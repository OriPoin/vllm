# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention E2E forced-preemption scenario.

Uses priority scheduling with A=10 (victim) and B=0 (protected) to force
SwapAttention preemption, then validates restart semantics and cleanup.
"""

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

from tests.v1.e2e.swap_attn.conftest import swap_attention_config

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.metrics.reader import (
    Counter,
    get_metrics_snapshot,
)

from tests.v1.e2e.swap_attn.conftest import (
    _check_hardware_prerequisites,
    resolve_model_path,
)
from tests.v1.e2e.swap_attn.helpers import (
    exact_prompt_token_ids,
)
from tests.v1.e2e.swap_attn.preemption_contract import (
    classify_preemption_observation,
)

PREEMPT_L1_BUDGET = 1968
PREEMPT_L2_BUDGET = 32
PREEMPT_L3_BUDGET = 16
PREEMPT_SINK = 4
PREEMPT_BLOCK_SIZE = 16
PREEMPT_MAX_MODEL_LEN = 16384
PREEMPT_GPU_UTIL = 0.70
PREEMPT_PROMPT_LEN = 2048
PREEMPT_MAX_TOKENS = 256
PREEMPT_MAX_NUM_SEQS = 8

_CALIB_AWAIT_TIMEOUT = 60
_AWAIT_TIMEOUT = 600


def _snapshot_counter(snapshot: dict | None, counter_name: str) -> int:
    if snapshot is None:
        return 0
    counters = snapshot.get("counters")
    if counters is None:
        return 0
    return int(counters.get(counter_name, 0))


def _prom_counter(name: str, metrics_snapshot: list) -> int:
    for m in metrics_snapshot:
        if m.name == name and isinstance(m, Counter):
            return m.value
    return 0


def _make_preempt_engine_args(
    model_path: Path, candidate_blocks: int | None = None
) -> AsyncEngineArgs:
    return AsyncEngineArgs(
        model=str(model_path),
        dtype="float16",
        enforce_eager=True,
        gpu_memory_utilization=PREEMPT_GPU_UTIL,
        max_model_len=2304 if candidate_blocks is not None else PREEMPT_MAX_MODEL_LEN,
        max_num_seqs=PREEMPT_MAX_NUM_SEQS,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        async_scheduling=False,
        enable_prefix_caching=False,
        block_size=PREEMPT_BLOCK_SIZE,
        num_gpu_blocks_override=candidate_blocks,
        scheduling_policy="priority" if candidate_blocks is not None else "fcfs",
        attention_config={
            **swap_attention_config("full"),
            "swap_l1_budget": PREEMPT_L1_BUDGET,
            "swap_l2_budget": PREEMPT_L2_BUDGET,
            "swap_l3_budget": PREEMPT_L3_BUDGET,
            "swap_num_sink_tokens": PREEMPT_SINK,
        },
        swap_attention_metrics=True,
    )


async def _get_worker_snapshot(engine) -> dict:
    try:
        results = await engine.collective_rpc(
            "get_swap_attention_snapshot"
        )
        if results:
            return results[0]
    except Exception:
        pass
    return {}


async def _get_metrics():
    return get_metrics_snapshot()


async def _drain_tokens(engine, request_id, prompt_ids, max_tokens, priority=0):
    tokens = []
    async for out in engine.generate(
        request_id=request_id,
        prompt={"prompt_token_ids": prompt_ids},
        sampling_params=SamplingParams(
            temperature=0, max_tokens=max_tokens, ignore_eos=True
        ),
        priority=priority,
    ):
        for completion in out.outputs:
            tokens.extend(completion.token_ids)
    return tokens


async def _await_condition(probe_coro, predicate, description, timeout_s=600):
    deadline = time.monotonic() + timeout_s
    backoff = 0.01
    last_value = None
    while time.monotonic() < deadline:
        value = await probe_coro()
        if predicate(value):
            return value
        last_value = value
        remaining = deadline - time.monotonic()
        await __import__("asyncio").sleep(min(backoff, remaining))
        backoff = min(backoff * 1.5, 0.250)
    raise AssertionError(
        f"Timed out waiting for: {description}\n"
        f"last probe value: {last_value!r}"
    )


def _write_calibration_result(outcome, counters_delta, block_count, restart_delta):
    path = os.environ.get("SWAPATT_CALIBRATION_RESULT")
    if path is None:
        return
    result = {
        "outcome": outcome,
        "block_count": block_count,
        "restart_delta": restart_delta,
        "counter_deltas": counters_delta,
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, path)


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_stress
@pytest.mark.swapatt_scenario("forced_preemption")
@pytest.mark.asyncio
async def test_forced_preemption(swapatt_model_path: Path, scenario_recorder):
    _check_hardware_prerequisites()

    calibration_mode = os.environ.get("SWAPATT_CALIBRATION_MODE") == "1"
    preempt_blocks_str = os.environ.get("SWAPATT_PREEMPTION_BLOCKS")
    if not calibration_mode and preempt_blocks_str is None:
        pytest.skip("SWAPATT_PREEMPTION_BLOCKS not set; run Task 13 calibration first")

    mpatch = __import__("pytest").MonkeyPatch()
    mpatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    preempt_blocks_int = (
        int(preempt_blocks_str) if preempt_blocks_str is not None else None
    )
    try:
        engine_args = _make_preempt_engine_args(
            swapatt_model_path, candidate_blocks=preempt_blocks_int
        )
        engine = AsyncLLM.from_engine_args(engine_args)
    except Exception:
        if calibration_mode:
            _write_calibration_result(
                "too_small", {}, preempt_blocks_int or 0, 0
            )
            mpatch.undo()
            return
        mpatch.undo()
        raise

    _calib_phase = "init"

    try:
        before_metrics = await _get_metrics()
        before_snap = await _get_worker_snapshot(engine)
        if scenario_recorder is not None:
            scenario_recorder.record_before(before_snap, before_metrics)

        prompt_a = exact_prompt_token_ids(PREEMPT_PROMPT_LEN)
        prompt_b = exact_prompt_token_ids(PREEMPT_PROMPT_LEN, identity=1)

        a_tokens: list[int] = []
        a_done = False

        async def _drain_a():
            nonlocal a_done
            try:
                async for out in engine.generate(
                    request_id="preempt-a",
                    prompt={"prompt_token_ids": prompt_a},
                    sampling_params=SamplingParams(
                        temperature=0,
                        max_tokens=PREEMPT_MAX_TOKENS,
                        ignore_eos=True,
                    ),
                    priority=10,
                ):
                    for completion in out.outputs:
                        a_tokens.extend(completion.token_ids)
            finally:
                a_done = True

        task_a = asyncio.create_task(_drain_a())

        _calib_phase = "a_compress"
        await _await_condition(
            lambda: _get_worker_snapshot(engine),
            lambda v: v.get("compressed_slots", 0) >= 1,
            "A compressed after prefill",
            timeout_s=_CALIB_AWAIT_TIMEOUT if calibration_mode else _AWAIT_TIMEOUT,
        )

        snap_after_a_comp = await _get_worker_snapshot(engine)
        a_compressions_before_b = _snapshot_counter(
            snap_after_a_comp, "compressions_completed"
        )
        assert a_compressions_before_b >= 1, (
            f"A should have compression ack before B, got {a_compressions_before_b}"
        )

        async def _reclaim_probe():
            snap = await _get_worker_snapshot(engine)
            metrics = await _get_metrics()
            reclaim = _prom_counter(
                "vllm:swap_attention_reclaim_events", metrics
            )
            return snap, reclaim

        _calib_phase = "reclaim"
        await _await_condition(
            _reclaim_probe,
            lambda v: v[1] > _prom_counter(
                "vllm:swap_attention_reclaim_events", before_metrics
            ),
            "reclaim event after A compression",
            timeout_s=_CALIB_AWAIT_TIMEOUT if calibration_mode else _AWAIT_TIMEOUT,
        )

        b_tokens: list[int] = []
        b_done = False

        async def _drain_b():
            nonlocal b_done
            try:
                async for out in engine.generate(
                    request_id="preempt-b",
                    prompt={"prompt_token_ids": prompt_b},
                    sampling_params=SamplingParams(
                        temperature=0,
                        max_tokens=PREEMPT_MAX_TOKENS,
                        ignore_eos=True,
                    ),
                    priority=0,
                ):
                    for completion in out.outputs:
                        b_tokens.extend(completion.token_ids)
            finally:
                b_done = True

        task_b = asyncio.create_task(_drain_b())

        _calib_phase = "both_compress"
        async def _both_compressed_probe():
            snap = await _get_worker_snapshot(engine)
            return (
                snap.get("compressed_slots", 0),
                _snapshot_counter(snap, "compressions_completed"),
                _snapshot_counter(snap, "request_restarts"),
            )

        both_result = await _await_condition(
            _both_compressed_probe,
            lambda v: v[0] >= 2 and v[1] >= 2 and v[2] == 0,
            "both A and B compressed with zero prior preemptions",
            timeout_s=_CALIB_AWAIT_TIMEOUT if calibration_mode else _AWAIT_TIMEOUT,
        )

        b_tokens_at_boundary = len(b_tokens)
        _compact_at_boundary = _snapshot_counter(
            await _get_worker_snapshot(engine), "compact_decode_layer_calls"
        )

        async def _preemption_probe():
            snap = await _get_worker_snapshot(engine)
            return (
                _snapshot_counter(snap, "request_restarts"),
                len(b_tokens),
            )

        _calib_phase = "preemption"
        await _await_condition(
            _preemption_probe,
            lambda v: v[0] >= 1,
            "A preemption (request_restarts >= 1)",
            timeout_s=_CALIB_AWAIT_TIMEOUT if calibration_mode else _AWAIT_TIMEOUT,
        )

        b_advance = len(b_tokens) - b_tokens_at_boundary
        assert b_advance <= 64, (
            f"B advanced by {b_advance} tokens before preemption, expected <= 64"
        )

        _calib_phase = "gather"
        await asyncio.gather(task_a, task_b, return_exceptions=True)

        for t in (task_a, task_b):
            exc = t.exception()
            if exc is not None:
                if calibration_mode:
                    _write_calibration_result(
                        "too_small",
                        {},
                        preempt_blocks_int or 0,
                        0,
                    )
                    return
                raise exc

        after_snap = await _get_worker_snapshot(engine)
        after_metrics = await _get_metrics()

        _calib_phase = "assertions"
        restart_delta = (
            _snapshot_counter(after_snap, "request_restarts")
            - _snapshot_counter(before_snap, "request_restarts")
        )
        assert restart_delta >= 1, (
            f"request_restarts delta={restart_delta} expected >= 1"
        )

        comp_after = _snapshot_counter(after_snap, "compressions_completed")
        assert comp_after >= 3, (
            f"total compressions_completed={comp_after} expected >= 3 "
            f"(A first, B first, A restart)"
        )

        corrupted_delta = (
            _prom_counter("vllm:corrupted_requests", after_metrics)
            - _prom_counter("vllm:corrupted_requests", before_metrics)
        )
        assert corrupted_delta == 0, (
            f"corrupted_requests delta={corrupted_delta} expected 0"
        )

        assert len(a_tokens) > 0, "A should produce tokens even after preemption"
        assert len(b_tokens) > 0, "B should produce tokens"

        assert a_done, "A should complete after restart"
        assert b_done, "B should complete"

        after_slots = after_snap.get("active_slots", 99)
        assert after_slots == 0, (
            f"final active_slots={after_slots} expected 0"
        )

        if scenario_recorder is not None:
            scenario_recorder.record_output(a_tokens + b_tokens)
            scenario_recorder.record_after(after_snap, after_metrics)
            free_blocks = _prom_counter(
                "vllm:swap_attention_current_free_blocks", after_metrics
            )
            scenario_recorder.record_final_resources(
                after_snap.get("active_slots", 0),
                after_snap.get("compressed_slots", 0),
                free_blocks,
            )
            scenario_recorder.record_golden_comparison(
                "forced_preemption", None, a_tokens + b_tokens
            )

        if calibration_mode:
            counter_deltas = {
                "request_restarts": restart_delta,
                "compressions_completed": (
                    comp_after
                    - _snapshot_counter(before_snap, "compressions_completed")
                ),
            }
            outcome = classify_preemption_observation(
                both_compressed=True,
                restart_delta=restart_delta,
                b_advance=b_advance,
                a_completed=a_done,
                b_completed=b_done,
            )
            _write_calibration_result(
                outcome,
                counter_deltas,
                preempt_blocks_int,
                restart_delta,
            )
            return

    except Exception as e:
        if calibration_mode:
            if _calib_phase in ("a_compress", "reclaim", "both_compress", "gather"):
                outcome = "too_small"
            elif _calib_phase in ("preemption",):
                outcome = "too_large"
            elif _calib_phase == "assertions":
                msg = str(e)
                if "b_advance" in msg or "restart_delta" in msg:
                    outcome = "too_large"
                else:
                    outcome = "probe_error"
            else:
                outcome = "probe_error"
            _write_calibration_result(
                outcome, {}, preempt_blocks_int or 0, 0
            )
        else:
            raise
    finally:
        engine.shutdown()
        mpatch.undo()
        __import__("torch").cuda.empty_cache()
        __import__("torch").cuda.synchronize()
