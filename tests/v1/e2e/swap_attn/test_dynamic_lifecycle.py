# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention E2E dynamic lifecycle scenarios.

Verifies:
- Mixed batching: decode + prefill interleaving.
- 16-request concurrency at max_num_seqs.
- Real abort and request-ID reuse across PREFILLING / COMPRESSED phases.
"""

import asyncio
import json
import time
from pathlib import Path

import pytest
import torch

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

GOLDEN_PATH = Path(__file__).parent / "golden" / "qwen3_0_6b.json"

TEST_GPU_UTIL = 0.70
TEST_MAX_MODEL_LEN = 16384
TEST_L1_BUDGET = 32
TEST_L2_BUDGET = 64
TEST_L3_BUDGET = 96
TEST_SINK = 4


# ---------------------------------------------------------------------------
#  Async helpers
# ---------------------------------------------------------------------------


def _load_golden():
    if not GOLDEN_PATH.exists():
        return None
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _make_async_engine_args(model_path: Path, max_num_seqs: int) -> AsyncEngineArgs:
    return AsyncEngineArgs(
        model=str(model_path),
        dtype="float16",
        enforce_eager=True,
        gpu_memory_utilization=TEST_GPU_UTIL,
        max_model_len=TEST_MAX_MODEL_LEN,
        max_num_seqs=max_num_seqs,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        async_scheduling=False,
        enable_prefix_caching=False,
        attention_config={
            **swap_attention_config("full"),
            "swap_l1_budget": TEST_L1_BUDGET,
            "swap_l2_budget": TEST_L2_BUDGET,
            "swap_l3_budget": TEST_L3_BUDGET,
            "swap_num_sink_tokens": TEST_SINK,
        },
        swap_attention_metrics=True,
    )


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


async def _aw_poll(probe_coro, predicate, description: str, timeout_s: float = 600):
    deadline = time.monotonic() + timeout_s
    backoff = 0.01
    last_value = None
    while time.monotonic() < deadline:
        value = await probe_coro()
        if predicate(value):
            return value
        last_value = value
        remaining = deadline - time.monotonic()
        await asyncio.sleep(min(backoff, remaining))
        backoff = min(backoff * 1.5, 0.250)
    raise AssertionError(
        f"Timed out waiting for: {description}\n"
        f"last probe value: {last_value!r}"
    )


async def _collect_tokens(engine, request_id, prompt_ids, max_tokens, ignore_eos=True):
    tokens = []
    async for out in engine.generate(
        request_id=request_id,
        prompt={"prompt_token_ids": prompt_ids},
        sampling_params=SamplingParams(
            temperature=0, max_tokens=max_tokens, ignore_eos=ignore_eos
        ),
    ):
        for completion in out.outputs:
            tokens.extend(completion.token_ids)
    return tokens


async def _get_worker_snapshot(engine) -> dict:
    try:
        results = await asyncio.wait_for(
            engine.collective_rpc("get_swap_attention_snapshot"),
            timeout=2.0,
        )
        if results:
            return results[0]
    except asyncio.TimeoutError:
        pass
    return {}


async def _get_request_phase(engine, req_id: str) -> str:
    try:
        results = await asyncio.wait_for(
            engine.collective_rpc(
                "get_swap_attention_request_snapshot",
                args=(req_id,),
            ),
            timeout=1.0,
        )
        if results:
            return str(results[0].get("phase", "UNKNOWN"))
    except (asyncio.TimeoutError, Exception):
        pass
    return "UNKNOWN"


async def _get_metrics():
    return get_metrics_snapshot()


def _cleanup():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
#  Step 1: Mixed batching
# ---------------------------------------------------------------------------


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_scenario("mixed_batch")
@pytest.mark.asyncio
async def test_mixed_batch(swapatt_model_path: Path, scenario_recorder):
    _check_hardware_prerequisites()

    mpatch = pytest.MonkeyPatch()
    mpatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    try:
        engine_args = _make_async_engine_args(swapatt_model_path, max_num_seqs=2)
        engine = AsyncLLM.from_engine_args(engine_args)
    except Exception:
        mpatch.undo()
        raise
    try:
        before_metrics = await _get_metrics()
        if scenario_recorder is not None:
            scenario_recorder.record_before(None, before_metrics)

        # ---- Phase 1: start A, wait until compressed ----
        gen_a = engine.generate(
            request_id="mixed-a",
            prompt={"prompt_token_ids": exact_prompt_token_ids(2048)},
            sampling_params=SamplingParams(
                temperature=0, max_tokens=128, ignore_eos=True
            ),
        )

        a_tokens: list[int] = []
        a_done = False

        async def _drain_a():
            nonlocal a_done
            try:
                async for out in gen_a:
                    for completion in out.outputs:
                        a_tokens.extend(completion.token_ids)
            except Exception:
                pass
            finally:
                a_done = True

        task_a = asyncio.create_task(_drain_a())

        async def _compressed_slots_probe():
            snap = await _get_worker_snapshot(engine)
            return snap.get("compressed_slots", 0)

        await _aw_poll(
            _compressed_slots_probe,
            lambda v: v >= 1,
            "compressed_slots >= 1",
        )

        before_b_snap = await _get_worker_snapshot(engine)
        before_b_compact = _snapshot_counter(
            before_b_snap, "compact_decode_layer_calls"
        )

        # ---- Phase 2: start B while A is still decoding ----
        gen_b = engine.generate(
            request_id="mixed-b",
            prompt={
                "prompt_token_ids": exact_prompt_token_ids(4096, identity=1)
            },
            sampling_params=SamplingParams(
                temperature=0, max_tokens=8, ignore_eos=True
            ),
        )

        b_tokens: list[int] = []
        b_done = False

        async def _drain_b():
            nonlocal b_done
            try:
                async for out in gen_b:
                    for completion in out.outputs:
                        b_tokens.extend(completion.token_ids)
            except Exception:
                pass
            finally:
                b_done = True

        task_b = asyncio.create_task(_drain_b())

        # ---- Phase 3: drain both, checking conditions ----
        mixed_seen = False
        a_compact_increased = False

        _, pre_b_mixed, _ = await _mixed_probe(engine)

        while not (a_done and b_done):
            snap, mixed_val, compact_val = await _mixed_probe(engine)

            if not mixed_seen and mixed_val > pre_b_mixed:
                mixed_seen = True

            if not a_compact_increased and compact_val > before_b_compact:
                a_compact_increased = True

            await asyncio.sleep(0.01)

        after_snap = await _get_worker_snapshot(engine)
        after_metrics = await _get_metrics()

        # ---- Assertions ----
        assert len(a_tokens) > 0, "A should produce decode tokens"
        assert len(b_tokens) > 0, "B should produce decode tokens"

        assert mixed_seen, (
            "mixed_prefill_decode_steps should increase after B is added"
        )
        assert a_compact_increased, (
            "A's compact_decode_layer_calls should increase after B is added"
        )

        b_comp_delta = (
            _snapshot_counter(after_snap, "compressions_completed")
            - _snapshot_counter(before_b_snap, "compressions_completed")
        )
        assert b_comp_delta >= 1, (
            f"B should get compression acknowledgement, got delta={b_comp_delta}"
        )

        corrupted_delta = (
            _prom_counter("vllm:corrupted_requests", after_metrics)
            - _prom_counter("vllm:corrupted_requests", before_metrics)
        )
        assert corrupted_delta == 0, (
            f"corrupted_requests delta={corrupted_delta} expected 0"
        )

        g = _load_golden()
        if g is not None:
            expected = g.get("outputs", {}).get("mixed_batch")
            if expected is not None:
                assert a_tokens + b_tokens == expected, (
                    f"mixed_batch output mismatch:\n"
                    f"  expected: {expected}\n"
                    f"  got:      {a_tokens + b_tokens}"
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
            g = _load_golden()
            expected = g.get("outputs", {}).get("mixed_batch") if g is not None else None
            scenario_recorder.record_golden_comparison(
                "mixed_batch", expected, a_tokens + b_tokens
            )

    finally:
        engine.shutdown()
        mpatch.undo()
        _cleanup()


async def _mixed_probe(engine):
    snap = await _get_worker_snapshot(engine)
    counters = snap.get("counters", {})
    mixed_steps = counters.get("mixed_prefill_decode_steps", 0)
    compact_calls = counters.get("compact_decode_layer_calls", 0)
    return snap, mixed_steps, compact_calls


# ---------------------------------------------------------------------------
#  Step 2: 16-request concurrency
# ---------------------------------------------------------------------------


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_scenario("concurrent_16")
@pytest.mark.asyncio
async def test_concurrent_16(swapatt_model_path: Path, scenario_recorder):
    _check_hardware_prerequisites()

    num_reqs = 16
    mpatch = pytest.MonkeyPatch()
    mpatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    try:
        engine_args = _make_async_engine_args(swapatt_model_path, max_num_seqs=num_reqs)
        engine = AsyncLLM.from_engine_args(engine_args)
    except Exception:
        mpatch.undo()
        raise
    try:
        before_metrics = await _get_metrics()
        if scenario_recorder is not None:
            scenario_recorder.record_before(None, before_metrics)

        prompt_lengths = [192 + i * 16 for i in range(num_reqs)]

        async def _run_one(idx: int) -> tuple[int, list[int]]:
            tokens = await _collect_tokens(
                engine,
                f"concurrent-{idx}",
                exact_prompt_token_ids(prompt_lengths[idx], identity=idx + 1),
                max_tokens=8,
            )
            return idx, tokens

        tasks = [asyncio.create_task(_run_one(i)) for i in range(num_reqs)]
        results = await asyncio.gather(*tasks)

        after_snap = await _get_worker_snapshot(engine)
        after_metrics = await _get_metrics()

        # ---- Assertions ----
        peak = after_snap.get("peak_active_slots", 0)
        assert peak == num_reqs, (
            f"peak_active_slots={peak} expected == {num_reqs}"
        )

        ack_delta = _snapshot_counter(after_snap, "compressions_completed")
        assert ack_delta >= num_reqs, (
            f"compressions_completed delta={ack_delta} expected >= {num_reqs}"
        )

        restart_delta = _snapshot_counter(after_snap, "request_restarts")
        assert restart_delta == 0, (
            f"request_restarts delta={restart_delta} expected 0 (no preemption)"
        )

        corrupted_delta = (
            _prom_counter("vllm:corrupted_requests", after_metrics)
            - _prom_counter("vllm:corrupted_requests", before_metrics)
        )
        assert corrupted_delta == 0, (
            f"corrupted_requests delta={corrupted_delta} expected 0"
        )

        for idx, tokens in results:
            assert len(tokens) > 0, f"request {idx} should produce tokens"

        g = _load_golden()
        if g is not None:
            expected_concurrent = g.get("outputs", {}).get("concurrent_16")
            if expected_concurrent is not None:
                for check_idx in (0, 7, 15):
                    _, check_tokens = results[check_idx]
                    expected_tokens = expected_concurrent[check_idx]
                    assert check_tokens == expected_tokens, (
                        f"request {check_idx} output mismatch:\n"
                        f"  expected: {expected_tokens}\n"
                        f"  got:      {check_tokens}"
                    )

        if scenario_recorder is not None:
            all_outputs: list[int] = []
            for _, tokens in results:
                all_outputs.extend(tokens)
            scenario_recorder.record_output(all_outputs)
            scenario_recorder.record_after(after_snap, after_metrics)
            free_blocks = _prom_counter(
                "vllm:swap_attention_current_free_blocks", after_metrics
            )
            scenario_recorder.record_final_resources(
                after_snap.get("active_slots", 0),
                after_snap.get("compressed_slots", 0),
                free_blocks,
            )
            g = _load_golden()
            expected = g.get("outputs", {}).get("concurrent_16") if g is not None else None
            scenario_recorder.record_golden_comparison(
                "concurrent_16", expected, all_outputs
            )

    finally:
        engine.shutdown()
        mpatch.undo()
        _cleanup()


# ---------------------------------------------------------------------------
#  Step 3: Real abort and request-ID reuse
# ---------------------------------------------------------------------------


async def _abort_and_reuse(
    engine: AsyncLLM,
    abort_phase: str,
    before_metrics: list,
):
    """Submit, wait for activity, abort, wait for cleanup, re-add with same ID."""
    req_id = "reused-request"

    # ---- Phase 1: Submit ----
    gen = engine.generate(
        request_id=req_id,
        prompt={"prompt_token_ids": exact_prompt_token_ids(4096)},
        sampling_params=SamplingParams(
            temperature=0, max_tokens=128, ignore_eos=True
        ),
    )

    outputs_before_abort = []
    drain_done = False
    gen_started = asyncio.Event()

    async def _drain_gen():
        nonlocal drain_done
        try:
            async for out in gen:
                outputs_before_abort.append(out)
                if not gen_started.is_set():
                    gen_started.set()
        except Exception:
            pass
        finally:
            drain_done = True

    drain_task = asyncio.create_task(_drain_gen())

    # ---- Phase 2: Wait for request to be active ----
    try:
        await asyncio.wait_for(gen_started.wait(), timeout=600.0)
    except asyncio.TimeoutError:
        drain_task.cancel()
        try:
            await drain_task
        except asyncio.CancelledError:
            pass
        raise AssertionError("Request never became active")

    # For COMPRESSED phase: wait until post-prefill (first output received)
    if abort_phase == "COMPRESSED":
        async def _post_prefill():
            while not drain_done and len(outputs_before_abort) < 1:
                await asyncio.sleep(0.01)
            return len(outputs_before_abort) >= 1

        try:
            await asyncio.wait_for(_post_prefill(), timeout=600.0)
        except asyncio.TimeoutError:
            drain_task.cancel()
            try:
                await drain_task
            except asyncio.CancelledError:
                pass
            raise AssertionError(
                "Request never completed prefill in COMPRESSED test"
            )

    # ---- Phase 3: Abort ----
    before_abort_snap = await _get_worker_snapshot(engine)
    before_abort_ack = _snapshot_counter(
        before_abort_snap, "compressions_completed"
    )

    await engine.abort(req_id)

    # ---- Phase 4: Wait for cleanup ----
    async def _cleanup_probe():
        snap = await _get_worker_snapshot(engine)
        return snap.get("active_slots", 99), snap.get("compressed_slots", 99)

    await _aw_poll(
        _cleanup_probe,
        lambda v: v[0] == 0 and v[1] == 0,
        "active_slots == 0 and compressed_slots == 0",
    )

    after_abort_snap = await _get_worker_snapshot(engine)
    after_abort_ack = _snapshot_counter(
        after_abort_snap, "compressions_completed"
    )

    stale_ack = after_abort_ack - before_abort_ack
    assert stale_ack == 0, (
        f"no stale acknowledgement expected between abort and re-add, "
        f"got delta={stale_ack}"
    )

    # ---- Phase 5: Re-add with same request ID ----
    new_tokens = await _collect_tokens(
        engine, req_id, exact_prompt_token_ids(2048, identity=42), max_tokens=8
    )

    after_snap = await _get_worker_snapshot(engine)
    after_metrics = await _get_metrics()

    # ---- Assertions for re-added request ----
    assert len(new_tokens) > 0, (
        f"re-added request [{abort_phase}] should produce decode tokens"
    )

    new_bootstrap = (
        _snapshot_counter(after_snap, "bootstrap_layer_calls")
        - _snapshot_counter(after_abort_snap, "bootstrap_layer_calls")
    )
    assert new_bootstrap >= 24, (
        f"[{abort_phase}] re-added request bootstrap_layer_calls "
        f"delta={new_bootstrap} expected >= 24"
    )

    new_ack = (
        _snapshot_counter(after_snap, "compressions_completed")
        - after_abort_ack
    )
    assert new_ack >= 1, (
        f"[{abort_phase}] re-added request should get compression "
        f"acknowledgement, got delta={new_ack}"
    )

    corrupted_delta = (
        _prom_counter("vllm:corrupted_requests", after_metrics)
        - _prom_counter("vllm:corrupted_requests", before_metrics)
    )
    assert corrupted_delta == 0, (
        f"[{abort_phase}] corrupted_requests delta={corrupted_delta} expected 0"
    )

    if not drain_done:
        drain_task.cancel()
        try:
            await drain_task
        except asyncio.CancelledError:
            pass

    return new_tokens


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_stress
@pytest.mark.swapatt_scenario("abort_reuse")
@pytest.mark.asyncio
@pytest.mark.parametrize("abort_phase", ["PREFILLING", "COMPRESSED"])
async def test_abort_and_reuse(swapatt_model_path: Path, abort_phase: str, scenario_recorder):
    _check_hardware_prerequisites()

    mpatch = pytest.MonkeyPatch()
    mpatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    try:
        engine_args = _make_async_engine_args(swapatt_model_path, max_num_seqs=2)
        engine = AsyncLLM.from_engine_args(engine_args)
    except Exception:
        mpatch.undo()
        raise
    try:
        before_metrics = await _get_metrics()
        new_tokens = await _abort_and_reuse(engine, abort_phase, before_metrics)

        if scenario_recorder is not None:
            after_metrics = await _get_metrics()
            scenario_recorder.record_output(new_tokens)
            after_snap = await _get_worker_snapshot(engine)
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
                "abort_reuse", None, new_tokens
            )
    finally:
        engine.shutdown()
        mpatch.undo()
        _cleanup()
