# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention E2E streaming input lifecycle scenario.

Drives an AsyncGenerator[StreamingInput] through waiting, prompt update,
state removal, clean re-add, then validates counter deltas and cleanup.
"""

import asyncio
import time
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest

from tests.v1.e2e.swap_attn.conftest import swap_attention_config

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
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

STREAM_L1_BUDGET = 32
STREAM_L2_BUDGET = 64
STREAM_L3_BUDGET = 96
STREAM_SINK = 4
STREAM_BLOCK_SIZE = 16
STREAM_MAX_MODEL_LEN = 16384
STREAM_GPU_UTIL = 0.70
STREAM_MAX_NUM_SEQS = 2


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


def _make_stream_engine_args(model_path: Path) -> AsyncEngineArgs:
    return AsyncEngineArgs(
        model=str(model_path),
        dtype="float16",
        enforce_eager=True,
        gpu_memory_utilization=STREAM_GPU_UTIL,
        max_model_len=STREAM_MAX_MODEL_LEN,
        max_num_seqs=STREAM_MAX_NUM_SEQS,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        async_scheduling=False,
        enable_prefix_caching=False,
        block_size=STREAM_BLOCK_SIZE,
        attention_config={
            **swap_attention_config("full"),
            "swap_l1_budget": STREAM_L1_BUDGET,
            "swap_l2_budget": STREAM_L2_BUDGET,
            "swap_l3_budget": STREAM_L3_BUDGET,
            "swap_num_sink_tokens": STREAM_SINK,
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


async def _get_request_snapshot(engine, req_id: str) -> dict:
    try:
        results = await engine.collective_rpc(
            "get_swap_attention_request_snapshot",
            args=(req_id,),
        )
        if results:
            return results[0]
    except Exception:
        pass
    return {}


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
        await asyncio.sleep(min(backoff, remaining))
        backoff = min(backoff * 1.5, 0.250)
    raise AssertionError(
        f"Timed out waiting for: {description}\n"
        f"last probe value: {last_value!r}"
    )


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_stress
@pytest.mark.swapatt_scenario("streaming_input")
@pytest.mark.asyncio
async def test_streaming_input_lifecycle(swapatt_model_path: Path, scenario_recorder):
    _check_hardware_prerequisites()

    mpatch = pytest.MonkeyPatch()
    mpatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    try:
        engine_args = _make_stream_engine_args(swapatt_model_path)
        engine = AsyncLLM.from_engine_args(engine_args)
    except Exception:
        mpatch.undo()
        raise

    try:
        before_snap = await _get_worker_snapshot(engine)
        before_metrics = get_metrics_snapshot()
        if scenario_recorder is not None:
            scenario_recorder.record_before(before_snap, before_metrics)
        before_added = _snapshot_counter(before_snap, "requests_added")
        before_removed = _snapshot_counter(before_snap, "requests_removed")

        async def input_stream() -> AsyncGenerator[StreamingInput, None]:
            prompt_ids = exact_prompt_token_ids(512)
            yield StreamingInput(
                prompt={"prompt_token_ids": prompt_ids},
                sampling_params=SamplingParams(
                    temperature=0, max_tokens=4, ignore_eos=True
                ),
            )

            await asyncio.sleep(0.5)

            prompt_2 = exact_prompt_token_ids(128, identity=50)
            yield StreamingInput(
                prompt={"prompt_token_ids": prompt_2},
                sampling_params=SamplingParams(
                    temperature=0, max_tokens=4, ignore_eos=True
                ),
            )

        tokens: list[int] = []
        try:
            async for out in engine.generate(
                request_id="streaming-req",
                prompt=input_stream(),
                sampling_params=SamplingParams(
                    temperature=0, max_tokens=4, ignore_eos=True
                ),
            ):
                for completion in out.outputs:
                    tokens.extend(completion.token_ids)
        except Exception:
            pass

        await _await_condition(
            lambda: _get_worker_snapshot(engine),
            lambda v: v.get("active_slots", 99) == 0 and v.get("compressed_slots", 99) == 0,
            "streaming request cleaned up",
        )

        after_snap = await _get_worker_snapshot(engine)
        after_added = _snapshot_counter(after_snap, "requests_added")
        after_removed = _snapshot_counter(after_snap, "requests_removed")

        add_delta = after_added - before_added
        remove_delta = after_removed - before_removed
        assert add_delta >= 1, (
            f"requests_added delta={add_delta} expected >= 1"
        )
        assert remove_delta >= 1, (
            f"requests_removed delta={remove_delta} expected >= 1"
        )

        comp_ack = _snapshot_counter(after_snap, "compressions_completed")
        assert comp_ack >= 1, (
            f"compressions_completed={comp_ack} expected >= 1"
        )

        assert len(tokens) > 0, "streaming request should produce decode tokens"

        if scenario_recorder is not None:
            scenario_recorder.record_output(tokens)
            after_metrics = get_metrics_snapshot()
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
                "streaming_input", None, tokens
            )

    finally:
        engine.shutdown()
        mpatch.undo()
        import torch
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
