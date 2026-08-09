# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention E2E resource reuse and cache-group isolation scenarios.

Verifies:
- Resource reuse: warm engine, 5 request waves, zero slots after each wave.
- Cache-group isolation: null-prefix count formula, inactive group zero nulls.
"""

import asyncio
import gc
import time
from pathlib import Path

import pytest
import torch

from tests.v1.e2e.swap_attn.conftest import (
    _check_hardware_prerequisites,
    resolve_model_path,
    swap_attention_config,
)
from tests.v1.e2e.swap_attn.helpers import (
    exact_prompt_token_ids,
    worker_snapshot,
)
from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.metrics.reader import (
    Counter,
    Gauge,
    get_metrics_snapshot,
)

RESOURCE_L1_BUDGET = 32
RESOURCE_L2_BUDGET = 64
RESOURCE_L3_BUDGET = 96
RESOURCE_SINK = 4
RESOURCE_BLOCK_SIZE = 16
RESOURCE_MAX_MODEL_LEN = 16384
RESOURCE_GPU_UTIL = 0.70
RESOURCE_MAX_NUM_SEQS = 8

ALLOCATED_MEMORY_LIMIT_MIB = 64
RESERVED_MEMORY_LIMIT_MIB = 256

RESOURCE_SPEC_K = 4

ZERO_LIVE_COUNTS = {
    "rounds": 0,
    "journals": 0,
    "target_plans": 0,
    "tier_plans": 0,
    "overlays": 0,
    "publications": 0,
    "leases": 0,
}

# Subproject D extends live_counts() with score_tasks/partial_tasks (both
# zero for every async backend after a request); the B2 7-key dict is kept
# for the older resource-reuse leg.
CPU_ZERO_LIVE_COUNTS = {
    **ZERO_LIVE_COUNTS,
    "score_tasks": 0,
    "partial_tasks": 0,
}


def _spec_config(k: int) -> dict:
    return {
        "method": "swapatt_self",
        "num_speculative_tokens": k,
        "draft_sample_method": "greedy",
    }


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


def _gauge_value(name: str, metrics_snapshot: list, label_filter=None) -> int:
    for m in metrics_snapshot:
        if m.name == name and isinstance(m, Gauge):
            if label_filter is None:
                return int(m.value)
            if all(m.labels.get(k) == v for k, v in label_filter.items()):
                return int(m.value)
    return 0


def _make_resource_engine_kwargs(
    model_path: Path, max_num_seqs: int = RESOURCE_MAX_NUM_SEQS
) -> dict:
    return {
        "model": str(model_path),
        "dtype": "float16",
        "enforce_eager": True,
        "gpu_memory_utilization": RESOURCE_GPU_UTIL,
        "max_model_len": RESOURCE_MAX_MODEL_LEN,
        "max_num_seqs": max_num_seqs,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "block_size": RESOURCE_BLOCK_SIZE,
        "attention_config": {
            **swap_attention_config("full"),
            "swap_l1_budget": RESOURCE_L1_BUDGET,
            "swap_l2_budget": RESOURCE_L2_BUDGET,
            "swap_l3_budget": RESOURCE_L3_BUDGET,
            "swap_num_sink_tokens": RESOURCE_SINK,
        },
        "swap_attention_metrics": True,
    }


def _make_iso_engine_args(model_path: Path) -> AsyncEngineArgs:
    return AsyncEngineArgs(
        model=str(model_path),
        dtype="float16",
        enforce_eager=True,
        gpu_memory_utilization=RESOURCE_GPU_UTIL,
        max_model_len=RESOURCE_MAX_MODEL_LEN,
        max_num_seqs=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        async_scheduling=False,
        enable_prefix_caching=False,
        block_size=RESOURCE_BLOCK_SIZE,
        attention_config={
            **swap_attention_config("full"),
            "swap_l1_budget": RESOURCE_L1_BUDGET,
            "swap_l2_budget": RESOURCE_L2_BUDGET,
            "swap_l3_budget": RESOURCE_L3_BUDGET,
            "swap_num_sink_tokens": RESOURCE_SINK,
        },
        swap_attention_metrics=True,
    )


def _synchronize_and_collect():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def _get_gpu_memory_mib():
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    used = total_bytes - free_bytes
    return used // (1024 * 1024)


# ---------------------------------------------------------------------------
#  gpu_async resource evidence
# ---------------------------------------------------------------------------


@pytest.mark.swapatt_e2e
def test_gpu_async_zero_live_resources_after_every_request():
    """gpu_async: zero live resources and no custom KV after every request.

    Runs with the resource budgets (B = 32+64+96 = 192 tokens) so the
    256-token prompts sit in the bounded-retention regime; the transaction
    lifecycle must still return to zero live rounds/journals/plans/overlays
    after each request and the engine must shut down cleanly.
    """
    _check_hardware_prerequisites()
    model_path = resolve_model_path()

    mpatch = pytest.MonkeyPatch()
    mpatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")

    spec_config = _spec_config(RESOURCE_SPEC_K)
    kwargs = _make_resource_engine_kwargs(model_path)
    kwargs["attention_config"] = {
        **swap_attention_config("full", speculative_config=spec_config),
        "swap_l1_budget": RESOURCE_L1_BUDGET,
        "swap_l2_budget": RESOURCE_L2_BUDGET,
        "swap_l3_budget": RESOURCE_L3_BUDGET,
        "swap_num_sink_tokens": RESOURCE_SINK,
    }
    kwargs["speculative_config"] = spec_config
    llm = LLM(**kwargs)
    try:
        sampling_params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        for wave in range(2):
            for i in range(2):
                llm.generate(
                    {
                        "prompt_token_ids": exact_prompt_token_ids(
                            256, identity=wave * 10 + i
                        )
                    },
                    sampling_params,
                )
            _synchronize_and_collect()
            after_snap = worker_snapshot(llm)
            assert after_snap is not None, f"wave {wave}: worker snapshot is None"
            assert after_snap.get("active_slots", -1) == 0, (
                f"wave {wave}: active_slots={after_snap.get('active_slots', -1)}"
            )
            assert after_snap["live_counts"] == CPU_ZERO_LIVE_COUNTS, (
                f"wave {wave}: live_counts={after_snap['live_counts']}"
            )
            assert after_snap["custom_draft_target_kv_blocks"] == 0
    finally:
        del llm
        mpatch.undo()
        _synchronize_and_collect()


# ---------------------------------------------------------------------------
#  cpu_async resource evidence (Subproject D)
# ---------------------------------------------------------------------------


@pytest.mark.swapatt_e2e
def test_cpu_async_zero_live_resources_after_every_request():
    """cpu_async: zero live resources (incl. score/partial tasks) and no
    custom KV after every request, with zero complete-L3 transfer.

    Mirrors the gpu_async leg: the resource budgets (B = 32+64+96 = 192
    tokens) keep the 256-token prompts in the bounded-retention regime, so
    the CPU score pipeline and the streamed target path must fully drain
    after each request and the engine must shut down cleanly.
    """
    _check_hardware_prerequisites()
    model_path = resolve_model_path()

    mpatch = pytest.MonkeyPatch()
    mpatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")

    spec_config = _spec_config(RESOURCE_SPEC_K)
    kwargs = _make_resource_engine_kwargs(model_path)
    kwargs["attention_config"] = {
        **swap_attention_config("full", speculative_config=spec_config),
        "swap_l1_budget": RESOURCE_L1_BUDGET,
        "swap_l2_budget": RESOURCE_L2_BUDGET,
        "swap_l3_budget": RESOURCE_L3_BUDGET,
        "swap_num_sink_tokens": RESOURCE_SINK,
        "swap_l3_backend": "cpu_async",
    }
    kwargs["speculative_config"] = spec_config
    llm = LLM(**kwargs)
    try:
        sampling_params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        for wave in range(2):
            for i in range(2):
                llm.generate(
                    {
                        "prompt_token_ids": exact_prompt_token_ids(
                            256, identity=wave * 10 + i
                        )
                    },
                    sampling_params,
                )
            _synchronize_and_collect()
            after_snap = worker_snapshot(llm)
            assert after_snap is not None, f"wave {wave}: worker snapshot is None"
            assert after_snap.get("active_slots", -1) == 0, (
                f"wave {wave}: active_slots={after_snap.get('active_slots', -1)}"
            )
            assert after_snap["live_counts"] == CPU_ZERO_LIVE_COUNTS, (
                f"wave {wave}: live_counts={after_snap['live_counts']}"
            )
            assert after_snap["custom_draft_target_kv_blocks"] == 0
            assert after_snap["complete_l3_transfer_bytes"] == 0
    finally:
        del llm
        mpatch.undo()
        _synchronize_and_collect()


# ---------------------------------------------------------------------------
#  resource_reuse
# ---------------------------------------------------------------------------


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_stress
@pytest.mark.swapatt_scenario("resource_reuse")
def test_resource_reuse(swapatt_model_path: Path, scenario_recorder):
    _check_hardware_prerequisites()

    mpatch = pytest.MonkeyPatch()
    mpatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")

    kwargs = _make_resource_engine_kwargs(swapatt_model_path)
    llm = LLM(**kwargs)
    try:
        prompt_ids = exact_prompt_token_ids(256)
        sampling_params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)

        _ = llm.generate({"prompt_token_ids": prompt_ids}, sampling_params)
        _synchronize_and_collect()

        baseline_free = _gauge_value(
            "vllm:swap_attention_current_free_blocks", get_metrics_snapshot()
        )
        baseline_memory_mib = _get_gpu_memory_mib()

        before_prom = get_metrics_snapshot()
        before_worker = worker_snapshot(llm)
        if scenario_recorder is not None:
            scenario_recorder.record_before(before_worker, before_prom)

        for wave in range(5):
            for i in range(2):
                llm.generate(
                    {
                        "prompt_token_ids": exact_prompt_token_ids(
                            256, identity=wave * 10 + i
                        )
                    },
                    sampling_params,
                )
            _synchronize_and_collect()

            after_snap = worker_snapshot(llm)
            assert after_snap is not None, f"wave {wave}: worker snapshot is None"

            active_slots = after_snap.get("active_slots", -1)
            assert active_slots == 0, (
                f"wave {wave}: active_slots={active_slots} expected 0"
            )

            compressed_slots = after_snap.get("compressed_slots", -1)
            assert compressed_slots == 0, (
                f"wave {wave}: compressed_slots={compressed_slots} expected 0"
            )

            current_memory_mib = _get_gpu_memory_mib()
            memory_delta = current_memory_mib - baseline_memory_mib
            assert memory_delta <= ALLOCATED_MEMORY_LIMIT_MIB, (
                f"wave {wave}: allocated memory delta={memory_delta} MiB "
                f"exceeds limit {ALLOCATED_MEMORY_LIMIT_MIB} MiB"
            )

        final_free = _gauge_value(
            "vllm:swap_attention_current_free_blocks", get_metrics_snapshot()
        )
        assert final_free == baseline_free, (
            f"final free blocks={final_free} expected baseline={baseline_free}"
        )

        if scenario_recorder is not None:
            final_snap = worker_snapshot(llm)
            after_prom = get_metrics_snapshot()
            scenario_recorder.record_after(final_snap, after_prom)
            scenario_recorder.record_final_resources(
                final_snap.get("active_slots", 0) if final_snap else 0,
                final_snap.get("compressed_slots", 0) if final_snap else 0,
                final_free,
            )
            scenario_recorder.record_golden_comparison("resource_reuse", None, None)

    finally:
        del llm
        mpatch.undo()
        _synchronize_and_collect()


# ---------------------------------------------------------------------------
#  cache_group_isolation
# ---------------------------------------------------------------------------


async def _get_worker_snapshot_iso(engine) -> dict:
    try:
        results = await engine.collective_rpc("get_swap_attention_snapshot")
        if results:
            return results[0]
    except Exception:
        pass
    return {}


def _per_group_block_count() -> int:
    total_tokens = (
        RESOURCE_L1_BUDGET + RESOURCE_L2_BUDGET + RESOURCE_L3_BUDGET + RESOURCE_SINK
    )
    return total_tokens // RESOURCE_BLOCK_SIZE


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_scenario("cache_group_isolation")
@pytest.mark.asyncio
async def test_cache_group_isolation(swapatt_model_path: Path, scenario_recorder):
    _check_hardware_prerequisites()

    mpatch = pytest.MonkeyPatch()
    mpatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")

    engine_args = _make_iso_engine_args(swapatt_model_path)
    engine = AsyncLLM.from_engine_args(engine_args)
    try:
        per_group_blocks = _per_group_block_count()
        assert per_group_blocks > 0, "block formula must yield positive count"

        prompt_ids = exact_prompt_token_ids(
            RESOURCE_L1_BUDGET + RESOURCE_L2_BUDGET + 64
        )

        before_metrics = get_metrics_snapshot()
        if scenario_recorder is not None:
            scenario_recorder.record_before(None, before_metrics)

        gen = engine.generate(
            request_id="iso-req",
            prompt={"prompt_token_ids": prompt_ids},
            sampling_params=SamplingParams(
                temperature=0, max_tokens=16, ignore_eos=True
            ),
        )

        tokens: list[int] = []

        async def _drain():
            try:
                async for out in gen:
                    for completion in out.outputs:
                        tokens.extend(completion.token_ids)
            except Exception:
                pass

        task = asyncio.create_task(_drain())

        deadline = time.monotonic() + 300
        seen_null = None
        seen_inactive_null = None
        while time.monotonic() < deadline:
            await asyncio.sleep(0.05)
            metrics = get_metrics_snapshot()
            reclaim = _prom_counter("vllm:swap_attention_reclaim_events", metrics)
            if reclaim > _prom_counter(
                "vllm:swap_attention_reclaim_events", before_metrics
            ):
                swap_null_val = _gauge_value(
                    "vllm:swap_attention_live_null_blocks",
                    metrics,
                    {"group_kind": "swap_attention"},
                )
                if swap_null_val > 0:
                    seen_null = swap_null_val
                inactive_null_val = _gauge_value(
                    "vllm:swap_attention_live_null_blocks",
                    metrics,
                    {"group_kind": "inactive_full_attention"},
                )
                if inactive_null_val is not None:
                    seen_inactive_null = inactive_null_val
                if seen_null is not None:
                    break

        await task

        assert len(tokens) > 0, "should produce tokens"
        assert seen_null is not None, (
            "must observe non-zero live_null_blocks for swap_attention "
            "group after reclaim"
        )

        assert seen_null % per_group_blocks == 0, (
            f"swap_attention live_null_blocks={seen_null} must be a "
            f"multiple of per-group blocks={per_group_blocks}"
        )
        num_active_groups = seen_null // per_group_blocks
        assert num_active_groups >= 1, (
            f"expected at least 1 active swap group, got {num_active_groups}"
        )

        if seen_inactive_null is not None:
            assert seen_inactive_null == 0, (
                f"inactive_full_attention live_null_blocks="
                f"{seen_inactive_null} expected 0"
            )

        inactive_final = _gauge_value(
            "vllm:swap_attention_live_null_blocks",
            get_metrics_snapshot(),
            {"group_kind": "inactive_full_attention"},
        )
        assert inactive_final >= 0, (
            "inactive_full_attention live_null_blocks should be non-negative"
        )

        after_snap = await _get_worker_snapshot_iso(engine)
        compact_after = _snapshot_counter(after_snap, "compact_decode_layer_calls")
        assert compact_after > 0, (
            "compact_decode_layer_calls should continue after reclaim"
        )

        if scenario_recorder is not None:
            scenario_recorder.record_output(tokens)
            scenario_recorder.record_after(after_snap, get_metrics_snapshot())
            free_blocks = _gauge_value(
                "vllm:swap_attention_current_free_blocks", get_metrics_snapshot()
            )
            scenario_recorder.record_final_resources(
                after_snap.get("active_slots", 0),
                after_snap.get("compressed_slots", 0),
                free_blocks,
            )
            scenario_recorder.record_golden_comparison(
                "cache_group_isolation", None, tokens
            )

    finally:
        engine.shutdown()
        mpatch.undo()
        _synchronize_and_collect()
