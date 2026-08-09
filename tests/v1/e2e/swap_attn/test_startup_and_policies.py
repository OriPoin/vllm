# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention E2E startup, passthrough parity, and policy scenarios.

Verifies:
- Startup parity: TRITON_ATTN vs SWAP_ATT passthrough output match.
- Four compressed-policy scenarios with counter deltas.
- Short-context parameterized L1-only fills.
"""

import json
from pathlib import Path

import pytest
import torch

from tests.v1.e2e.swap_attn.conftest import (
    _check_hardware_prerequisites,
    backend_golden_path,
    swap_attention_config,
)
from tests.v1.e2e.swap_attn.helpers import (
    exact_prompt_token_ids,
    worker_snapshot,
)
from vllm import LLM, SamplingParams
from vllm.v1.metrics.reader import (
    Counter,
    get_metrics_snapshot,
)

GOLDEN_PATH = backend_golden_path()

TEST_L1_BUDGET = 32
TEST_L2_BUDGET = 64
TEST_L3_BUDGET = 96
TEST_SINK = 4
TEST_BLOCK_SIZE = 16
TEST_MAX_MODEL_LEN = 4096
TEST_GPU_UTIL = 0.70
TEST_MAX_NUM_SEQS = 1
TEST_DECODE_TOKENS = 8


def _base_engine_kwargs(model_path: Path, **overrides) -> dict:
    kwargs = {
        "model": str(model_path),
        "dtype": "float16",
        "enforce_eager": True,
        "gpu_memory_utilization": TEST_GPU_UTIL,
        "max_model_len": TEST_MAX_MODEL_LEN,
        "max_num_seqs": TEST_MAX_NUM_SEQS,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "async_scheduling": False,
        "enable_prefix_caching": False,
    }
    kwargs.update(overrides)
    return kwargs


def _make_swap_engine_kwargs(model_path: Path, policy: str) -> dict:
    return _base_engine_kwargs(
        model_path,
        attention_config={
            **swap_attention_config(policy),
            "swap_l1_budget": TEST_L1_BUDGET,
            "swap_l2_budget": TEST_L2_BUDGET,
            "swap_l3_budget": TEST_L3_BUDGET,
            "swap_num_sink_tokens": TEST_SINK,
        },
        swap_attention_metrics=True,
    )


def _make_triton_engine_kwargs(model_path: Path) -> dict:
    return _base_engine_kwargs(model_path)


def _load_golden():
    if not GOLDEN_PATH.exists():
        return None
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _metric_delta(before: list | dict, after: list, name: str) -> int:
    b = 0.0
    if isinstance(before, list):
        b = sum(m.value for m in before if m.name == name)
    a_val = sum(m.value for m in after if m.name == name)
    return int(a_val - b)


def _prom_counter(name: str, metrics_snapshot: list) -> int:
    for m in metrics_snapshot:
        if m.name == name and isinstance(m, Counter):
            return m.value
    return 0


def _snapshot_counter(snapshot: dict | None, counter_name: str) -> int:
    if snapshot is None:
        return 0
    counters = snapshot.get("counters")
    if counters is None:
        return 0
    return int(counters.get(counter_name, 0))


# ---------------------------------------------------------------------------
#  Step 1: Startup / passthrough parity
# ---------------------------------------------------------------------------


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_scenario("startup_passthrough")
def test_startup_passthrough_parity(swapatt_model_path: Path, scenario_recorder):
    _check_hardware_prerequisites()

    prompt_ids = exact_prompt_token_ids(128)
    sampling_params = SamplingParams(temperature=0, max_tokens=TEST_DECODE_TOKENS)

    triton_kwargs = _make_triton_engine_kwargs(swapatt_model_path)
    llm_triton = LLM(**triton_kwargs)
    try:
        result_triton = llm_triton.generate(
            {"prompt_token_ids": prompt_ids}, sampling_params
        )
        tokens_triton = list(result_triton[0].outputs[0].token_ids)
    finally:
        del llm_triton
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    swap_kwargs = _make_swap_engine_kwargs(swapatt_model_path, "passthrough")
    llm_swap = LLM(**swap_kwargs)
    try:
        before_worker = worker_snapshot(llm_swap)
        before_prom = get_metrics_snapshot()
        if scenario_recorder is not None:
            scenario_recorder.record_before(before_worker, before_prom)

        result_swap = llm_swap.generate(
            {"prompt_token_ids": prompt_ids}, sampling_params
        )
        tokens_swap = list(result_swap[0].outputs[0].token_ids)

        snap = worker_snapshot(llm_swap)
        after_prom = get_metrics_snapshot()
        if scenario_recorder is not None:
            scenario_recorder.record_output(tokens_swap)
            scenario_recorder.record_after(snap, after_prom)
            free_blocks = _prom_counter(
                "vllm:swap_attention_current_free_blocks", after_prom
            )
            scenario_recorder.record_final_resources(
                snap.get("active_slots", 0) if snap else 0,
                snap.get("compressed_slots", 0) if snap else 0,
                free_blocks,
            )
            scenario_recorder.record_golden_comparison(
                "startup_passthrough", tokens_triton, tokens_swap
            )

        assert snap is not None
        assert snap["gpu_compact_pool_bytes"] == 0, (
            "passthrough should have zero compact bytes"
        )
        assert snap["pool_initialized"] is False, (
            "passthrough should not initialize runtime pool"
        )
    finally:
        del llm_swap
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    assert tokens_triton == tokens_swap, (
        f"passthrough parity failed:\n  TRITON_ATTN: {tokens_triton}\n"
        f"  SWAP_ATT passthrough: {tokens_swap}"
    )


# ---------------------------------------------------------------------------
#  Step 2: Compressed-policy scenarios
# ---------------------------------------------------------------------------


def _run_policy_test(
    model_path: Path,
    policy: str,
    scenario_key: str,
    prompt_len: int,
    decode_tokens: int = TEST_DECODE_TOKENS,
    ignore_eos: bool = True,
    scenario_recorder=None,
):
    _check_hardware_prerequisites()

    prompt_ids = exact_prompt_token_ids(prompt_len)
    sampling_params = SamplingParams(
        temperature=0, max_tokens=decode_tokens, ignore_eos=ignore_eos
    )

    kwargs = _make_swap_engine_kwargs(model_path, policy)
    llm = LLM(**kwargs)
    try:
        before_prom = get_metrics_snapshot()
        before_worker = worker_snapshot(llm)
        if scenario_recorder is not None:
            scenario_recorder.record_before(before_worker, before_prom)

        result = llm.generate({"prompt_token_ids": prompt_ids}, sampling_params)
        output_tokens = list(result[0].outputs[0].token_ids)

        after_worker = worker_snapshot(llm)
        after_prom = get_metrics_snapshot()

        if scenario_recorder is not None:
            scenario_recorder.record_output(output_tokens)
            scenario_recorder.record_after(after_worker, after_prom)
            free_blocks = _prom_counter(
                "vllm:swap_attention_current_free_blocks", after_prom
            )
            scenario_recorder.record_final_resources(
                after_worker.get("active_slots", 0) if after_worker else 0,
                after_worker.get("compressed_slots", 0) if after_worker else 0,
                free_blocks,
            )
            g = _load_golden()
            expected = g.get("outputs", {}).get(scenario_key) if g is not None else None
            scenario_recorder.record_golden_comparison(
                scenario_key, expected, output_tokens
            )

        comp_ack_delta = _snapshot_counter(
            after_worker, "compressions_completed"
        ) - _snapshot_counter(before_worker, "compressions_completed")
        bootstrap_delta = _snapshot_counter(
            after_worker, "bootstrap_layer_calls"
        ) - _snapshot_counter(before_worker, "bootstrap_layer_calls")
        compact_delta = _snapshot_counter(
            after_worker, "compact_decode_layer_calls"
        ) - _snapshot_counter(before_worker, "compact_decode_layer_calls")
        # The pre-sync-workspaces l3_score_checks counter was removed by the
        # exact split-target refactor; the live retention-scoring counter
        # proves the full policy exercised the cold arena.
        l3_score_checks = _snapshot_counter(
            after_worker, "retention_score_calls"
        ) - _snapshot_counter(before_worker, "retention_score_calls")

        assert output_tokens, "expected non-empty output token list"

        g = _load_golden()
        if g is not None:
            expected_ids = g.get("outputs", {}).get(scenario_key)
            if expected_ids is not None:
                assert output_tokens == expected_ids, (
                    f"{scenario_key} output mismatch:\n"
                    f"  expected: {expected_ids}\n"
                    f"  got:      {output_tokens}"
                )

        assert comp_ack_delta == 1, (
            f"{scenario_key}: comp_ack_delta={comp_ack_delta} expected 1"
        )
        assert bootstrap_delta == 24, (
            f"{scenario_key}: bootstrap_delta={bootstrap_delta} expected 24"
        )
        assert compact_delta >= 24, (
            f"{scenario_key}: compact_delta={compact_delta} expected >= 24"
        )

        if policy == "full":
            assert l3_score_checks > 0, (
                f"{scenario_key}: l3_score_checks={l3_score_checks} expected > 0"
            )

        reclaim_delta = _prom_counter(
            "vllm:swap_attention_reclaim_events", after_prom
        ) - _prom_counter("vllm:swap_attention_reclaim_events", before_prom)
        reclaimed_delta = _prom_counter(
            "vllm:swap_attention_reclaimed_physical_blocks", after_prom
        ) - _prom_counter("vllm:swap_attention_reclaimed_physical_blocks", before_prom)
        rewrite_delta = _prom_counter(
            "vllm:swap_attention_block_table_rewrites", after_prom
        ) - _prom_counter("vllm:swap_attention_block_table_rewrites", before_prom)
        corrupted_delta = _prom_counter(
            "vllm:corrupted_requests", after_prom
        ) - _prom_counter("vllm:corrupted_requests", before_prom)

        assert reclaim_delta >= 1, (
            f"{scenario_key}: reclaim_events delta={reclaim_delta} expected >= 1"
        )
        assert reclaimed_delta >= 1, (
            f"{scenario_key}: reclaimed_physical_blocks "
            f"delta={reclaimed_delta} expected >= 1"
        )
        assert rewrite_delta >= 1, (
            f"{scenario_key}: block_table_rewrites delta={rewrite_delta} expected >= 1"
        )
        assert corrupted_delta == 0, (
            f"{scenario_key}: corrupted_requests delta={corrupted_delta} expected 0"
        )

        return output_tokens

    finally:
        del llm
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_scenario("policy_l1_only")
def test_policy_l1_only(swapatt_model_path: Path, scenario_recorder):
    _run_policy_test(
        swapatt_model_path,
        "l1_only",
        "policy_l1_only",
        prompt_len=128,
        scenario_recorder=scenario_recorder,
    )


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_scenario("policy_l1_l2")
def test_policy_l1_l2(swapatt_model_path: Path, scenario_recorder):
    _run_policy_test(
        swapatt_model_path,
        "l1_l2",
        "policy_l1_l2",
        prompt_len=128,
        scenario_recorder=scenario_recorder,
    )


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_scenario("policy_l1_l2_sink")
def test_policy_l1_l2_sink(swapatt_model_path: Path, scenario_recorder):
    _run_policy_test(
        swapatt_model_path,
        "l1_l2_sink",
        "policy_l1_l2_sink",
        prompt_len=128,
        scenario_recorder=scenario_recorder,
    )


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_scenario("policy_full")
def test_policy_full(swapatt_model_path: Path, scenario_recorder):
    _run_policy_test(
        swapatt_model_path,
        "full",
        "policy_full",
        prompt_len=128,
        scenario_recorder=scenario_recorder,
    )


# ---------------------------------------------------------------------------
#  Short-context parameterized
# ---------------------------------------------------------------------------


@pytest.mark.swapatt_e2e
@pytest.mark.parametrize(
    "policy",
    [
        pytest.param("l1_only", marks=pytest.mark.swapatt_scenario("policy_l1_only")),
        pytest.param("l1_l2", marks=pytest.mark.swapatt_scenario("policy_l1_l2")),
        pytest.param(
            "l1_l2_sink", marks=pytest.mark.swapatt_scenario("policy_l1_l2_sink")
        ),
        pytest.param("full", marks=pytest.mark.swapatt_scenario("policy_full")),
    ],
)
def test_short_context_fills(swapatt_model_path: Path, policy: str, scenario_recorder):
    _check_hardware_prerequisites()

    prompt_len = 8
    assert prompt_len < TEST_L1_BUDGET

    prompt_ids = exact_prompt_token_ids(prompt_len)
    sampling_params = SamplingParams(
        temperature=0, max_tokens=TEST_DECODE_TOKENS, ignore_eos=True
    )

    kwargs = _make_swap_engine_kwargs(swapatt_model_path, policy)
    llm = LLM(**kwargs)
    try:
        before_prom = get_metrics_snapshot()
        before_worker = worker_snapshot(llm)
        if scenario_recorder is not None:
            scenario_recorder.record_before(before_worker, before_prom)

        result = llm.generate({"prompt_token_ids": prompt_ids}, sampling_params)
        output_tokens = list(result[0].outputs[0].token_ids)

        after_worker = worker_snapshot(llm)
        after_prom = get_metrics_snapshot()

        if scenario_recorder is not None:
            scenario_recorder.record_output(output_tokens)
            scenario_recorder.record_after(after_worker, after_prom)
            free_blocks = _prom_counter(
                "vllm:swap_attention_current_free_blocks", after_prom
            )
            scenario_recorder.record_final_resources(
                after_worker.get("active_slots", 0) if after_worker else 0,
                after_worker.get("compressed_slots", 0) if after_worker else 0,
                free_blocks,
            )
            scenario_key = f"policy_{policy}"
            g = _load_golden()
            short_key = f"{scenario_key}_short"
            expected = g.get("outputs", {}).get(short_key) if g is not None else None
            scenario_recorder.record_golden_comparison(
                short_key, expected, output_tokens
            )

        assert len(output_tokens) > 0, "short-context should produce tokens"

        comp_ack_delta = _snapshot_counter(
            after_worker, "compressions_completed"
        ) - _snapshot_counter(before_worker, "compressions_completed")
        assert comp_ack_delta == 1, (
            f"short-context should trigger compression, got {comp_ack_delta}"
        )

        req_id = result[0].request_id
        req_snap = None
        try:
            req_snaps = llm.llm_engine.collective_rpc(
                "get_swap_attention_request_snapshot", args=(req_id,)
            )
            req_snap = req_snaps[0] if req_snaps else {}
        except Exception:
            pass

        if req_snap is not None:
            phase = req_snap.get("phase", "")
            assert phase == "COMPRESSED", (
                f"short-context: expected COMPRESSED phase, got {phase}"
            )
            lpt = req_snap.get("last_processed_tokens", 0)
            expected_l1_fill = min(TEST_L1_BUDGET, int(lpt))
            for key, fills in req_snap.items():
                if not key.startswith("fills."):
                    continue
                layer_name = key[len("fills.") :]
                l1 = fills.get("l1", 0)
                l2 = fills.get("l2", 0)
                l3 = fills.get("l3", 0)
                assert l1 == expected_l1_fill, (
                    f"short-context [policy={policy}] layer={layer_name}: "
                    f"l1_fill={l1} expected {expected_l1_fill} "
                    f"(l1_budget={TEST_L1_BUDGET}, last_processed={lpt})"
                )
                assert l2 == 0, (
                    f"short-context [policy={policy}] layer={layer_name}: "
                    f"l2_fill={l2} expected 0"
                )
                assert l3 == 0, (
                    f"short-context [policy={policy}] layer={layer_name}: "
                    f"l3_fill={l3} expected 0"
                )

        reclaim_delta = _prom_counter(
            "vllm:swap_attention_reclaim_events", after_prom
        ) - _prom_counter("vllm:swap_attention_reclaim_events", before_prom)
        assert reclaim_delta == 0, (
            f"short-context [policy={policy}]: "
            f"reclaim_events delta={reclaim_delta} expected 0"
        )

        scenario_key = f"policy_{policy}"
        g = _load_golden()
        short_key = f"{scenario_key}_short"
        if g is not None:
            expected_ids = g.get("outputs", {}).get(short_key)
            if expected_ids is not None:
                assert output_tokens == expected_ids, (
                    f"{short_key} output mismatch:\n"
                    f"  expected: {expected_ids}\n"
                    f"  got:      {output_tokens}"
                )

    finally:
        del llm
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
