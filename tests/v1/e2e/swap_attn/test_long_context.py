# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention E2E exact 16k chunked-prefill scenario.

Verifies chunked prefill with exactly 16,384 prompt tokens under the full
policy, using max_num_batched_tokens=4096 and max_num_seqs=1.
"""

import json
from pathlib import Path

import pytest
import torch

from vllm import LLM, SamplingParams

from tests.v1.e2e.swap_attn.conftest import (
    _check_hardware_prerequisites,
    resolve_model_path,
    swap_attention_config,
)
from tests.v1.e2e.swap_attn.helpers import (
    exact_prompt_token_ids,
    worker_snapshot,
)
from vllm.v1.metrics.reader import (
    Counter,
    get_metrics_snapshot,
)

GOLDEN_PATH = Path(__file__).parent / "golden" / "qwen3_0_6b.json"

EXACT_16K = 16384
CHUNK_SIZE = 4096
TEST_L1_BUDGET = 32
TEST_L2_BUDGET = 64
TEST_L3_BUDGET = 96
TEST_SINK = 4


def _load_golden():
    if not GOLDEN_PATH.exists():
        return None
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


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


@pytest.mark.swapatt_e2e
@pytest.mark.swapatt_scenario("exact_16k_chunked")
def test_exact_16k_chunked_prefill(swapatt_model_path: Path, scenario_recorder):
    _check_hardware_prerequisites()

    prompt_ids = exact_prompt_token_ids(EXACT_16K)
    assert len(prompt_ids) == EXACT_16K

    sampling_params = SamplingParams(
        temperature=0, max_tokens=8, ignore_eos=True
    )

    llm = LLM(
        model=str(swapatt_model_path),
        dtype="float16",
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=32768,
        max_num_seqs=1,
        max_num_batched_tokens=CHUNK_SIZE,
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

    try:
        before_prom = get_metrics_snapshot()
        before_worker = worker_snapshot(llm)
        if scenario_recorder is not None:
            scenario_recorder.record_before(before_worker, before_prom)

        assert before_worker is not None
        assert before_worker.get("compressed_slots", -1) == 0, (
            "compressed_slots should be 0 before prefill begins"
        )

        result = llm.generate(
            {"prompt_token_ids": prompt_ids}, sampling_params
        )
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
            expected = g.get("outputs", {}).get("exact_16k_chunked") if g is not None else None
            scenario_recorder.record_golden_comparison(
                "exact_16k_chunked", expected, output_tokens
            )

        comp_ack_delta = (
            _snapshot_counter(after_worker, "compressions_completed")
            - _snapshot_counter(before_worker, "compressions_completed")
        )
        bootstrap_delta = _snapshot_counter(
            after_worker, "bootstrap_layer_calls"
        ) - _snapshot_counter(before_worker, "bootstrap_layer_calls")

        compact_delta = _snapshot_counter(
            after_worker, "compact_decode_layer_calls"
        ) - _snapshot_counter(before_worker, "compact_decode_layer_calls")

        l3_score_checks = (
            _snapshot_counter(after_worker, "l3_score_checks")
            - _snapshot_counter(before_worker, "l3_score_checks")
        )

        assert output_tokens, "expected non-empty output token list"

        g = _load_golden()
        if g is not None:
            expected_ids = g.get("outputs", {}).get("exact_16k_chunked")
            if expected_ids is not None:
                assert output_tokens == expected_ids, (
                    f"exact_16k output mismatch:\n"
                    f"  expected: {expected_ids}\n"
                    f"  got:      {output_tokens}"
                )

        assert comp_ack_delta >= 1, (
            f"comp_ack_delta={comp_ack_delta} expected >= 1"
        )
        assert bootstrap_delta >= 24, (
            f"bootstrap_delta={bootstrap_delta} expected >= 24"
        )
        assert compact_delta >= 24, (
            f"compact_delta={compact_delta} expected >= 24"
        )
        assert compact_delta > 0, (
            f"compact_decode_layer_calls delta={compact_delta} expected > 0 after compression"
        )
        assert l3_score_checks > 0, (
            f"l3_score_checks={l3_score_checks} expected > 0"
        )

        reclaim_delta = (
            _prom_counter("vllm:swap_attention_reclaim_events", after_prom)
            - _prom_counter("vllm:swap_attention_reclaim_events", before_prom)
        )
        rewrite_delta = (
            _prom_counter("vllm:swap_attention_block_table_rewrites", after_prom)
            - _prom_counter("vllm:swap_attention_block_table_rewrites", before_prom)
        )

        assert reclaim_delta >= 1, (
            f"reclaim_events delta={reclaim_delta} expected >= 1"
        )
        assert rewrite_delta >= 1, (
            f"block_table_rewrites delta={rewrite_delta} expected >= 1"
        )

    finally:
        del llm
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
