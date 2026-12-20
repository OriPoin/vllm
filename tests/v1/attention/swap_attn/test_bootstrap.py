# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Score-driven final-prefill bootstrap tests (design Section 11.3).

Bootstrap must score paged prompt keys with the ordered tail-query window
through B1 cuda_paged_retention_scores_into (no full K/V gather), select
with the reference select_retention, and copy only selected rows. Exact
coverage holds through B = l1+l2+l3 with no EVICTED disposition; B+1
produces exactly one explicit permanent eviction.
"""

import pytest
import torch


@pytest.mark.parametrize("history", [23, 24, 25, 64])
def test_bootstrap_exact_coverage_and_eviction(history):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
    from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime

    config = SwapAttentionConfig(
        policy="full",
        l1_budget=4,
        l2_budget=8,
        l3_budget=12,
        num_sink_tokens=1,
        l3_backend="gpu_sync",
    )
    runtime = SwapAttentionRuntime(2, config, max_draft_tokens=0)
    topology = None
    runtime.initialize_pool(
        contract=type(
            "C",
            (),
            {
                "model_path": "m",
                "config_sha256": "s",
                "resolved_config": {"num_hidden_layers": 28},
                "projection_shapes": {},
            },
        )(),
        active_layers=["model.layers.4.self_attn.attn"],
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=topology,
    )
    runtime.add_request("req_a")
    layer_name = "model.layers.4.self_attn.attn"
    for _ in range(min(4, history)):
        runtime.capture_bootstrap_query_tail(
            "req_a",
            layer_name,
            torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda"),
        )

    g = torch.Generator(device="cuda").manual_seed(31)
    kv_cache = torch.randn(
        8, 2, 16, 8, 128, generator=g, device="cuda", dtype=torch.float16
    )
    block_table = torch.arange(8, dtype=torch.int64, device="cuda")

    plan = runtime.build_bootstrap_plan(
        "req_a", layer_name, kv_cache, block_table, history, block_size=16
    )
    plan.validate()
    plan.validate_unique_dispositions(4, 8, 12)
    retained = plan.new_l1_fill + plan.new_l2_fill + plan.new_l3_fill
    if history <= 24:
        assert retained == history
        assert plan.evicted_sequences == []
        assert plan.new_l1_fill == 4
    else:
        assert retained == 24
        assert len(plan.evicted_sequences) == history - 24

    runtime.apply_bootstrap_plan(plan, kv_cache, block_table, 16)
    li = runtime._layer_idx[layer_name]
    slot, _ = runtime._req_id_to_slot["req_a"]
    valid = runtime._pools["cold_valid"][li, slot]
    assert int(valid.sum().item()) == plan.new_l2_fill + plan.new_l3_fill
    assert int(runtime._partition_generations[li, slot].item()) == 1
    runtime.remove_request("req_a")
    runtime.close()


def _serial_ordered_mean(scores_per_query, count):
    """Scalar FP32 oracle for the window mean.

    Each key's accumulator is ``(((0.0 + s1) + s2) + ...) / count`` where the
    additions follow ascending absolute-position query order and the single
    division rounds to FP32 once (transformers _score_keys(...).mean).
    """
    acc = torch.tensor(0.0, dtype=torch.float32)
    for scores in scores_per_query:
        acc = acc + torch.tensor(scores, dtype=torch.float32)
    return acc / torch.tensor(float(count), dtype=torch.float32)


def test_bootstrap_ordered_mean_matches_scalar_oracle():
    """The window aggregation is an ordered FP32 mean, not a window max."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )
    from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime

    config = SwapAttentionConfig(
        policy="full",
        l1_budget=4,
        l2_budget=8,
        l3_budget=12,
        num_sink_tokens=1,
        l3_backend="gpu_sync",
    )
    runtime = SwapAttentionRuntime(2, config, max_draft_tokens=0)
    runtime.initialize_pool(
        contract=type(
            "C",
            (),
            {
                "model_path": "m",
                "config_sha256": "s",
                "resolved_config": {"num_hidden_layers": 28},
                "projection_shapes": {},
            },
        )(),
        active_layers=["model.layers.4.self_attn.attn"],
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=None,
    )
    runtime.add_request("req_a")
    layer_name = "model.layers.4.self_attn.attn"

    g = torch.Generator(device="cuda").manual_seed(33)
    query_a = torch.randn(16, 128, generator=g, device="cuda").half()
    query_b = torch.randn(16, 128, generator=g, device="cuda").half()
    query_c = torch.randn(16, 128, generator=g, device="cuda").half()
    query_d = torch.randn(16, 128, generator=g, device="cuda").half()
    # Capture the full l1_budget window (4 rows) in ascending
    # absolute-position order; nq = min(l1_budget, num_history) = 4.
    for query in (query_a, query_b, query_c, query_d):
        runtime.capture_bootstrap_query_tail("req_a", layer_name, query.unsqueeze(0))
    kv_cache = torch.randn(
        4, 2, 16, 8, 128, generator=g, device="cuda", dtype=torch.float16
    )
    block_table = torch.arange(4, dtype=torch.int64, device="cuda")
    # history=20, l1=4 -> earlier=16 keys, window nq=4 queries. The separate
    # multi-chunk test below covers histories larger than the score workspace.
    runtime.build_bootstrap_plan(
        "req_a", layer_name, kv_cache, block_table, 20, block_size=16
    )
    accumulator = runtime._pools["bootstrap_scores"][:16]

    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    per_query = []
    for query in (query_a, query_b, query_c, query_d):
        scores = torch.empty(16, dtype=torch.float32, device="cuda")
        cuda_paged_retention_scores_into(
            scores, query, kv_cache, block_table, 0, 16, 128**-0.5, 2, status
        )
        per_query.append(scores)
    for key in range(16):
        expected = _serial_ordered_mean(
            [float(scores[key].item()) for scores in per_query], 4
        )
        assert accumulator[key].item() == expected.item()
    # The reversed query order may differ in the last FP32 bit; it must
    # never be asserted equal.
    runtime.remove_request("req_a")
    runtime.close()


def test_bootstrap_scratch_does_not_alias_accumulator():
    """B1 scorer output must land in bootstrap_score_scratch, not the
    accumulator, so the ordered mean never adds a partially overwritten
    accumulator to itself."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
    from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime

    config = SwapAttentionConfig(
        policy="full",
        l1_budget=4,
        l2_budget=8,
        l3_budget=12,
        num_sink_tokens=1,
        l3_backend="gpu_sync",
    )
    runtime = SwapAttentionRuntime(2, config, max_draft_tokens=0)
    runtime.initialize_pool(
        contract=type(
            "C",
            (),
            {
                "model_path": "m",
                "config_sha256": "s",
                "resolved_config": {"num_hidden_layers": 28},
                "projection_shapes": {},
            },
        )(),
        active_layers=["model.layers.4.self_attn.attn"],
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=None,
    )
    runtime.add_request("req_a")
    acc = runtime._pools["bootstrap_scores"]
    scratch = runtime._pools["bootstrap_score_scratch"]
    assert acc.untyped_storage().data_ptr() != scratch.untyped_storage().data_ptr()
    assert acc.shape == scratch.shape
    assert acc.dtype == torch.float32 and scratch.dtype == torch.float32
    assert acc.numel() == 20  # cold_budget, not max context/layers/requests
    host = runtime._pools["bootstrap_scores_host"]
    assert host.shape == acc.shape and host.is_pinned()
    runtime.remove_request("req_a")
    runtime.close()


def test_bootstrap_chunks_history_and_keeps_stable_global_top(monkeypatch):
    """Chunk boundaries cannot change score ties or sink protection."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.v1.attention.backends.swap_attn import runtime as runtime_module
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
    from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime

    config = SwapAttentionConfig(
        policy="full",
        l1_budget=4,
        l2_budget=8,
        l3_budget=12,
        num_sink_tokens=1,
        l3_backend="gpu_sync",
    )
    runtime = SwapAttentionRuntime(2, config, max_draft_tokens=0)
    runtime.initialize_pool(
        contract=type(
            "C",
            (),
            {
                "model_path": "m",
                "config_sha256": "s",
                "resolved_config": {"num_hidden_layers": 28},
                "projection_shapes": {},
            },
        )(),
        active_layers=["model.layers.4.self_attn.attn"],
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=None,
    )
    runtime.add_request("req_a")
    layer_name = "model.layers.4.self_attn.attn"
    for _ in range(4):
        runtime.capture_bootstrap_query_tail(
            "req_a",
            layer_name,
            torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda"),
        )

    calls: list[tuple[int, int]] = []

    def tied_scores(
        scores,
        query,
        kv_cache,
        block_table,
        abs_start,
        count,
        scale,
        num_kv_groups=2,
        status=None,
        *,
        check_status=True,
    ):
        calls.append((abs_start, count))
        scores.zero_()  # exact tie: lower absolute position must win globally

    monkeypatch.setattr(runtime_module, "cuda_paged_retention_scores_into", tied_scores)
    kv_cache = torch.zeros(4, 2, 16, 8, 128, dtype=torch.float16, device="cuda")
    block_table = torch.arange(4, dtype=torch.int64, device="cuda")
    plan = runtime.build_bootstrap_plan(
        "req_a", layer_name, kv_cache, block_table, 64, block_size=16
    )
    retained_cold = {
        move.absolute_position
        for move in plan.moves
        if move.destination.name in ("L2", "L3")
    }
    assert retained_cold == set(range(20))
    # earlier=60, nq=4: the contract is COVERAGE -- the windows for one query
    # tile [0, 60) contiguously, so every retained row is scored exactly once
    # with no gap, overlap or repeat. How many windows that takes is an
    # implementation choice (the scorer's per-launch cost is fixed, so one
    # window per query is what the runtime uses).
    assert calls == calls[: len(calls) // 4] * 4
    windows = sorted(calls[: len(calls) // 4])
    position = 0
    for start, count in windows:
        assert start == position
        position += count
    assert position == 60
    assert plan.evicted_sequences == list(range(20, 60))
    runtime.remove_request("req_a")
    runtime.close()


def test_bootstrap_tail_is_zeroed_on_slot_reuse():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
    from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime

    config = SwapAttentionConfig(
        policy="full",
        l1_budget=4,
        l2_budget=8,
        l3_budget=12,
        num_sink_tokens=1,
        l3_backend="gpu_sync",
    )
    runtime = SwapAttentionRuntime(1, config, max_draft_tokens=0)
    runtime.initialize_pool(
        contract=type(
            "C",
            (),
            {
                "model_path": "m",
                "config_sha256": "s",
                "resolved_config": {"num_hidden_layers": 28},
                "projection_shapes": {},
            },
        )(),
        active_layers=["model.layers.4.self_attn.attn"],
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=None,
    )
    layer_name = "model.layers.4.self_attn.attn"
    runtime.add_request("old")
    runtime.capture_bootstrap_query_tail(
        "old",
        layer_name,
        torch.ones(2, 16, 128, dtype=torch.float16, device="cuda"),
    )
    old_slot, _ = runtime._req_id_to_slot["old"]
    runtime.remove_request("old")
    runtime.add_request("new")
    new_slot, _ = runtime._req_id_to_slot["new"]
    assert new_slot == old_slot
    li = runtime._layer_idx[layer_name]
    assert int(runtime._pools["bootstrap_tail_fill"][li, new_slot]) == 0
    assert int(runtime._pools["bootstrap_tail_start"][li, new_slot]) == 0
    assert not bool(runtime._pools["bootstrap_query_tail"][li, new_slot].any().item())
    runtime.remove_request("new")
    runtime.close()
