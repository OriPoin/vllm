# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lifecycle stress tests: abort, preempt, remove, slot reuse, zero-live.

Every request and every shutdown must end with zero live rounds, journals,
target plans, tier plans, overlays, publications, and leases (design
Section 20). Removal and preemption increment generation before
cancellation; a stale result cannot satisfy a later barrier.
"""

import pytest
import torch

from vllm.config import SpeculativeConfig


def _runtime(k=4):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
    from vllm.v1.attention.backends.swap_attn.model_contract import (
        Qwen3ModelContract,
    )
    from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime

    runtime = SwapAttentionRuntime(
        2,
        SwapAttentionConfig(
            policy="full", l1_budget=4, l2_budget=8, l3_budget=12, l3_backend="gpu_sync"
        ),
        max_draft_tokens=k,
        metrics_enabled=True,
    )
    runtime.initialize_pool(
        contract=Qwen3ModelContract(
            model_path="/fake/Model/Qwen3-0.6B",
            config_sha256="0" * 64,
            resolved_config=(
                ("architectures", ("Qwen3ForCausalLM",)),
                ("num_hidden_layers", 28),
                ("hidden_size", 1024),
                ("num_attention_heads", 16),
                ("num_key_value_heads", 8),
                ("head_dim", 128),
            ),
            projection_shapes=(
                ("model.layers.0.self_attn.q_proj.weight", (2048, 1024)),
                ("model.layers.0.self_attn.k_proj.weight", (1024, 1024)),
            ),
        ),
        active_layers=["model.layers.4.self_attn.attn"],
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=None,
    )
    return runtime


_ZERO = {
    "rounds": 0,
    "journals": 0,
    "target_plans": 0,
    "tier_plans": 0,
    "overlays": 0,
    "publications": 0,
    "leases": 0,
    "score_tasks": 0,
    "partial_tasks": 0,
}


def test_abort_returns_overlays_and_zeroes_live():
    from vllm.v1.attention.backends.swap_attn.transaction import (
        OverlayState,
        SlotOverlay,
    )

    runtime = _runtime()
    runtime.add_request("req_a")
    slot, generation = runtime._req_id_to_slot["req_a"]
    round_id = runtime.freeze_round(slot, generation, req_id="req_a")
    runtime.set_overlay(
        SlotOverlay(
            slot,
            generation,
            round_id.round_id,
            0,
            "model.layers.4.self_attn.attn",
            100,
            7,
            OverlayState.DRAFT,
        )
    )
    assert runtime.live_counts()["overlays"] == 1
    runtime.abort_round(round_id, "test abort")
    assert runtime.live_counts() == _ZERO
    # Overlay returned to RESERVED semantics: next write must be DRAFT/TARGET.
    runtime.remove_request("req_a")
    runtime.close()


def test_remove_aborts_live_rounds_and_reuses_slot():
    runtime = _runtime()
    runtime.add_request("req_a")
    slot, generation = runtime._req_id_to_slot["req_a"]
    runtime.freeze_round(slot, generation, req_id="req_a")
    assert runtime.live_counts()["rounds"] == 1
    runtime.remove_request("req_a")
    assert runtime.live_counts() == _ZERO
    runtime.add_request("req_b")
    slot2, generation2 = runtime._req_id_to_slot["req_b"]
    assert slot2 == slot
    assert generation2 == generation + 1
    runtime.freeze_round(slot2, generation2, req_id="req_b")
    # A stale freeze with the old generation must be rejected.
    from vllm.v1.attention.backends.swap_attn.transaction import (
        SwapAttentionTransactionError,
    )

    with pytest.raises(SwapAttentionTransactionError, match="stale"):
        runtime.freeze_round(slot, generation, req_id="req_b")
    runtime.remove_request("req_b")
    runtime.close()


def test_shutdown_zero_live_and_counters():
    runtime = _runtime()
    runtime.add_request("req_a")
    slot, generation = runtime._req_id_to_slot["req_a"]
    round_id = runtime.freeze_round(slot, generation, req_id="req_a")
    runtime.abort_round(round_id, "test")
    runtime.remove_request("req_a")
    assert runtime.live_counts() == _ZERO
    snapshot = runtime.snapshot()
    assert snapshot["live_counts"] == _ZERO
    assert snapshot["custom_draft_target_kv_blocks"] == 0
    assert snapshot["max_draft_tokens"] == 4
    assert snapshot["max_target_rows"] == 5
    assert snapshot["cold_budget"] == 20
    runtime.close()


def test_async_backends_eligibility():
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig

    # gpu_async is eligible under policy=full as of Subproject C Task 1.
    SwapAttentionConfig(l3_backend="gpu_async").validate()
    SwapAttentionConfig(l3_backend="cpu_async").validate(
        SpeculativeConfig(method="swapatt_self", num_speculative_tokens=4)
    )
    SwapAttentionConfig(l3_backend="gpu_sync").validate()
    SwapAttentionConfig(l3_backend="cpu_sync").validate()


def test_remove_request_while_journal_live():
    runtime = _runtime(k=2)
    runtime.add_request("req_a")
    slot, generation = runtime._req_id_to_slot["req_a"]
    round_id = runtime.freeze_round(slot, generation, req_id="req_a")
    query = torch.zeros(3, 16, 128, dtype=torch.float16, device="cuda")
    runtime.record_target_query_journal(
        round_id, "req_a", "model.layers.4.self_attn.attn", query, 50
    )
    assert runtime.live_counts()["journals"] == 1
    runtime.remove_request("req_a")
    assert runtime.live_counts() == _ZERO
    runtime.close()
