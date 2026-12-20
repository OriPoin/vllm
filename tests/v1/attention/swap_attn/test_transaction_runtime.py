# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime transaction lifecycle tests with real V2 metadata.

Builds real vLLM V1 InputBatch and SamplerOutput objects (the same types the
model runner produces) and drives freeze -> journal -> target plan -> tier
plan -> postprocess -> apply -> commit_barrier, plus abort and lifecycle
counts. K is parameterized over 1/2/4/8 without changing source constants.
"""

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.output import SamplerOutput


def _make_sampler_output(num_tokens: int, num_rejected: int) -> SamplerOutput:
    return SamplerOutput(
        sampled_token_ids=torch.randint(0, 100, (num_tokens,)),
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=None,
        num_rejected=torch.tensor([num_rejected], dtype=torch.int32),
    )


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_freeze_round_rejects_overlap_and_assigns_monotonic_ids(k):
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
    from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime

    runtime = SwapAttentionRuntime(
        2,
        SwapAttentionConfig(
            policy="full", l1_budget=4, l2_budget=8, l3_budget=12, l3_backend="gpu_sync"
        ),
        max_draft_tokens=k,
    )
    runtime.add_request("req_a")
    slot, generation = runtime._req_id_to_slot["req_a"]
    round_a = runtime.freeze_round(slot, generation, req_id="req_a")
    from vllm.v1.attention.backends.swap_attn.transaction import (
        SwapAttentionTransactionError,
    )

    with pytest.raises(SwapAttentionTransactionError, match="live round"):
        runtime.freeze_round(slot, generation, req_id="req_a")
    runtime.abort_round(round_a, "test")
    round_b = runtime.freeze_round(slot, generation, req_id="req_a")
    assert round_b.round_id == round_a.round_id + 1
    assert runtime.live_counts()["rounds"] == 1
    runtime.abort_round(round_b, "test")
    assert runtime.live_counts() == {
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


def _make_input_batch(req_ids, query_lens, positions, device="cpu"):
    """Real vLLM V1 InputBatch with ragged speculative query spans."""
    num_reqs = len(req_ids)
    query_start_loc_np = np.empty(num_reqs + 1, dtype=np.int32)
    query_start_loc_np[0] = 0
    np.cumsum(query_lens, out=query_start_loc_np[1:])
    num_tokens = int(query_start_loc_np[-1])
    idx_np = np.arange(num_reqs, dtype=np.int32)
    return InputBatch(
        req_ids=req_ids,
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs,
        idx_mapping=torch.from_numpy(idx_np),
        idx_mapping_np=idx_np,
        expanded_idx_mapping=torch.from_numpy(idx_np),
        expanded_local_pos=torch.zeros(num_tokens, dtype=torch.int32),
        num_scheduled_tokens=np.asarray(query_lens, dtype=np.int32),
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens,
        num_draft_tokens=num_tokens - num_reqs,
        num_draft_tokens_per_req=np.asarray(
            [q - 1 for q in query_lens], dtype=np.int32
        ),
        query_start_loc=torch.from_numpy(query_start_loc_np),
        query_start_loc_np=query_start_loc_np,
        seq_lens=torch.from_numpy(np.asarray(query_lens, dtype=np.int32)),
        seq_lens_cpu_upper_bound=torch.from_numpy(
            np.asarray(query_lens, dtype=np.int32)
        ),
        dcp_local_seq_lens=None,
        num_computed_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        prefill_len_np=np.zeros(num_reqs, dtype=np.int32),
        num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        is_prefilling_np=np.zeros(num_reqs, dtype=np.bool_),
        max_seq_len_np=None,
        input_ids=torch.from_numpy(np.asarray(positions, dtype=np.int32)),
        positions=torch.from_numpy(np.asarray(positions, dtype=np.int64)),
        is_padding=torch.zeros(num_tokens, dtype=torch.bool),
        logits_indices=torch.from_numpy(query_start_loc_np[1:] - 1),
        cu_num_logits=torch.from_numpy(query_start_loc_np),
        cu_num_logits_np=query_start_loc_np,
        has_structured_output_reqs=False,
        prompt_lens=None,
    )


def _make_runtime(max_num_reqs=2, max_draft_tokens=1, metrics_enabled=False):
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
    from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime

    config = SwapAttentionConfig(
        policy="full", l1_budget=4, l2_budget=8, l3_budget=12, l3_backend="gpu_sync"
    )
    return SwapAttentionRuntime(
        max_num_reqs,
        config,
        max_draft_tokens=max_draft_tokens,
        metrics_enabled=metrics_enabled,
    )


def _fake_contract():
    from vllm.v1.attention.backends.swap_attn.model_contract import (
        Qwen3ModelContract,
    )

    return Qwen3ModelContract(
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
    )


def _fake_topology():
    from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
        CpuTopology,
    )

    return CpuTopology(
        requested_threads=1,
        resolved_threads=1,
        resolved_cpu_ids=(0,),
        gpu_pci_bus_id="0000:01:00.0",
        gpu_numa_node=0,
        affinity_pinned=False,
        warnings=(),
        fallback_kind="physical_core",
    )


def _allocated_runtime(
    active_layers=("layer_0", "layer_1"),
    max_draft_tokens=1,
    l3_backend="gpu_sync",
    cpu_topology=None,
    metrics_enabled=False,
):
    runtime = _make_runtime(
        max_draft_tokens=max_draft_tokens,
        metrics_enabled=metrics_enabled,
    )
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig

    runtime._config = SwapAttentionConfig(
        policy="full",
        l1_budget=4,
        l2_budget=8,
        l3_budget=12,
        l3_backend=l3_backend,
    )
    runtime.initialize_pool(
        contract=_fake_contract(),
        active_layers=list(active_layers),
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=cpu_topology,
    )
    return runtime


def _seed_tiers(runtime, slot, seed=11):
    """Fill L1 ring with positions 6..9 and the L2 cold arena with 0..5."""
    g = torch.Generator(device=torch.device("cuda")).manual_seed(seed)
    device = torch.device("cuda")
    for li in range(len(runtime._layer_names)):
        l1_k = runtime._pools["l1_k"][li, slot]
        l1_v = runtime._pools["l1_v"][li, slot]
        l1_k.copy_(torch.randn(l1_k.shape, generator=g, device=device).half())
        l1_v.copy_(torch.randn(l1_v.shape, generator=g, device=device).half())
        runtime._pools["l1_seq"][li, slot][:4] = torch.tensor(
            [6, 7, 8, 9], dtype=torch.int64
        )
        runtime._pools["l1_fill"][li, slot] = 4
        runtime._pools["l1_start"][li, slot] = 0
        cold_k = runtime._pools["cold_k"][li, slot]
        cold_v = runtime._pools["cold_v"][li, slot]
        cold_k[:6].copy_(
            torch.randn((6,) + cold_k.shape[1:], generator=g, device=device).half()
        )
        cold_v[:6].copy_(
            torch.randn((6,) + cold_v.shape[1:], generator=g, device=device).half()
        )
        runtime._pools["cold_pos"][li, slot][:6] = torch.arange(6, dtype=torch.int64)
        runtime._pools["cold_seq"][li, slot][:6] = torch.arange(6, dtype=torch.int64)
        runtime._pools["cold_tier"][li, slot][:6] = 0
        runtime._pools["cold_valid"][li, slot][:6] = True
        runtime._pools["cold_sink"][li, slot][:4] = True
        runtime._pools["l2_scan"][li, slot][:6] = torch.arange(
            6, dtype=torch.int64, device=device
        )
        runtime._pools["l2_fill"][li, slot] = 6
        runtime._test_sync_mirror_from_pools(li, slot)


@pytest.mark.parametrize(
    "k,query_len,rejected", [(1, 2, 0), (2, 3, 1), (4, 5, 3), (8, 9, 0)]
)
def test_build_target_commit_plan_rejection_cases(k, query_len, rejected):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
    from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime

    runtime = SwapAttentionRuntime(
        2,
        SwapAttentionConfig(
            policy="full", l1_budget=4, l2_budget=8, l3_budget=12, l3_backend="gpu_sync"
        ),
        max_draft_tokens=k,
    )
    runtime.add_request("req_a")
    slot, generation = runtime._req_id_to_slot["req_a"]
    round_id = runtime.freeze_round(slot, generation, req_id="req_a")
    runtime.set_proposal_length("req_a", query_len - 1)
    batch = _make_input_batch(["req_a"], [query_len], list(range(100, 100 + query_len)))
    sampled = torch.randint(0, 100, (query_len,))
    sampler_output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=None,
        num_rejected=torch.tensor([rejected], dtype=torch.int32),
    )
    slot_mapping = torch.tensor(list(range(50, 50 + query_len)), dtype=torch.int64)
    plan = runtime.build_target_commit_plan(
        round_id, batch, sampler_output, slot_mapping
    )
    plan.validate()
    assert plan.accepted_target_input_counts[0] == query_len - rejected
    runtime.abort_round(round_id, "test")
    assert runtime.live_counts()["rounds"] == 0
    runtime.remove_request("req_a")
    runtime.close()


def test_mixed_two_request_batch_produces_one_plan_per_round():
    from vllm.v1.attention.backends.swap_attn.transaction import (
        SwapAttentionTransactionError,
    )

    runtime = _make_runtime()
    runtime.add_request("req_a")
    runtime.add_request("req_b")
    slot_a, gen_a = runtime._req_id_to_slot["req_a"]
    slot_b, gen_b = runtime._req_id_to_slot["req_b"]
    round_a = runtime.freeze_round(slot_a, gen_a, req_id="req_a")
    round_b = runtime.freeze_round(slot_b, gen_b, req_id="req_b")
    with pytest.raises(SwapAttentionTransactionError, match="live round"):
        runtime.freeze_round(slot_a, gen_a, req_id="req_a")
    runtime.set_proposal_length("req_a", 1)
    runtime.set_proposal_length("req_b", 1)
    batch = _make_input_batch(["req_a", "req_b"], [2, 2], [100, 101, 200, 201])
    sampler_output = SamplerOutput(
        sampled_token_ids=torch.randint(0, 100, (4,)),
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=None,
        num_rejected=torch.tensor([1, 0], dtype=torch.int32),
    )
    slot_mapping = torch.tensor([50, 51, 60, 61], dtype=torch.int64)
    plan_a = runtime.build_target_commit_plan(
        round_a, batch, sampler_output, slot_mapping
    )
    plan_b = runtime.build_target_commit_plan(
        round_b, batch, sampler_output, slot_mapping
    )
    assert plan_a.req_ids == ["req_a"]
    assert plan_b.req_ids == ["req_b"]
    assert plan_a.request_slots == [slot_a]
    assert plan_b.request_slots == [slot_b]
    assert plan_a.accepted_target_input_counts[0] == 1
    assert plan_b.accepted_target_input_counts[0] == 2
    assert plan_a.bonus_positions[0] == -1
    assert plan_b.bonus_positions[0] == 202
    runtime.abort_round(round_a, "test")
    runtime.abort_round(round_b, "test")
    runtime.remove_request("req_a")
    runtime.remove_request("req_b")
    runtime.close()


def test_abort_after_postprocess_raises():
    from vllm.v1.attention.backends.swap_attn.transaction import (
        SwapAttentionTransactionError,
    )

    runtime = _make_runtime()
    runtime.add_request("req_a")
    slot, generation = runtime._req_id_to_slot["req_a"]
    round_id = runtime.freeze_round(slot, generation, req_id="req_a")
    runtime.set_proposal_length("req_a", 0)
    batch = _make_input_batch(["req_a"], [1], [100])
    sampler_output = _make_sampler_output(1, 0)
    slot_mapping = torch.tensor([50], dtype=torch.int64)
    runtime.build_target_commit_plan(round_id, batch, sampler_output, slot_mapping)
    runtime.mark_target_postprocess_done(round_id)
    with pytest.raises(SwapAttentionTransactionError, match="postprocess"):
        runtime.abort_round(round_id, "late failure")
    runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pool required")
class TestTransactionRuntimeCuda:
    def test_set_overlay_transitions_and_stale_identity(self):
        from vllm.v1.attention.backends.swap_attn.transaction import (
            OverlayState,
            SlotOverlay,
            SwapAttentionTransactionError,
        )

        runtime = _allocated_runtime()
        try:
            runtime.add_request("req_a")
            slot, generation = runtime._req_id_to_slot["req_a"]
            round_id = runtime.freeze_round(slot, generation, req_id="req_a")
            rid = round_id.round_id
            for layer_name in runtime._layer_names:
                runtime.set_overlay(
                    SlotOverlay(
                        slot, generation, rid, 0, layer_name, 100, 5, OverlayState.DRAFT
                    )
                )
                runtime.set_overlay(
                    SlotOverlay(
                        slot,
                        generation,
                        rid,
                        0,
                        layer_name,
                        100,
                        5,
                        OverlayState.TARGET,
                    )
                )
            assert runtime.live_counts()["overlays"] == 2
            with pytest.raises(SwapAttentionTransactionError, match="owner mismatch"):
                runtime.set_overlay(
                    SlotOverlay(
                        slot,
                        generation,
                        rid,
                        0,
                        "layer_0",
                        100,
                        6,
                        OverlayState.ACCEPTED_PAGED,
                    )
                )
            with pytest.raises(
                SwapAttentionTransactionError, match="first overlay write"
            ):
                runtime.set_overlay(
                    SlotOverlay(
                        slot,
                        generation,
                        rid,
                        0,
                        "layer_0",
                        200,
                        7,
                        OverlayState.RESERVED,
                    )
                )
            with pytest.raises(
                SwapAttentionTransactionError, match="first overlay write"
            ):
                runtime.set_overlay(
                    SlotOverlay(
                        slot,
                        generation,
                        rid,
                        0,
                        "layer_0",
                        201,
                        8,
                        OverlayState.ACCEPTED_PAGED,
                    )
                )
            with pytest.raises(SwapAttentionTransactionError, match="no live round"):
                runtime.set_overlay(
                    SlotOverlay(
                        slot,
                        generation + 1,
                        rid,
                        0,
                        "layer_0",
                        100,
                        5,
                        OverlayState.DRAFT,
                    )
                )
            with pytest.raises(SwapAttentionTransactionError, match="no live round"):
                runtime.set_overlay(
                    SlotOverlay(
                        slot,
                        generation,
                        rid + 1,
                        0,
                        "layer_0",
                        100,
                        5,
                        OverlayState.DRAFT,
                    )
                )
            with pytest.raises(SwapAttentionTransactionError, match="no live round"):
                runtime.set_overlay(
                    SlotOverlay(
                        slot + 1,
                        generation,
                        rid,
                        0,
                        "layer_0",
                        100,
                        5,
                        OverlayState.DRAFT,
                    )
                )
            with pytest.raises(
                SwapAttentionTransactionError, match="layer is not active"
            ):
                runtime.set_overlay(
                    SlotOverlay(
                        slot, generation, rid, 0, "layer_zz", 100, 5, OverlayState.DRAFT
                    )
                )
            with pytest.raises(
                SwapAttentionTransactionError, match="invalid overlay row identity"
            ):
                runtime.set_overlay(
                    SlotOverlay(
                        slot, generation, rid, 0, "layer_0", -1, 5, OverlayState.DRAFT
                    )
                )
            runtime.abort_round(round_id, "test")
            assert runtime.live_counts()["overlays"] == 0
        finally:
            runtime.close()

    def test_record_target_query_journal_span_and_bits(self):
        from vllm.v1.attention.backends.swap_attn.transaction import (
            SwapAttentionTransactionError,
        )

        runtime = _allocated_runtime()
        try:
            runtime.add_request("req_a")
            slot, generation = runtime._req_id_to_slot["req_a"]
            round_id = runtime.freeze_round(slot, generation, req_id="req_a")
            qb = torch.randn(2, 16, 128, device=torch.device("cuda")).half()
            span = runtime.record_target_query_journal(
                round_id, "req_a", "layer_0", qb, position_start=10
            )
            assert span.request_slot == slot
            assert span.request_generation == generation
            assert span.round_id == round_id.round_id
            assert span.layer_name == "layer_0"
            assert span.partition_generation == 0
            assert span.position_start == 10
            assert span.rows == 2
            assert span.storage_index == 0
            journal = runtime._gpu_journal
            assert torch.equal(journal[0, slot, :2], qb)
            with pytest.raises(SwapAttentionTransactionError, match="journal rows"):
                runtime.record_target_query_journal(
                    round_id,
                    "req_a",
                    "layer_0",
                    torch.randn(3, 16, 128, device=torch.device("cuda")).half(),
                    position_start=10,
                )
            with pytest.raises(SwapAttentionTransactionError, match="is not active"):
                runtime.record_target_query_journal(
                    round_id,
                    "req_a",
                    "layer_zz",
                    torch.randn(1, 16, 128, device=torch.device("cuda")).half(),
                    position_start=10,
                )
            runtime.abort_round(round_id, "test")
        finally:
            runtime.close()

    def test_mark_target_postprocess_done_rejects_missing_plans(self):
        from vllm.v1.attention.backends.swap_attn.transaction import (
            SwapAttentionTransactionError,
        )

        runtime = _allocated_runtime()
        try:
            runtime.add_request("req_a")
            slot, generation = runtime._req_id_to_slot["req_a"]
            _seed_tiers(runtime, slot)
            round_id = runtime.freeze_round(slot, generation, req_id="req_a")
            runtime.set_proposal_length("req_a", 0)
            for layer_name in runtime._layer_names:
                qb = torch.randn(1, 16, 128, device=torch.device("cuda")).half()
                runtime.record_target_query_journal(
                    round_id, "req_a", layer_name, qb, position_start=100
                )
            batch = _make_input_batch(["req_a"], [1], [100])
            slot_mapping = torch.tensor([100], dtype=torch.int64)
            runtime.build_target_commit_plan(
                round_id, batch, _make_sampler_output(1, 0), slot_mapping
            )
            with pytest.raises(SwapAttentionTransactionError, match="tier plan"):
                runtime.mark_target_postprocess_done(round_id)
            runtime.build_tier_commit_plan(round_id, "req_a", "layer_0")
            with pytest.raises(SwapAttentionTransactionError, match="tier plan"):
                runtime.mark_target_postprocess_done(round_id)
            runtime.build_tier_commit_plan(round_id, "req_a", "layer_1")
            runtime.mark_target_postprocess_done(round_id)
            with pytest.raises(SwapAttentionTransactionError, match="postprocess"):
                runtime.abort_round(round_id, "too late")
        finally:
            runtime.close()

    def test_commit_barrier_rejects_missing_write_then_advances(self):
        from vllm.v1.attention.backends.swap_attn.transaction import (
            OverlayState,
            SlotOverlay,
            SwapAttentionTransactionError,
        )

        runtime = _allocated_runtime()
        try:
            runtime.add_request("req_a")
            slot, generation = runtime._req_id_to_slot["req_a"]
            _seed_tiers(runtime, slot)
            kv_before = {
                li: (
                    runtime._pools["l1_k"][li, slot].clone(),
                    runtime._pools["l1_v"][li, slot].clone(),
                )
                for li in range(len(runtime._layer_names))
            }
            round_id = runtime.freeze_round(slot, generation, req_id="req_a")
            rid = round_id.round_id
            for layer_name in runtime._layer_names:
                runtime.set_overlay(
                    SlotOverlay(
                        slot,
                        generation,
                        rid,
                        0,
                        layer_name,
                        10,
                        100,
                        OverlayState.DRAFT,
                    )
                )
                runtime.set_overlay(
                    SlotOverlay(
                        slot,
                        generation,
                        rid,
                        0,
                        layer_name,
                        11,
                        101,
                        OverlayState.DRAFT,
                    )
                )
                runtime.set_overlay(
                    SlotOverlay(
                        slot,
                        generation,
                        rid,
                        0,
                        layer_name,
                        10,
                        100,
                        OverlayState.TARGET,
                    )
                )
            runtime.set_proposal_length("req_a", 1)
            for layer_name in runtime._layer_names:
                qb = torch.randn(2, 16, 128, device=torch.device("cuda")).half()
                runtime.record_target_query_journal(
                    round_id, "req_a", layer_name, qb, position_start=10
                )
            batch = _make_input_batch(["req_a"], [2], [10, 11])
            slot_mapping = torch.tensor([100, 101], dtype=torch.int64)
            target = runtime.build_target_commit_plan(
                round_id, batch, _make_sampler_output(2, 1), slot_mapping
            )
            assert target.accepted_target_input_counts[0] == 1
            tier_a = runtime.build_tier_commit_plan(round_id, "req_a", "layer_0")
            tier_b = runtime.build_tier_commit_plan(round_id, "req_a", "layer_1")
            assert runtime.live_counts() == {
                "rounds": 1,
                "journals": 2,
                "target_plans": 1,
                "tier_plans": 2,
                "overlays": 4,
                "publications": 0,
                "leases": 0,
                "score_tasks": 0,
                "partial_tasks": 0,
            }
            runtime.mark_target_postprocess_done(round_id)
            with pytest.raises(
                SwapAttentionTransactionError, match="not all tier writes applied"
            ):
                runtime.commit_barrier(round_id)
            source_a = {
                10: (
                    torch.randn(8, 128, device=torch.device("cuda")).half(),
                    torch.randn(8, 128, device=torch.device("cuda")).half(),
                )
            }
            source_b = {
                10: (
                    torch.randn(8, 128, device=torch.device("cuda")).half(),
                    torch.randn(8, 128, device=torch.device("cuda")).half(),
                )
            }
            runtime.apply_tier_writes(tier_a, source_rows=source_a)
            with pytest.raises(
                SwapAttentionTransactionError, match="not all tier writes applied"
            ):
                runtime.commit_barrier(round_id)
            runtime.apply_tier_writes(tier_b, source_rows=source_b)
            with pytest.raises(
                SwapAttentionTransactionError, match="not all layers published"
            ):
                runtime.commit_barrier(round_id)
            runtime.publish_l2_replica(tier_a)
            with pytest.raises(
                SwapAttentionTransactionError, match="not all layers published"
            ):
                runtime.commit_barrier(round_id)
            runtime.publish_l2_replica(tier_b)
            runtime.commit_barrier(round_id)

            for li in range(len(runtime._layer_names)):
                assert int(runtime._partition_generations[li, slot].item()) == 1
            assert int(runtime._pools["l1_fill"][0, slot].item()) == 4
            assert int(runtime._pools["l1_start"][0, slot].item()) == 1
            assert runtime._pools["l1_seq"][0, slot].tolist() == [10, 7, 8, 9]
            assert torch.equal(runtime._pools["l1_k"][0, slot][0], source_a[10][0])
            cold_k = runtime._pools["cold_k"][0, slot]
            cold_v = runtime._pools["cold_v"][0, slot]
            assert torch.equal(cold_k[6], kv_before[0][0][0])
            assert torch.equal(cold_v[6], kv_before[0][1][0])
            assert bool(runtime._pools["cold_valid"][0, slot][6].item())
            assert int(runtime._pools["cold_pos"][0, slot][6].item()) == 6
            assert int(runtime._pools["cold_seq"][0, slot][6].item()) == 6
            assert int(runtime._pools["cold_tier"][0, slot][6].item()) == 0
            assert not bool(runtime._pools["cold_sink"][0, slot][6].item())
            assert not torch.any(runtime._pools["cold_valid"][0, slot][7:])
            assert torch.all(runtime._pools["cold_k"][0, slot][7:] == 0)
            assert int(runtime._pools["l2_fill"][0, slot].item()) == 7
            assert runtime._pools["l2_scan"][0, slot][:7].tolist() == list(range(7))
            assert torch.all(runtime._pools["l2_scan"][0, slot][7:] == 0)
            assert runtime._overlays[slot] == {}
            assert runtime.live_counts() == {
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
        finally:
            runtime.close()

    def test_cpu_sync_commit_publishes_dense_replica(self):
        from vllm.v1.attention.backends.swap_attn.transaction import (
            OverlayState,
            SlotOverlay,
        )

        runtime = _allocated_runtime(
            active_layers=("layer_0",),
            l3_backend="cpu_sync",
            cpu_topology=_fake_topology(),
            metrics_enabled=True,
        )
        try:
            runtime.add_request("req_a")
            slot, generation = runtime._req_id_to_slot["req_a"]
            _seed_tiers(runtime, slot)
            round_id = runtime.freeze_round(slot, generation, req_id="req_a")
            runtime.set_overlay(
                SlotOverlay(
                    slot,
                    generation,
                    round_id.round_id,
                    0,
                    "layer_0",
                    10,
                    100,
                    OverlayState.TARGET,
                )
            )
            runtime.set_proposal_length("req_a", 1)
            qb = torch.randn(2, 16, 128, device=torch.device("cuda")).half()
            runtime.record_target_query_journal(
                round_id, "req_a", "layer_0", qb, position_start=10
            )
            batch = _make_input_batch(["req_a"], [2], [10, 11])
            slot_mapping = torch.tensor([100, 101], dtype=torch.int64)
            runtime.build_target_commit_plan(
                round_id, batch, _make_sampler_output(2, 1), slot_mapping
            )
            tier = runtime.build_tier_commit_plan(round_id, "req_a", "layer_0")
            runtime.mark_target_postprocess_done(round_id)
            runtime.apply_tier_writes(
                tier,
                source_rows={
                    10: (
                        torch.randn(8, 128, device=torch.device("cuda")).half(),
                        torch.randn(8, 128, device=torch.device("cuda")).half(),
                    )
                },
            )
            runtime.publish_l2_replica(tier)
            runtime.commit_barrier(round_id)
            row_bytes = 8 * 128 * 2 * 2
            assert runtime._counters.l1_eviction_d2h_bytes == row_bytes
            # First publish for this occupant: full copy (7 rows). Later
            # publishes in the same generation transfer only the plan diff.
            assert runtime._counters.l2_replica_h2d_bytes == 7 * row_bytes
            replica_k = runtime._pools["l2_replica_k"][0, slot]
            replica_v = runtime._pools["l2_replica_v"][0, slot]
            cold_k = runtime._pools["cold_k"][0, slot]
            cold_v = runtime._pools["cold_v"][0, slot]
            for j in range(7):
                assert torch.equal(replica_k[j].cpu(), cold_k[j])
                assert torch.equal(replica_v[j].cpu(), cold_v[j])
            assert torch.all(replica_k[7:] == 0)
            assert torch.all(replica_v[7:] == 0)
        finally:
            runtime.close()
