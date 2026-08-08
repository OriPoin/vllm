# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""cpu_async streamed target CPU L3 partial tests (Subproject D, Task 7)."""

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
    CpuTopology,
)
from vllm.v1.attention.backends.swap_attn.partial_attention import (
    PartialAttentionState,
)
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionRuntime,
)

Q_HEADS, KV_HEADS, HEAD_DIM = 16, 8, 128


@pytest.fixture
def runtime():
    torch.manual_seed(0)
    config = SwapAttentionConfig(
        policy="full",
        l1_budget=4,
        l2_budget=4,
        l3_budget=8,
        num_sink_tokens=1,
        start_layer=0,
        end_layer=-1,
        l3_backend="cpu_async",
        l3_cpu_threads=2,
    )
    rt = SwapAttentionRuntime(
        max_num_reqs=2,
        config=config,
        metrics_enabled=True,
        max_draft_tokens=4,
    )
    rt.initialize_pool(
        contract=None,
        active_layers=["model.layers.1.self_attn.attn"],
        q_heads=Q_HEADS,
        kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=CpuTopology(
            requested_threads=2,
            resolved_threads=2,
            resolved_cpu_ids=(0, 1),
            gpu_pci_bus_id=None,
            gpu_numa_node=None,
            affinity_pinned=True,
            warnings=(),
            fallback_kind="none",
        ),
    )
    yield rt
    rt.close()


def _seed_l3(runtime, req_id: str, *, rows: int = 8, shuffle: bool = False):
    rt = runtime
    rt.add_request(req_id)
    slot, _ = rt._req_id_to_slot[req_id]
    li = 0
    rt._pools["cold_valid"][li, slot, :rows] = True
    rt._pools["cold_k"][li, slot, :rows] = torch.randn(
        rows, KV_HEADS, HEAD_DIM, dtype=torch.float16
    )
    rt._pools["cold_v"][li, slot, :rows] = torch.randn(
        rows, KV_HEADS, HEAD_DIM, dtype=torch.float16
    )
    scan = torch.randperm(rows)[:rows] if shuffle else torch.arange(rows)
    rt._pools["l3_scan"][li, slot, :rows] = scan
    rt._pools["l3_fill"][li, slot] = rows
    return slot


def _destination(rows: int) -> PartialAttentionState:
    return PartialAttentionState(
        output=torch.empty(rows, Q_HEADS, HEAD_DIM, dtype=torch.float32, device="cuda"),
        lse=torch.empty(Q_HEADS, rows, dtype=torch.float32, device="cuda"),
        status=torch.zeros(1, dtype=torch.int32, device="cuda"),
        is_empty=True,
    )


def _freeze(runtime, req_id: str):
    slot, _ = runtime._req_id_to_slot[req_id]
    return runtime.freeze_round(slot, runtime._slot_generations[slot], req_id=req_id)


def test_target_partial_streams_and_merges(runtime):
    rt = runtime
    _seed_l3(rt, "r0", rows=8)
    query_block = torch.randn(2, Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    destination = _destination(2)
    round_identity = _freeze(rt, "r0")
    rt.record_target_query_ready()
    rt.compute_cpu_l3_partial_async(
        round_identity,
        "r0",
        rt.active_layer_names[0],
        query_block,
        position_start=10,
        destination=destination,
    )
    torch.cuda.current_stream().wait_event(rt.target_result_h2d_event)
    rt.wait_target_result_h2d()
    assert not destination.is_empty
    assert torch.isfinite(destination.output).all()
    assert torch.isfinite(destination.lse).all()
    assert rt._cpu_executor.pending_score_count == 0


def test_target_partial_honors_l3_scan_shuffle(runtime):
    rt = runtime
    _seed_l3(rt, "r0", rows=8, shuffle=True)
    slot, _ = rt._req_id_to_slot["r0"]
    li = 0
    scan = rt._pools["l3_scan"][li, slot, :8].clone().cpu()
    query_block = torch.randn(1, Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    destination = _destination(1)
    round_identity = _freeze(rt, "r0")
    rt.record_target_query_ready()
    rt.compute_cpu_l3_partial_async(
        round_identity,
        "r0",
        rt.active_layer_names[0],
        query_block,
        position_start=10,
        destination=destination,
    )
    torch.cuda.current_stream().wait_event(rt.target_result_h2d_event)
    rt.wait_target_result_h2d()
    keys = rt._pools["cold_k"][li, slot][scan].float()
    reference = torch.einsum(
        "hd,thd->ht",
        query_block[0].float().cpu(),
        keys.repeat_interleave(Q_HEADS // KV_HEADS, dim=1),
    )
    lse = torch.logsumexp(reference * (HEAD_DIM**-0.5), dim=-1)
    torch.testing.assert_close(destination.lse[:, 0].cpu(), lse, atol=1e-5, rtol=1e-5)


def test_empty_l3_journals_query_and_transfers_empty_state(runtime):
    rt = runtime
    rt.add_request("r0")
    slot, _ = rt._req_id_to_slot["r0"]
    round_identity = _freeze(rt, "r0")
    destination = _destination(2)
    query_block = torch.randn(2, Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    rt.record_target_query_ready()
    rt.compute_cpu_l3_partial_async(
        round_identity,
        "r0",
        rt.active_layer_names[0],
        query_block,
        position_start=10,
        destination=destination,
    )
    torch.cuda.current_stream().wait_event(rt.target_result_h2d_event)
    rt.wait_target_result_h2d()
    assert destination.is_empty
    assert rt._counters.target_query_d2h_bytes == query_block.numel() * 2
    assert rt._counters.partial_result_h2d_bytes == 2 * Q_HEADS * (HEAD_DIM + 1) * 4
    assert rt._counters.cpu_partial_tasks == 0
    assert rt.live_counts()["leases"] == 0
    assert torch.equal(rt._cpu_journal[0, slot, :2], query_block.cpu())


def test_target_lease_single_holder(runtime):
    rt = runtime
    _seed_l3(rt, "r0", rows=8)
    query_block = torch.randn(1, Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    destination = _destination(1)
    round_identity = _freeze(rt, "r0")
    rt.record_target_query_ready()
    rt.compute_cpu_l3_partial_async(
        round_identity,
        "r0",
        rt.active_layer_names[0],
        query_block,
        position_start=10,
        destination=destination,
    )
    with pytest.raises(RuntimeError, match="lease"):
        rt.compute_cpu_l3_partial_async(
            round_identity,
            "r0",
            rt.active_layer_names[0],
            query_block,
            position_start=10,
            destination=destination,
        )
    rt.wait_target_result_h2d()
