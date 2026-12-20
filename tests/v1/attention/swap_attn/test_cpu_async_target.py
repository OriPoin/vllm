# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""cpu_async streamed target CPU L3 partial tests (Subproject D, Task 7)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.forward_context import override_forward_context
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
    CpuTopology,
)
from vllm.v1.attention.backends.swap_attn.impl import SwapAttentionImpl
from vllm.v1.attention.backends.swap_attn.partial_attention import (
    KvSpan,
    PartialAttentionState,
)
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionBatchContext,
    SwapAttentionLayerState,
    SwapAttentionPhase,
    SwapAttentionRuntime,
)
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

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
    rt._test_sync_mirror_from_pools(li, slot)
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


def _seed_ready_state(runtime, req_id: str) -> None:
    """Register a READY layer state with empty hot tiers and a blank span."""
    rt = runtime
    layer_name = rt.active_layer_names[0]
    li = rt._layer_idx[layer_name]
    slot, _ = rt._req_id_to_slot[req_id]
    dummy = torch.zeros(4, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    rt._layer_states[li][slot] = SwapAttentionLayerState(
        phase=SwapAttentionPhase.READY,
        l1_span=KvSpan(dummy, dummy, 0, 0),
        l2_span=KvSpan(dummy, dummy, 0, 0),
        block_span=KvSpan(dummy, dummy, 0, 0),
        l3_span=KvSpan(dummy, dummy, 0, 0),
    )


def _native_stub(
    self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs
):
    """Stand-in for TritonAttentionImpl.forward in the split-target path."""
    return output


def _make_impl() -> SwapAttentionImpl:
    impl = object.__new__(SwapAttentionImpl)
    impl._swapatt_config = None
    impl.num_heads = Q_HEADS
    impl.num_kv_heads = KV_HEADS
    impl.scale = HEAD_DIM**-0.5
    return impl


def _record_target_calls(impl):
    calls: list = []
    original = SwapAttentionImpl._target_partial_attention

    def wrapped(self, *args, **kwargs):
        calls.append((args, kwargs))
        return original(self, *args, **kwargs)

    impl._target_partial_attention = wrapped.__get__(impl)
    return calls


def _forward_target(runtime, impl, rows, *, rounds, cache_groups=None):
    """Drive one non-direct-span target forward for req "r0" (rows target rows)."""
    rt = runtime
    layer_name = rt.active_layer_names[0]
    batch_ctx = SwapAttentionBatchContext(
        req_ids=("r0",),
        query_start_loc_np=np.array([0, rows], dtype=np.int32),
        num_scheduled_tokens=np.array([rows], dtype=np.int32),
        num_computed_tokens=np.array([10], dtype=np.int32),
        prefill_lens=np.array([0], dtype=np.int32),
        is_prefilling=np.array([False], dtype=bool),
        runtime=rt,
    )
    query = torch.randn(rows, Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    key = torch.randn(rows, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    value = torch.randn(rows, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    output = torch.zeros(rows, Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    attn_metadata = SimpleNamespace(
        slot_mapping=torch.arange(rows, dtype=torch.int64, device="cuda")
    )
    ctx = SimpleNamespace(
        additional_kwargs={
            "swapatt": batch_ctx,
            "swapatt_rounds": rounds,
            "swapatt_cache_groups": cache_groups or {},
        }
    )
    with override_forward_context(ctx):
        impl.forward(
            SimpleNamespace(layer_name=layer_name),
            query,
            key,
            value,
            None,
            attn_metadata,
            output,
        )
    return output


def test_cpu_async_forward_journals_via_lease_single_pass(runtime, monkeypatch):
    rt = runtime
    _seed_l3(rt, "r0", rows=8)
    _seed_ready_state(rt, "r0")
    round_identity = _freeze(rt, "r0")
    impl = _make_impl()
    monkeypatch.setattr(TritonAttentionImpl, "forward", _native_stub)
    calls = _record_target_calls(impl)
    output = _forward_target(
        rt,
        impl,
        2,
        rounds={"r0": round_identity},
        cache_groups={rt.active_layer_names[0]: "cg0"},
    )
    assert len(calls) == 1
    assert rt._counters.cpu_partial_tasks == 1
    assert rt._counters.target_query_d2h_bytes == 2 * Q_HEADS * HEAD_DIM * 2
    assert torch.isfinite(output).all()


def test_cpu_async_forward_missing_round_fails_closed(runtime, monkeypatch):
    rt = runtime
    _seed_l3(rt, "r0", rows=8)
    _seed_ready_state(rt, "r0")
    _freeze(rt, "r0")
    impl = _make_impl()
    monkeypatch.setattr(TritonAttentionImpl, "forward", _native_stub)
    with pytest.raises(RuntimeError, match="without a frozen round"):
        _forward_target(rt, impl, 2, rounds={})


@pytest.fixture
def runtime_cpu_sync():
    torch.manual_seed(0)
    config = SwapAttentionConfig(
        policy="full",
        l1_budget=4,
        l2_budget=4,
        l3_budget=8,
        num_sink_tokens=1,
        start_layer=0,
        end_layer=-1,
        l3_backend="cpu_sync",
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


def test_sync_forward_runs_target_once(runtime_cpu_sync, monkeypatch):
    rt = runtime_cpu_sync
    _seed_l3(rt, "r0", rows=8)
    _seed_ready_state(rt, "r0")
    impl = _make_impl()
    monkeypatch.setattr(TritonAttentionImpl, "forward", _native_stub)
    calls = _record_target_calls(impl)
    _forward_target(rt, impl, 2, rounds={})
    assert len(calls) == 1
    assert rt._counters.cpu_partial_tasks == 1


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
    rt.join_cpu_l3_partial_async(destination)
    torch.cuda.current_stream().wait_event(rt.target_result_h2d_event)
    rt.wait_target_result_h2d()
    assert not destination.is_empty
    assert torch.isfinite(destination.output).all()
    assert torch.isfinite(destination.lse).all()
    assert rt._cpu_executor.pending_score_count == 0

    counters = rt.snapshot()["counters"]
    assert counters["target_cpu_task_calls"] == 1
    assert counters["query_d2h_calls"] == 1
    assert counters["partial_result_h2d_calls"] == 1
    for field in (
        "target_cpu_task_us",
        "target_cpu_wait_us",
        "query_d2h_us",
        "partial_result_h2d_us",
    ):
        assert isinstance(counters[field], int)
        assert counters[field] >= 0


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
    rt.join_cpu_l3_partial_async(destination)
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
    rt.join_cpu_l3_partial_async(destination)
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
    rt.join_cpu_l3_partial_async(destination)
    rt.wait_target_result_h2d()


def test_live_counts_include_score_and_partial_tasks(runtime):
    rt = runtime
    counts = rt.live_counts()
    assert set(counts) >= {
        "rounds",
        "journals",
        "target_plans",
        "tier_plans",
        "overlays",
        "publications",
        "leases",
        "score_tasks",
        "partial_tasks",
    }
    assert counts["score_tasks"] == 0
    assert counts["partial_tasks"] == 0


def test_live_counts_preserve_b2_publication_accounting(runtime):
    rt = runtime
    slot = _seed_l3(rt, "r0", rows=1)
    round_id = rt.freeze_round(slot, rt._slot_generations[slot], req_id="r0")
    record = rt._rounds[round_id]
    record.published_layers.add(rt.active_layer_names[0])
    assert rt.live_counts()["publications"] == 1
    record.published_layers.clear()
    rt.abort_round(round_id, reason="test cleanup")


def test_task7_reuses_single_query_transfer_for_journal(runtime):
    rt = runtime
    slot = _seed_l3(rt, "r0", rows=8)
    round_id = rt.freeze_round(slot, rt._slot_generations[slot], req_id="r0")
    query_block = torch.randn(3, Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    destination = _destination(3)
    rt.record_target_query_ready()
    rt.compute_cpu_l3_partial_async(
        round_id,
        "r0",
        rt.active_layer_names[0],
        query_block,
        position_start=10,
        destination=destination,
    )
    rt.join_cpu_l3_partial_async(destination)
    rt.wait_target_result_h2d()
    span = rt._rounds[round_id].journal_spans[rt.active_layer_names[0]]
    assert span.rows == 3
    assert span.position_start == 10
    assert rt._counters.target_query_d2h_bytes == query_block.numel() * 2
    assert torch.equal(rt._cpu_journal[0, slot, :3], query_block.cpu())


def test_cpu_async_adds_no_second_commit_or_freeze_path(runtime):
    import inspect

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    assert not hasattr(runtime, "commit_cpu_async_round")
    source = inspect.getsource(GPUModelRunner._run_swapatt_target_commit)
    assert "commit_cpu_async_round" not in source
    assert "freeze_round" not in source
