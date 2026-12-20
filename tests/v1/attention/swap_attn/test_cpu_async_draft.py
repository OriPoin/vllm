# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""cpu_async runtime draft score pipeline tests (Subproject D, Tasks 3-4)."""

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
    CpuTopology,
)
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionRuntime,
)

Q_HEADS, KV_HEADS, HEAD_DIM = 16, 8, 128


def _topology(n: int = 2) -> CpuTopology:
    return CpuTopology(
        requested_threads=n,
        resolved_threads=n,
        resolved_cpu_ids=tuple(range(n)),
        gpu_pci_bus_id=None,
        gpu_numa_node=None,
        affinity_pinned=True,
        warnings=(),
        fallback_kind="none",
    )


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
        active_layers=[
            "model.layers.1.self_attn.attn",
            "model.layers.2.self_attn.attn",
        ],
        q_heads=Q_HEADS,
        kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=_topology(),
    )
    yield rt
    rt.close()


def _seed_request(
    rt,
    req_id: str,
    cold_rows: int,
    *,
    l2_scan,
    l3_scan,
    hot_arena_row: int | None = None,
    sink_arena_row=None,
):
    """Fill the B2 cold arena and scans for one request on every layer."""
    rt.add_request(req_id)
    slot, _ = rt._req_id_to_slot[req_id]
    for li in range(len(rt.active_layer_names)):
        rt._pools["cold_k"][li, slot].zero_()
        rt._pools["cold_v"][li, slot].zero_()
        rt._pools["cold_valid"][li, slot].zero_()
        rt._pools["cold_valid"][li, slot, :cold_rows] = True
        rt._pools["cold_pos"][li, slot, :cold_rows] = (
            torch.arange(cold_rows, dtype=torch.int64) + 10
        )
        rt._pools["l2_scan"][li, slot, : len(l2_scan)] = torch.tensor(
            l2_scan, dtype=torch.int64
        )
        rt._pools["l3_scan"][li, slot, : len(l3_scan)] = torch.tensor(
            l3_scan, dtype=torch.int64
        )
        rt._pools["l2_fill"][li, slot] = len(l2_scan)
        rt._pools["l3_fill"][li, slot] = len(l3_scan)
        rt._pools["cold_tier"][li, slot, l2_scan] = 0
        rt._pools["cold_tier"][li, slot, l3_scan] = 1
        if hot_arena_row is not None:
            rt._pools["cold_k"][li, slot, hot_arena_row].zero_()
            rt._pools["cold_k"][li, slot, hot_arena_row, 0, 0] = 4.0
        if sink_arena_row is not None:
            rt._pools["cold_sink"][li, slot, sink_arena_row] = True
        rt._test_sync_mirror_from_pools(li, slot)
    return slot


def _query(rows: int):
    query = torch.zeros(rows, Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    query[:, :, 0] = 1.0
    return query


def _begin(rt, req_ids: tuple[str, ...], step: int = 1):
    rounds = {}
    for req_id in req_ids:
        slot, generation = rt._req_id_to_slot[req_id]
        rounds[req_id] = rt.freeze_round(slot, generation, req_id=req_id)
        rt.prepare_cpu_draft_round(rounds[req_id], req_id)
    rt.begin_draft_step(step=step, rounds=rounds)
    return rounds


def test_pipeline_slots_allocated(runtime):
    nlayers = len(runtime.active_layer_names)
    assert runtime._score_query_slots.shape == (nlayers, 2, 1, Q_HEADS, HEAD_DIM)
    assert runtime._score_buf.shape[-1] == 12  # cold_budget = l2 + l3
    assert runtime._transfer_stream is not None


def test_pipeline_triggers_when_l3_row_outranks_l2_row(runtime):
    rt = runtime
    # L2 is full; arena row 4 is L3 and scores highest -> L3->L2 trigger.
    _seed_request(
        rt, "r0", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4], hot_arena_row=4
    )
    _begin(rt, ("r0",))
    for li in range(len(rt.active_layer_names)):
        query = _query(1)
        rt.record_query_ready(rt.active_layer_names[li])
        rt.enqueue_draft_score_transfers(rt.active_layer_names[li], query, ("r0",))
        rt.dispatch_draft_score_jobs(rt.active_layer_names[li])
    assert rt.wait_draft_token_barrier() == {"r0": True}


def test_pipeline_no_trigger_without_l3_promotion(runtime):
    rt = runtime
    _seed_request(rt, "r0", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4])
    _begin(rt, ("r0",))
    for li in range(len(rt.active_layer_names)):
        query = _query(1)
        rt.record_query_ready(rt.active_layer_names[li])
        rt.enqueue_draft_score_transfers(rt.active_layer_names[li], query, ("r0",))
        rt.dispatch_draft_score_jobs(rt.active_layer_names[li])
    assert rt.wait_draft_token_barrier() == {"r0": False}


def test_pipeline_empty_cold_arena_never_triggers(runtime):
    rt = runtime
    _seed_request(rt, "r0", cold_rows=0, l2_scan=[], l3_scan=[])
    _begin(rt, ("r0",))
    for li in range(len(rt.active_layer_names)):
        query = _query(1)
        rt.record_query_ready(rt.active_layer_names[li])
        rt.enqueue_draft_score_transfers(rt.active_layer_names[li], query, ("r0",))
        rt.dispatch_draft_score_jobs(rt.active_layer_names[li])
    assert rt.wait_draft_token_barrier() == {"r0": False}


def test_begin_draft_step_requires_cpu_async(runtime):
    rt = runtime
    rt._config = SwapAttentionConfig(policy="full", l3_backend="gpu_async")
    with pytest.raises(RuntimeError, match="cpu_async"):
        rt.begin_draft_step(step=1, rounds={})


def test_barrier_waits_all_layers_before_any_trigger(runtime):
    rt = runtime
    _seed_request(
        rt, "r0", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4], hot_arena_row=4
    )
    rounds = _begin(rt, ("r0",))
    # layer 0 dispatched; layer 1 never dispatched -> missing result aborts.
    query = _query(1)
    rt.record_query_ready(rt.active_layer_names[0])
    rt.enqueue_draft_score_transfers(rt.active_layer_names[0], query, ("r0",))
    rt.dispatch_draft_score_jobs(rt.active_layer_names[0])
    with pytest.raises(RuntimeError, match="missing draft score result"):
        rt.wait_draft_token_barrier()
    assert rounds["r0"] not in rt._rounds


def test_barrier_or_reduces_layers_per_request(runtime):
    rt = runtime
    # Only layer 1 of request r0 triggers.
    _seed_request(rt, "r0", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4])
    _seed_request(rt, "r1", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4])
    slot0, _ = rt._req_id_to_slot["r0"]
    rt._pools["cold_k"][1, slot0, 4, 0, 0] = 4.0
    _begin(rt, ("r0", "r1"))
    for li in range(len(rt.active_layer_names)):
        query = _query(2)
        rt.record_query_ready(rt.active_layer_names[li])
        rt.enqueue_draft_score_transfers(rt.active_layer_names[li], query, ("r0", "r1"))
        rt.dispatch_draft_score_jobs(rt.active_layer_names[li])
    assert rt.wait_draft_token_barrier() == {"r0": True, "r1": False}


def test_stale_generation_result_is_discarded_and_counted(runtime):
    from dataclasses import replace

    rt = runtime
    _seed_request(rt, "r0", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4])
    _begin(rt, ("r0",))
    slot, _ = rt._req_id_to_slot["r0"]
    for li in range(len(rt.active_layer_names)):
        query = _query(1)
        rt.record_query_ready(rt.active_layer_names[li])
        rt.enqueue_draft_score_transfers(rt.active_layer_names[li], query, ("r0",))
        rt.dispatch_draft_score_jobs(rt.active_layer_names[li])
    # A malformed current-round expectation is an L2 abort, not a no-trigger.
    rt._draft_step.expectations = {
        key: replace(exp, req_generation=exp.req_generation - 1)
        for key, exp in rt._draft_step.expectations.items()
    }
    with pytest.raises(RuntimeError, match="draft score identity"):
        rt.wait_draft_token_barrier()
    assert rt._counters.stale_draft_score_discards > 0


def test_drop_expectations_on_removal_skips_barrier(runtime):
    rt = runtime
    _seed_request(rt, "r0", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4])
    _begin(rt, ("r0",))
    rt.remove_request("r0")  # drops expectations for the slot
    assert rt.wait_draft_token_barrier() == {}


def test_begin_draft_step_drains_previous_score_residue(runtime):
    rt = runtime
    _seed_request(rt, "r0", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4])
    rounds = _begin(rt, ("r0",))
    slot, _ = rt._req_id_to_slot["r0"]
    for li in range(len(rt.active_layer_names)):
        query = _query(1)
        rt.record_query_ready(rt.active_layer_names[li])
        rt.enqueue_draft_score_transfers(rt.active_layer_names[li], query, ("r0",))
        rt.dispatch_draft_score_jobs(rt.active_layer_names[li])
    rt.drop_draft_expectations(slot)  # abort-style drop without waiting
    rt.end_draft_step()
    rt.abort_round(rounds["r0"], reason="test residue")
    _seed_request(rt, "r1", cold_rows=0, l2_scan=[], l3_scan=[])
    _begin(rt, ("r1",), step=2)  # drains residue before reusing score slots
    assert rt._cpu_executor.pending_score_count == 0
    rt.abort_draft_step("test cleanup")


def _dispatch_all_layers(rt, req_ids: tuple[str, ...], step: int = 1):
    """Record q_ready, enqueue the score transfers, and dispatch every layer."""
    rounds = _begin(rt, req_ids, step=step)
    for li in range(len(rt.active_layer_names)):
        query = _query(len(req_ids))
        rt.record_query_ready(rt.active_layer_names[li])
        rt.enqueue_draft_score_transfers(rt.active_layer_names[li], query, req_ids)
        rt.dispatch_draft_score_jobs(rt.active_layer_names[li])
    return rounds


def test_barrier_fail_closed_on_injected_worker_exception(runtime, monkeypatch):
    """A CPU worker exception aborts the round, counts the failure, and
    re-raises (lifecycle scenario 16's fail-closed contract; pool-level
    poisoning is covered in test_cpu_partial_attention.py)."""
    rt = runtime
    _seed_request(rt, "r0", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4])
    rounds = _dispatch_all_layers(rt, ("r0",))

    def _raise(*args, **kwargs):
        raise RuntimeError("injected cpu worker exception")

    real_wait_score_all = rt._cpu_executor.wait_score_all
    monkeypatch.setattr(rt._cpu_executor, "wait_score_all", _raise)
    with pytest.raises(RuntimeError, match="injected cpu worker exception"):
        rt.wait_draft_token_barrier()
    assert rounds["r0"] not in rt._rounds
    # Drain the in-flight score jobs (they complete asynchronously on the
    # pool workers) before asserting the live counts.
    real_wait_score_all()
    snap = rt.snapshot()
    assert snap["counters"]["draft_score_failures"] == 1
    assert snap["counters"]["cpu_timeout_poisons"] == 0
    assert snap["live_counts"]["rounds"] == 0
    assert snap["live_counts"]["score_tasks"] == 0
    assert snap["live_counts"]["partial_tasks"] == 0


def test_barrier_fail_closed_poisons_on_injected_timeout(runtime, monkeypatch):
    """A CPU score timeout increments cpu_timeout_poisons and aborts the
    round; the pool is poisoned and every later pool call raises."""
    rt = runtime
    _seed_request(rt, "r0", cold_rows=5, l2_scan=[0, 1, 2, 3], l3_scan=[4])
    rounds = _dispatch_all_layers(rt, ("r0",))

    def _timeout(*args, **kwargs):
        raise RuntimeError("swapatt cpu score generation timed out")

    real_wait_score_all = rt._cpu_executor.wait_score_all
    monkeypatch.setattr(rt._cpu_executor, "wait_score_all", _timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        rt.wait_draft_token_barrier()
    assert rounds["r0"] not in rt._rounds
    real_wait_score_all()
    snap = rt.snapshot()
    assert snap["counters"]["draft_score_failures"] == 1
    assert snap["counters"]["cpu_timeout_poisons"] == 1
    assert snap["live_counts"]["rounds"] == 0
    assert snap["live_counts"]["score_tasks"] == 0
    assert snap["live_counts"]["partial_tasks"] == 0
