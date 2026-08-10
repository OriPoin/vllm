# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""cpu_async in-memory round trace tests (Subproject D, Task 9)."""

import collections
import hashlib
import struct

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionRuntime,
)
from vllm.v1.attention.backends.swap_attn.transaction import SpecRound

TRACE_KEYS = {
    "request_slot",
    "request_generation",
    "round_id",
    "num_speculative_tokens",
    "draft_steps",
    "proposal_length",
    "first_trigger_step",
    "num_rejected",
    "accepted_count",
    "score_bits_sha256",
    "layer_trigger_bits_sha256",
    "tier_disposition_sha256",
    "emitted_token_ids",
}


def _runtime():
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
    rt._layer_names = ["layer_0"]
    return rt


def test_record_round_trace_row_schema():
    rt = _runtime()
    round_identity = SpecRound(0, 1, 3)
    rt._layer_idx = {"layer_0": 0}
    rt.begin_round_trace(round_identity)
    rt.record_round_trace_step(
        round_identity,
        step=1,
        layer_scores=[torch.zeros(12, dtype=torch.float32)],
        layer_triggers=[1],
    )
    rt.prepare_round_trace(
        round_identity,
        num_speculative_tokens=4,
        proposal_length=1,
        first_trigger_step=1,
        num_rejected=0,
        accepted_count=2,
        discarded_draft_count=0,
        tier_dispositions=[("layer_0", 10, "L1")],
        emitted_token_ids=[42, 43],
    )
    rt.publish_round_trace(round_identity)
    rows = rt.drain_round_trace()
    assert len(rows) == 1
    assert set(rows[0].keys()) == TRACE_KEYS
    assert len(rows[0]) == 13
    assert rows[0]["proposal_length"] == 1
    assert rows[0]["emitted_token_ids"] == [42, 43]
    frame = struct.pack("<III", 1, 0, 12)
    digest = hashlib.sha256(frame + torch.zeros(12).numpy().tobytes()).hexdigest()
    assert rows[0]["score_bits_sha256"] == digest


def test_trace_ring_is_bounded_and_drains_clear():
    rt = _runtime()
    rt._layer_idx = {"layer_0": 0}
    rt._round_trace = collections.deque(maxlen=16)
    for i in range(32):
        round_identity = SpecRound(0, 1, i)
        rt.begin_round_trace(round_identity)
        rt.prepare_round_trace(
            round_identity,
            num_speculative_tokens=4,
            proposal_length=0,
            first_trigger_step=0,
            num_rejected=0,
            accepted_count=1,
            discarded_draft_count=0,
            tier_dispositions=[("layer_0", i, "L1")],
            emitted_token_ids=[i],
        )
        rt.publish_round_trace(round_identity)
    rows = rt.drain_round_trace()
    assert len(rows) == 16
    assert rows[0]["round_id"] == 16  # oldest 16 dropped
    assert rt.drain_round_trace() == []


def test_abort_drops_accumulator_without_emitting_row():
    rt = _runtime()
    round_identity = SpecRound(0, 1, 3)
    rt.begin_round_trace(round_identity)
    rt.drop_round_trace(round_identity)
    assert rt.drain_round_trace() == []


def test_budget_discard_preserves_draft_steps_but_commits_direct_target():
    rt = _runtime()
    rt._layer_idx = {"layer_0": 0}
    round_identity = SpecRound(0, 1, 3)
    rt.begin_round_trace(round_identity)
    for step in (1, 2):
        rt.record_round_trace_step(
            round_identity,
            step=step,
            layer_scores=[torch.zeros(12, dtype=torch.float32)],
            layer_triggers=[0],
        )
    rt.prepare_round_trace(
        round_identity,
        num_speculative_tokens=4,
        proposal_length=0,
        first_trigger_step=0,
        num_rejected=0,
        accepted_count=1,
        discarded_draft_count=2,
        tier_dispositions=[("layer_0", 10, "L1")],
        emitted_token_ids=[42],
    )
    rt.publish_round_trace(round_identity)
    row = rt.drain_round_trace()[0]
    assert row["draft_steps"] == 2
    assert row["proposal_length"] == 0


def test_snapshot_exposes_live_counts_and_new_counters():
    rt = _runtime()
    rt.increment_counter("draft_score_tasks", 4)
    deltas = rt.snapshot_and_drain_counter_deltas()
    assert deltas["draft_score_tasks"] == 4
    snap = rt.snapshot()
    for key in (
        "rounds",
        "journals",
        "target_plans",
        "tier_plans",
        "overlays",
        "publications",
        "leases",
        "score_tasks",
        "partial_tasks",
    ):
        assert key in snap["live_counts"]
    assert snap["draft_score_slot_bytes"] >= 0
    assert snap["score_buffer_bytes"] >= 0
    for key in (
        "requested_cpu_threads",
        "aten_threads_before_pool",
        "aten_threads_active",
        "aten_threads_forced_one",
        "peak_l3_fill_rows",
    ):
        assert key in snap
    for key in (
        "draft_forward_us",
        "draft_forward_calls",
        "promotion_score_us",
        "promotion_score_calls",
        "draft_score_window_us",
        "draft_score_overlap_us",
        "draft_score_steps",
        "draft_score_wait_us",
        "target_gpu_partial_us",
        "target_gpu_partial_calls",
        "target_cpu_task_us",
        "target_cpu_task_calls",
        "target_cpu_wait_us",
        "target_merge_us",
        "target_merge_calls",
        "query_d2h_us",
        "query_d2h_calls",
        "partial_result_h2d_us",
        "partial_result_h2d_calls",
        "model_runner_step_wall_us",
        "model_runner_steps",
    ):
        assert key in snap["counters"]


def test_prefilled_round_only_accepted_for_warmup_generation():
    """The scheduler-pre-filled trace shape (draft_steps=0, proposal>0) is
    accepted only for the engine warmup dummy batch (slot generation 1); a
    later generation with the same shape is a trace-integrity violation."""
    rt = _runtime()
    rt._layer_idx = {"layer_0": 0}
    warmup = SpecRound(0, 1, 3)
    rt.begin_round_trace(warmup)
    rt.prepare_round_trace(
        warmup,
        num_speculative_tokens=4,
        proposal_length=4,
        first_trigger_step=0,
        num_rejected=0,
        accepted_count=5,
        discarded_draft_count=0,
        tier_dispositions=[("layer_0", 10, "L1")],
        emitted_token_ids=[42],
    )
    rt.publish_round_trace(warmup)
    rows = rt.drain_round_trace()
    assert len(rows) == 1
    assert rows[0]["draft_steps"] == 0
    assert rows[0]["proposal_length"] == 4

    real = SpecRound(0, 2, 0)
    rt.begin_round_trace(real)
    with pytest.raises(RuntimeError, match="trace mismatch"):
        rt.prepare_round_trace(
            real,
            num_speculative_tokens=4,
            proposal_length=4,
            first_trigger_step=0,
            num_rejected=0,
            accepted_count=5,
            discarded_draft_count=0,
            tier_dispositions=[("layer_0", 10, "L1")],
            emitted_token_ids=[42],
        )
    rt.drop_round_trace(real)
    assert rt.drain_round_trace() == []
