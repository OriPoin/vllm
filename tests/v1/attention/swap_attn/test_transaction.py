# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the canonical SwapAttention transaction metadata.

The dataclasses below are the exact contract the runtime (B2) and the
speculative backends (C/D) exchange. Validation must fail closed with
SwapAttentionTransactionError; the accepted-prefix arithmetic mirrors the
V2 spec-decode rule query_len - num_rejected (parent design Section 11.4).
"""

import numpy as np
import pytest

from vllm.v1.attention.backends.swap_attn.retention import TierDisposition
from vllm.v1.attention.backends.swap_attn.transaction import (
    BudgetDiscardEvidence,
    JournalSpan,
    OverlayState,
    SpecRound,
    SwapAttentionTransactionError,
    TargetCommitPlan,
    TargetRowKind,
    TierCommitPlan,
    TierMove,
    TierMoveSource,
    apply_overlay_transition,
)

ROUND = SpecRound(request_slot=3, request_generation=2, round_id=7)


def _plan(query_lens, num_rejected, positions, slots, kinds):
    ql = np.asarray(query_lens, dtype=np.int32)
    nr = np.asarray(num_rejected, dtype=np.int32)
    return TargetCommitPlan(
        round=ROUND,
        req_ids=["req_a"],
        request_slots=[3],
        query_lens=ql,
        num_rejected=nr,
        accepted_target_input_counts=ql - nr,
        row_kinds=np.asarray(kinds, dtype=np.int8),
        absolute_positions=np.asarray(positions, dtype=np.int64),
        physical_slots=np.asarray(slots, dtype=np.int64),
        bonus_positions=np.asarray([-1], dtype=np.int64),
    )


def test_spec_round_validation():
    SpecRound(0, 0, 0).validate()
    with pytest.raises(SwapAttentionTransactionError, match="request_slot"):
        SpecRound(-1, 0, 0).validate()
    with pytest.raises(SwapAttentionTransactionError, match="round_id"):
        SpecRound(1, 0, -1).validate()


def test_overlay_transition_table():
    apply_overlay_transition(OverlayState.RESERVED, OverlayState.DRAFT)
    apply_overlay_transition(OverlayState.RESERVED, OverlayState.TARGET)
    apply_overlay_transition(OverlayState.DRAFT, OverlayState.TARGET)
    apply_overlay_transition(OverlayState.TARGET, OverlayState.ACCEPTED_PAGED)
    apply_overlay_transition(OverlayState.TARGET, OverlayState.RESERVED)
    apply_overlay_transition(OverlayState.DRAFT, OverlayState.RESERVED)
    with pytest.raises(SwapAttentionTransactionError, match="transition"):
        apply_overlay_transition(OverlayState.ACCEPTED_PAGED, OverlayState.DRAFT)
    with pytest.raises(SwapAttentionTransactionError, match="transition"):
        apply_overlay_transition(OverlayState.RESERVED, OverlayState.ACCEPTED_PAGED)


def test_journal_span_and_discard_evidence_fields():
    span = JournalSpan(3, 2, 7, "model.layers.4.self_attn.attn", 5, 100, 3, 0)
    assert span.rows == 3
    ev = BudgetDiscardEvidence("req_a", 3, 2, 7, 4)
    assert ev.discarded_draft_count == 4


def test_target_plan_all_accepted_with_bonus():
    plan = _plan(
        [5],
        [0],
        [100, 101, 102, 103, 104],
        [11, 12, 13, 14, 15],
        [
            TargetRowKind.MANDATORY,
            TargetRowKind.ACCEPTED_DRAFT,
            TargetRowKind.ACCEPTED_DRAFT,
            TargetRowKind.ACCEPTED_DRAFT,
            TargetRowKind.ACCEPTED_DRAFT,
        ],
    )
    plan.bonus_positions = np.asarray([105], dtype=np.int64)
    plan.validate()
    assert plan.accepted_target_input_counts[0] == 5


def test_target_plan_first_draft_rejected():
    plan = _plan(
        [5],
        [4],
        [100, 101, 102, 103, 104],
        [11, 12, 13, 14, 15],
        [
            TargetRowKind.MANDATORY,
            TargetRowKind.REJECTED_DRAFT,
            TargetRowKind.REJECTED_DRAFT,
            TargetRowKind.REJECTED_DRAFT,
            TargetRowKind.REJECTED_DRAFT,
        ],
    )
    plan.validate()
    assert plan.accepted_target_input_counts[0] == 1


def test_target_plan_partial_prefix_acceptance():
    plan = _plan(
        [5],
        [2],
        [100, 101, 102, 103, 104],
        [11, 12, 13, 14, 15],
        [
            TargetRowKind.MANDATORY,
            TargetRowKind.ACCEPTED_DRAFT,
            TargetRowKind.ACCEPTED_DRAFT,
            TargetRowKind.REJECTED_DRAFT,
            TargetRowKind.REJECTED_DRAFT,
        ],
    )
    plan.validate()
    assert plan.accepted_target_input_counts[0] == 3


def test_target_plan_rejects_bad_rejection_count():
    plan = _plan(
        [5],
        [5],
        [100, 101, 102, 103, 104],
        [11, 12, 13, 14, 15],
        [TargetRowKind.MANDATORY] * 5,
    )
    with pytest.raises(SwapAttentionTransactionError, match="num_rejected"):
        plan.validate()


def test_target_plan_rejects_wrong_kind_order():
    plan = _plan(
        [3],
        [2],
        [100, 101, 102],
        [11, 12, 13],
        [
            TargetRowKind.MANDATORY,
            TargetRowKind.ACCEPTED_DRAFT,
            TargetRowKind.REJECTED_DRAFT,
        ],
    )
    with pytest.raises(SwapAttentionTransactionError, match="kind"):
        plan.validate()


def test_target_plan_rejects_wrong_num_rejected_shape():
    plan = _plan(
        [3],
        [0, 1],
        [100, 101, 102],
        [11, 12, 13],
        [
            TargetRowKind.MANDATORY,
            TargetRowKind.ACCEPTED_DRAFT,
            TargetRowKind.ACCEPTED_DRAFT,
        ],
    )
    with pytest.raises(SwapAttentionTransactionError, match="num_rejected"):
        plan.validate()


def test_tier_commit_plan_validation():
    moves = [
        TierMove(200, 200, TierMoveSource.ARENA_ROW, 5, TierDisposition.L2, 5, False),
        TierMove(201, 201, TierMoveSource.PAGED_SLOT, 9, TierDisposition.L2, 0, True),
        TierMove(
            202, 202, TierMoveSource.L1_RING, 3, TierDisposition.EVICTED, -1, False
        ),
    ]
    plan = TierCommitPlan(
        round=ROUND,
        req_id="req_a",
        layer_name="model.layers.4.self_attn.attn",
        generation=5,
        next_generation=6,
        moves=moves,
        evicted_sequences=[202],
        new_l1_start=1,
        new_l1_fill=4,
        new_l2_fill=2,
        new_l3_fill=0,
        l1_ring_writes=[(0, 200), (1, 201)],
        l2_scan=[5, 0],
        l3_scan=[],
        l2_replica_rows=[0, 5],
    )
    plan.validate()
    plan.validate_unique_dispositions(l1_budget=4, l2_budget=2, l3_budget=2)
    with pytest.raises(SwapAttentionTransactionError, match="fill"):
        TierCommitPlan(
            round=ROUND,
            req_id="req_a",
            layer_name="model.layers.4.self_attn.attn",
            generation=5,
            next_generation=6,
            moves=moves,
            evicted_sequences=[202],
            new_l1_start=1,
            new_l1_fill=4,
            new_l2_fill=3,
            new_l3_fill=0,
            l1_ring_writes=[(0, 200), (1, 201)],
            l2_scan=[5, 0],
            l3_scan=[],
            l2_replica_rows=[0, 5],
        ).validate()
