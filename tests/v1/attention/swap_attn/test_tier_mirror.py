# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the host-side tier-index mirror (tolist/item elimination).

The mirror shadows the planner inputs (fills/starts/scans/seq/pos) so
``_plan_from_replay`` never host-syncs. Every update derives from the
same plan fields the tensor writes use, so mirror and tensors agree
exactly; ``SWAPATT_MIRROR_CHECK=1`` cross-checks them in the planner.
"""

from vllm.v1.attention.backends.swap_attn.retention import TierDisposition
from vllm.v1.attention.backends.swap_attn.runtime import _SlotTierMirror
from vllm.v1.attention.backends.swap_attn.transaction import (
    TierCommitPlan,
    TierMove,
    TierMoveSource,
)


def _make_mirror() -> _SlotTierMirror:
    return _SlotTierMirror(
        l1_seq=[0] * 4,
        cold_seq=[0] * 6,
        cold_pos=[0] * 6,
        cold_valid=[False] * 6,
        l2_scan=[0] * 4,
        l3_scan=[0] * 2,
    )


def _make_plan() -> TierCommitPlan:
    moves = [
        TierMove(100, 100, TierMoveSource.PAGED_SLOT, 7, TierDisposition.L2, 0, True),
        TierMove(50, 50, TierMoveSource.ARENA_ROW, 3, TierDisposition.L2, 3, False),
        TierMove(90, 90, TierMoveSource.L1_RING, 1, TierDisposition.L3, 4, True),
        TierMove(10, 10, TierMoveSource.ARENA_ROW, 5, TierDisposition.EVICTED, -1, False),
    ]
    return TierCommitPlan(
        round=None,  # type: ignore[arg-type]
        req_id="r0",
        layer_name="layer_0",
        generation=1,
        next_generation=2,
        moves=moves,
        evicted_sequences=[10],
        new_l1_start=1,
        new_l1_fill=3,
        new_l2_fill=2,
        new_l3_fill=1,
        l1_ring_writes=[(1, 100), (2, 101), (3, 102)],
        l2_scan=[0, 3],
        l3_scan=[4],
        l2_replica_rows=[0],
    )


def test_mirror_init_zeros():
    m = _make_mirror()
    assert (m.l1_start, m.l1_fill, m.l2_fill, m.l3_fill) == (0, 0, 0, 0)
    assert m.l1_seq == [0, 0, 0, 0]
    assert m.cold_seq == [0] * 6
    assert m.cold_pos == [0] * 6
    assert m.l2_scan == [0] * 4
    assert m.l3_scan == [0] * 2

def test_mirror_apply_plan_matches_tensor_semantics():
    m = _make_mirror()
    plan = _make_plan()
    m.apply_plan(plan, clear_rows=[1, 2, 5])
    # non-evicted moves land seq/pos
    assert (m.cold_seq[0], m.cold_pos[0]) == (100, 100)
    assert (m.cold_seq[3], m.cold_pos[3]) == (50, 50)
    assert (m.cold_seq[4], m.cold_pos[4]) == (90, 90)
    # evicted + cleared rows are zero
    assert (m.cold_seq[5], m.cold_pos[5]) == (0, 0)
    assert (m.cold_seq[1], m.cold_pos[1]) == (0, 0)
    assert (m.cold_seq[2], m.cold_pos[2]) == (0, 0)
    # ring writes + tail-zero (fill=3 zeroes slot 3, same as tensor path)
    assert m.l1_seq == [0, 100, 101, 0]
    assert (m.l1_start, m.l1_fill, m.l2_fill, m.l3_fill) == (1, 3, 2, 1)
    assert m.l2_scan == [0, 3, 0, 0]
    assert m.l3_scan == [4, 0]


def test_mirror_reset_restores_zeros():
    m = _make_mirror()
    m.apply_plan(_make_plan(), clear_rows=[1, 2, 5])
    m.reset()
    assert (m.l1_start, m.l1_fill, m.l2_fill, m.l3_fill) == (0, 0, 0, 0)
    assert m.l1_seq == [0, 0, 0, 0]
    assert m.cold_seq == [0] * 6
    assert m.l2_scan == [0] * 4
    assert m.cold_valid == [False] * 6


def test_mirror_tracks_valid_flags():
    m = _make_mirror()
    assert m.cold_valid == [False] * 6
    m.apply_plan(_make_plan(), clear_rows=[1, 2, 5])
    assert m.cold_valid == [True, False, False, True, True, False]
    m.reset()
    assert m.cold_valid == [False] * 6
