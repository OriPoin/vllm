# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the reference stable retention selection and ordered replay.

The pure-Python selection is the oracle that the native CPU/CUDA selection
producers must match bit-for-bit, and the K/V-free replay consumes it. All
selection outputs are ascending absolute-position order; the trigger is
true iff a current L3 row enters the selected L2 (design Section 8.2).
"""

import pytest

from vllm.v1.attention.backends.swap_attn.retention import (
    CandidateRef,
    CandidateSource,
    select_retention,
)


def _cold(*positions):
    return [CandidateRef(CandidateSource.COLD, p) for p in positions]


def test_selection_fills_budgets_and_evicts_overflow():
    sel = select_retention(
        _cold(10, 20, 30, 40, 50),
        [0.5, 0.4, 0.3, 0.2, 0.1],
        frozenset(),
        2,
        2,
        frozenset(),
    )
    assert sel.l2_positions == (10, 20)
    assert sel.l3_positions == (30, 40)
    assert sel.evicted_positions == (50,)
    assert not sel.trigger


def test_selection_keeps_sinks_in_l2_despite_low_scores():
    sel = select_retention(
        _cold(10, 20, 30),
        [9.9, 0.0, 0.1],
        frozenset({20}),
        2,
        1,
        frozenset(),
    )
    assert sel.l2_positions == (10, 20)
    assert sel.l3_positions == (30,)
    assert not sel.evicted_positions


def test_selection_sinks_ordered_ascending_among_l2():
    sel = select_retention(
        _cold(10, 20, 30, 40),
        [0.9, 0.8, 0.7, 0.6],
        frozenset({30, 10}),
        2,
        2,
        frozenset(),
    )
    assert sel.l2_positions == (10, 30)
    assert sel.l3_positions == (20, 40)


def test_selection_exact_ties_resolved_by_absolute_position():
    sel = select_retention(
        _cold(13, 10, 12, 11),
        [1.0, 1.0, 1.0, 1.0],
        frozenset(),
        2,
        2,
        frozenset(),
    )
    assert sel.l2_positions == (10, 11)
    assert sel.l3_positions == (12, 13)
    assert not sel.evicted_positions


def test_selection_trigger_iff_current_l3_row_enters_l2():
    candidates = _cold(10, 20, 30)
    sel = select_retention(
        candidates, [0.1, 0.2, 9.9], frozenset(), 2, 1, frozenset({30})
    )
    assert sel.trigger
    assert sel.l2_positions == (20, 30)


def test_selection_no_trigger_when_l3_row_stays_in_l3():
    candidates = _cold(10, 20, 30)
    sel = select_retention(
        candidates, [9.9, 0.2, 0.1], frozenset(), 2, 1, frozenset({30})
    )
    assert not sel.trigger
    assert sel.l2_positions == (10, 20)
    assert sel.l3_positions == (30,)


def test_selection_no_trigger_for_l2_internal_reorder():
    # Same memberships as the current partition; only the ranking order of
    # the L2 rows changes. Equivalent set changes caused only by ordering
    # must never trigger (design Section 8.2).
    sel = select_retention(
        _cold(10, 20, 30), [0.4, 0.9, 0.1], frozenset(), 2, 1, frozenset({30})
    )
    assert not sel.trigger
    assert sel.l2_positions == (10, 20)
    assert sel.l3_positions == (30,)


def test_selection_output_independent_of_candidate_order():
    candidates = _cold(10, 20, 30, 40)
    scores = [0.1, 0.4, 0.3, 0.2]
    a = select_retention(candidates, scores, frozenset(), 2, 2, frozenset())
    shuffled = select_retention(
        list(reversed(candidates)),
        list(reversed(scores)),
        frozenset(),
        2,
        2,
        frozenset(),
    )
    assert a == shuffled


def test_selection_empty_candidates():
    sel = select_retention([], [], frozenset(), 2, 2, frozenset())
    assert sel.l2_positions == ()
    assert sel.l3_positions == ()
    assert sel.evicted_positions == ()
    assert not sel.trigger


def test_selection_validation_errors():
    with pytest.raises(ValueError, match="count mismatch"):
        select_retention(_cold(10, 20), [1.0], frozenset(), 2, 2, frozenset())
    with pytest.raises(ValueError, match="sink count exceeds"):
        select_retention(
            _cold(10, 20), [1.0, 2.0], frozenset({10, 20}), 1, 2, frozenset()
        )
    with pytest.raises(ValueError, match="non-finite"):
        select_retention(
            _cold(10, 20), [1.0, float("nan")], frozenset(), 2, 2, frozenset()
        )
    with pytest.raises(ValueError, match="duplicate candidate positions"):
        select_retention(_cold(10, 10), [1.0, 2.0], frozenset(), 2, 2, frozenset())
    with pytest.raises(ValueError, match="sink row not among candidates"):
        select_retention(_cold(10, 20), [1.0, 2.0], frozenset({30}), 2, 2, frozenset())
