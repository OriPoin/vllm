# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the reference stable retention selection and ordered replay.

The pure-Python selection is the oracle that the native CPU/CUDA selection
producers must match bit-for-bit, and the K/V-free replay consumes it. All
selection outputs are ascending absolute-position order; the trigger is
true iff a current L3 row enters the selected L2 (design Section 8.2).
"""

from pathlib import Path

import pytest

import vllm.v1.attention.backends.swap_attn as swap_attn_pkg
from vllm.v1.attention.backends.swap_attn.retention import (
    AcceptedInputRef,
    CandidateRef,
    CandidateSource,
    RetentionPartition,
    RetentionReplayResult,
    StableSelection,
    replay_accepted_queries,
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


_EMPTY = RetentionPartition((), (), (), frozenset())


class _FakeSelector:
    """Deterministic K/V-free score provider for tests."""

    def __init__(
        self,
        seed=0,
        sink_positions=frozenset(),
        l2_budget=2,
        l3_budget=2,
    ):
        self._g = __import__("torch").Generator().manual_seed(seed)
        self.calls = 0
        self._sink_positions = sink_positions
        self._l2_budget = l2_budget
        self._l3_budget = l3_budget

    def score(self, query, candidates, current_l3_positions):
        self.calls += 1
        torch = __import__("torch")
        scores = [
            float(torch.randn(1, generator=self._g).item()) for _ in candidates
        ]
        return select_retention(
            candidates,
            scores,
            self._sink_positions,
            self._l2_budget,
            self._l3_budget,
            current_l3_positions,
        )


class _ScriptedSelector:
    """Scores candidates by a fixed per-position table."""

    def __init__(
        self,
        table,
        sink_positions=frozenset(),
        l2_budget=2,
        l3_budget=2,
    ):
        self._table = table
        self._sink_positions = sink_positions
        self._l2_budget = l2_budget
        self._l3_budget = l3_budget

    def score(self, query, candidates, current_l3_positions):
        scores = [self._table[c.abs_position] for c in candidates]
        return select_retention(
            candidates,
            scores,
            self._sink_positions,
            self._l2_budget,
            self._l3_budget,
            current_l3_positions,
        )


class _RecordingSelector(_FakeSelector):
    def __init__(self, seed=0):
        super().__init__(seed)
        self.candidate_positions: list[tuple[int, ...]] = []

    def score(self, query, candidates, current_l3_positions):
        self.candidate_positions.append(tuple(c.abs_position for c in candidates))
        return super().score(query, candidates, current_l3_positions)


def _accepted(*positions):
    return [AcceptedInputRef(i, p) for i, p in enumerate(positions)]


def test_replay_appends_l1_and_displaces_oldest():
    selector = _RecordingSelector(seed=1)
    result = replay_accepted_queries(
        _EMPTY,
        _accepted(0, 1, 2),
        selector,
        l1_budget=2,
        l2_budget=2,
        l3_budget=2,
        sink_positions=frozenset(),
    )
    assert result.final.l1_positions == (1, 2)
    # position 0 was displaced and entered the cold candidate set
    cold = set(result.final.l2_positions) | set(result.final.l3_positions)
    assert 0 in cold
    assert len(result.steps) == 3


def test_replay_displaced_source_is_l1_then_target():
    captured: list[list[CandidateSource]] = []

    class _SourceSelector:
        def score(self, query, candidates, current_l3_positions):
            captured.append([c.source for c in candidates])
            return select_retention(
                candidates,
                [0.0 for _ in candidates],
                frozenset(),
                2,
                2,
                current_l3_positions,
            )

    # L1 rows carried over from a previous round become L1-sourced
    # candidates when they are displaced; rows accepted in this round
    # become TARGET-sourced (design Section 15, CandidateRef sources).
    partition = RetentionPartition((8,), (), (), frozenset())
    replay_accepted_queries(
        partition,
        _accepted(9, 10),
        _SourceSelector(),
        l1_budget=1,
        l2_budget=2,
        l3_budget=2,
        sink_positions=frozenset(),
    )
    # step 1 (accepted 9): L1 [8, 9] -> displace 8 (old L1 row)
    assert CandidateSource.L1 in captured[0]
    # step 2 (accepted 10): L1 [9, 10] -> displace 9 (accepted this round)
    assert CandidateSource.TARGET in captured[1]


def test_replay_target_sourced_candidate_when_accepted_row_leaves_l1():
    captured: list[list[CandidateSource]] = []

    class _SourceSelector:
        def score(self, query, candidates, current_l3_positions):
            captured.append([c.source for c in candidates])
            return select_retention(
                candidates,
                [0.0 for _ in candidates],
                frozenset(),
                2,
                2,
                current_l3_positions,
            )

    # l1_budget=1 with empty history: every displaced row was accepted in
    # this round, so every displaced candidate is TARGET-sourced. The first
    # step has no candidates at all.
    replay_accepted_queries(
        _EMPTY,
        _accepted(0, 1, 2, 3),
        _SourceSelector(),
        l1_budget=1,
        l2_budget=2,
        l3_budget=2,
        sink_positions=frozenset(),
    )
    assert captured[0] == []
    for step_sources in captured[1:]:
        assert CandidateSource.TARGET in step_sources


def test_replay_exact_one_owner_coverage_through_budget():
    l1, l2, l3 = 2, 2, 2  # B = 6
    result = replay_accepted_queries(
        _EMPTY,
        _accepted(0, 1, 2, 3, 4, 5),
        _FakeSelector(1),
        l1,
        l2,
        l3,
        frozenset(),
    )
    assert result.evictions == 0
    assert result.final.evicted_positions == frozenset()
    owned = (
        set(result.final.l1_positions)
        | set(result.final.l2_positions)
        | set(result.final.l3_positions)
    )
    assert owned == set(range(6))
    assert (
        len(result.final.l1_positions)
        + len(result.final.l2_positions)
        + len(result.final.l3_positions)
    ) == 6


def test_replay_evicts_exactly_overflow_after_budget():
    l1, l2, l3 = 2, 2, 2
    result = replay_accepted_queries(
        _EMPTY,
        _accepted(0, 1, 2, 3, 4, 5, 6),
        _FakeSelector(2),
        l1,
        l2,
        l3,
        frozenset(),
    )
    assert result.evictions == 1
    assert len(result.final.evicted_positions) == 1
    owned = (
        set(result.final.l1_positions)
        | set(result.final.l2_positions)
        | set(result.final.l3_positions)
        | result.final.evicted_positions
    )
    assert owned == set(range(7))


def test_replay_evicted_rows_are_permanently_absent():
    l1, l2, l3 = 2, 2, 2  # B = 6, history length 9 -> evictions
    selector = _RecordingSelector(seed=5)
    result = replay_accepted_queries(
        _EMPTY,
        _accepted(0, 1, 2, 3, 4, 5, 6, 7, 8),
        selector,
        l1,
        l2,
        l3,
        frozenset(),
    )
    assert result.evictions >= 1
    evicted = result.final.evicted_positions
    assert evicted
    # A row evicted at step k must never appear in a later step's
    # candidate set: permanently absent, never resurrected.
    evicted_so_far: set[int] = set()
    for step, positions in zip(result.steps, selector.candidate_positions):
        assert not (set(positions) & evicted_so_far)
        retained = set(step.l2_positions) | set(step.l3_positions)
        evicted_so_far |= set(positions) - retained
    assert evicted_so_far == evicted


def test_replay_confirms_promotion_from_authoritative_query():
    l1, l2, l3 = 1, 2, 2
    partition = RetentionPartition((), (0, 1), (2, 3), frozenset())
    table = {0: 0.0, 1: 0.1, 2: 0.2, 3: 9.9, 4: 0.3, 5: 0.4, 6: 0.5}
    result = replay_accepted_queries(
        partition,
        _accepted(4, 5, 6),
        _ScriptedSelector(table),
        l1,
        l2,
        l3,
        frozenset(),
    )
    assert any(step.trigger for step in result.steps)
    assert result.confirmed_promotions >= 1
    assert 3 in result.final.l2_positions


def test_replay_preserves_sinks_throughout():
    l1, l2, l3 = 1, 2, 2
    # sink row 0 is a current cold row in L2
    partition = RetentionPartition((), (0, 1), (2, 3), frozenset())
    table = {0: -9.9, 1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4, 5: 0.5}
    result = replay_accepted_queries(
        partition,
        _accepted(4, 5),
        _ScriptedSelector(table, sink_positions=frozenset({0})),
        l1,
        l2,
        l3,
        frozenset({0}),
    )
    for step in result.steps:
        assert 0 in step.l2_positions
    assert 0 in result.final.l2_positions


def test_replay_ignores_rejected_query():
    # Position 1 is rejected by vLLM: only the accepted prefix is replayed,
    # so the rejected query has no canonical effect (design Section 14).
    result = replay_accepted_queries(
        _EMPTY,
        _accepted(0, 2),
        _FakeSelector(3),
        2,
        2,
        2,
        frozenset(),
    )
    owned = (
        set(result.final.l1_positions)
        | set(result.final.l2_positions)
        | set(result.final.l3_positions)
        | result.final.evicted_positions
    )
    assert 1 not in owned
    assert len(result.steps) == 2


def test_replay_runs_policy_for_every_accepted_query():
    selector = _FakeSelector(4)
    result = replay_accepted_queries(
        _EMPTY,
        _accepted(0, 1, 2, 3, 4),
        selector,
        2,
        2,
        2,
        frozenset(),
    )
    assert selector.calls == 5
    assert len(result.steps) == 5


@pytest.mark.parametrize("accepted_count", [1, 2, 4, 8])
def test_replay_is_draft_limit_independent(accepted_count):
    result = replay_accepted_queries(
        _EMPTY,
        _accepted(*range(accepted_count)),
        _FakeSelector(accepted_count, l2_budget=4, l3_budget=8),
        l1_budget=2,
        l2_budget=4,
        l3_budget=8,
        sink_positions=frozenset(),
    )
    assert len(result.steps) == accepted_count
    assert len(result.final.l1_positions) == min(accepted_count, 2)


def test_replay_deterministic():
    a = replay_accepted_queries(
        _EMPTY,
        _accepted(0, 1, 2, 3),
        _FakeSelector(6),
        2,
        2,
        2,
        frozenset(),
    )
    b = replay_accepted_queries(
        _EMPTY,
        _accepted(0, 1, 2, 3),
        _FakeSelector(6),
        2,
        2,
        2,
        frozenset(),
    )
    assert a == b
    assert isinstance(a, RetentionReplayResult)


def test_replay_validation_errors():
    with pytest.raises(ValueError, match="strictly ascending"):
        replay_accepted_queries(
            _EMPTY,
            _accepted(0, 0),
            _FakeSelector(7),
            2,
            2,
            2,
            frozenset(),
        )
    with pytest.raises(ValueError, match="index out of order"):
        replay_accepted_queries(
            _EMPTY,
            [AcceptedInputRef(1, 5)],
            _FakeSelector(7),
            2,
            2,
            2,
            frozenset(),
        )
    with pytest.raises(ValueError, match="sink count exceeds"):
        replay_accepted_queries(
            _EMPTY,
            _accepted(0),
            _FakeSelector(7),
            2,
            1,
            2,
            frozenset({0, 1}),
        )
    with pytest.raises(ValueError, match="sink row is not a current cold row"):
        replay_accepted_queries(
            _EMPTY,
            _accepted(0),
            _FakeSelector(7),
            2,
            2,
            2,
            frozenset({9}),
        )
    with pytest.raises(ValueError, match="budgets must be >= 1"):
        replay_accepted_queries(
            _EMPTY,
            _accepted(0),
            _FakeSelector(7),
            0,
            2,
            2,
            frozenset(),
        )


def test_replay_consumes_selector_selection_verbatim():
    # Score-count and non-finite validation moved into the selector
    # implementation (runtime CUDA/CPU status checks); the replay core now
    # applies the selector's StableSelection unchanged.
    selections: list[StableSelection] = []

    class _SelectionSelector:
        def score(self, query, candidates, current_l3_positions):
            sel = select_retention(
                candidates,
                [0.5 for _ in candidates],
                frozenset(),
                2,
                2,
                current_l3_positions,
            )
            selections.append(sel)
            return sel

    result = replay_accepted_queries(
        _EMPTY,
        _accepted(0, 1, 2),
        _SelectionSelector(),
        2,
        2,
        2,
        frozenset(),
    )
    assert result.steps == tuple(selections)


def test_retention_core_has_no_draft_limit_constants():
    root = Path(swap_attn_pkg.__file__).parent
    for name in ("retention.py", "retention_scores.py"):
        source = (root / name).read_text()
        assert "num_speculative_tokens" not in source
        assert "MAX_TARGET_ROWS" not in source
