# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical retention metadata types for the async SwapAttention design.

The B1 deterministic retention core is metadata-only: these types describe
tier membership by absolute position, never by physical K/V. Physical score
access is supplied by the ``ReplayScoreSelector`` callback (Subproject B2);
this module never touches paged KV, arena storage, or the vLLM scheduler.
"""

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class TierDisposition(enum.Enum):
    """Explicit final disposition of one accepted sequence."""

    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    EVICTED = "EVICTED"


class CandidateSource(enum.Enum):
    """Where a candidate row lives before a retention selection step."""

    COLD = "COLD"
    L1 = "L1"
    TARGET = "TARGET"


@dataclass(frozen=True)
class CandidateRef:
    """Metadata reference to one candidate key row.

    ``physical_index`` is an arena row or scheduler-owned slot used by the
    B2 score provider; it stays ``-1`` until then.
    """

    source: CandidateSource
    abs_position: int
    physical_index: int = -1


@dataclass(frozen=True, order=True)
class IndexedKeySpan:
    """Half-open window ``[start, start + length)`` into a dense key arena."""

    start: int
    length: int


@dataclass(frozen=True)
class AcceptedInputRef:
    """One accepted target-input query in the round's accepted prefix."""

    index: int
    abs_position: int


@dataclass(frozen=True)
class RetentionPartition:
    """Immutable L1/L2/L3/EVICTED membership of one active layer."""

    l1_positions: tuple[int, ...]
    l2_positions: tuple[int, ...]
    l3_positions: tuple[int, ...]
    evicted_positions: frozenset[int]
    generation: int = 0


@dataclass(frozen=True)
class StableSelection:
    """Output of one stable retention selection step.

    All position tuples are ascending absolute-position order.
    """

    l2_positions: tuple[int, ...]
    l3_positions: tuple[int, ...]
    evicted_positions: tuple[int, ...]
    trigger: bool


def select_retention(
    candidates: Sequence[CandidateRef],
    scores: Sequence[float],
    sink_positions: frozenset[int],
    l2_budget: int,
    l3_budget: int,
    current_l3_positions: frozenset[int],
) -> StableSelection:
    """Reference stable L2/L3/EVICTED selection (design Section 8.2).

    Rank candidates by ``(score descending, absolute_position ascending)``;
    keep sink rows in L2 first in ascending position order; fill the
    remaining L2 budget from the rank order, then L3 up to ``l3_budget``;
    assign overflow an explicit ``EVICTED`` disposition. The promotion
    trigger is true iff at least one selected L2 row is a current L3 row.

    This is the pure-Python oracle that the native CPU/CUDA selection
    producers must match exactly, and the selection engine of
    :func:`replay_accepted_queries`.
    """
    if len(candidates) != len(scores):
        raise ValueError("candidate/score count mismatch")
    if len(sink_positions) > l2_budget:
        raise ValueError("sink count exceeds l2 budget")
    if any(not math.isfinite(float(s)) for s in scores):
        raise ValueError("non-finite retention score")
    positions = [c.abs_position for c in candidates]
    if len(set(positions)) != len(positions):
        raise ValueError("duplicate candidate positions")
    if any(p < 0 for p in positions):
        raise ValueError("negative candidate position")
    if not sink_positions <= set(positions):
        raise ValueError("sink row not among candidates")

    sinks = sorted(sink_positions)
    ranked = sorted(
        range(len(candidates)),
        key=lambda i: (-scores[i], positions[i]),
    )
    placed = set(sinks)
    l2: list[int] = list(sinks)
    l3: list[int] = []
    evicted: list[int] = []
    for i in ranked:
        p = positions[i]
        if p in placed:
            continue
        placed.add(p)
        if len(l2) < l2_budget:
            l2.append(p)
        elif len(l3) < l3_budget:
            l3.append(p)
        else:
            evicted.append(p)
    trigger = any(p in current_l3_positions for p in l2)
    return StableSelection(
        l2_positions=tuple(sorted(l2)),
        l3_positions=tuple(sorted(l3)),
        evicted_positions=tuple(sorted(evicted)),
        trigger=trigger,
    )


class ReplayScoreSelector(Protocol):
    """K/V-free score provider for accepted-query replay.

    Implementations (B2) resolve physical key access from ``CandidateRef``
    metadata; the replay core never touches K/V.
    """

    def score(
        self,
        query: AcceptedInputRef,
        candidates: Sequence[CandidateRef],
    ) -> Sequence[float]:
        """Return one FP32 score per candidate, aligned with ``candidates``."""
        raise NotImplementedError


@dataclass(frozen=True)
class RetentionReplayResult:
    """Outcome of one ordered accepted-query replay per active layer."""

    final: RetentionPartition
    steps: tuple[StableSelection, ...]
    confirmed_promotions: int
    demotions: int
    evictions: int


def replay_accepted_queries(
    partition: RetentionPartition,
    accepted_inputs: Sequence[AcceptedInputRef],
    selector: ReplayScoreSelector,
    l1_budget: int,
    l2_budget: int,
    l3_budget: int,
    sink_positions: frozenset[int],
) -> RetentionReplayResult:
    """Ordered accepted-query replay (design Section 15).

    Runs one stable selection per accepted target input in ascending
    absolute-position order, appending each input to L1, displacing the
    oldest L1 row into the cold candidate set when L1 is full, and
    removing permanently evicted rows from all later steps. Purely
    metadata and K/V-free: every score arrives through ``selector``, and
    ``CandidateRef`` sources are ``COLD``, ``L1``, or ``TARGET``.
    """
    if l1_budget < 1 or l2_budget < 1 or l3_budget < 1:
        raise ValueError("budgets must be >= 1")
    if len(sink_positions) > l2_budget:
        raise ValueError("sink count exceeds l2 budget")
    for a, b in zip(accepted_inputs, accepted_inputs[1:]):
        if b.abs_position <= a.abs_position:
            raise ValueError(
                "accepted inputs must be in strictly ascending absolute-position order"
            )
    for i, a in enumerate(accepted_inputs):
        if a.index != i:
            raise ValueError(f"accepted input index out of order at {i}")
    cold = frozenset(partition.l2_positions) | frozenset(partition.l3_positions)
    if not sink_positions <= cold:
        raise ValueError("sink row is not a current cold row")

    l1 = list(partition.l1_positions)
    l2 = set(partition.l2_positions)
    l3 = set(partition.l3_positions)
    evicted = set(partition.evicted_positions)
    round_positions: set[int] = set()
    steps: list[StableSelection] = []
    confirmed_promotions = 0
    demotions = 0
    evictions = 0
    prev_l2 = frozenset(l2)
    prev_l3 = frozenset(l3)

    for a in accepted_inputs:
        round_positions.add(a.abs_position)
        l1.append(a.abs_position)
        displaced: CandidateRef | None = None
        while len(l1) > l1_budget:
            old = l1.pop(0)
            source = (
                CandidateSource.TARGET if old in round_positions else CandidateSource.L1
            )
            displaced = CandidateRef(source, old)
        candidates = [CandidateRef(CandidateSource.COLD, p) for p in sorted(l2 | l3)]
        if displaced is not None:
            if displaced.abs_position in l2 or displaced.abs_position in l3:
                raise RuntimeError("displaced row already retained")
            candidates.append(displaced)
        scores = list(selector.score(a, candidates))
        if len(scores) != len(candidates):
            raise ValueError("selector returned wrong score count")
        if any(not math.isfinite(float(s)) for s in scores):
            raise ValueError("non-finite replay score")
        sel = select_retention(
            candidates,
            scores,
            sink_positions,
            l2_budget,
            l3_budget,
            prev_l3,
        )
        promoted = frozenset(sel.l2_positions) & prev_l3
        demoted = frozenset(sel.l3_positions) & prev_l2
        retained = frozenset(sel.l2_positions) | frozenset(sel.l3_positions)
        evicted_step = {c.abs_position for c in candidates} - retained
        confirmed_promotions += len(promoted)
        demotions += len(demoted)
        evictions += len(evicted_step)
        evicted |= evicted_step
        l2 = set(sel.l2_positions)
        l3 = set(sel.l3_positions)
        prev_l2 = frozenset(l2)
        prev_l3 = frozenset(l3)
        steps.append(sel)

    final = RetentionPartition(
        l1_positions=tuple(l1),
        l2_positions=tuple(sorted(l2)),
        l3_positions=tuple(sorted(l3)),
        evicted_positions=frozenset(evicted),
        generation=partition.generation + 1,
    )
    return RetentionReplayResult(
        final=final,
        steps=tuple(steps),
        confirmed_promotions=confirmed_promotions,
        demotions=demotions,
        evictions=evictions,
    )
