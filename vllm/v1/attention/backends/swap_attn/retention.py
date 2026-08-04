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
