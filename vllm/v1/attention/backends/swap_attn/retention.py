# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical retention metadata types for the async SwapAttention design.

The B1 deterministic retention core is metadata-only: these types describe
tier membership by absolute position, never by physical K/V. Physical score
access is supplied by the ``ReplayScoreSelector`` callback (Subproject B2);
this module never touches paged KV, arena storage, or the vLLM scheduler.
"""

import enum
from dataclasses import dataclass
from typing import Protocol, Sequence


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


@dataclass(frozen=True, order=True)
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
