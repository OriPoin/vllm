# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical SwapAttention transaction metadata (async design Sections 17-19).

One round is identified by ``SpecRound(request_slot, request_generation,
round_id)``; every journal span, overlay, target plan, and tier plan carries
the round and partition-generation identities needed to reject stale work.
This module is device-neutral and allocation-free: it only validates
metadata. Physical commit and the model-runner commit barrier live in
``runtime.py``.
"""

import enum
from dataclasses import dataclass

import numpy as np

from vllm.v1.attention.backends.swap_attn.retention import TierDisposition


class SwapAttentionTransactionError(RuntimeError):
    """A transactional invariant violation; always fail closed."""


class RoundPhase(enum.Enum):
    FROZEN = "FROZEN"
    PLANNED = "PLANNED"
    POSTPROCESSED = "POSTPROCESSED"
    COMMITTED = "COMMITTED"
    ABORTED = "ABORTED"


class OverlayState(enum.Enum):
    RESERVED = "RESERVED"
    DRAFT = "DRAFT"
    TARGET = "TARGET"
    ACCEPTED_PAGED = "ACCEPTED_PAGED"


@dataclass(frozen=True)
class SpecRound:
    """Immutable identity of one speculative round (parent Section 11.1)."""

    request_slot: int
    request_generation: int
    round_id: int

    def validate(self) -> None:
        if self.request_slot < 0:
            raise SwapAttentionTransactionError(
                f"request_slot must be >= 0, got {self.request_slot}"
            )
        if self.request_generation < 0:
            raise SwapAttentionTransactionError(
                f"request_generation must be >= 0, got {self.request_generation}"
            )
        if self.round_id < 0:
            raise SwapAttentionTransactionError(
                f"round_id must be >= 0, got {self.round_id}"
            )


@dataclass(frozen=True)
class SlotOverlay:
    """Owner overlay of one provisional paged slot (parent Section 10.4)."""

    request_slot: int
    request_generation: int
    round_id: int
    cache_group: int
    layer_name: str
    absolute_position: int
    physical_slot: int
    state: OverlayState


@dataclass(frozen=True)
class JournalSpan:
    """One recorded target query journal region for a (round, layer)."""

    request_slot: int
    request_generation: int
    round_id: int
    layer_name: str
    partition_generation: int
    position_start: int
    rows: int
    storage_index: int


@dataclass(frozen=True)
class BudgetDiscardEvidence:
    """Explicit atomic budget discard of a ragged proposal (Section 10.3)."""

    req_id: str
    request_slot: int
    request_generation: int
    round_id: int
    discarded_draft_count: int


class TargetRowKind(enum.IntEnum):
    MANDATORY = 0
    ACCEPTED_DRAFT = 1
    REJECTED_DRAFT = 2
    PADDING = 3
    BONUS = 4


@dataclass
class TargetCommitPlan:
    """Accepted target-input prefix derived from real V2 metadata.

    One B2 round owns exactly one request, so ``req_ids`` and ``request_slots``
    each contain one entry. ``query_lens``, ``num_rejected``, and
    ``accepted_target_input_counts`` are one-element int32 arrays;
    ``row_kinds``, ``absolute_positions``, and ``physical_slots`` contain that
    request's real target rows only. ``bonus_positions`` holds its unmaterialized
    sampled bonus output position, or -1 (parent Section 11.4).
    """

    round: SpecRound
    req_ids: list[str]
    request_slots: list[int]
    query_lens: np.ndarray
    num_rejected: np.ndarray
    accepted_target_input_counts: np.ndarray
    row_kinds: np.ndarray
    absolute_positions: np.ndarray
    physical_slots: np.ndarray
    bonus_positions: np.ndarray
    validated: bool = False

    def validate(self) -> None:
        self.round.validate()
        num_reqs = len(self.req_ids)
        if num_reqs != 1 or len(self.request_slots) != 1:
            raise SwapAttentionTransactionError(
                "TargetCommitPlan must own exactly one request"
            )
        if self.request_slots[0] != self.round.request_slot:
            raise SwapAttentionTransactionError("target request slot mismatch")
        if self.query_lens.shape != (num_reqs,):
            raise SwapAttentionTransactionError("query_lens shape mismatch")
        if self.num_rejected.shape != (num_reqs,):
            raise SwapAttentionTransactionError(
                "num_rejected must be shaped [num_reqs]"
            )
        if self.num_rejected.dtype != np.int32:
            raise SwapAttentionTransactionError("num_rejected must be int32")
        if self.accepted_target_input_counts.shape != (num_reqs,):
            raise SwapAttentionTransactionError(
                "accepted_target_input_counts shape mismatch"
            )
        total_rows = int(self.query_lens.sum())
        if self.row_kinds.shape != (total_rows,):
            raise SwapAttentionTransactionError("row_kinds packed shape mismatch")
        if self.absolute_positions.shape != (total_rows,):
            raise SwapAttentionTransactionError(
                "absolute_positions packed shape mismatch"
            )
        if self.physical_slots.shape != (total_rows,):
            raise SwapAttentionTransactionError("physical_slots packed shape mismatch")
        if self.bonus_positions.shape != (num_reqs,):
            raise SwapAttentionTransactionError(
                "bonus_positions must be shaped [num_reqs]"
            )
        offset = 0
        for i in range(num_reqs):
            query_len = int(self.query_lens[i])
            rejected = int(self.num_rejected[i])
            if rejected < 0 or rejected >= query_len:
                raise SwapAttentionTransactionError(
                    f"req {self.req_ids[i]}: num_rejected={rejected} "
                    f"outside [0, {query_len})"
                )
            accepted = query_len - rejected
            if self.accepted_target_input_counts[i] != accepted:
                raise SwapAttentionTransactionError(
                    f"req {self.req_ids[i]}: accepted count {accepted} mismatch"
                )
            kinds = self.row_kinds[offset : offset + query_len]
            expected = (
                [TargetRowKind.MANDATORY.value]
                + [TargetRowKind.ACCEPTED_DRAFT.value] * (accepted - 1)
                + [TargetRowKind.REJECTED_DRAFT.value] * rejected
            )
            if list(kinds) != expected:
                raise SwapAttentionTransactionError(
                    f"req {self.req_ids[i]}: row kind order mismatch"
                )
            offset += query_len
        self.validated = True


class TierMoveSource(enum.Enum):
    PAGED_SLOT = "PAGED_SLOT"
    ARENA_ROW = "ARENA_ROW"
    L1_RING = "L1_RING"


@dataclass(frozen=True, slots=True)
class TierMove:
    """One final disposition decision for one accepted sequence."""

    sequence: int
    absolute_position: int
    source: TierMoveSource
    source_physical: int
    destination: TierDisposition
    destination_row: int
    copy_required: bool


@dataclass
class TierCommitPlan:
    """Validated, index-only commit plan for one (round, request, layer).

    ``moves`` carry every disposition (L2/L3/EVICTED) for newly accepted and
    already retained sequences; ``l2_scan``/``l3_scan`` are the physical arena
    rows in ascending absolute-position order within each tier; ``l2_replica_rows``
    lists arena rows that must be republished to the dense GPU L2 execution
    replica (CPU backends only).
    """

    round: SpecRound
    req_id: str
    layer_name: str
    generation: int
    next_generation: int
    moves: list[TierMove]
    evicted_sequences: list[int]
    new_l1_start: int
    new_l1_fill: int
    new_l2_fill: int
    new_l3_fill: int
    l1_ring_writes: list[tuple[int, int]]
    l2_scan: list[int]
    l3_scan: list[int]
    l2_replica_rows: list[int]
    validated: bool = False

    def validate(self) -> None:
        self.round.validate()
        if self.next_generation != self.generation + 1:
            raise SwapAttentionTransactionError("generation must advance by one")
        if self.new_l1_fill < 0 or self.new_l2_fill < 0 or self.new_l3_fill < 0:
            raise SwapAttentionTransactionError("negative fill")
        if len(self.l2_scan) != self.new_l2_fill:
            raise SwapAttentionTransactionError("l2_scan fill mismatch")
        if len(self.l3_scan) != self.new_l3_fill:
            raise SwapAttentionTransactionError("l3_scan fill mismatch")
        if len(set(self.l2_scan)) != len(self.l2_scan):
            raise SwapAttentionTransactionError("duplicate arena row in l2_scan")
        if len(set(self.l3_scan)) != len(self.l3_scan):
            raise SwapAttentionTransactionError("duplicate arena row in l3_scan")
        if set(self.l2_scan) & set(self.l3_scan):
            raise SwapAttentionTransactionError("arena row in both l2_scan and l3_scan")
        self.validated = True

    def validate_unique_dispositions(
        self, l1_budget: int, l2_budget: int, l3_budget: int
    ) -> None:
        if self.new_l1_fill > l1_budget:
            raise SwapAttentionTransactionError("L1 fill exceeds budget")
        if self.new_l2_fill > l2_budget:
            raise SwapAttentionTransactionError("L2 fill exceeds budget")
        if self.new_l3_fill > l3_budget:
            raise SwapAttentionTransactionError("L3 fill exceeds budget")
        destinations: dict[int, TierDisposition] = {}
        for move in self.moves:
            previous = destinations.get(move.sequence)
            if previous is not None:
                raise SwapAttentionTransactionError(
                    f"duplicate disposition for sequence {move.sequence}"
                )
            destinations[move.sequence] = move.destination
        for sequence in self.evicted_sequences:
            if destinations.get(sequence) is not TierDisposition.EVICTED:
                raise SwapAttentionTransactionError(
                    f"evicted sequence {sequence} lacks EVICTED move"
                )


def apply_overlay_transition(current: OverlayState, next_state: OverlayState) -> None:
    allowed = {
        (OverlayState.RESERVED, OverlayState.DRAFT),
        (OverlayState.RESERVED, OverlayState.TARGET),
        (OverlayState.DRAFT, OverlayState.TARGET),
        (OverlayState.TARGET, OverlayState.ACCEPTED_PAGED),
        (OverlayState.TARGET, OverlayState.RESERVED),
        (OverlayState.DRAFT, OverlayState.RESERVED),
    }
    if (current, next_state) not in allowed:
        raise SwapAttentionTransactionError(
            f"invalid overlay transition {current.value} -> {next_state.value}"
        )
