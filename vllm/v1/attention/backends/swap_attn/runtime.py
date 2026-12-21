# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention per-request runtime state management.

Task 5 replaces the cadence runtime with synchronous workspaces: the fixed
CPU partial-attention pool owns all pinned transfer storage, every tier is
allocated and first-touched before the CUDA target workspace, and decode
acquires/releases prebuilt leases instead of staging epochs.
"""

import collections
import hashlib
import json
import os
import struct
import threading
import time
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Any, cast

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.attention.backends.swap_attn.config import (
    SwapAttentionConfig,
    parse_qwen_layer_index,
)
from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
    CpuPartialAttentionPool,
    CpuPartialWork,
    CpuTopology,
)
from vllm.v1.attention.backends.swap_attn.model_contract import Qwen3ModelContract
from vllm.v1.attention.backends.swap_attn.ops import copy_ring_row_to_transfer_scratch
from vllm.v1.attention.backends.swap_attn.partial_attention import (
    _PARTIAL_STATUS_CHECK,
    KvSpan,
    PartialAttentionState,
    TargetAttentionStates,
    TargetAttentionWorkspace,
    allocate_target_attention_workspace,
    empty_partial_state_,
    validate_partial_state_values_cuda,
    warm_rows_attention_kernel,
    warm_target_attention_kernels,
)
from vllm.v1.attention.backends.swap_attn._perf_debug import (
    ENABLED as _PHASE_ON,
)
from vllm.v1.attention.backends.swap_attn._perf_debug import (
    accumulate as _phase,
)
from vllm.v1.attention.backends.swap_attn.replay import ArenaReplayScoreSelector
from vllm.v1.attention.backends.swap_attn.retention import (
    AcceptedInputRef,
    CandidateRef,
    CandidateSource,
    IndexedKeySpan,
    RetentionPartition,
    StableSelection,
    replay_accepted_queries,
    select_retention,
)
from vllm.v1.attention.backends.swap_attn.retention_scores import (
    RetentionSelectionBuffers,
    check_status_once,
    cpu_retention_scores_into,
    cpu_select_retention_fast_into,
    cpu_select_retention_into,
    cuda_paged_retention_scores_into,
    cuda_retention_scores_into,
    read_selection,
    read_selection_trigger,
)
from vllm.v1.attention.backends.swap_attn.transaction import (
    JournalSpan,
    OverlayState,
    RoundPhase,
    SlotOverlay,
    SpecRound,
    SwapAttentionTransactionError,
    TargetCommitPlan,
    TargetRowKind,
    TierCommitPlan,
    TierDisposition,
    TierMove,
    TierMoveSource,
    apply_overlay_transition,
)

logger = init_logger(__name__)

_JOURNAL_DIAG_SEEN = False
_JOURNAL_WRITE_DIAG_SEEN = False
_JOURNAL_MAG_BUCKET = -1


def _journal_diag_enabled() -> bool:
    """Debug-only (``SWAPATT_NAN_DIAG=1``): log the first out-of-bounds journal
    row read in the replay scoring path; the cold-arena prescore path checks the
    same bound and skips, this path used to read unwritten pinned rows."""
    return os.environ.get("SWAPATT_NAN_DIAG", "0") == "1"


_OP_INPUT_DIAG_SEEN: set[str] = set()


def _diag_op_input(tag: str, q: "torch.Tensor") -> None:
    """Debug-only (``SWAPATT_DIAG_JOURNAL=1``): name the native scorer call
    whose query rows are non-finite, and print one line per call site."""
    if os.environ.get("SWAPATT_DIAG_JOURNAL") != "1":
        return
    _bad = int((~torch.isfinite(q.float())).any(dim=-1).sum())
    if _bad or tag not in _OP_INPUT_DIAG_SEEN:
        _OP_INPUT_DIAG_SEEN.add(tag)
        print(
            f"[diag-op-input] site={tag} shape={tuple(q.shape)} "
            f"dst={q.dtype} nonfinite_rows={_bad}/{int(q.shape[0])}",
            flush=True,
        )


_TIER_POOL_NAMES = frozenset(
    {
        "l1_k",
        "l1_v",
        "cold_k",
        "cold_v",
        "l2_replica_k",
        "l2_replica_v",
        "l1_fill",
        "l1_start",
        "l1_seq",
        "l2_fill",
        "l3_fill",
        "cold_seq",
        "cold_pos",
        "cold_tier",
        "cold_valid",
        "cold_sink",
        "l2_scan",
        "l3_scan",
    }
)


@dataclass
class _SlotTierMirror:
    """Host-side shadow of one (layer, slot) tier-index state.

    Shadows exactly the planner inputs (fills/starts/scans/seq/pos) so
    ``_plan_from_replay`` never host-syncs (.item/.tolist). Every mutation
    derives from the same plan fields the tensor writes use; tensors stay
    the source of truth for every other reader.
    """

    l1_start: int = 0
    l1_fill: int = 0
    l2_fill: int = 0
    l3_fill: int = 0
    l1_seq: list[int] = field(default_factory=list)
    cold_seq: list[int] = field(default_factory=list)
    cold_pos: list[int] = field(default_factory=list)
    cold_valid: list[bool] = field(default_factory=list)
    l2_scan: list[int] = field(default_factory=list)
    l3_scan: list[int] = field(default_factory=list)

    def reset(self) -> None:
        self.l1_start = 0
        self.l1_fill = 0
        self.l2_fill = 0
        self.l3_fill = 0
        for lst in (self.l1_seq, self.cold_seq, self.cold_pos,
                    self.l2_scan, self.l3_scan):
            lst[:] = [0] * len(lst)
        self.cold_valid[:] = [False] * len(self.cold_valid)

    def apply_plan(self, plan: TierCommitPlan, clear_rows: list[int]) -> None:
        """Mirror one apply (bootstrap or tier-writes) from plan fields."""
        for move in plan.moves:
            if move.destination is TierDisposition.EVICTED:
                continue
            self.cold_seq[move.destination_row] = move.sequence
            self.cold_pos[move.destination_row] = move.absolute_position
            self.cold_valid[move.destination_row] = True
        for row in clear_rows:
            self.cold_seq[row] = 0
            self.cold_pos[row] = 0
            self.cold_valid[row] = False
        for ring_slot, sequence in plan.l1_ring_writes:
            self.l1_seq[ring_slot] = sequence
        if plan.new_l1_fill < len(self.l1_seq):
            self.l1_seq[plan.new_l1_fill:] = [0] * (
                len(self.l1_seq) - plan.new_l1_fill)
        self.l1_start = plan.new_l1_start
        self.l1_fill = plan.new_l1_fill
        self.l2_fill = plan.new_l2_fill
        self.l3_fill = plan.new_l3_fill
        self.l2_scan[: plan.new_l2_fill] = list(plan.l2_scan)
        if plan.new_l2_fill < len(self.l2_scan):
            self.l2_scan[plan.new_l2_fill:] = [0] * (
                len(self.l2_scan) - plan.new_l2_fill)
        if plan.new_l3_fill > 0:
            self.l3_scan[: plan.new_l3_fill] = list(plan.l3_scan)
        if plan.new_l3_fill < len(self.l3_scan):
            self.l3_scan[plan.new_l3_fill:] = [0] * (
                len(self.l3_scan) - plan.new_l3_fill)


class SwapAttentionPhase(Enum):
    PREFILLING = auto()
    READY = auto()
    COMPRESSED = auto()
    INVALID = auto()


@dataclass
class SwapAttentionRuntimeCounters:
    requests_added: int = 0
    requests_removed: int = 0
    compressions_completed: int = 0
    request_restarts: int = 0
    mixed_prefill_decode_steps: int = 0
    bootstrap_layer_calls: int = 0
    compact_decode_layer_calls: int = 0
    native_full_attn_layer_calls: int = 0
    native_full_attn_skipped_layer_calls: int = 0
    l3_ingest_d2h_bytes: int = 0
    l1_eviction_d2h_bytes: int = 0
    l2_replica_h2d_bytes: int = 0
    target_query_d2h_bytes: int = 0
    partial_result_h2d_bytes: int = 0
    complete_l3_h2d_bytes: int = 0
    complete_l3_d2h_bytes: int = 0
    complete_l3_transfer_bytes: int = 0
    cpu_partial_tasks: int = 0
    cpu_partial_failures: int = 0
    target_split_attn_layer_calls: int = 0
    journal_rows: int = 0
    rounds_aborted: int = 0
    rounds_committed: int = 0
    budget_discards: int = 0
    stale_results_discarded: int = 0
    retention_score_calls: int = 0
    draft_attn_layer_calls: int = 0
    draft_l3_read_rows: int = 0
    draft_rows_batched: int = 0
    draft_rows_skip_config: int = 0
    draft_rows_skip_schedule: int = 0
    draft_rows_skip_strides: int = 0
    draft_rows_skip_empty_hot: int = 0
    draft_rows_skip_width: int = 0
    draft_rows_skip_depth: int = 0
    draft_trigger_status_d2h_bytes: int = 0
    direct_target_tails: int = 0
    promotion_interruptions: int = 0
    max_k_completions: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0
    draft_bypass_rounds: int = 0
    draft_tokens_rejected: int = 0
    evictions: int = 0
    draft_score_tasks: int = 0
    draft_score_failures: int = 0
    stale_draft_score_discards: int = 0
    draft_score_wait_us: int = 0
    draft_score_window_us: int = 0
    draft_score_overlap_us: int = 0
    draft_score_steps: int = 0
    draft_query_d2h_bytes: int = 0
    draft_forward_us: int = 0
    draft_forward_calls: int = 0
    promotion_score_us: int = 0
    promotion_score_calls: int = 0
    target_gpu_partial_us: int = 0
    target_gpu_partial_calls: int = 0
    target_cpu_task_us: int = 0
    target_cpu_task_calls: int = 0
    target_merge_us: int = 0
    target_merge_calls: int = 0
    query_d2h_us: int = 0
    query_d2h_calls: int = 0
    partial_result_h2d_us: int = 0
    partial_result_h2d_calls: int = 0
    target_query_rows_total: int = 0
    l3_fill_layer_transaction_rows: int = 0
    strict_score_trace_d2h_bytes: int = 0
    target_cpu_wait_us: int = 0
    target_cpu_join_us: int = 0
    plan_partition_us: int = 0
    plan_replay_us: int = 0
    plan_materialize_us: int = 0
    mat_read_us: int = 0
    mat_build_us: int = 0
    plan_validate_us: int = 0
    accept_batch_calls: int = 0
    accept_batch_rows: int = 0
    replay_arena_us: int = 0
    replay_tail_us: int = 0
    tail_maps_us: int = 0
    tail_gather_us: int = 0
    tail_select_us: int = 0
    gather_tolist_us: int = 0
    gather_loop_us: int = 0
    gather_ring_us: int = 0
    ring_copy_us: int = 0
    ring_score_us: int = 0
    cpu_timeout_poisons: int = 0
    model_runner_step_wall_us: int = 0
    model_runner_steps: int = 0
    commit_sample_us: int = 0
    commit_plan_us: int = 0
    commit_postprocess_us: int = 0
    commit_apply_us: int = 0
    apply_writes_us: int = 0
    writes_moves_us: int = 0
    writes_meta_us: int = 0
    writes_copy_us: int = 0
    writes_ring_us: int = 0
    loop_wall_us: int = 0
    loop_plans: int = 0
    mirror_sync_us: int = 0
    writes_tail_us: int = 0
    apply_replica_us: int = 0
    replica_skipped: int = 0
    replica_delta_rows: int = 0
    commit_barrier_us: int = 0
    apply_trace_us: int = 0
    apply_release_us: int = 0
    commit_propose_us: int = 0
    l1_mirror_boot_rows: int = 0
    ring_row_calls: int = 0
    l1_mirror_dec_rows: int = 0
    l1_mirror_fills: int = 0
    propose_overlay_us: int = 0
    propose_pack_us: int = 0
    propose_begin_us: int = 0
    propose_boundary_us: int = 0
    propose_sample_us: int = 0
    propose_meta_us: int = 0
    propose_ctxbuild_us: int = 0
    propose_fctx_us: int = 0
    propose_tail_us: int = 0
    propose_resolve_us: int = 0
    propose_setup_us: int = 0
    propose_compact_us: int = 0


_SCORE_BARRIER_TIMEOUT_S = 60.0


class _RoundTraceAccumulator:
    """In-memory per-round evidence accumulator (Subproject D, Task 9)."""

    __slots__ = ("scores", "triggers", "draft_steps")

    def __init__(self) -> None:
        self.scores = hashlib.sha256()
        self.triggers = hashlib.sha256()
        self.draft_steps = 0


@dataclass
class _DraftScoreExpectation:
    """Identity and shape of one (request, layer) score expectation."""

    req_generation: int
    round: SpecRound
    step: int
    partition_generation: int
    cold_rows: int
    l2_fill: int
    l3_fill: int


@dataclass
class _DraftStepState:
    step: int
    rounds: dict[str, SpecRound]
    expectations: dict[tuple[int, int], _DraftScoreExpectation]  # (slot, li)
    transferred_layers: set[int]
    first_score_publish_ns: int | None = None


def _mirror_check_enabled() -> bool:
    """Cross-check host mirrors against the device (SWAPATT_MIRROR_CHECK=1)."""
    return os.environ.get("SWAPATT_MIRROR_CHECK") == "1"


def _cpp_replay_enabled() -> bool:
    """SWAPATT_CPP_REPLAY=0 restores the Python ordered replay.

    The native replay (``swapatt_cpu_replay_tier_plan``) reproduces the Python
    replay exactly -- verified over random partitions -- and removes the
    per-candidate Python work (object construction, dict/numpy score gathers,
    three set rebuilds per accepted row) from the commit phase. The switch
    exists for A/B measurement and as a fail-safe.
    """
    return os.environ.get("SWAPATT_CPP_REPLAY", "1") == "1"


@dataclass
class _RoundRecord:
    """Mutable per-round transaction state of one live speculative round."""

    phase: RoundPhase
    req_id: str
    proposal_length: int
    generations: dict[str, int]
    journal_spans: dict[str, JournalSpan]
    target_plan: TargetCommitPlan | None = None
    tier_plans: dict[str, TierCommitPlan] | None = None
    applied_layers: set[str] = field(default_factory=set)
    published_layers: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class SwapAttentionBatchContext:
    req_ids: tuple[str, ...]
    query_start_loc_np: np.ndarray
    num_scheduled_tokens: np.ndarray
    num_computed_tokens: np.ndarray
    prefill_lens: np.ndarray
    is_prefilling: np.ndarray
    runtime: "SwapAttentionRuntime"


@dataclass
class SwapAttentionLayerState:
    phase: SwapAttentionPhase = SwapAttentionPhase.PREFILLING
    l1_span: KvSpan | None = None
    l2_span: KvSpan | None = None
    block_span: KvSpan | None = None
    l3_span: KvSpan | None = None


@dataclass
class DraftTriggerWorkspace:
    """Fixed per-(layer, request) CUDA workspace for the draft trigger scorer.

    ``cold_keys`` aliases the request/layer's canonical dense cold arena (no
    K/V allocation). ``candidate_count``/``sink_count``/``l3_count`` are the
    Python-integer prefixes staged by ``prepare_draft_trigger_round``.
    """

    cold_keys: torch.Tensor
    physical_scores: torch.Tensor
    candidate_rows: torch.Tensor
    candidate_positions: torch.Tensor
    sink_positions: torch.Tensor
    current_l3_positions: torch.Tensor
    candidate_count: int
    sink_count: int
    l3_count: int
    selection: RetentionSelectionBuffers
    score_status: torch.Tensor
    selection_status: torch.Tensor
    trigger: torch.Tensor
    scale: float


@dataclass(frozen=True)
class SwapAttentionPoolSizing:
    """Expected bytes for every concrete tier and workspace.

    ``tier_pool_bytes`` is the sum of all K/V tier storage plus sequence/fill
    metadata; ``target_workspace_bytes``, ``cpu_transfer_lease_bytes`` and
    ``retention_scratch_bytes`` are the separate non-tier categories.
    ``gpu_compact_pool_bytes`` is the total CUDA compact-memory footprint and
    ``cpu_pinned_pool_bytes`` is the total pinned host footprint (including
    the transfer lease and one-row scratch).
    """

    config: SwapAttentionConfig
    active_layer_count: int
    request_capacity: int
    q_heads: int
    kv_heads: int
    head_dim: int
    dtype: torch.dtype
    max_target_rows: int
    elem_bytes: int
    l1_tier_bytes: int
    cold_arena_bytes: int
    l2_replica_bytes: int
    seq_metadata_bytes: int
    target_workspace_bytes: int
    cpu_transfer_lease_bytes: int
    retention_scratch_bytes: int
    journal_bytes: int
    replay_score_bytes: int
    bootstrap_chunk_rows: int
    bootstrap_scores_bytes: int
    bootstrap_score_scratch_bytes: int
    bootstrap_scores_host_bytes: int
    draft_score_slot_bytes: int
    strict_trace_staging_bytes: int

    @property
    def tier_pool_bytes(self) -> int:
        return (
            self.l1_tier_bytes
            + self.cold_arena_bytes
            + self.l2_replica_bytes
            + self.seq_metadata_bytes
        )

    @property
    def l2_tier_bytes(self) -> int:
        """Read-only alias of the L2 cold-arena bytes (pre-arena field name)."""
        n = self.active_layer_count
        cap = self.request_capacity
        l2 = self.config.l2_budget if self.config.uses_l2 else 0
        return n * cap * l2 * self.kv_heads * self.head_dim * self.elem_bytes * 2

    @property
    def l3_tier_bytes(self) -> int:
        """Read-only alias of the L3 cold-arena bytes (pre-arena field name)."""
        n = self.active_layer_count
        cap = self.request_capacity
        l3 = self.config.l3_budget if self.config.uses_l3 else 0
        return n * cap * l3 * self.kv_heads * self.head_dim * self.elem_bytes * 2

    @property
    def cpu_l2_replica_bytes(self) -> int:
        """Read-only alias of the GPU L2 replica bytes (pre-arena field name)."""
        return self.l2_replica_bytes

    @property
    def gpu_compact_pool_bytes(self) -> int:
        gpu_cold = self.cold_arena_bytes if self.config.l3_backend == "gpu_sync" else 0
        n = self.active_layer_count
        cap = self.request_capacity
        l2 = self.config.l2_budget if self.config.uses_l2 else 0
        l3 = self.config.l3_budget if self.config.uses_l3 else 0
        scan_bytes = n * cap * (l2 + l3) * 8
        return self.l1_tier_bytes + gpu_cold + self.l2_replica_bytes + scan_bytes

    @property
    def cpu_pinned_pool_bytes(self) -> int:
        pinned_cold = (
            self.cold_arena_bytes if self.config.l3_backend != "gpu_sync" else 0
        )
        trace_staging = (
            self.strict_trace_staging_bytes
            if self.config.l3_backend == "gpu_async"
            else 0
        )
        score_slots = (
            self.draft_score_slot_bytes if self.config.l3_backend == "cpu_async" else 0
        )
        return (
            pinned_cold
            + self.cpu_transfer_lease_bytes
            + self.retention_scratch_bytes
            + trace_staging
            + score_slots
        )


#: One batched partial-attention launch per (layer, draft step) instead of one
#: per request. Escape hatch for A/B: SWAPATT_DRAFT_ROWS=0 restores the
#: per-request producer.
_DRAFT_ROWS_BATCHED = os.environ.get("SWAPATT_DRAFT_ROWS", "1") == "1"

#: Diagnostic: drop the whole host-L3 contribution from the batched target
#: merge (every staged request is treated as an empty cold tier). If the
#: produced tokens are unchanged, the cold term does not reach the layer
#: output at all -- the failure mode the full-retention layer sweep points at.
_DEBUG_DROP_COLD = os.environ.get("SWAPATT_DEBUG_DROP_COLD", "0") == "1"

#: Diagnostic: histogram the (rows, l3_fill) pairs the batched target merge
#: sees, so "the cold tier is never populated" can be read off directly
#: instead of inferred from output equality. Off by default; no effect on any
#: code path when unset.
_DEBUG_TIERS = os.environ.get("SWAPATT_DEBUG_TIERS", "0") == "1"
_TIER_DIAG: dict[tuple[int, int], int] = {}
_TIER_DIAG_CALLS = 0
_TIER_DIAG_FLAGGED = False


_TIER_COMMIT: dict[int, int] = {}
_TIER_COMMIT_CALLS = 0
_TIER_COMMIT_MAX = 0


def _tier_commit_diag(new_l3_fill: int) -> None:
    """Histogram the L3 depth the tier commit APPLIES (SWAPATT_DEBUG_TIERS=1)."""
    global _TIER_COMMIT_CALLS, _TIER_COMMIT_MAX
    _TIER_COMMIT_CALLS += 1
    _TIER_COMMIT[new_l3_fill] = _TIER_COMMIT.get(new_l3_fill, 0) + 1
    if new_l3_fill > _TIER_COMMIT_MAX:
        if _TIER_COMMIT_MAX == 0:
            print(
                f"[swapatt-tiers-commit] FIRST_NONZERO l3_fill={new_l3_fill} "
                f"applies={_TIER_COMMIT_CALLS} staged_flushes_so_far={_TIER_DIAG_CALLS}",
                flush=True,
            )
        _TIER_COMMIT_MAX = new_l3_fill
    if _TIER_COMMIT_CALLS <= 3 or _TIER_COMMIT_CALLS % 500 == 0:
        top = sorted(_TIER_COMMIT.items(), key=lambda kv: -kv[1])[:6]
        print(
            f"[swapatt-tiers-commit] applies={_TIER_COMMIT_CALLS} "
            f"(l3_fill)->n {top}",
            flush=True,
        )


def _tier_fill_diag(entries) -> None:
    """Record/emit staged cold-partial fill depths (SWAPATT_DEBUG_TIERS=1).

    Emits the first three flushes, then every 25th, and immediately whenever a
    nonzero ``l3_fill`` shows up for the first time -- the pre-bootstrap
    flushes legitimately see an empty cold tier, so the interesting window is
    the post-commit one and must not be throttled away.
    """
    global _TIER_DIAG_CALLS, _TIER_DIAG_FLAGGED
    _TIER_DIAG_CALLS += 1
    for entry in entries:
        key = (int(entry["rows"]), int(entry["l3_fill"]))
        _TIER_DIAG[key] = _TIER_DIAG.get(key, 0) + 1
    nonzero = sum(c for (_r, f), c in _TIER_DIAG.items() if f != 0)
    first_nonzero = bool(nonzero) and not _TIER_DIAG_FLAGGED
    if first_nonzero:
        _TIER_DIAG_FLAGGED = True
    # Once the commit side has written a nonzero cold depth, print EVERY staged
    # flush: that is the only window in which a write/read mismatch would be
    # observable in order (early flushes legitimately see an empty cold).
    if (
        _TIER_DIAG_CALLS <= 3
        or first_nonzero
        or _TIER_DIAG_CALLS % 25 == 0
        or _TIER_COMMIT_MAX > 0
    ):
        top = sorted(_TIER_DIAG.items(), key=lambda kv: -kv[1])[:6]
        nonzero = sum(c for (_r, f), c in _TIER_DIAG.items() if f != 0)
        total = sum(_TIER_DIAG.values())
        print(
            f"[swapatt-tiers] flushes={_TIER_DIAG_CALLS} staged={total} "
            f"with_l3={nonzero} writer_max_l3={_TIER_COMMIT_MAX} "
            f"writer_applies={_TIER_COMMIT_CALLS} top(rows,l3_fill)->n {top}",
            flush=True,
        )

_LOCAL_ROW_INDEX: dict[int, "np.ndarray"] = {}


def _local_row_index(count: int) -> "np.ndarray":
    """Cached ``arange(count)`` of the draft-row offsets within one request."""
    cached = _LOCAL_ROW_INDEX.get(count)
    if cached is None:
        cached = np.arange(count, dtype=np.int32)
        _LOCAL_ROW_INDEX[count] = cached
    return cached


def _workspace_bytes_for(
    max_target_rows: int, q_heads: int, head_dim: int, max_slots: int = 1
) -> int:
    from vllm.v1.attention.backends.swap_attn.partial_attention import (
        workspace_storage_bytes,
    )

    return workspace_storage_bytes(max_target_rows, q_heads, head_dim, max_slots)


def _transfer_lease_bytes_for(max_target_rows: int, q_heads: int, head_dim: int) -> int:
    """Flat O(K) bytes of the CPU pool lease: one max-size FP16 query,
    one max-size FP32 output, one int32 status, one flat head-major FP32 LSE."""
    query = max_target_rows * q_heads * head_dim * 2
    output = max_target_rows * q_heads * head_dim * 4
    status = 4
    lse = q_heads * max_target_rows * 4
    return query + output + status + lse


def calculate_swapatt_pool_sizing(
    config: SwapAttentionConfig,
    *,
    max_target_rows: int = 1,
    active_layer_count: int,
    request_capacity: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    target_slots: int = 1,
) -> SwapAttentionPoolSizing:
    """Return the expected pool bytes before any tier allocation.

    ``cpu_async`` skips the re-validation: the swapatt_self eligibility
    pairing is enforced when a speculative config is present (config
    construction), and a bare ``validate()`` here would reject every
    cpu_async runtime at pool initialization.
    """
    if config.l3_backend != "cpu_async":
        config.validate()
    elem = dtype.itemsize
    n = active_layer_count
    cap = request_capacity
    token_kv = kv_heads * head_dim * elem
    l2 = config.l2_budget if config.uses_l2 else 0
    l3 = config.l3_budget if config.uses_l3 else 0

    l1_tier = n * cap * config.l1_budget * token_kv * 2
    cold_budget = l2 + l3
    cold_tier = n * cap * cold_budget * token_kv * 2
    l2_replica = n * cap * config.l2_budget * token_kv * 2 if config.uses_cpu_l3 else 0
    seq_metadata = n * cap * (config.l1_budget * 8 + 4 + 4)
    seq_metadata += (
        n
        * cap
        * (
            cold_budget * 8
            + cold_budget * 8
            + cold_budget
            + cold_budget
            + cold_budget
            + l2 * 8
            + l3 * 8
            + 4
            + 4
        )
    )
    target_workspace = _workspace_bytes_for(
        max_target_rows, q_heads, head_dim, target_slots
    )
    if _DRAFT_ROWS_BATCHED and config.uses_l2 and config.uses_cpu_l3:
        # The batched draft producer owns a second workspace over
        # requests*steps rows (see initialize_pool); it is counted in the
        # target-workspace category both here and by the memory inventory.
        target_workspace += _workspace_bytes_for(
            max(1, request_capacity * max_target_rows), q_heads, head_dim
        )
    cpu_transfer_lease = (
        _transfer_lease_bytes_for(max_target_rows, q_heads, head_dim)
        if config.uses_cpu_l3
        else 0
    )
    retention_scratch = 2 * 8 * 128 * 2 if config.uses_cpu_l3 else 0
    journal = n * cap * max_target_rows * q_heads * head_dim * elem
    cold_budget = l2 + l3
    replay_score = cold_budget * 4 + 4 + 4
    bootstrap_chunk_rows = max(1, cold_budget)
    draft_score_slot = 0
    strict_trace_staging = 0
    if config.l3_backend == "cpu_async":
        # Fixed CPU async draft-score arena staging: one query slot, FP32
        # score arena, int64 candidate positions, and the int64 sink table.
        draft_score_slot = (
            n * cap * (q_heads * head_dim * 2 + cold_budget * (4 + 8) + l2 * 8)
        )
    elif config.l3_backend == "gpu_async":
        # Bounded strict-trace pinned staging: FP32 scores plus int64 layer
        # trigger per (layer, slot).
        strict_trace_staging = n * cap * (cold_budget * 4 + 8)
    return SwapAttentionPoolSizing(
        config=config,
        active_layer_count=n,
        request_capacity=cap,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        max_target_rows=max_target_rows,
        elem_bytes=elem,
        l1_tier_bytes=l1_tier,
        cold_arena_bytes=cold_tier,
        l2_replica_bytes=l2_replica,
        seq_metadata_bytes=seq_metadata,
        target_workspace_bytes=target_workspace,
        cpu_transfer_lease_bytes=cpu_transfer_lease,
        retention_scratch_bytes=retention_scratch,
        journal_bytes=journal,
        replay_score_bytes=replay_score,
        bootstrap_chunk_rows=bootstrap_chunk_rows,
        bootstrap_scores_bytes=bootstrap_chunk_rows * 4,
        bootstrap_score_scratch_bytes=bootstrap_chunk_rows * 4,
        bootstrap_scores_host_bytes=bootstrap_chunk_rows * 4,
        draft_score_slot_bytes=draft_score_slot,
        strict_trace_staging_bytes=strict_trace_staging,
    )


class SwapAttentionRuntime:
    def __init__(
        self,
        max_num_reqs: int,
        config: SwapAttentionConfig,
        max_draft_tokens: int = 0,
        metrics_enabled: bool = False,
    ):
        if max_draft_tokens < 0:
            raise ValueError(f"max_draft_tokens must be >= 0, got {max_draft_tokens}")
        self._max_draft_tokens = max_draft_tokens
        self._max_num_reqs = max_num_reqs
        self._config = config
        self._req_id_to_slot: dict[str, tuple[int, int]] = {}
        self._free_slots: list[int] = list(range(max_num_reqs))
        self._pools: dict[str, torch.Tensor] = {}
        self._tier_mirrors: list[list[_SlotTierMirror]] = []
        self._replica_pub_gen: list[list[int]] = []
        self._layer_names: list[str] = []
        self._layer_idx: dict[str, int] = {}
        self._layer_states: list[list[SwapAttentionLayerState]] = []
        self._contract: Qwen3ModelContract | None = None
        self._q_heads = 0
        self._kv_heads = 0
        self._head_dim = 0
        self._dtype: torch.dtype | None = None
        self._sizing: SwapAttentionPoolSizing | None = None
        self._cpu_executor: CpuPartialAttentionPool | None = None
        self._target_workspace: TargetAttentionWorkspace | None = None
        self._draft_rows_enabled = False
        self._draft_workspace: TargetAttentionWorkspace | None = None
        self._draft_layout: torch.Tensor | None = None
        self._draft_layout_host: torch.Tensor | None = None
        self._retention_scratch: torch.Tensor | None = None
        self._arena_d2h_pending = False
        self._retention_scratch_alias: torch.Tensor | None = None
        self._paged_kv_cache: dict[str, torch.Tensor] | None = None
        self._batch_ctx: SwapAttentionBatchContext | None = None
        self._step_layer_ready: dict[str, set[int]] = {}
        self._step_layer_compressed: dict[str, set[int]] = {}
        self._phases: torch.Tensor = torch.full(
            (max_num_reqs,), SwapAttentionPhase.PREFILLING.value, dtype=torch.int32
        )
        self._metrics_enabled = metrics_enabled
        self._counters = SwapAttentionRuntimeCounters()
        self._last_drained = SwapAttentionRuntimeCounters()
        self._last_processed_tokens: list[int] = [0] * max_num_reqs
        self._pending_restarts: dict[str, None] = {}
        self._peak_active_slots: int = 0
        self._slot_generations: list[int] = [0] * max_num_reqs
        self._generation_lock = threading.Lock()
        self._closed: bool = False
        self._target_lease = None
        self._target_pending_l3_fill = 0
        self._target_joined = False
        # Batched target flow: one entry per participating request, in request
        # order. ``stage_*`` records the whole layer's transfers without
        # blocking; ``flush_target_batch`` publishes them as ONE pool
        # generation and stages one result H2D per request. The single-request
        # flow keeps using the fields above.
        self._target_batch: list[dict] | None = None
        self._target_batch_joined = False
        # Staged draft-score dispatch state keyed by (layer, slot): the
        # candidate/sink staging depends only on the frozen mirror, which
        # changes exclusively at commit (partition generation bump), so the
        # build is reused across the K draft steps of one round.
        self._draft_stage_cache: dict[tuple[int, int], tuple] = {}
        self._trace_zero_buf: torch.Tensor | None = None
        self._replay_map_cache: dict[tuple[int, int, int], tuple] = {}
        self._plan_pools: dict[int, object] = {}
        self._ring_batch_tls: dict[int, tuple] = {}
        self._ring_batch_tls_lock = threading.Lock()
        self._l3_row_indices_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        self._select_pos_cache: dict[tuple[int, int, int], tuple] = {}
        self._saved_torch_threads: int | None = None
        self._aten_threads_before_pool: int | None = None
        self._aten_threads_active: int | None = None
        self._aten_threads_forced_one: bool | None = None
        self._partition_generations = torch.zeros((0,), dtype=torch.int64)
        self._round_ids: list[int] = [0] * max_num_reqs
        self._rounds: dict[SpecRound, _RoundRecord] = {}
        self._live_round_by_slot: dict[int, SpecRound] = {}
        self._draft_step: _DraftStepState | None = None
        self._cpu_prepared_rounds: set[SpecRound] = set()
        self._peak_l3_fill_rows: int = 0
        self._round_trace: collections.deque[dict] = collections.deque(maxlen=4096)
        self._round_trace_accumulators: dict[SpecRound, _RoundTraceAccumulator] = {}
        self._pending_round_trace: dict[SpecRound, dict] = {}
        self._target_d2h_start_event: torch.cuda.Event | None = None
        self._target_h2d_start_event: torch.cuda.Event | None = None
        self._sync_target_d2h_start_event: torch.cuda.Event | None = None
        self._sync_target_d2h_end_event: torch.cuda.Event | None = None
        self._sync_target_h2d_start_event: torch.cuda.Event | None = None
        self._sync_target_h2d_end_event: torch.cuda.Event | None = None
        self._gpu_trace_scores_host: torch.Tensor | None = None
        self._gpu_trace_triggers_host: torch.Tensor | None = None
        self._promotion_score_event_pairs: list[
            list[list[tuple[torch.cuda.Event, torch.cuda.Event]]]
        ] = []
        self._target_partial_event_pairs: list[
            list[tuple[torch.cuda.Event, torch.cuda.Event]]
        ] = []
        self._target_merge_event_pairs: list[
            list[tuple[torch.cuda.Event, torch.cuda.Event]]
        ] = []
        self._overlays: dict[int, dict[tuple[int, str, int], SlotOverlay]] = {
            slot: {} for slot in range(max_num_reqs)
        }
        self._gpu_journal: torch.Tensor | None = None
        self._cpu_journal: torch.Tensor | None = None
        self._replay_arena_scores: torch.Tensor | None = None
        self._replay_row_scores: torch.Tensor | None = None
        self._replay_status: torch.Tensor | None = None
        self._replay_arena_tls: dict[int, torch.Tensor] = {}
        self._replay_arena_tls_lock = threading.Lock()
        self._replay_row_tls: dict[int, torch.Tensor] = {}
        self._replay_row_tls_lock = threading.Lock()
        self._prescored_arenas: dict = {}
        self._l1_mirror_filled: dict = {}
        self._mirror_filled_generation: dict[int, int] = {}
        self._mirror_d2h_pending = False
        self._mirror_row_keys: torch.Tensor | None = None
        self._mirror_row_tls: dict[int, torch.Tensor] = {}
        self._mirror_row_tls_lock = threading.Lock()
        self._bootstrap_status: torch.Tensor | None = None
        self._replay_cpp_tls: dict[int, tuple[dict, dict]] = {}
        self._bootstrap_leased: bool = False
        self._draft_trigger_workspaces: list[list[DraftTriggerWorkspace]] = []
        self._trigger_staging: dict[str, torch.Tensor] | None = None
        self._trigger_request_results_gpu: torch.Tensor | None = None
        self._trigger_request_results_pinned: torch.Tensor | None = None
        self._trigger_boundary_event: torch.cuda.Event | None = None
        self._draft_trigger_scorer_singleton: Any | None = None

    def initialize_pool(
        self,
        *,
        contract: Qwen3ModelContract,
        active_layers: list[str],
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        cpu_topology: CpuTopology | None,
    ) -> None:
        """Create the executor, allocate/first-touch tiers, then the CUDA
        target workspace. On any exception, ``close()`` shuts the executor
        down and restores the saved ATen thread count."""
        if self._closed:
            raise RuntimeError("SwapAttention runtime is closed")
        device = torch.device(device)
        if device.type != "cuda":
            raise RuntimeError(
                "SwapAttention: non-passthrough initialize_pool requires a "
                f"CUDA device, got {device}"
            )
        cap = self._max_num_reqs
        nlayers = len(active_layers)
        l1 = self._config.l1_budget
        l2 = self._config.l2_budget
        l3 = self._config.l3_budget
        cpu_l3 = self._config.uses_cpu_l3

        try:
            self._cpu_executor = None
            if cpu_topology is not None:
                score_kwargs: dict[str, int] = {}
                if self._config.l3_backend == "cpu_async":
                    cold = (l2 if self._config.uses_l2 else 0) + (
                        l3 if self._config.uses_l3 else 0
                    )
                    score_kwargs = {
                        "max_score_rows": cold,
                        "score_capacity": nlayers * cap,
                    }
                self._cpu_executor = CpuPartialAttentionPool(
                    topology=cpu_topology,
                    max_target_rows=self.max_target_rows,
                    q_heads=q_heads,
                    kv_heads=kv_heads,
                    head_dim=head_dim,
                    max_slots=self.target_slot_count(),
                    **score_kwargs,
                )
            executor = self._cpu_executor

            new_pools: dict[str, torch.Tensor] = {}
            new_pools["l1_fill"] = torch.zeros(nlayers, cap, dtype=torch.int32)
            new_pools["l1_start"] = torch.zeros(nlayers, cap, dtype=torch.int32)
            new_pools["l1_seq"] = torch.zeros(nlayers, cap, l1, dtype=torch.int64)
            self._partition_generations = torch.zeros(nlayers, cap, dtype=torch.int64)
            l1_shape = (nlayers, cap, l1, kv_heads, head_dim)
            new_pools["l1_k"] = torch.zeros(l1_shape, dtype=dtype, device=device)
            new_pools["l1_v"] = torch.zeros(l1_shape, dtype=dtype, device=device)
            # CPU L1 mirror (cpu_l3 only): pinned host shadow of the GPU L1
            # ring, written through on every L1 ring write. Lets replay
            # ring-row scoring read host memory directly (no per-row GPU
            # copy + full-device sync). GPU pools stay the execution source
            # of truth; the mirror is a write-through cache validated by
            # SWAPATT_L1_MIRROR_CHECK.
            if cpu_l3:
                if executor is None:
                    raise RuntimeError(
                        "SwapAttention: CPU L1 mirror requires a cpu_topology"
                    )
                new_pools["l1_mirror_k"] = executor.allocate_pinned(
                    l1_shape, dtype)
                new_pools["l1_mirror_v"] = executor.allocate_pinned(
                    l1_shape, dtype)

            if self._config.uses_l2:
                new_pools["l2_fill"] = torch.zeros(nlayers, cap, dtype=torch.int32)

            if self._config.uses_l3:
                new_pools["l3_fill"] = torch.zeros(nlayers, cap, dtype=torch.int32)

            cold_budget = (l2 if self._config.uses_l2 else 0) + (
                l3 if self._config.uses_l3 else 0
            )
            cold_shape = (nlayers, cap, cold_budget, kv_heads, head_dim)
            new_pools["cold_seq"] = torch.zeros(
                nlayers, cap, cold_budget, dtype=torch.int64
            )
            new_pools["cold_pos"] = torch.zeros(
                nlayers, cap, cold_budget, dtype=torch.int64
            )
            new_pools["cold_tier"] = torch.zeros(
                nlayers, cap, cold_budget, dtype=torch.int8
            )
            new_pools["cold_valid"] = torch.zeros(
                nlayers, cap, cold_budget, dtype=torch.bool
            )
            new_pools["cold_sink"] = torch.zeros(
                nlayers, cap, cold_budget, dtype=torch.bool
            )
            scan_l2 = l2 if self._config.uses_l2 else 0
            scan_l3 = l3 if self._config.uses_l3 else 0
            new_pools["l2_scan"] = torch.zeros(
                nlayers, cap, scan_l2, dtype=torch.int64, device=device
            )
            new_pools["l3_scan"] = torch.zeros(
                nlayers, cap, scan_l3, dtype=torch.int64, device=device
            )
            if not self._config.uses_cpu_l3:
                new_pools["cold_k"] = torch.zeros(
                    cold_shape, dtype=dtype, device=device
                )
                new_pools["cold_v"] = torch.zeros(
                    cold_shape, dtype=dtype, device=device
                )
            else:
                if executor is None:
                    raise RuntimeError(
                        "SwapAttention: backend "
                        f"{self._config.l3_backend} requires a cpu_topology"
                    )
                new_pools["cold_k"] = executor.allocate_pinned(cold_shape, dtype)
                new_pools["cold_v"] = executor.allocate_pinned(cold_shape, dtype)

            if cpu_l3:
                if executor is None:
                    raise RuntimeError(
                        "SwapAttention: backend "
                        f"{self._config.l3_backend} requires a cpu_topology"
                    )
                replica_shape = (nlayers, cap, l2, kv_heads, head_dim)
                new_pools["l2_replica_k"] = torch.zeros(
                    replica_shape, dtype=dtype, device=device
                )
                new_pools["l2_replica_v"] = torch.zeros(
                    replica_shape, dtype=dtype, device=device
                )
                # Pinned staging for replica publish (avoids per-round pageable
                # temporaries in the staged H2D): one full-L2 staging pair +
                # one pinned index buffer, shared across layers (publish is
                # serial across layers; rows are copied per call).
                new_pools["l2_staging_k"] = executor.allocate_pinned(
                    (l2, kv_heads, head_dim), dtype)
                new_pools["l2_staging_v"] = executor.allocate_pinned(
                    (l2, kv_heads, head_dim), dtype)
                new_pools["l2_staging_idx"] = executor.allocate_pinned(
                    (l2,), torch.int64)

            journal_shape = (nlayers, cap, self.max_target_rows, q_heads, head_dim)
            if self._config.uses_cpu_l3:
                if executor is None:
                    raise RuntimeError(
                        "SwapAttention: backend "
                        f"{self._config.l3_backend} requires a cpu_topology"
                    )
                self._gpu_journal = None
                # Zero the pinned journal: a scoring worker can run before the
                # flush has written a given (layer, slot) row, and reading that
                # row otherwise returns uninitialized host bytes whose FP16 bit
                # patterns are frequently inf/NaN (`allocate_pinned` gives no
                # initialized storage, unlike the `torch.zeros` GPU journal).
                # Zeros keep such a read defined and finite, exactly like the
                # `bootstrap_scores_host` buffer below.
                self._cpu_journal = executor.allocate_pinned(
                    journal_shape, dtype
                ).zero_()
            else:
                self._gpu_journal = torch.zeros(
                    journal_shape, dtype=dtype, device=device
                )
                self._cpu_journal = None

            bootstrap_tail_shape = (nlayers, cap, l1, q_heads, head_dim)
            new_pools["bootstrap_query_tail"] = torch.zeros(
                bootstrap_tail_shape, dtype=dtype, device=device
            )
            new_pools["bootstrap_tail_start"] = torch.zeros(
                nlayers, cap, dtype=torch.int32
            )
            new_pools["bootstrap_tail_fill"] = torch.zeros(
                nlayers, cap, dtype=torch.int32
            )
            bootstrap_chunk_rows = max(1, cold_budget)
            new_pools["bootstrap_scores"] = torch.zeros(
                bootstrap_chunk_rows, dtype=torch.float32, device=device
            )
            new_pools["bootstrap_score_scratch"] = torch.zeros(
                bootstrap_chunk_rows, dtype=torch.float32, device=device
            )
            new_pools["bootstrap_scores_host"] = torch.empty(
                bootstrap_chunk_rows, dtype=torch.float32, pin_memory=True
            ).zero_()
            # The bootstrap scorer's shared status word. The device op zeroes
            # it per call and reads it in later calls, so one tensor serves the
            # whole plan build; without it the op allocates a fresh zeros(1)
            # per launch (one per query row, ~400K per bootstrap).
            self._bootstrap_status = torch.zeros(
                1, dtype=torch.int32, device=device
            )
            arena_device = (
                torch.device("cpu")
                if self._config.uses_cpu_l3
                else torch.device("cuda", device.index)
            )
            op_device = arena_device
            self._replay_arena_scores = torch.zeros(
                cold_budget, dtype=torch.float32, device=arena_device
            )
            self._replay_row_scores = torch.zeros(
                1, dtype=torch.float32, device=op_device
            )
            # Mirror row staging: reused [1, kv, dim] FP16 host buffer for
            # L1-mirror ring-row scores (avoids a torch.empty per call).
            self._mirror_row_keys: torch.Tensor | None = None
            self._mirror_row_tls: dict[int, torch.Tensor] = {}
            self._mirror_row_tls_lock = threading.Lock()
            self._replay_status = torch.zeros(1, dtype=torch.int32, device=op_device)
            # Thread-local arena scratch for parallel plan builds: the shared
            # buffer above serves the serial path; worker threads use slots
            # keyed by threading.get_ident() to avoid cross-layer clobbering.
            self._replay_arena_tls: dict[int, torch.Tensor] = {}
            self._replay_arena_tls_lock = threading.Lock()
            self._replay_row_tls: dict[int, torch.Tensor] = {}
            self._replay_row_tls_lock = threading.Lock()
            self._prescored_arenas = {}
            self._l1_mirror_filled = {}
            self._mirror_filled_generation = {}
            self._mirror_d2h_pending = False

            if executor is not None:
                pinned_tensors = [
                    tensor
                    for tensor in new_pools.values()
                    if tensor.device.type == "cpu" and tensor.is_pinned()
                ]
                if self._cpu_journal is not None:
                    pinned_tensors.append(self._cpu_journal)
                if pinned_tensors:
                    executor.first_touch(pinned_tensors)
                scratch = executor.allocate_pinned((2, 8, 128), torch.float16)
                executor.first_touch([scratch])
                self._retention_scratch = scratch
                self._retention_scratch_alias = (
                    torch.ops._C.get_cuda_view_from_cpu_tensor(scratch)
                )
            else:
                self._retention_scratch = None
                self._retention_scratch_alias = None

            max_kv_rows = max(
                max(2 + self.max_target_rows, 5),
                l1 + (l2 if self._config.uses_l2 else 0),
                l3 if self._config.uses_l3 else 0,
            )
            target_workspace = allocate_target_attention_workspace(
                max_target_rows=self.max_target_rows,
                max_kv_rows=max_kv_rows,
                q_heads=q_heads,
                head_dim=head_dim,
                device=device,
                num_kv_groups=q_heads // kv_heads,
                max_slots=self.target_slot_count(),
            )
            self._target_workspace = target_workspace
            warm_target_attention_kernels(target_workspace)

            # Batched draft producer: one state over every (request, draft step)
            # row of the step, so the draft pays the per-layer dispatch cost
            # once per layer instead of once per request. It needs its own
            # workspace because its row count is `requests * step`, wider than
            # the target's `step`, and it is only allocated for the backends
            # whose L2 is one dense slab per layer -- the only layout whose
            # rows share an addressable base.
            self._draft_rows_enabled = (
                _DRAFT_ROWS_BATCHED
                and self._config.uses_l2
                and self._config.uses_cpu_l3
            )
            if self._draft_rows_enabled:
                draft_rows = max(1, self._max_num_reqs * self.max_target_rows)
                self._draft_workspace = allocate_target_attention_workspace(
                    max_target_rows=draft_rows,
                    max_kv_rows=max_kv_rows,
                    q_heads=q_heads,
                    head_dim=head_dim,
                    device=device,
                    num_kv_groups=q_heads // kv_heads,
                )
                # Per-row span descriptors, laid out as fixed planes so one
                # pinned copy per layer refreshes the whole step's addressing.
                # Planes 1 (hot ring start, always 0) and 9 (causal disabled)
                # are constants written once here, never rewritten per step.
                layout_planes = 10
                self._draft_layout = torch.zeros(
                    layout_planes, draft_rows, dtype=torch.int32, device=device
                )
                self._draft_layout[9].fill_(-1)
                self._draft_layout_host = torch.zeros(
                    layout_planes,
                    draft_rows,
                    dtype=torch.int32,
                    pin_memory=True,
                )
                self._draft_layout_host[9].fill_(-1)
                warm_rows_attention_kernel(self._draft_workspace)

            self._pools = new_pools
            self._tier_mirrors = [
                [
                    _SlotTierMirror(
                        l1_start=0,
                        l1_fill=0,
                        l2_fill=0,
                        l3_fill=0,
                        l1_seq=[0] * l1,
                        cold_seq=[0] * cold_budget,
                        cold_pos=[0] * cold_budget,
                        cold_valid=[False] * cold_budget,
                        l2_scan=[0] * scan_l2,
                        l3_scan=[0] * scan_l3,
                    )
                    for _ in range(cap)
                ]
                for _ in range(nlayers)
            ]
            # Replica sync generation per (layer, slot): publish may use the
            # plan diff only when the replica already matches this occupant's
            # scan state (bootstrap or a prior publish). Slot reuse bumps the
            # generation (add_request), which auto-invalidates stale rows.
            self._replica_pub_gen = [[0] * cap for _ in range(nlayers)]
            self._layer_names = active_layers
            self._layer_idx = {name: i for i, name in enumerate(active_layers)}
            self._contract = contract
            self._device = device
            self._q_heads = q_heads
            self._kv_heads = kv_heads
            self._head_dim = head_dim
            self._dtype = dtype
            self._sizing = calculate_swapatt_pool_sizing(
                config=self._config,
                max_target_rows=self.max_target_rows,
                active_layer_count=nlayers,
                request_capacity=cap,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                target_slots=self.target_slot_count(),
            )
            self._precreate_layer_states()
            self._alloc_draft_trigger_workspaces()
            if self._config.l3_backend == "cpu_async" and executor is not None:
                self._allocate_cpu_async_pipeline(executor)
            if (
                self._config.l3_backend == "cpu_sync"
                and self._config.uses_cpu_l3
                and self._metrics_enabled
            ):
                self._sync_target_d2h_start_event = torch.cuda.Event(enable_timing=True)
                self._sync_target_d2h_end_event = torch.cuda.Event(enable_timing=True)
                self._sync_target_h2d_start_event = torch.cuda.Event(enable_timing=True)
                self._sync_target_h2d_end_event = torch.cuda.Event(enable_timing=True)
            if (
                self._config.l3_backend in ("gpu_async", "cpu_async")
                and self._metrics_enabled
            ):
                self._target_partial_event_pairs = [
                    [
                        (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        for _ in range(cap)
                    ]
                    for _ in range(nlayers)
                ]
                self._target_merge_event_pairs = [
                    [
                        (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        for _ in range(cap)
                    ]
                    for _ in range(nlayers)
                ]
        except Exception:
            self.close()
            raise

        logger.info(
            "SwapAttention runtime pool: %d layers, %d slots, %.1f MiB GPU, "
            "%.1f MiB pinned CPU",
            nlayers,
            cap,
            self._sizing.gpu_compact_pool_bytes / (1024 * 1024),
            self._sizing.cpu_pinned_pool_bytes / (1024 * 1024),
        )

    def _precreate_layer_states(self) -> None:
        """Precreate one ``SwapAttentionLayerState`` per (layer, slot).

        Disabled tiers alias the non-empty L1 storage and permanently carry
        ``fill=0, start=0``; the producer never reads the alias. L2/L3 share
        the cold arena: the L2 span is an indexed arena view for GPU backends
        (or the dense GPU replica for CPU backends) and the L3 span is always
        an indexed arena view starting at the L2 budget.
        """
        cap = self._max_num_reqs
        l1_k_pool = self._pools["l1_k"]
        l1_v_pool = self._pools["l1_v"]
        cold_k_pool = self._pools.get("cold_k")
        cold_v_pool = self._pools.get("cold_v")
        scratch_alias = self._retention_scratch_alias
        self._layer_states = []
        for li in range(len(self._layer_names)):
            layer_states: list[SwapAttentionLayerState] = []
            for slot in range(cap):
                l1_k = l1_k_pool[li, slot]
                l1_v = l1_v_pool[li, slot]
                if cold_k_pool is not None:
                    assert cold_v_pool is not None
                    cold_k = cold_k_pool[li, slot]
                    cold_v = cold_v_pool[li, slot]
                    l2_scan = self._pools["l2_scan"][li, slot]
                    l3_scan = self._pools["l3_scan"][li, slot]
                else:
                    cold_k = cold_v = l2_scan = l3_scan = None
                if self._config.uses_l2:
                    if self._config.uses_cpu_l3:
                        l2_span = KvSpan(
                            self._pools["l2_replica_k"][li, slot],
                            self._pools["l2_replica_v"][li, slot],
                        )
                    else:
                        l2_span = KvSpan(cold_k, cold_v, 0, start=0, indices=l2_scan)
                else:
                    l2_span = KvSpan(l1_k, l1_v, 0, 0)
                if self._config.uses_l3:
                    l3_span = KvSpan(
                        cold_k,
                        cold_v,
                        0,
                        start=self._config.l2_budget,
                        indices=l3_scan,
                    )
                else:
                    l3_span = KvSpan(l1_k, l1_v, 0, 0)
                layer_states.append(
                    SwapAttentionLayerState(
                        phase=SwapAttentionPhase.PREFILLING,
                        l1_span=KvSpan(l1_k, l1_v),
                        l2_span=l2_span,
                        block_span=(
                            KvSpan(scratch_alias, scratch_alias)
                            if scratch_alias is not None
                            else KvSpan(l1_k, l1_v, 0, 0)
                        ),
                        l3_span=l3_span,
                    )
                )
            self._layer_states.append(layer_states)

    def _alloc_draft_trigger_workspaces(self) -> None:
        """Allocate the fixed gpu_async draft-trigger workspaces (Task 6).

        One ``DraftTriggerWorkspace`` per (active layer, request slot),
        backed by aliases of the canonical dense cold arena (no K/V
        allocation), plus fixed pinned CPU staging for the frozen L2/L3 scan
        and cold-position/sink metadata snapshot, per-slot GPU/pinned request
        result tensors, one CUDA boundary event, and the singleton scorer.
        Non-gpu_async backends stay fail-closed: nothing is allocated and
        every trigger entry point raises.
        """
        config = self._config
        if config.l3_backend != "gpu_async":
            return
        from vllm.v1.worker.gpu.spec_decode.swapatt_self.trigger import (
            DraftTriggerScorer,
        )

        cap = self._max_num_reqs
        l2 = config.l2_budget
        l3 = config.l3_budget
        cold_budget = l2 + l3
        device = self._pools["cold_k"].device
        scale = float(self._head_dim**-0.5)
        self._trigger_staging = {
            "l2_scan": torch.empty(l2, dtype=torch.int64, pin_memory=True),
            "l3_scan": torch.empty(l3, dtype=torch.int64, pin_memory=True),
            "cold_pos": torch.empty(cold_budget, dtype=torch.int64, pin_memory=True),
            "cold_sink": torch.empty(cold_budget, dtype=torch.bool, pin_memory=True),
        }
        self._trigger_request_results_gpu = torch.zeros(
            cap, 2, dtype=torch.int64, device=device
        )
        self._trigger_request_results_pinned = torch.zeros(
            cap, 2, dtype=torch.int64, pin_memory=True
        )
        self._trigger_boundary_event = torch.cuda.Event()
        self._draft_trigger_scorer_singleton = DraftTriggerScorer()
        if self._metrics_enabled:
            self._gpu_trace_scores_host = torch.empty(
                (len(self._layer_names), cap, cold_budget),
                dtype=torch.float32,
                pin_memory=True,
            )
            self._gpu_trace_triggers_host = torch.empty(
                (len(self._layer_names), cap),
                dtype=torch.int64,
                pin_memory=True,
            )
            draft_steps = max(1, self._max_draft_tokens)
            self._promotion_score_event_pairs = [
                [
                    [
                        (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        for _ in range(draft_steps)
                    ]
                    for _ in range(cap)
                ]
                for _ in range(len(self._layer_names))
            ]
        workspaces: list[list[DraftTriggerWorkspace]] = []
        for li in range(len(self._layer_names)):
            layer_workspaces: list[DraftTriggerWorkspace] = []
            for slot in range(cap):
                layer_workspaces.append(
                    DraftTriggerWorkspace(
                        cold_keys=self._pools["cold_k"][li, slot],
                        physical_scores=torch.empty(
                            cold_budget, dtype=torch.float32, device=device
                        ),
                        candidate_rows=torch.empty(
                            cold_budget, dtype=torch.int64, device=device
                        ),
                        candidate_positions=torch.empty(
                            cold_budget, dtype=torch.int64, device=device
                        ),
                        sink_positions=torch.empty(
                            l2, dtype=torch.int64, device=device
                        ),
                        current_l3_positions=torch.empty(
                            l3, dtype=torch.int64, device=device
                        ),
                        candidate_count=0,
                        sink_count=0,
                        l3_count=0,
                        selection=RetentionSelectionBuffers.make(
                            device, l2, l3, capacity=cold_budget
                        ),
                        score_status=torch.zeros(1, dtype=torch.int32, device=device),
                        selection_status=torch.zeros(
                            1, dtype=torch.int32, device=device
                        ),
                        trigger=torch.zeros(1, dtype=torch.int64, device=device),
                        scale=scale,
                    )
                )
            workspaces.append(layer_workspaces)
        self._draft_trigger_workspaces = workspaces

    def draft_trigger_scorer(self) -> Any:
        """Return the gpu_async singleton ``DraftTriggerScorer`` (fail-closed).

        Non-gpu_async backends never allocate the singleton and raise here,
        so an accidentally wired draft path cannot silently skip scoring.
        """
        scorer = self._draft_trigger_scorer_singleton
        if scorer is None:
            raise RuntimeError(
                "SwapAttention: draft trigger scoring requires l3_backend=gpu_async"
            )
        return scorer

    def draft_trigger_workspace(
        self, req_id: str, layer_name: str
    ) -> DraftTriggerWorkspace:
        """Return the fixed per-(layer, request) trigger workspace."""
        slot, layer_idx = self._resolve(req_id, layer_name)
        if not self._draft_trigger_workspaces:
            raise RuntimeError(
                "SwapAttention: draft trigger workspaces require l3_backend=gpu_async"
            )
        return self._draft_trigger_workspaces[layer_idx][slot]

    def cold_keys(self, req_id: str, layer_name: str) -> torch.Tensor:
        """Alias of the request/layer's canonical dense cold key arena."""
        return self.draft_trigger_workspace(req_id, layer_name).cold_keys

    def retention_buffers(
        self, req_id: str, layer_name: str
    ) -> RetentionSelectionBuffers:
        """Return the request/layer's B1 selection buffers."""
        return self.draft_trigger_workspace(req_id, layer_name).selection

    def attention_scale(self) -> float:
        return float(self._head_dim**-0.5)

    def prepare_draft_trigger_round(self, round_id: SpecRound, req_id: str) -> None:
        """Validate the frozen partition snapshot and stage one trigger round.

        Runs once after ``freeze_round`` and before the first draft layer.
        For every active layer it validates the frozen partition generation,
        reads ``l2_scan[:l2_fill]`` then ``l3_scan[:l3_fill]`` into the fixed
        pinned staging, requires unique in-range rows whose ``cold_valid``
        and ``cold_tier`` match, requires every invalid arena row's K/V to be
        zero and finite, fills the workspace candidate staging prefixes, and
        resets both statuses and the trigger. Performs no tier mutation.
        """
        if self._config.l3_backend != "gpu_async":
            raise RuntimeError(
                "SwapAttention: draft trigger scoring requires l3_backend=gpu_async"
            )
        record = self._require_round(round_id)
        if record.req_id != req_id:
            raise SwapAttentionTransactionError(
                "prepare_draft_trigger_round round/request mismatch"
            )
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise SwapAttentionTransactionError(f"no state for req_id={req_id}")
        slot, generation = entry
        if slot != round_id.request_slot or generation != round_id.request_generation:
            raise SwapAttentionTransactionError(
                "prepare_draft_trigger_round stale request generation"
            )
        staging = self._trigger_staging
        if staging is None:
            raise RuntimeError(
                "SwapAttention: draft trigger staging requires l3_backend=gpu_async"
            )
        stream = torch.cuda.current_stream()
        for layer_name, li in self._layer_idx.items():
            if (
                int(self._partition_generations[li, slot].item())
                != record.generations[layer_name]
            ):
                raise SwapAttentionTransactionError(
                    f"frozen partition generation mismatch for layer {layer_name}"
                )
            workspace = self._draft_trigger_workspaces[li][slot]
            l2_fill = int(self._pools["l2_fill"][li, slot].item())
            l3_fill = int(self._pools["l3_fill"][li, slot].item())
            cold_budget = int(workspace.cold_keys.shape[0])
            if l2_fill > staging["l2_scan"].shape[0]:
                raise SwapAttentionTransactionError("l2 scan fill out of range")
            if l3_fill > staging["l3_scan"].shape[0]:
                raise SwapAttentionTransactionError("l3 scan fill out of range")
            staging["l2_scan"][:l2_fill].copy_(
                self._pools["l2_scan"][li, slot, :l2_fill]
            )
            staging["l3_scan"][:l3_fill].copy_(
                self._pools["l3_scan"][li, slot, :l3_fill]
            )
            staging["cold_pos"].copy_(self._pools["cold_pos"][li, slot])
            staging["cold_sink"].copy_(self._pools["cold_sink"][li, slot])
            stream.synchronize()

            l2_rows = staging["l2_scan"][:l2_fill].numpy()
            l3_rows = staging["l3_scan"][:l3_fill].numpy()
            n = l2_fill + l3_fill
            rows = (
                np.concatenate([l2_rows, l3_rows])
                if n > 0
                else np.empty(0, dtype=np.int64)
            )
            if n > 0:
                if np.any(rows < 0) or np.any(rows >= cold_budget):
                    raise SwapAttentionTransactionError("scan row out of range")
                if np.unique(rows).size != n:
                    raise SwapAttentionTransactionError("duplicate scan row")
            cold_pos_np = staging["cold_pos"].numpy()
            cold_sink_np = staging["cold_sink"].numpy()
            sink_rows = np.flatnonzero(cold_sink_np)
            if sink_rows.size > 0 and not np.isin(sink_rows, rows).all():
                raise SwapAttentionTransactionError("sink row not among candidates")
            candidate_positions = (
                cold_pos_np[rows] if n > 0 else np.empty(0, dtype=np.int64)
            )
            sink_positions = (
                cold_pos_np[sink_rows]
                if sink_rows.size > 0
                else np.empty(0, dtype=np.int64)
            )
            if n > 0:
                workspace.candidate_rows[:n].copy_(torch.from_numpy(rows))
                workspace.candidate_positions[:n].copy_(
                    torch.from_numpy(candidate_positions)
                )
            workspace.sink_positions[: sink_rows.size].copy_(
                torch.from_numpy(sink_positions)
            )
            workspace.current_l3_positions[:l3_fill].copy_(staging["l3_scan"][:l3_fill])
            cold_valid_np = self._pools["cold_valid"][li, slot].numpy()
            cold_tier_np = self._pools["cold_tier"][li, slot].numpy()
            if n > 0:
                if not cold_valid_np[rows].all():
                    raise SwapAttentionTransactionError(
                        f"scan row metadata mismatch for layer {layer_name}"
                    )
                expected_tier = np.concatenate(
                    [
                        np.zeros(l2_fill, dtype=np.int8),
                        np.ones(l3_fill, dtype=np.int8),
                    ]
                )
                if np.any(cold_tier_np[rows] != expected_tier):
                    raise SwapAttentionTransactionError(
                        f"scan row metadata mismatch for layer {layer_name}"
                    )
            invalid_rows = np.flatnonzero(np.logical_not(cold_valid_np))
            if invalid_rows.size > 0:
                invalid_idx = torch.from_numpy(invalid_rows).to(
                    device=workspace.cold_keys.device
                )
                if (
                    self._pools["cold_k"][li, slot][invalid_idx].ne(0).any().item()
                    or self._pools["cold_v"][li, slot][invalid_idx].ne(0).any().item()
                ):
                    raise SwapAttentionTransactionError(
                        f"invalid arena row has non-zero K/V for layer {layer_name}"
                    )
            workspace.candidate_count = n
            workspace.sink_count = int(sink_rows.size)
            workspace.l3_count = l3_fill
            workspace.score_status.zero_()
            workspace.selection_status.zero_()
            workspace.trigger.zero_()

    def _sync_layer_phases(self, slot: int) -> None:
        if not self._layer_states:
            return
        phase = SwapAttentionPhase(int(self._phases[slot].item()))
        for layer_states in self._layer_states:
            layer_states[slot].phase = phase

    # ------------------------------------------------------------------
    # CPU async draft score pipeline
    # ------------------------------------------------------------------

    def _allocate_cpu_async_pipeline(self, executor) -> None:
        nlayers = len(self._layer_names)
        cap = self._max_num_reqs
        cold = self._config.l2_budget + self._config.l3_budget
        q_heads = self._q_heads
        head_dim = self._head_dim
        self._score_query_slots = executor.allocate_pinned(
            (nlayers, cap, 1, q_heads, head_dim), self._dtype
        )
        self._score_buf = executor.allocate_pinned((nlayers, cap, cold), torch.float32)
        self._candidate_positions = executor.allocate_pinned(
            (nlayers, cap, cold), torch.int64
        )
        self._score_sink_positions = executor.allocate_pinned(
            (nlayers, cap, self._config.l2_budget), torch.int64
        )
        self._sink_fill = torch.zeros(nlayers, cap, dtype=torch.int32)
        # Capacity covers the full cold arena PLUS displaced rows: replay
        # candidates can hold all cold rows + one displaced L1/TARGET row.
        self._score_selection = [
            [
                RetentionSelectionBuffers.make(
                    torch.device("cpu"),
                    self._config.l2_budget,
                    self._config.l3_budget,
                    cold + self.max_target_rows,
                )
                for _ in range(cap)
            ]
            for _ in range(nlayers)
        ]
        executor.first_touch(
            [
                self._score_query_slots,
                self._score_buf,
                self._candidate_positions,
                self._score_sink_positions,
            ]
        )
        self._transfer_stream = torch.cuda.Stream(device=self._device)
        self._q_ready_events = [torch.cuda.Event() for _ in range(nlayers)]
        self._d2h_done_events = [torch.cuda.Event() for _ in range(nlayers)]
        self._target_q_ready_event = torch.cuda.Event()
        self._target_d2h_done_event = (
            torch.cuda.Event(enable_timing=True)
            if self._metrics_enabled
            else torch.cuda.Event()
        )
        self._target_result_h2d_event = (
            torch.cuda.Event(enable_timing=True)
            if self._metrics_enabled
            else torch.cuda.Event()
        )
        if self._metrics_enabled:
            self._target_d2h_start_event = torch.cuda.Event(enable_timing=True)
            self._target_h2d_start_event = torch.cuda.Event(enable_timing=True)
        self._draft_step: _DraftStepState | None = None
        self._target_lease = None
        self._target_pending_l3_fill = 0
        self._cpu_prepared_rounds: set[SpecRound] = set()

    def prepare_cpu_draft_round(self, round_identity: SpecRound, req_id: str) -> None:
        """Validate one frozen CPU arena without allocating or staging K/V."""
        if self._config.l3_backend != "cpu_async":
            raise RuntimeError("CPU draft preparation requires cpu_async")
        record = self._require_round(round_identity)
        if self._req_id_to_slot.get(req_id) != (
            round_identity.request_slot,
            round_identity.request_generation,
        ):
            raise RuntimeError("CPU draft preparation request identity mismatch")
        if round_identity in self._cpu_prepared_rounds:
            raise RuntimeError("CPU draft round already prepared")
        slot = round_identity.request_slot
        cold = self._config.l2_budget + self._config.l3_budget
        for layer_name, li in self._layer_idx.items():
            mirror = self._tier_mirrors[li][slot]
            current_generation = int(self._partition_generations[li, slot].item())
            if record.generations[layer_name] != current_generation:
                raise RuntimeError("CPU draft partition generation mismatch")
            l2_fill = mirror.l2_fill
            l3_fill = mirror.l3_fill
            row_ids = mirror.l2_scan[:l2_fill] + mirror.l3_scan[:l3_fill]
            if len(set(row_ids)) != len(row_ids):
                raise RuntimeError("CPU draft scan contains duplicate arena row")
            if any(row < 0 or row >= cold for row in row_ids):
                raise RuntimeError("CPU draft scan arena row out of range")
            valid = self._pools["cold_valid"][li, slot]
            tier = self._pools["cold_tier"][li, slot]
            # Vectorized scan-metadata checks (was per-row bool()/int() over
            # up to 768 rows). Identical errors, C-speed tensor ops.
            _l2rows = torch.tensor(row_ids[:l2_fill], dtype=torch.int64)
            _l3rows = torch.tensor(row_ids[l2_fill:], dtype=torch.int64)
            if _l2rows.numel() and not bool(
                (valid[_l2rows] & (tier[_l2rows] == 0)).all()
            ):
                raise RuntimeError("CPU draft L2 scan metadata mismatch")
            if _l3rows.numel() and not bool(
                (valid[_l3rows] & (tier[_l3rows] == 1)).all()
            ):
                raise RuntimeError("CPU draft L3 scan metadata mismatch")
            # Fast path: full arenas (decode steady state) have no invalid
            # rows; skip the nonzero+selects+reductions entirely.
            if not bool(valid.all()):
                invalid_rows = torch.nonzero(~valid, as_tuple=False).flatten()
                if invalid_rows.numel():
                    invalid_k = self._pools["cold_k"][li, slot].index_select(
                        0, invalid_rows
                    )
                    invalid_v = self._pools["cold_v"][li, slot].index_select(
                        0, invalid_rows
                    )
                    if (
                        not bool(torch.isfinite(invalid_k).all())
                        or not bool(torch.isfinite(invalid_v).all())
                        or int(torch.count_nonzero(invalid_k)) != 0
                        or int(torch.count_nonzero(invalid_v)) != 0
                    ):
                        raise RuntimeError("invalid CPU arena rows must be finite zero")
        self._cpu_prepared_rounds.add(round_identity)

    def begin_draft_step(self, *, step: int, rounds: dict[str, SpecRound]) -> None:
        if self._config.l3_backend != "cpu_async":
            raise RuntimeError("SwapAttention: begin_draft_step requires cpu_async")
        if self._draft_step is not None:
            raise RuntimeError("SwapAttention: draft step already begun")
        if self._cpu_executor is None:
            raise RuntimeError("SwapAttention: CPU executor not initialized")
        self._cpu_executor.wait_score_all()
        checked: dict[str, SpecRound] = {}
        for req_id, round_identity in rounds.items():
            current = self._req_id_to_slot.get(req_id)
            expected = (
                round_identity.request_slot,
                round_identity.request_generation,
            )
            if current != expected:
                raise RuntimeError(f"SwapAttention: stale round for req_id={req_id}")
            self._require_round(round_identity)
            if round_identity not in self._cpu_prepared_rounds:
                raise RuntimeError("CPU draft round was not prepared")
            checked[req_id] = round_identity
        self._draft_step = _DraftStepState(
            step=step,
            rounds=checked,
            expectations={},
            transferred_layers=set(),
        )

    def record_query_ready(self, layer_name: str) -> None:
        li = self._layer_idx.get(layer_name)
        if li is None:
            raise RuntimeError(f"SwapAttention: layer {layer_name} is not active")
        if self._draft_step is None:
            raise RuntimeError("SwapAttention: q_ready outside a draft step")
        self._q_ready_events[li].record(torch.cuda.current_stream())

    def stage_target_partial_request(
        self,
        round_identity: SpecRound,
        req_id: str,
        layer_name: str,
        query_block: torch.Tensor,
        position_start: int,
        slot: int,
    ) -> None:
        """Stage one request of a layer's batched CPU cold partial.

        Issues the query D2H on the transfer stream WITHOUT the host sync the
        single-request path performs, and defers the accepted-query journal to
        ``flush_target_batch``: the journal reads the pinned lease buffer, so
        it may only run once that D2H has completed. The CPU workers likewise
        only need the copy visible before they read it, which the flush gates
        on ``d2h_done``.
        """
        if self._closed:
            raise RuntimeError("SwapAttention runtime is closed")
        if self._cpu_executor is None:
            raise RuntimeError("SwapAttention: CPU partial executor is not initialized")
        if self._config.l3_backend != "cpu_async":
            raise RuntimeError("stage_target_partial_request requires cpu_async")
        li = self._layer_idx.get(layer_name)
        if li is None:
            raise RuntimeError(f"SwapAttention: layer {layer_name} is not active")
        rows = query_block.shape[0]
        l3_fill = self._tier_mirrors[li][slot].l3_fill
        lease = self._cpu_executor.lease(rows, slot=slot)
        torch.cuda.current_stream().wait_event(self._target_q_ready_event)
        with torch.cuda.stream(self._transfer_stream):
            self._transfer_stream.wait_event(self._target_q_ready_event)
            if self._metrics_enabled and self._target_d2h_start_event is not None:
                self._target_d2h_start_event.record(self._transfer_stream)
            lease.query.copy_(query_block)
            self._target_d2h_done_event.record(self._transfer_stream)
        self.increment_counter(
            "target_query_d2h_bytes",
            query_block.numel() * query_block.element_size(),
        )
        self.increment_counter("target_query_rows_total", rows)
        self.increment_counter("l3_fill_layer_transaction_rows", rows * l3_fill)
        if l3_fill == 0:
            empty_partial_state_(lease.state)
        # Same host-mirror convention as the single-request path: the round
        # record's generation IS the device value for the live round, so no
        # host sync (or .item()) is needed here.
        record = self._rounds.get(round_identity)
        if record is not None and layer_name in record.generations:
            generation = record.generations[layer_name]
        else:
            generation = int(self._partition_generations[li, slot].item())
        if self._target_batch is None:
            self._target_batch = []
        self._target_batch.append(
            {
                "lease": lease,
                "slot": slot,
                "layer_name": layer_name,
                "round_identity": round_identity,
                "req_id": req_id,
                "position_start": position_start,
                "rows": rows,
                "l3_fill": l3_fill,
                "generation": generation,
                "keys": None,
                "values": None,
                "row_indices": None,
                "num_kv_groups": self._q_heads // self._kv_heads,
                "scale": self._head_dim**-0.5,
                "destination": None,
            }
        )

    def watch_target_batch(self, watched: list[PartialAttentionState]) -> None:
        """Attach the per-request result states this batch must fill."""
        if self._target_batch is None:
            raise RuntimeError("SwapAttention: no staged target batch")
        if len(watched) != len(self._target_batch):
            raise RuntimeError(
                "SwapAttention: watched states must match staged requests "
                f"({len(watched)} != {len(self._target_batch)})"
            )
        for entry, state in zip(self._target_batch, watched):
            entry["destination"] = state

    def flush_target_batch(self) -> None:
        """Publish the stage's requests as ONE CPU generation, then join it."""
        if self._target_batch is None:
            return
        entries = self._target_batch
        if _DEBUG_DROP_COLD:
            for entry in entries:
                entry["l3_fill"] = 0
        if _DEBUG_TIERS:
            _tier_fill_diag(entries)
        non_empty = [entry for entry in entries if entry["l3_fill"] != 0]
        try:
            # Gate the whole layer's query D2H here, as the score path does in
            # its worker, instead of blocking the host per request.
            self._target_d2h_done_event.synchronize()
            if self._metrics_enabled and self._target_d2h_start_event is not None:
                d2h_us = int(
                    self._target_d2h_start_event.elapsed_time(
                        self._target_d2h_done_event
                    )
                    * 1_000
                )
                self.increment_counter("query_d2h_us", d2h_us)
                self.increment_counter("query_d2h_calls", 1)
            # The accepted-query journal is a host-pinned copy of the lease
            # query, so it is only valid after the sync above. Every staged
            # request is journalled, including the empty-L3 ones: the
            # single-request path records the journal before it branches on
            # l3_fill, so an empty tier still contributes its query row.
            for entry in entries:
                self.record_target_query_journal(
                    entry["round_identity"],
                    entry["req_id"],
                    entry["layer_name"],
                    entry["lease"].query,
                    position_start=entry["position_start"],
                )
            if non_empty:
                for entry in non_empty:
                    li = self._layer_idx[entry["layer_name"]]
                    slot = entry["slot"]
                    l3_fill = entry["l3_fill"]
                    # The full (layer, slot) slab, exactly as the single-request
                    # path hands it over: `row_indices` carries l3_scan, whose
                    # physical row ids address the WHOLE slab. Slicing the slab
                    # to the L3 window first would index it twice and overflow
                    # (l3_scan holds ids past l2_budget + l3_fill).
                    entry["keys"] = self._pools["cold_k"][li, slot]
                    entry["values"] = self._pools["cold_v"][li, slot]
                    entry["row_indices"] = self.cpu_l3_row_indices(
                        li, slot, l3_fill, entry["generation"]
                    )
                task_started_ns = time.perf_counter_ns()
                try:
                    self._cpu_executor.compute_submit_batch(
                        [
                            CpuPartialWork(
                                entry["lease"],
                                entry["keys"],
                                entry["values"],
                                entry["l3_fill"],
                                entry["row_indices"],
                            )
                            for entry in non_empty
                        ],
                        non_empty[0]["num_kv_groups"],
                        non_empty[0]["scale"],
                    )
                except BaseException:
                    self.increment_counter("cpu_partial_failures")
                    raise
                self.increment_counter("cpu_partial_tasks", len(non_empty))
                self.increment_counter(
                    "target_cpu_task_us",
                    (time.perf_counter_ns() - task_started_ns) // 1_000,
                )
                self.increment_counter("target_cpu_task_calls", 1)
                wait_started_ns = time.perf_counter_ns()
                try:
                    self._cpu_executor.compute_join_batch()
                except BaseException:
                    self.increment_counter("cpu_partial_failures")
                    raise
                self.increment_counter(
                    "target_cpu_join_us",
                    (time.perf_counter_ns() - wait_started_ns) // 1_000,
                )
            # Stage every request's result on the transfer stream, then record
            # ONE event after all of them: there is a single H2D event object
            # and it must cover the whole batch.
            with torch.cuda.stream(self._transfer_stream):
                if self._metrics_enabled and self._target_h2d_start_event is not None:
                    self._target_h2d_start_event.record(self._transfer_stream)
                for entry in entries:
                    destination = entry["destination"]
                    if destination is None:
                        raise RuntimeError(
                            "SwapAttention: staged target without a destination"
                        )
                    destination.output.copy_(entry["lease"].state.output)
                    destination.lse.copy_(entry["lease"].state.lse)
                    self.increment_counter(
                        "partial_result_h2d_bytes",
                        (destination.output.numel() + destination.lse.numel()) * 4,
                    )
                    destination.is_empty = entry["l3_fill"] == 0
                self._target_result_h2d_event.record(self._transfer_stream)
        except BaseException:
            self._release_target_batch()
            raise

    def target_slot_count(self) -> int:
        """Slots the target workspace and CPU lease pool are sized for.

        Only the layer-wide cpu_async target path dispatches more than one
        request per (layer, generation), so it is the only consumer that needs
        per-slot state; every other backend allocates a single slot.
        """
        if self._config.l3_backend == "cpu_async":
            return self._max_num_reqs
        return 1

    def slot_of(self, req_id: str) -> tuple[int, int]:
        """``(slot, generation)`` for a live request; fails closed if absent."""
        key = self._req_id_to_slot.get(req_id)
        if key is None:
            raise RuntimeError(f"SwapAttention: unknown req_id {req_id}")
        return key

    def tier_mirror(self, layer_name: str, slot: int) -> _SlotTierMirror:
        """The host-side tier mirror for ``(layer, slot)``."""
        li = self._layer_idx.get(layer_name)
        if li is None:
            raise RuntimeError(f"SwapAttention: layer {layer_name} is not active")
        return self._tier_mirrors[li][slot]

    def discard_target_batch(self) -> None:
        """Drop a staged batch without publishing it.

        Used when the caller abandons the layer after staging some requests
        (an assertion or exception); the staged leases are still held by this
        runtime, so they must be handed back here.
        """
        if self._target_batch is not None:
            self._release_target_batch()

    def target_batch_supported(self) -> bool:
        """Whether the layer-wide batched target path is available.

        Requires the per-slot target workspace, the per-slot CPU lease pool,
        and the transfer stream that stages the batched query/result copies.
        """
        return (
            self._target_workspace is not None
            and self._cpu_executor is not None
            and self._transfer_stream is not None
        )

    def join_target_batch(self) -> None:
        """Release every lease of the flushed batch after its result H2D."""
        if self._target_batch is None:
            return
        wait_started_ns = time.perf_counter_ns()
        self._target_result_h2d_event.synchronize()
        self.increment_counter(
            "target_cpu_wait_us", (time.perf_counter_ns() - wait_started_ns) // 1_000
        )
        if self._metrics_enabled and self._target_h2d_start_event is not None:
            h2d_us = int(
                self._target_h2d_start_event.elapsed_time(self._target_result_h2d_event)
                * 1_000
            )
            self.increment_counter("partial_result_h2d_us", h2d_us)
            self.increment_counter("partial_result_h2d_calls", 1)
        self._release_target_batch()

    def _release_target_batch(self) -> None:
        entries = self._target_batch
        if entries is None:
            return
        executor = self._cpu_executor
        if executor is not None:
            for entry in entries:
                try:
                    executor.release(entry["lease"])
                except BaseException:
                    # Already released, or the pool is gone during teardown.
                    pass
        self._target_batch = None


    def record_target_query_ready(self) -> None:
        if self._transfer_stream is None:
            raise RuntimeError("SwapAttention: cpu_async transfer stream missing")
        self._target_q_ready_event.record(torch.cuda.current_stream())

    def enqueue_draft_score_transfers(
        self,
        layer_name: str,
        query: torch.Tensor,
        req_ids: tuple[str, ...],
        q_start_np: np.ndarray | None = None,
        num_scheduled: np.ndarray | None = None,
    ) -> None:
        li = self._layer_idx.get(layer_name)
        if li is None:
            raise RuntimeError(f"SwapAttention: layer {layer_name} is not active")
        if self._draft_step is None:
            raise RuntimeError("SwapAttention: transfer outside a draft step")
        row_bytes = self._q_heads * self._head_dim * 2
        with torch.cuda.stream(self._transfer_stream):
            self._transfer_stream.wait_event(self._q_ready_events[li])
            for i, req_id in enumerate(req_ids):
                slot, _generation = self._req_id_to_slot[req_id]
                # At draft step s every request packs s query rows; the row
                # whose hidden state yields the step-s draft logit is the
                # last row of the request's span (same index the gpu_async
                # trigger scorer uses). Callers without the packed offsets
                # (one-row-per-request unit fixtures) fall back to row i.
                if q_start_np is not None and num_scheduled is not None:
                    query_row = int(q_start_np[i]) + int(num_scheduled[i]) - 1
                else:
                    query_row = i
                self._score_query_slots[li, slot, 0].copy_(query[query_row])
            self._d2h_done_events[li].record(self._transfer_stream)
        self._draft_step.transferred_layers.add(li)
        self.increment_counter("draft_query_d2h_bytes", len(req_ids) * row_bytes)

    def _trace_zero_scores(self) -> torch.Tensor:
        """Zero-filled CPU score buffer for a scoring-free round trace step."""
        cold = self._config.l2_budget + self._config.l3_budget
        if self._trace_zero_buf is None or self._trace_zero_buf.numel() != cold:
            self._trace_zero_buf = torch.zeros(cold, dtype=torch.float32)
        return self._trace_zero_buf

    def dispatch_draft_score_jobs(self, layer_name: str) -> None:
        """Publish one arena-span score job per (request, layer).

        The job scores the frozen B2 cold arena rows ``[0, cold_budget)``;
        candidate/sink positions are compacted from ``l2_scan``/``l3_scan``
        through ``cold_pos``/``cold_sink`` into the pinned scratch with
        bounded ``index_select`` temporaries (the same indexing order the
        GPU path performs with its B2 selection buffers).

        The compaction depends only on the frozen mirror, which changes
        exclusively at commit (the partition generation bump), so its result
        is cached per ``(layer, slot)`` and reused across the K draft steps
        of one round. The query D2H is not waited on here: the transfer
        event travels with the descriptor and the consuming worker blocks on
        it, keeping the host off the critical path.
        """
        step = self._draft_step
        if step is None:
            raise RuntimeError("SwapAttention: dispatch outside a draft step")
        li = self._layer_idx.get(layer_name)
        if li is None:
            raise RuntimeError(f"SwapAttention: layer {layer_name} is not active")
        num_kv_groups = self._q_heads // self._kv_heads
        scale = self._head_dim**-0.5
        cold_rows = self._config.l2_budget + self._config.l3_budget
        publish_event = self._d2h_done_events[li]
        published = 0
        for req_id, round_identity in step.rounds.items():
            slot = round_identity.request_slot
            mirror = self._tier_mirrors[li][slot]
            l2_fill = mirror.l2_fill
            l3_fill = mirror.l3_fill
            partition_generation = int(
                self._partition_generations[li, slot].item())
            cache_key = (li, slot)
            cached = self._draft_stage_cache.get(cache_key)
            if cached is not None and cached[0] == partition_generation:
                sink_fill = cached[1]
            else:
                sink_fill = self._stage_draft_score_scan(
                    li, slot, mirror, l2_fill, l3_fill)
                self._draft_stage_cache[cache_key] = (
                    partition_generation, sink_fill)
            if cold_rows > 0:
                if step.first_score_publish_ns is None:
                    step.first_score_publish_ns = time.perf_counter_ns()
                self._cpu_executor.publish_score(
                    query=self._score_query_slots[li, slot, 0],
                    keys=self._pools["cold_k"][li, slot, :cold_rows],
                    kv_fill=cold_rows,
                    num_kv_groups=num_kv_groups,
                    scale=scale,
                    score_out=self._score_buf[li, slot, :cold_rows],
                    ready_event=publish_event,
                )
                published += 1
            step.expectations[(slot, li)] = _DraftScoreExpectation(
                req_generation=round_identity.request_generation,
                round=round_identity,
                step=step.step,
                partition_generation=partition_generation,
                cold_rows=cold_rows,
                l2_fill=l2_fill,
                l3_fill=l3_fill,
            )
        self.increment_counter("draft_score_tasks", published)

    def _stage_draft_score_scan(
        self, li: int, slot: int, mirror, l2_fill: int, l3_fill: int
    ) -> int:
        """Rebuild one (layer, slot)'s draft-score candidate/sink staging.

        Returns the sink row count. Pure mirror compaction: identical tensor
        operations and indexing order to the previous inline build.
        """
        kv_rows = l2_fill + l3_fill
        if kv_rows <= 0:
            return 0
        scans = torch.tensor(
            mirror.l2_scan[:l2_fill] + mirror.l3_scan[:l3_fill],
            dtype=torch.int64,
        )
        candidates = self._candidate_positions[li, slot, :kv_rows]
        candidates.copy_(
            self._pools["cold_pos"][li, slot].index_select(0, scans)
        )
        l2_scan_t = torch.tensor(
            mirror.l2_scan[:l2_fill], dtype=torch.int64)
        l2_sink = self._pools["cold_sink"][li, slot].index_select(0, l2_scan_t)
        sink_rows = l2_scan_t[l2_sink]
        sink_fill = int(sink_rows.shape[0])
        self._score_sink_positions[li, slot, :sink_fill].copy_(
            self._pools["cold_pos"][li, slot].index_select(0, sink_rows)
        )
        self._sink_fill[li, slot] = sink_fill
        return sink_fill

    def _barrier_layer_select(
        self, req_id: str, round_identity, slot: int, li: int,
        step,
    ) -> tuple[torch.Tensor, int]:
        """One (request, layer) of the draft-token barrier (thread-safe).

        Validates identity, compacts arena scores through the scans, runs
        the B1 stable selection into per-(layer, slot) buffers, and returns
        (scores, layer_trigger). Buffers are disjoint per (li, slot); the
        only shared mutation is counter increments (GIL-atomic).
        """
        exp = step.expectations.get((slot, li))
        if exp is None:
            raise RuntimeError(
                "SwapAttention: missing draft score result "
                f"req_id={req_id} layer={self._layer_names[li]} "
                f"round={round_identity.round_id} step={step.step}"
            )
        partition_generation = int(
            self._partition_generations[li, slot].item()
        )
        if (
            exp.req_generation != round_identity.request_generation
            or exp.round != round_identity
            or exp.step != step.step
            or exp.partition_generation != partition_generation
        ):
            self.increment_counter("stale_draft_score_discards")
            raise RuntimeError(
                f"SwapAttention: draft score identity mismatch "
                f"req_id={req_id} layer={self._layer_names[li]}"
            )
        scores = self._score_buf[li, slot, : exp.cold_rows]
        if not bool(torch.isfinite(scores).all()):
            raise RuntimeError(
                f"SwapAttention: non-finite draft score "
                f"req_id={req_id} layer={self._layer_names[li]}"
            )
        kv_rows = exp.l2_fill + exp.l3_fill
        layer_trigger = 0
        if kv_rows:
            buffers = self._score_selection[li][slot]
            mirror_b = self._tier_mirrors[li][slot]
            scans = torch.tensor(
                mirror_b.l2_scan[: exp.l2_fill]
                + mirror_b.l3_scan[: exp.l3_fill],
                dtype=torch.int64,
            )
            buffers.scores[:kv_rows].copy_(scores.index_select(0, scans))
            candidates = self._candidate_positions[li, slot, :kv_rows]
            sinks = self._score_sink_positions[
                li, slot, : int(self._sink_fill[li, slot])
            ]
            l3_view = self._candidate_positions[
                li, slot, exp.l2_fill : kv_rows
            ]
            with torch.inference_mode():
                cpu_select_retention_into(buffers, candidates, sinks, l3_view)
            layer_trigger = int(read_selection_trigger(buffers))
        return scores, layer_trigger

    def wait_draft_token_barrier(
        self, timeout: float = _SCORE_BARRIER_TIMEOUT_S
    ) -> dict[str, bool]:
        """Complete-token barrier for one cpu_async draft step.

        Waits every score descriptor published for the current step, then
        sweeps the per-(request, layer) expectations: identity validation
        (request slot/generation, round, step, layer, partition generation),
        stale discard, arena-score compaction through the scans, B1 stable
        selection per (request, layer), and a final per-request OR of layer
        trigger bits. A missing current result or a timeout aborts (raises)
        and, on timeout, poisons the pool.
        """
        if self._config.l3_backend != "cpu_async":
            raise RuntimeError("SwapAttention: draft token barrier requires cpu_async")
        step = self._draft_step
        if step is None:
            raise RuntimeError(
                "SwapAttention: draft token barrier without begin_draft_step"
            )
        if self._cpu_executor is None:
            raise RuntimeError("SwapAttention: CPU executor not initialized")
        wait_started_ns = time.perf_counter_ns()
        try:
            self._cpu_executor.wait_score_all(timeout)
            score_done_ns = time.perf_counter_ns()
            self.increment_counter(
                "draft_score_wait_us", (score_done_ns - wait_started_ns) // 1_000
            )
            if not step.expectations:
                # No draft score was published for this step (the promotion
                # trigger is bypassed), so the boundary is a uniform
                # no-trigger result. The step is still recorded in the round
                # trace so draft/proposal bookkeeping stays consistent; the
                # score/trigger digests stay at their initial (empty) state,
                # which is the truthful record of a scoring-free round.
                for round_identity in step.rounds.values():
                    self.record_round_trace_step(
                        round_identity,
                        step=step.step,
                        layer_scores=[
                            self._trace_zero_scores() for _ in self._layer_names
                        ],
                        layer_triggers=[0] * len(self._layer_names),
                    )
                self._draft_step = None
                return {req_id: False for req_id in step.rounds}
            if step.expectations and step.first_score_publish_ns is None:
                raise RuntimeError(
                    "SwapAttention: draft step published scores without a "
                    "score window start"
                )
            if step.first_score_publish_ns is not None:
                score_window_us = (score_done_ns - step.first_score_publish_ns) // 1_000
                overlap_us = max(
                    0,
                    (wait_started_ns - step.first_score_publish_ns) // 1_000,
                )
                self.increment_counter("draft_score_window_us", score_window_us)
                self.increment_counter(
                    "draft_score_overlap_us", min(overlap_us, score_window_us)
                )
                self.increment_counter("draft_score_steps", 1)
            triggers: dict[str, bool] = {}
            for req_id, round_identity in step.rounds.items():
                slot = round_identity.request_slot
                current = self._req_id_to_slot.get(req_id)
                expected = (
                    round_identity.request_slot,
                    round_identity.request_generation,
                )
                if current != expected:
                    # Removal/preemption already bumped generation and aborted
                    # the B2 round. Its completed writes cannot satisfy this step.
                    self.increment_counter("stale_draft_score_discards")
                    continue
                import concurrent.futures as _fut
                import os as _os
                try:
                    _par = int(_os.environ.get("SWAPATT_BARRIER_PAR", "0"))
                except ValueError:
                    _par = 0
                _lis = list(range(len(self._layer_names)))
                if _par <= 1:
                    _results = [self._barrier_layer_select(
                        req_id, round_identity, slot, li, step)
                        for li in _lis]
                else:
                    import torch as _torch
                    def _one(li: int):
                        with _torch.inference_mode():
                            return self._barrier_layer_select(
                                req_id, round_identity, slot, li, step)
                    with _fut.ThreadPoolExecutor(
                            max_workers=min(_par, len(_lis)),
                            thread_name_prefix="swapatt-barrier") as ex:
                        _results = list(ex.map(_one, _lis))
                triggered = False
                layer_scores: list[torch.Tensor] = []
                layer_triggers: list[int] = []
                for scores, layer_trigger in _results:
                    if layer_trigger:
                        triggered = True
                    layer_scores.append(scores)
                    layer_triggers.append(layer_trigger)
                if self._metrics_enabled:
                    self.record_round_trace_step(
                        round_identity,
                        step=step.step,
                        layer_scores=layer_scores,
                        layer_triggers=layer_triggers,
                    )
                triggers[req_id] = triggered
        except Exception as exc:
            self.increment_counter("draft_score_failures")
            if "timed out" in str(exc):
                self.increment_counter("cpu_timeout_poisons")
            for round_identity in step.rounds.values():
                if round_identity in self._rounds:
                    self.abort_round(round_identity, reason=str(exc))
            self._draft_step = None
            raise
        self._draft_step = None
        return triggers

    def drop_draft_expectations(self, slot: int) -> None:
        """Drop a slot's expectations and entries from the current draft step.

        Used by removal, preemption, abort, and slot reuse. In-flight pool
        work still completes into the pinned buffers; the next
        ``begin_draft_step`` drains it, after which the slot is reusable.
        """
        step = self._draft_step
        if step is None:
            return
        for req_id in list(step.rounds):
            if step.rounds[req_id].request_slot == slot:
                del step.rounds[req_id]
        for key in [key for key in step.expectations if key[0] == slot]:
            del step.expectations[key]

    def end_draft_step(self) -> None:
        """Clear a step after its rounds were committed, aborted, or removed."""
        self._draft_step = None

    def abort_draft_step(self, reason: str) -> None:
        """Event-safe, idempotent L2 abort of every live round in this step."""
        step = self._draft_step
        if step is None:
            return
        first_error: BaseException | None = None
        for li in step.transferred_layers:
            try:
                self._d2h_done_events[li].synchronize()
            except BaseException as exc:
                first_error = first_error or exc
        try:
            self._cpu_executor.wait_score_all()
        except BaseException as exc:
            first_error = first_error or exc
        for round_identity in step.rounds.values():
            if round_identity in self._rounds:
                self.abort_round(round_identity, reason=reason)
        self._draft_step = None
        if first_error is not None:
            raise first_error

    def abort_rounds_if_live(self, rounds: tuple[SpecRound, ...], reason: str) -> None:
        """Abort exactly the supplied identities that remain live."""
        for round_identity in rounds:
            if round_identity in self._rounds:
                self.abort_round(round_identity, reason=reason)

    def add_request(self, req_id: str) -> None:
        if self._closed:
            raise RuntimeError("SwapAttention runtime is closed")
        if req_id in self._req_id_to_slot:
            raise RuntimeError(f"SwapAttention: req_id={req_id} already added")
        if not self._free_slots:
            raise RuntimeError(
                f"SwapAttention runtime: no free slots (max {self._max_num_reqs})"
            )
        if req_id in self._pending_restarts:
            del self._pending_restarts[req_id]
            self.increment_counter("request_restarts")
        slot = self._free_slots.pop()
        with self._generation_lock:
            self._slot_generations[slot] += 1
            generation = self._slot_generations[slot]
        self._req_id_to_slot[req_id] = (slot, generation)
        active = len(self._req_id_to_slot)
        if active > self._peak_active_slots:
            self._peak_active_slots = active
        self.increment_counter("requests_added")

    def remove_request(self, req_id: str, *, preempted: bool = False) -> None:
        self._pending_restarts.pop(req_id, None)
        if preempted:
            self._remember_pending_restart(req_id)
        entry = self._req_id_to_slot.pop(req_id, None)
        if entry is None:
            return
        slot, _gen = entry

        for spec_round in [r for r in self._rounds if r.request_slot == slot]:
            self._return_overlays_to_reserved(spec_round)
            del self._rounds[spec_round]
            del self._live_round_by_slot[spec_round.request_slot]
            self.drop_round_trace(spec_round)
            self._cpu_prepared_rounds.discard(spec_round)
            self.increment_counter("rounds_aborted")
        self._live_round_by_slot.pop(slot, None)

        for key in ("l1_fill", "l1_start", "l2_fill", "l3_fill"):
            if key in self._pools:
                self._pools[key][:, slot] = 0
        for key in (
            "l1_seq",
            "cold_seq",
            "cold_pos",
            "l2_scan",
            "l3_scan",
        ):
            if key in self._pools:
                self._pools[key][:, slot] = 0
        self._mirror_reset_slot(slot)
        for key in ("cold_tier",):
            if key in self._pools:
                self._pools[key][:, slot] = 0
        for key in ("cold_valid", "cold_sink"):
            if key in self._pools:
                self._pools[key][:, slot] = False
        for key in ("l1_k", "l1_v", "cold_k", "cold_v", "l2_replica_k", "l2_replica_v"):
            if key in self._pools:
                self._pools[key][:, slot].zero_()
        for key in ("l1_mirror_k", "l1_mirror_v"):
            if key in self._pools:
                self._pools[key][:, slot].zero_()
        for _li in list(self._l1_mirror_filled.keys()):
            if _li[1] == slot:
                del self._l1_mirror_filled[_li]

        for key in ("bootstrap_query_tail",):
            if key in self._pools:
                self._pools[key][:, slot].zero_()
        for key in ("bootstrap_tail_start", "bootstrap_tail_fill"):
            if key in self._pools:
                self._pools[key][:, slot] = 0

        self._free_slots.append(slot)
        self._last_processed_tokens[slot] = 0

        for marks_dict in (self._step_layer_ready, self._step_layer_compressed):
            for layer_marks in marks_dict.values():
                layer_marks.discard(slot)

        self._phases[slot] = SwapAttentionPhase.PREFILLING.value
        self._sync_layer_phases(slot)
        self.drop_draft_expectations(slot)
        self.increment_counter("requests_removed")

    def close(self) -> None:
        """Close the executor exactly once and restore the saved ATen count."""
        if self._closed:
            return
        self._closed = True

        # The plan executors are process-lifetime; shut them down so no worker
        # thread outlives the runtime.
        for _pool in self._plan_pools.values():
            try:
                _pool.shutdown(wait=False)
            except Exception:
                pass
        self._plan_pools.clear()

        shutdown_error: BaseException | None = None
        if self._cpu_executor is not None:
            executor = self._cpu_executor
            if self._target_batch is not None:
                # A staged batch that never flushed holds leases; the pool is
                # still alive here, so release them before closing it.
                self._release_target_batch()
            if self._target_lease is not None and self._target_result_enqueued:
                # The result H2D is queued: wait it out, then release the
                # lease before the pool is closed.
                try:
                    self._target_result_h2d_event.synchronize()
                except BaseException as exc:
                    shutdown_error = shutdown_error or exc
                try:
                    executor.release(self._target_lease)
                except BaseException as exc:
                    shutdown_error = shutdown_error or exc
                self._target_lease = None
                self._target_result_enqueued = False
            try:
                executor.wait_score_all(timeout=_SCORE_BARRIER_TIMEOUT_S)
            except BaseException as exc:
                shutdown_error = shutdown_error or exc
            try:
                executor.close()
            except BaseException as exc:
                shutdown_error = shutdown_error or exc
            if self._target_lease is not None:
                # CPU computation failed or timed out before the result H2D
                # was enqueued; the pool is closed and joined, so no worker
                # can still write the lease. Release it only now.
                try:
                    executor.release(self._target_lease)
                except BaseException as exc:
                    shutdown_error = shutdown_error or exc
                self._target_lease = None
                self._target_result_enqueued = False
            self._cpu_executor = None
        self._transfer_stream = None

        self._batch_ctx = None
        self._step_layer_ready.clear()
        self._step_layer_compressed.clear()

        if self._saved_torch_threads is not None:
            try:
                torch.set_num_threads(self._saved_torch_threads)
            except Exception:
                logger.warning(
                    "SwapAttention: failed to restore torch thread count",
                    exc_info=True,
                )

        if shutdown_error is not None:
            logger.warning(
                "SwapAttention: error draining CPU partial pool at close",
                exc_info=shutdown_error,
            )

    def save_torch_threads(self, count: int) -> None:
        self._saved_torch_threads = count

    @property
    def metrics_enabled(self) -> bool:
        return self._metrics_enabled

    def record_aten_thread_state(
        self, *, before: int, active: int, forced_one: bool
    ) -> None:
        if before < 1 or active < 1:
            raise RuntimeError("SwapAttention: invalid ATen thread count")
        if forced_one and active != 1:
            raise RuntimeError("SwapAttention: ATen single-thread setting failed")
        if not forced_one and active != before:
            raise RuntimeError("SwapAttention: ATen validation control changed count")
        self._aten_threads_before_pool = before
        self._aten_threads_active = active
        self._aten_threads_forced_one = forced_one

    def get_layer_state(self, req_id: str, layer_name: str) -> SwapAttentionLayerState:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(f"SwapAttention: no state for req_id={req_id}")
        if layer_name not in self._layer_idx:
            raise RuntimeError(
                f"SwapAttention: layer {layer_name} not in active layers"
            )
        li = self._layer_idx[layer_name]
        slot, _gen = entry
        return self._layer_states[li][slot]

    # ------------------------------------------------------------------
    # Resolver and error construction
    # ------------------------------------------------------------------

    def _resolve(self, req_id: str, layer_name: str) -> tuple[int, int]:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise self.state_error(req_id, layer_name, "missing request state")
        layer_idx = self._layer_idx.get(layer_name)
        if layer_idx is None:
            raise self.state_error(req_id, layer_name, "layer is not active")
        slot, _generation = entry
        return slot, layer_idx

    def state_error(self, req_id: str, layer_name: str, detail: str) -> RuntimeError:
        entry = self._req_id_to_slot.get(req_id)
        phase = "UNKNOWN"
        if entry is not None:
            slot, _generation = entry
            phase = SwapAttentionPhase(int(self._phases[slot].item())).name
        return RuntimeError(
            f"SwapAttention: req_id={req_id} layer={layer_name} "
            f"policy={self._config.policy} phase={phase}; {detail}"
        )

    # ------------------------------------------------------------------
    # Fill accessors
    # ------------------------------------------------------------------

    def _set_fill(
        self,
        pool_name: str,
        req_id: str,
        layer_name: str,
        fill: int,
        capacity: int,
    ) -> None:
        if not 0 <= fill <= capacity:
            raise RuntimeError(
                f"SwapAttention: req_id={req_id} layer={layer_name} "
                f"{pool_name}={fill} exceeds capacity={capacity}"
            )
        slot, layer_idx = self._resolve(req_id, layer_name)
        self._pools[pool_name][layer_idx, slot] = fill
        if self._tier_mirrors:
            mirror = self._tier_mirrors[layer_idx][slot]
            setattr(mirror, pool_name, fill)

    def get_l1_fill(self, req_id: str, layer_name: str) -> int:
        slot, layer_idx = self._resolve(req_id, layer_name)
        return int(self._pools["l1_fill"][layer_idx, slot].item())

    def set_l1_fill(self, req_id: str, layer_name: str, fill: int) -> None:
        self._set_fill("l1_fill", req_id, layer_name, fill, self._config.l1_budget)

    def get_l1_start(self, req_id: str, layer_name: str) -> int:
        slot, layer_idx = self._resolve(req_id, layer_name)
        return int(self._pools["l1_start"][layer_idx, slot].item())

    def set_l1_start(self, req_id: str, layer_name: str, start: int) -> None:
        if not 0 <= start < self._config.l1_budget:
            raise RuntimeError(
                f"SwapAttention: req_id={req_id} layer={layer_name} "
                f"l1_start={start} exceeds capacity={self._config.l1_budget}"
            )
        slot, layer_idx = self._resolve(req_id, layer_name)
        self._pools["l1_start"][layer_idx, slot] = start
        if self._tier_mirrors:
            self._tier_mirrors[layer_idx][slot].l1_start = start

    def get_l2_fill(self, req_id: str, layer_name: str) -> int:
        slot, layer_idx = self._resolve(req_id, layer_name)
        return int(self._pools["l2_fill"][layer_idx, slot].item())

    def set_l2_fill(self, req_id: str, layer_name: str, fill: int) -> None:
        self._set_fill("l2_fill", req_id, layer_name, fill, self._config.l2_budget)

    def get_l3_fill(self, req_id: str, layer_name: str) -> int:
        slot, layer_idx = self._resolve(req_id, layer_name)
        return int(self._pools["l3_fill"][layer_idx, slot].item())

    def set_l3_fill(self, req_id: str, layer_name: str, fill: int) -> None:
        self._set_fill("l3_fill", req_id, layer_name, fill, self._config.l3_budget)
        self._peak_l3_fill_rows = max(self._peak_l3_fill_rows, fill)

    # ------------------------------------------------------------------
    # Bootstrap query tail and score-driven tier plan (design Section 11.3)
    # ------------------------------------------------------------------

    def capture_bootstrap_query_tail(
        self, req_id: str, layer_name: str, query_block: torch.Tensor
    ) -> None:
        """Keep the last l1_budget post-RoPE queries in a fixed ring."""
        slot, li = self._resolve(req_id, layer_name)
        tail = self._pools["bootstrap_query_tail"][li, slot]
        rows = int(query_block.shape[0])
        if rows <= 0:
            return
        capacity = int(tail.shape[0])
        if rows >= capacity:
            tail.copy_(query_block[-capacity:])
            self._pools["bootstrap_tail_start"][li, slot] = 0
            self._pools["bootstrap_tail_fill"][li, slot] = capacity
            return
        start = int(self._pools["bootstrap_tail_start"][li, slot].item())
        fill = int(self._pools["bootstrap_tail_fill"][li, slot].item())
        write = (start + fill) % capacity
        first = min(rows, capacity - write)
        tail[write : write + first].copy_(query_block[:first])
        if first < rows:
            tail[: rows - first].copy_(query_block[first:])
        overflow = max(0, fill + rows - capacity)
        self._pools["bootstrap_tail_start"][li, slot] = (start + overflow) % capacity
        self._pools["bootstrap_tail_fill"][li, slot] = min(capacity, fill + rows)

    def build_bootstrap_plan(
        self,
        req_id: str,
        layer_name: str,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        num_history: int,
        block_size: int,
    ) -> TierCommitPlan:
        import time as _tb_mod
        _tb0 = _tb_mod.perf_counter_ns()
        try:
            return self._build_bootstrap_plan_inner(
                req_id, layer_name, kv_cache, block_table, num_history, block_size
            )
        finally:
            if _PHASE_ON:
                _phase("boot_plan", _tb_mod.perf_counter_ns() - _tb0)

    def _build_bootstrap_plan_inner(
        self,
        req_id: str,
        layer_name: str,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        num_history: int,
        block_size: int,
    ) -> TierCommitPlan:
        if self._bootstrap_leased:
            raise SwapAttentionTransactionError(
                "bootstrap score workspace already leased"
            )
        self._bootstrap_leased = True
        try:
            return self._build_bootstrap_plan_leased(
                req_id,
                layer_name,
                kv_cache,
                block_table,
                num_history,
                block_size,
            )
        finally:
            self._bootstrap_leased = False

    def _build_bootstrap_plan_leased(
        self,
        req_id: str,
        layer_name: str,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        num_history: int,
        block_size: int,
    ) -> TierCommitPlan:
        slot, li = self._resolve(req_id, layer_name)
        config = self._config
        if num_history < 0:
            raise SwapAttentionTransactionError("negative bootstrap history")
        if block_size != int(kv_cache.shape[2]):
            raise SwapAttentionTransactionError("bootstrap block-size mismatch")
        if block_table.dtype != torch.int64:
            block_table = block_table.to(torch.int64)
        required_blocks = (num_history + block_size - 1) // block_size
        if required_blocks > int(block_table.numel()):
            raise SwapAttentionTransactionError("bootstrap history exceeds block table")
        l1_budget = config.l1_budget
        l1_count = min(l1_budget, num_history)
        earlier = num_history - l1_count
        tail = self._pools["bootstrap_query_tail"][li, slot]
        tail_start = int(self._pools["bootstrap_tail_start"][li, slot].item())
        nq = int(self._pools["bootstrap_tail_fill"][li, slot].item())
        if earlier > 0 and nq <= 0:
            raise SwapAttentionTransactionError(
                "bootstrap history has no captured query tail"
            )
        chunk_rows = int(self._pools["bootstrap_scores"].shape[0])
        accumulator_store = self._pools["bootstrap_scores"]
        scratch_store = self._pools["bootstrap_score_scratch"]
        score_device = accumulator_store.device
        status = self._bootstrap_status
        sinks = (
            frozenset(range(min(config.num_sink_tokens, earlier)))
            if config.uses_sink
            else frozenset()
        )
        eff_l2 = config.l2_budget if config.uses_l2 else 0
        eff_l3 = config.l3_budget if config.uses_l3 else 0
        non_sink_limit = eff_l2 + eff_l3 - len(sinks)
        if non_sink_limit < 0:
            raise SwapAttentionTransactionError(
                "bootstrap sink count exceeds cold capacity"
            )
        sink_scores: dict[int, float] = {}
        best_non_sinks: list[tuple[float, int, int]] = []

        import time as _bt_mod
        _bt0 = _bt_mod.perf_counter_ns()
        if _PHASE_ON:
            _phase("bp_chunks", 0)
        # The scorer now covers the whole retained history in one launch per
        # query row, so its score buffers must span `earlier` rows rather than
        # one chunk. They start at the chunk size the pool was sized for and
        # grow on first use of a longer history; replacing the pool entries
        # keeps the memory inventory truthful.
        needed = max(earlier, chunk_rows, 1)
        if self._pools["bootstrap_scores"].numel() < needed:
            self._pools["bootstrap_scores"] = torch.zeros(
                needed, dtype=torch.float32, device=score_device
            )
            self._pools["bootstrap_score_scratch"] = torch.zeros(
                needed, dtype=torch.float32, device=score_device
            )
            self._pools["bootstrap_scores_host"] = torch.empty(
                needed, dtype=torch.float32, pin_memory=True
            )
            if self._cpu_executor is not None:
                self._cpu_executor.first_touch(
                    [self._pools["bootstrap_scores_host"]]
                )
        accumulator_store = self._pools["bootstrap_scores"]
        scratch_store = self._pools["bootstrap_score_scratch"]
        host_store = self._pools["bootstrap_scores_host"]

        # One launch per query row spanning the WHOLE retained history, instead
        # of one per (query row, chunk). A single launch of this scorer costs
        # ~220 us no matter how many rows it scores (measured: count=1 ->
        # 226 us, count=384 -> 302 us), so `chunk_rows`-sized launches paid
        # that fixed cost once per chunk for no extra parallelism, and the same
        # held for the one D2H synchronization per chunk -- each of which waits
        # for the whole device queue. The per-(query, row) arithmetic and the
        # copy_/add_/div_ accumulation order are unchanged, so the scores are
        # bit-identical.
        if earlier > 0:
            _tk = _bt_mod.perf_counter_ns()
            for q_idx in range(nq):
                query_row = tail[(tail_start + q_idx) % tail.shape[0]]
                cuda_paged_retention_scores_into(
                    scratch_store[:earlier],
                    query_row,
                    kv_cache,
                    block_table,
                    0,
                    earlier,
                    self._head_dim**-0.5,
                    self._q_heads // self._kv_heads,
                    status,
                    check_status=False,
                )
                if q_idx == 0:
                    accumulator_store[:earlier].copy_(scratch_store[:earlier])
                else:
                    accumulator_store[:earlier].add_(scratch_store[:earlier])
            if _PHASE_ON:
                _phase("bp_kernel", _bt_mod.perf_counter_ns() - _tk)
                _phase("bp_nq_each", nq)
            accumulator_store[:earlier].div_(float(nq))

        # Single host read for the whole history. The op's default status check
        # is int(status.item()) -- a full device synchronization -- and it would
        # otherwise be paid once per query row (~130 per chunk, ~400K per
        # bootstrap), which measured as 90% of build_bootstrap_plan.
        _td = _bt_mod.perf_counter_ns()
        _tdc = _bt_mod.perf_counter_ns()
        host_store[:earlier].copy_(
            accumulator_store[:earlier], non_blocking=False
        )
        if _PHASE_ON:
            _phase("bp_d2h_copy", _bt_mod.perf_counter_ns() - _tdc)
        _tst = _bt_mod.perf_counter_ns()
        check_status_once(status, "bootstrap paged retention scores")
        if _PHASE_ON:
            _phase("bp_status", _bt_mod.perf_counter_ns() - _tst)
        # Vectorized top-k. The heap this replaces pushed every non-sink and
        # kept the best `non_sink_limit` by (score desc, position asc) -- ties
        # resolved toward the lower absolute position, which is what the
        # chunk-stability contract in test_bootstrap requires. An argsort of
        # the ascending position range reproducing that order (torch guarantees a
        # stable sort preserves input order for equal keys, including with
        # descending=True), so the retained set and the tie order are identical;
        # only the scan changes. The per-element .item() version cost ~23 ms
        # per (request, layer) -- 15% of total decode time at conc=64, where it
        # runs 4608 times over ~512 history rows each.
        n_sinks = len(sinks)
        n_non_sinks = earlier - n_sinks
        if n_non_sinks > 0:
            non_sink_scores = host_store[n_sinks:earlier]
            for position in range(n_sinks):
                sink_scores[position] = float(host_store[position].item())
            take = min(non_sink_limit, n_non_sinks)
            if take > 0:
                order = torch.argsort(
                    non_sink_scores, descending=True, stable=True
                )
                for offset in order[:take].tolist():
                    position = n_sinks + offset
                    best_non_sinks.append(
                        (float(non_sink_scores[offset].item()), -position, position)
                    )
        if _PHASE_ON:
            _phase("bp_d2h_py", _bt_mod.perf_counter_ns() - _td)
            _phase("bp_chunk_each", 1)

        if _PHASE_ON:
            _phase("bp_score_loop", _bt_mod.perf_counter_ns() - _bt0)
        _bt1 = _bt_mod.perf_counter_ns()
        compact_scores = dict(sink_scores)
        compact_scores.update(
            (position, score) for score, _neg_position, position in best_non_sinks
        )
        compact_positions = sorted(compact_scores)
        candidates = [
            CandidateRef(CandidateSource.COLD, position)
            for position in compact_positions
        ]
        if _PHASE_ON:
            _phase("bp_candidates", _bt_mod.perf_counter_ns() - _bt1)
        _bt2 = _bt_mod.perf_counter_ns()
        selection = select_retention(
            candidates,
            [compact_scores[position] for position in compact_positions],
            sinks,
            eff_l2,
            eff_l3,
            frozenset(),
        )
        if _PHASE_ON:
            _phase("bp_select", _bt_mod.perf_counter_ns() - _bt2)
        moves: list[TierMove] = []
        arena_row = 0
        for position in selection.l2_positions:
            moves.append(
                TierMove(
                    position,
                    position,
                    TierMoveSource.PAGED_SLOT,
                    position,
                    TierDisposition.L2,
                    arena_row,
                    True,
                )
            )
            arena_row += 1
        for position in selection.l3_positions:
            moves.append(
                TierMove(
                    position,
                    position,
                    TierMoveSource.PAGED_SLOT,
                    position,
                    TierDisposition.L3,
                    arena_row,
                    True,
                )
            )
            arena_row += 1
        retained_cold = set(selection.l2_positions) | set(selection.l3_positions)
        evicted_positions = [
            position for position in range(earlier) if position not in retained_cold
        ]
        for position in evicted_positions:
            moves.append(
                TierMove(
                    position,
                    position,
                    TierMoveSource.PAGED_SLOT,
                    position,
                    TierDisposition.EVICTED,
                    -1,
                    False,
                )
            )
        l1_start = (num_history - l1_count) % l1_budget
        return TierCommitPlan(
            round=SpecRound(slot, self._slot_generations[slot], 0),
            req_id=req_id,
            layer_name=layer_name,
            generation=0,
            next_generation=1,
            moves=moves,
            evicted_sequences=evicted_positions,
            new_l1_start=l1_start,
            new_l1_fill=l1_count,
            new_l2_fill=len(selection.l2_positions),
            new_l3_fill=len(selection.l3_positions),
            l1_ring_writes=[
                ((l1_start + i) % l1_budget, num_history - l1_count + i)
                for i in range(l1_count)
            ],
            l2_scan=[
                m.destination_row for m in moves if m.destination is TierDisposition.L2
            ],
            l3_scan=[
                m.destination_row for m in moves if m.destination is TierDisposition.L3
            ],
            l2_replica_rows=list(range(len(selection.l2_positions))),
        )

    def apply_bootstrap_plan(
        self,
        plan: TierCommitPlan,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
    ) -> None:
        """Copy the plan's selected paged rows into L1 and the cold arena,
        publish partition generation 1, and bind the scan descriptors."""
        from vllm.v1.attention.backends.swap_attn.ops import (
            copy_paged_range_to_gpu,
        )

        import time as _ta_mod
        _ta0 = _ta_mod.perf_counter_ns()
        if _PHASE_ON:
            _phase("boot_moves", len(plan.moves))
        layer_idx = self._layer_idx[plan.layer_name]
        slot = plan.round.request_slot
        config = self._config
        kv_heads = self._kv_heads
        head_dim = self._head_dim
        row_bytes = kv_heads * head_dim * 2 * 2
        l1_k = self._pools["l1_k"][layer_idx, slot]
        l1_v = self._pools["l1_v"][layer_idx, slot]
        l1_seq = self._pools["l1_seq"][layer_idx, slot]
        cold_k = self._pools["cold_k"][layer_idx, slot]
        cold_v = self._pools["cold_v"][layer_idx, slot]
        cold_seq = self._pools["cold_seq"][layer_idx, slot]
        cold_pos = self._pools["cold_pos"][layer_idx, slot]
        cold_tier = self._pools["cold_tier"][layer_idx, slot]
        cold_valid = self._pools["cold_valid"][layer_idx, slot]
        cold_sink = self._pools["cold_sink"][layer_idx, slot]
        l2_scan = self._pools["l2_scan"][layer_idx, slot]
        l3_scan = (
            self._pools["l3_scan"][layer_idx, slot]
            if "l3_scan" in self._pools
            else None
        )
        cpu_l3 = config.uses_cpu_l3
        sinks = self._sink_positions()

        def copy_paged_row(absolute_position: int, k_dest, v_dest) -> None:
            copy_paged_range_to_gpu(
                kv_cache,
                block_table,
                absolute_position,
                1,
                k_dest,
                v_dest,
            )

        if cpu_l3:
            scratch = self._retention_scratch
            alias = self._retention_scratch_alias
        else:
            scratch = None
            alias = None

        for move in plan.moves:
            if move.destination is TierDisposition.EVICTED:
                continue
            destination_row = move.destination_row
            cold_tier[destination_row] = (
                0 if move.destination is TierDisposition.L2 else 1
            )
            cold_seq[destination_row] = move.sequence
            cold_pos[destination_row] = move.absolute_position
            cold_valid[destination_row] = True
            cold_sink[destination_row] = move.absolute_position in sinks
            if cpu_l3:
                assert scratch is not None and alias is not None
                # One barrier per row: the gather below writes the shared
                # pinned scratch, so its host copy must not run until it lands.
                copy_paged_row(move.absolute_position, alias[0:1], alias[1:2])
                torch.cuda.synchronize()
                cold_k[destination_row].copy_(scratch[0, :kv_heads, :head_dim])
                cold_v[destination_row].copy_(scratch[1, :kv_heads, :head_dim])
                if move.destination is TierDisposition.L3:
                    self.increment_counter("l3_ingest_d2h_bytes", row_bytes)
            else:
                copy_paged_row(
                    move.absolute_position,
                    cold_k[destination_row : destination_row + 1],
                    cold_v[destination_row : destination_row + 1],
                )

        final_cold_rows = set(plan.l2_scan) | set(plan.l3_scan)
        # Vectorize the clear of non-final cold rows: the per-row loop below
        # issued 2 GPU kernels + 5 CPU writes per row (~768 rows/layer/token),
        # dominating decode (~66% of the model_runner step). One batched
        # advanced-index assignment replaces the whole loop.
        clear_rows = [
            row for row in range(cold_k.shape[0]) if row not in final_cold_rows
        ]
        if clear_rows:
            cold_k[clear_rows] = 0
            cold_v[clear_rows] = 0
            cold_seq[clear_rows] = 0
            cold_pos[clear_rows] = 0
            cold_tier[clear_rows] = 0
            cold_valid[clear_rows] = False
            cold_sink[clear_rows] = False

        l1_count = len(plan.l1_ring_writes)
        if l1_count > 0 and plan.new_l1_start + l1_count <= l1_k.shape[0]:
            copy_paged_range_to_gpu(
                kv_cache,
                block_table,
                plan.l1_ring_writes[0][1],
                l1_count,
                l1_k[plan.new_l1_start : plan.new_l1_start + l1_count],
                l1_v[plan.new_l1_start : plan.new_l1_start + l1_count],
            )
        else:
            for ring_slot, sequence in plan.l1_ring_writes:
                copy_paged_range_to_gpu(
                    kv_cache,
                    block_table,
                    sequence,
                    1,
                    l1_k[ring_slot : ring_slot + 1],
                    l1_v[ring_slot : ring_slot + 1],
                )
        for ring_slot, sequence in plan.l1_ring_writes:
            l1_seq[ring_slot] = sequence
        # NOTE: no eager mirror fill here (bootstrap GPU copies may not be
        # visible yet despite syncs; the lazy fill in _score_ring_row covers
        # bootstrap rows after streams drain).
        if plan.new_l1_fill < l1_seq.shape[0]:
            l1_seq[plan.new_l1_fill :] = 0

        self._pools["l1_start"][layer_idx, slot] = plan.new_l1_start
        self._pools["l1_fill"][layer_idx, slot] = plan.new_l1_fill
        if "l2_fill" in self._pools:
            self._pools["l2_fill"][layer_idx, slot] = plan.new_l2_fill
        if "l3_fill" in self._pools:
            self._pools["l3_fill"][layer_idx, slot] = plan.new_l3_fill
            if _DEBUG_TIERS:
                _tier_commit_diag(plan.new_l3_fill)
        l2_scan[: plan.new_l2_fill].copy_(
            torch.tensor(plan.l2_scan, dtype=torch.int64, device=l2_scan.device)
        )
        if plan.new_l2_fill < l2_scan.shape[0]:
            l2_scan[plan.new_l2_fill :] = 0
        if l3_scan is not None:
            if plan.new_l3_fill > 0:
                l3_scan[: plan.new_l3_fill].copy_(
                    torch.tensor(plan.l3_scan, dtype=torch.int64, device=l3_scan.device)
                )
            if plan.new_l3_fill < l3_scan.shape[0]:
                l3_scan[plan.new_l3_fill :] = 0
        self._mirror_apply_plan(layer_idx, slot, plan, clear_rows)

        if cpu_l3:
            replica_k = self._pools["l2_replica_k"][layer_idx, slot]
            replica_v = self._pools["l2_replica_v"][layer_idx, slot]
            for index, arena_row in enumerate(plan.l2_scan):
                replica_k[index].copy_(cold_k[arena_row])
                replica_v[index].copy_(cold_v[arena_row])
                self.increment_counter("l2_replica_h2d_bytes", row_bytes)
            if plan.new_l2_fill < replica_k.shape[0]:
                replica_k[plan.new_l2_fill :].zero_()
                replica_v[plan.new_l2_fill :].zero_()
        if cpu_l3:
            self._replica_pub_gen[layer_idx][slot] = self._slot_generations[slot]

        self._partition_generations[layer_idx, slot] = 1
        if _PHASE_ON:
            _phase("boot_apply", _ta_mod.perf_counter_ns() - _ta0)

    # ------------------------------------------------------------------
    # Phase accessors
    # ------------------------------------------------------------------

    def set_phase(self, req_id: str, phase: SwapAttentionPhase) -> None:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(f"SwapAttention: no state for req_id={req_id}")
        slot, _gen = entry
        self._phases[slot] = phase.value
        self._sync_layer_phases(slot)

    def get_phase(self, req_id: str) -> SwapAttentionPhase:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(f"SwapAttention: no state for req_id={req_id}")
        slot, _gen = entry
        phase_val = int(self._phases[slot].item())
        return SwapAttentionPhase(phase_val)

    # ------------------------------------------------------------------
    # Step management
    # ------------------------------------------------------------------

    def _remember_pending_restart(self, req_id: str) -> None:
        self._pending_restarts.pop(req_id, None)
        self._pending_restarts[req_id] = None
        while len(self._pending_restarts) > self._max_num_reqs:
            del self._pending_restarts[next(iter(self._pending_restarts))]

    def increment_counter(self, name: str, value: int = 1) -> None:
        if not self._metrics_enabled:
            return
        current = getattr(self._counters, name, None)
        if current is not None:
            setattr(self._counters, name, current + value)

    def _harvest_cpu_timing_stats(self) -> None:
        """Fold the CPU pool's worker-owned timing totals into the counters."""
        if not self._metrics_enabled:
            return
        executor = self._cpu_executor
        if executor is None:
            return
        drain = getattr(executor, "snapshot_and_drain_timing_stats", None)
        if drain is None:
            return
        for name, value in drain().items():
            self.increment_counter(name, value)

    def snapshot_and_drain_counter_deltas(self) -> dict[str, int] | None:
        if not self._metrics_enabled:
            return None
        self._harvest_cpu_timing_stats()
        counters = self._counters
        last = self._last_drained
        deltas: dict[str, int] = {}
        for field_name in (
            "requests_added",
            "requests_removed",
            "compressions_completed",
            "request_restarts",
            "mixed_prefill_decode_steps",
            "bootstrap_layer_calls",
            "compact_decode_layer_calls",
            "native_full_attn_layer_calls",
            "native_full_attn_skipped_layer_calls",
            "l3_ingest_d2h_bytes",
            "l1_eviction_d2h_bytes",
            "l2_replica_h2d_bytes",
            "target_query_d2h_bytes",
            "partial_result_h2d_bytes",
            "complete_l3_h2d_bytes",
            "complete_l3_d2h_bytes",
            "cpu_partial_tasks",
            "cpu_partial_failures",
            "target_split_attn_layer_calls",
            "journal_rows",
            "rounds_aborted",
            "rounds_committed",
            "budget_discards",
            "stale_results_discarded",
            "retention_score_calls",
            "draft_attn_layer_calls",
            "draft_l3_read_rows",
            "draft_rows_batched",
            "draft_rows_skip_config",
            "draft_rows_skip_schedule",
            "draft_rows_skip_strides",
            "draft_rows_skip_empty_hot",
            "draft_rows_skip_width",
            "draft_rows_skip_depth",
            "draft_trigger_status_d2h_bytes",
            "direct_target_tails",
            "promotion_interruptions",
            "max_k_completions",
            "draft_tokens_proposed",
            "draft_tokens_accepted",
            "draft_bypass_rounds",
            "draft_tokens_rejected",
            "evictions",
            "draft_score_tasks",
            "draft_score_failures",
            "stale_draft_score_discards",
            "draft_score_wait_us",
            "draft_score_window_us",
            "draft_score_overlap_us",
            "draft_score_steps",
            "draft_query_d2h_bytes",
            "draft_forward_us",
            "draft_forward_calls",
            "promotion_score_us",
            "promotion_score_calls",
            "target_gpu_partial_us",
            "target_gpu_partial_calls",
            "target_cpu_task_us",
            "target_cpu_task_calls",
            "target_merge_us",
            "target_merge_calls",
            "query_d2h_us",
            "query_d2h_calls",
            "partial_result_h2d_us",
            "partial_result_h2d_calls",
            "target_query_rows_total",
            "l3_fill_layer_transaction_rows",
            "strict_score_trace_d2h_bytes",
            "target_cpu_wait_us",
            "target_cpu_join_us",
            "plan_partition_us",
            "plan_replay_us",
            "plan_materialize_us",
            "mat_read_us",
            "mat_build_us",
            "plan_validate_us",
            "accept_batch_calls",
            "accept_batch_rows",
            "replay_arena_us",
            "replay_tail_us",
            "tail_maps_us",
            "tail_gather_us",
            "gather_tolist_us",
            "gather_loop_us",
            "gather_ring_us",
            "ring_copy_us",
            "ring_score_us",
            "tail_select_us",
            "cpu_timeout_poisons",
            "model_runner_step_wall_us",
            "model_runner_steps",
            "commit_sample_us",
            "commit_plan_us",
            "commit_postprocess_us",
            "commit_apply_us",
            "apply_writes_us",
            "writes_moves_us",
            "writes_meta_us",
            "writes_copy_us",
            "writes_ring_us",
            "loop_wall_us",
            "loop_plans",
            "mirror_sync_us",
            "writes_tail_us",
            "apply_replica_us",
            "replica_skipped",
            "replica_delta_rows",
            "commit_barrier_us",
            "apply_trace_us",
            "apply_release_us",
            "commit_propose_us",
            "l1_mirror_boot_rows",
            "ring_row_calls",
            "l1_mirror_dec_rows",
            "l1_mirror_fills",
            "propose_overlay_us",
            "propose_pack_us",
            "propose_begin_us",
            "propose_boundary_us",
            "propose_sample_us",
            "propose_meta_us",
            "propose_ctxbuild_us",
            "propose_fctx_us",
            "propose_tail_us",
            "propose_resolve_us",
            "propose_setup_us",
            "propose_compact_us",
        ):
            total = getattr(counters, field_name, 0)
            prev = getattr(last, field_name, 0)
            delta = max(0, total - prev)
            setattr(last, field_name, total)
            if delta != 0:
                deltas[field_name] = delta
        h2d_total = counters.complete_l3_h2d_bytes
        d2h_total = counters.complete_l3_d2h_bytes
        h2d_prev = last.complete_l3_h2d_bytes
        d2h_prev = last.complete_l3_d2h_bytes
        transfer = (h2d_total - h2d_prev) + (d2h_total - d2h_prev)
        last.complete_l3_transfer_bytes = h2d_total + d2h_total
        if transfer != 0:
            deltas["complete_l3_transfer_bytes"] = transfer
        return deltas

    def begin_step(self, batch: SwapAttentionBatchContext) -> None:
        if self._batch_ctx is not None:
            self.end_step()
        self._batch_ctx = batch
        has_prefill = any(bool(v) for v in batch.is_prefilling)
        has_decode = any(not bool(v) for v in batch.is_prefilling)
        if has_prefill and has_decode:
            self.increment_counter("mixed_prefill_decode_steps")

    def _require_current_step_request(self, req_id: str, layer_name: str) -> None:
        if self._batch_ctx is None:
            raise self.state_error(req_id, layer_name, "layer mark without begin_step")
        if req_id not in self._batch_ctx.req_ids:
            raise self.state_error(
                req_id,
                layer_name,
                "request is not in the current model step",
            )

    def mark_decode_requests_compressed(self) -> None:
        """Mark READY decode requests' layers COMPRESSED (async flow).

        The sync per-token mark only runs for 1-row direct spans
        (``_direct_decode_span``); multi-row target steps never mark, so
        the runner commits the READY -> COMPRESSED barrier uniformly for
        every READY decode request not already marked by the impl. Without
        a live step batch there is nothing to mark (``finish_step``
        enforces the barrier on real steps).
        """
        if self._batch_ctx is None:
            return
        for i, req_id in enumerate(self._batch_ctx.req_ids):
            if self._batch_ctx.is_prefilling[i]:
                continue
            entry = self._req_id_to_slot.get(req_id)
            if entry is None:
                continue
            slot, _generation = entry
            if self._phases[slot].item() != SwapAttentionPhase.READY.value:
                continue
            if any(slot in marks for marks in self._step_layer_compressed.values()):
                continue  # direct span already marked by the impl
            for layer_name in self._layer_names:
                self._record_layer_mark(
                    self._step_layer_compressed, req_id, layer_name, slot
                )

    def _record_layer_mark(
        self,
        marks: dict[str, set[int]],
        req_id: str,
        layer_name: str,
        slot: int,
    ) -> None:
        layer_marks = marks.setdefault(layer_name, set())
        if slot in layer_marks:
            raise self.state_error(
                req_id, layer_name, "duplicate layer completion mark"
            )
        layer_marks.add(slot)

    def mark_layer_ready(self, req_id: str, layer_name: str) -> None:
        self._require_current_step_request(req_id, layer_name)
        slot, _ = self._resolve(req_id, layer_name)
        if self.get_phase(req_id) is not SwapAttentionPhase.PREFILLING:
            raise self.state_error(
                req_id, layer_name, "final prefill requires PREFILLING"
            )
        self._record_layer_mark(self._step_layer_ready, req_id, layer_name, slot)

    def mark_layer_compressed(self, req_id: str, layer_name: str) -> None:
        self._require_current_step_request(req_id, layer_name)
        slot, _ = self._resolve(req_id, layer_name)
        phase = self.get_phase(req_id)
        if phase is not SwapAttentionPhase.READY:
            raise RuntimeError(
                f"SwapAttention: req_id={req_id} layer={layer_name} "
                f"policy={self._config.policy} phase={phase.name}; "
                "bootstrap requires READY"
            )
        self._record_layer_mark(self._step_layer_compressed, req_id, layer_name, slot)

    def _marked_in_every_layer(self, marks: dict[str, set[int]]) -> set[int]:
        if not self._layer_names:
            return set()
        result = set(marks.get(self._layer_names[0], set()))
        for name in self._layer_names[1:]:
            result.intersection_update(marks.get(name, set()))
        return result

    @staticmethod
    def _marked_in_any_layer(marks: dict[str, set[int]]) -> set[int]:
        return set().union(*marks.values())

    def finish_step(self) -> list[str]:
        if self._batch_ctx is None:
            raise RuntimeError("SwapAttention: finish_step without begin_step")

        ready_slots = self._marked_in_every_layer(self._step_layer_ready)
        compressed_slots = self._marked_in_every_layer(self._step_layer_compressed)
        partial_ready = self._marked_in_any_layer(self._step_layer_ready) - ready_slots
        partial_compressed = (
            self._marked_in_any_layer(self._step_layer_compressed) - compressed_slots
        )
        slot_to_req = {
            slot: req_id for req_id, (slot, _generation) in self._req_id_to_slot.items()
        }

        expected_ready: set[int] = set()
        expected_compressed: set[int] = set()
        for i, req_id in enumerate(self._batch_ctx.req_ids):
            entry = self._req_id_to_slot.get(req_id)
            if entry is None:
                raise self.state_error(
                    req_id,
                    "<request-barrier>",
                    "batch request lost runtime state",
                )
            slot, _generation = entry
            phase = self.get_phase(req_id)
            processed = int(
                self._batch_ctx.num_computed_tokens[i]
                + self._batch_ctx.num_scheduled_tokens[i]
            )
            final_prefill = bool(self._batch_ctx.is_prefilling[i]) and (
                processed >= int(self._batch_ctx.prefill_lens[i])
            )
            if final_prefill and phase is SwapAttentionPhase.PREFILLING:
                expected_ready.add(slot)
            elif not bool(self._batch_ctx.is_prefilling[i]) and (
                phase is SwapAttentionPhase.READY
            ):
                expected_compressed.add(slot)

        for slot in sorted(partial_ready | partial_compressed):
            req_id = slot_to_req[slot]
            raise self.state_error(
                req_id,
                "<request-barrier>",
                "partial active-layer completion",
            )
        for slot in sorted(expected_ready ^ ready_slots):
            req_id = slot_to_req[slot]
            raise self.state_error(
                req_id,
                "<request-barrier>",
                "missing or unexpected READY barrier",
            )
        for slot in sorted(expected_compressed ^ compressed_slots):
            req_id = slot_to_req[slot]
            raise self.state_error(
                req_id,
                "<request-barrier>",
                "missing or unexpected COMPRESSED barrier",
            )
        for slot in ready_slots:
            req_id = slot_to_req[slot]
            if self.get_phase(req_id) is not SwapAttentionPhase.PREFILLING:
                raise self.state_error(
                    req_id, "<request-barrier>", "invalid READY commit"
                )
        for slot in compressed_slots:
            req_id = slot_to_req[slot]
            if self.get_phase(req_id) is not SwapAttentionPhase.READY:
                raise self.state_error(
                    req_id,
                    "<request-barrier>",
                    "invalid COMPRESSED commit",
                )

        for slot in ready_slots:
            self._phases[slot] = SwapAttentionPhase.READY.value
            self._sync_layer_phases(slot)
        for slot in compressed_slots:
            self._phases[slot] = SwapAttentionPhase.COMPRESSED.value
            self._sync_layer_phases(slot)

        compressed_req_ids = [slot_to_req[slot] for slot in sorted(compressed_slots)]

        for i, req_id in enumerate(self._batch_ctx.req_ids):
            entry = self._req_id_to_slot.get(req_id)
            if entry is not None:
                slot, _generation = entry
                self._last_processed_tokens[slot] = int(
                    self._batch_ctx.num_computed_tokens[i]
                    + self._batch_ctx.num_scheduled_tokens[i]
                )
        self.increment_counter("compressions_completed", len(compressed_req_ids))
        self._step_layer_ready.clear()
        self._step_layer_compressed.clear()

        self._batch_ctx = None
        return compressed_req_ids

    def end_step(self) -> None:
        self._step_layer_ready.clear()
        self._step_layer_compressed.clear()
        self._batch_ctx = None

    def abort_step(self) -> None:
        self.abort_draft_step("model_step_aborted")
        if self._batch_ctx is not None:
            for req_id in self._batch_ctx.req_ids:
                entry = self._req_id_to_slot.get(req_id)
                if entry is not None:
                    slot, _generation = entry
                    self._phases[slot] = SwapAttentionPhase.INVALID.value
                    self._sync_layer_phases(slot)
        self._step_layer_ready.clear()
        self._step_layer_compressed.clear()
        self._batch_ctx = None

    # ------------------------------------------------------------------
    # Target workspace access
    # ------------------------------------------------------------------

    def acquire_target_states(self, rows: int, slot: int = 0) -> TargetAttentionStates:
        if self._target_workspace is None:
            raise RuntimeError("SwapAttention: target workspace not initialized")
        return self._target_workspace.states(rows, slot)

    def draft_rows_batched_ok(self) -> bool:
        """Whether the batched per-row draft producer can serve this config.

        The per-row producer addresses K/V by physical offset into one dense
        slab per layer, which only the CPU-L3 dense L2 replica provides; the
        indexed arena spans of the GPU-L3 backends keep the per-request
        producer.
        """
        return self._draft_rows_enabled and self._draft_workspace is not None

    def build_draft_row_layout(
        self,
        layer_idx: int,
        req_ids,
        query_start_loc,
        num_scheduled,
    ) -> tuple[int, int] | None:
        """Fill one draft step's per-row span descriptors for one layer.

        Each row is one (request, draft step) pair. The row carries its slot's
        physical base in the layer's dense slab, its L1 ring start, and both
        fill depths, so the batched producer reaches every active slot without
        slicing or copying K/V. Returns ``(rows, widest_hot_fill)``, or ``None``
        when a row has an empty hot range: that row would need its own empty
        state, which the single batched state cannot express, so the caller
        falls back to the per-request producer. Nothing is read back from the
        device -- ``widest_hot_fill`` is tracked in Python from the mirrors.
        """
        mirrors = self._tier_mirrors[layer_idx]
        host = self._draft_layout_host.numpy()
        uses_l2 = self._config.uses_l2
        l1_budget = self._config.l1_budget
        l2_budget = self._config.l2_budget if uses_l2 else 0
        rows = 0
        widest = 0
        for i, req_id in enumerate(req_ids):
            slot = self._req_id_to_slot[req_id][0]
            mirror = mirrors[slot]
            start = int(query_start_loc[i])
            count = int(num_scheduled[i])
            stop = start + count
            l1_fill = mirror.l1_fill
            l2_fill = mirror.l2_fill if uses_l2 else 0
            if l1_fill + l2_fill == 0:
                return None
            host[0, start:stop] = slot * l2_budget
            host[2, start:stop] = l2_fill
            host[3, start:stop] = slot * l1_budget
            host[4, start:stop] = mirror.l1_start
            host[5, start:stop] = l1_fill
            host[6, start:stop] = _local_row_index(count)
            host[7, start:stop] = start
            host[8, start:stop] = count
            rows = stop
            widest = max(widest, l1_fill + l2_fill)
        self._draft_layout[:, :rows].copy_(self._draft_layout_host[:, :rows])
        return rows, widest

    def release_target_states(self, slot: int = 0) -> None:
        if self._target_workspace is None:
            raise RuntimeError("SwapAttention: target workspace not initialized")
        self._target_workspace.release(slot)

    # ------------------------------------------------------------------
    # CPU partial bridge
    # ------------------------------------------------------------------

    def cpu_l3_row_indices(
        self, layer_idx: int, slot: int, l3_fill: int, generation: int
    ) -> torch.Tensor:
        """Materialized L3 logical->physical row permutation for one layer.

        The l3_scan prefix only changes when a commit advances the layer's
        generation, so the index tensor is cached on (layer, slot, generation)
        instead of being rebuilt on every layer of every round.
        """
        key = (layer_idx, slot, generation)
        cached = self._l3_row_indices_cache.get(key)
        if cached is not None and cached.numel() == l3_fill:
            return cached
        cached = torch.tensor(
            self._tier_mirrors[layer_idx][slot].l3_scan[:l3_fill], dtype=torch.int64
        )
        self._l3_row_indices_cache = {key: cached}
        return cached

    def compute_cpu_l3_partial_into(
        self,
        req_id: str,
        layer_name: str,
        query: torch.Tensor,
        destination: PartialAttentionState,
    ) -> None:
        """Compute the CPU partial state over pinned canonical L3.

        Blocking D2H query copy and H2D result copy; no streams or events.
        The CPU lease is always released in a ``finally`` block.
        """
        if self._closed:
            raise RuntimeError("SwapAttention runtime is closed")
        if self._cpu_executor is None:
            raise RuntimeError("SwapAttention: CPU partial executor is not initialized")
        slot, layer_idx = self._resolve(req_id, layer_name)
        l3_fill = int(self._pools["l3_fill"][layer_idx, slot].item())
        if l3_fill == 0:
            empty_partial_state_(destination)
            return

        self.increment_counter("target_query_rows_total", query.shape[0])
        self.increment_counter(
            "l3_fill_layer_transaction_rows", query.shape[0] * l3_fill
        )
        lease = self._cpu_executor.lease(query.shape[0])
        try:
            if self._metrics_enabled and self._sync_target_d2h_start_event is not None:
                self._sync_target_d2h_start_event.record(torch.cuda.current_stream())
            lease.query.copy_(query)
            if self._metrics_enabled and self._sync_target_d2h_end_event is not None:
                self._sync_target_d2h_end_event.record(torch.cuda.current_stream())
            self.increment_counter(
                "target_query_d2h_bytes", query.numel() * query.element_size()
            )
            torch.cuda.synchronize(query.device)
            if self._metrics_enabled and self._sync_target_d2h_end_event is not None:
                d2h_us = int(
                    self._sync_target_d2h_start_event.elapsed_time(
                        self._sync_target_d2h_end_event
                    )
                    * 1_000
                )
                self.increment_counter("query_d2h_us", d2h_us)
                self.increment_counter("query_d2h_calls", 1)

            l2_budget = self._config.l2_budget
            keys = self._pools["cold_k"][
                layer_idx, slot, l2_budget : l2_budget + l3_fill
            ]
            values = self._pools["cold_v"][
                layer_idx, slot, l2_budget : l2_budget + l3_fill
            ]
            num_kv_groups = self._q_heads // self._kv_heads
            scale = self._head_dim**-0.5
            task_started_ns = time.perf_counter_ns()
            try:
                self._cpu_executor.compute_into(
                    lease, keys, values, l3_fill, num_kv_groups, scale
                )
            except BaseException:
                self.increment_counter("cpu_partial_failures")
                raise
            self.increment_counter("cpu_partial_tasks")
            self.increment_counter(
                "target_cpu_task_us",
                (time.perf_counter_ns() - task_started_ns) // 1_000,
            )
            self.increment_counter("target_cpu_task_calls", 1)

            if self._metrics_enabled and self._sync_target_h2d_start_event is not None:
                self._sync_target_h2d_start_event.record(torch.cuda.current_stream())
            destination.output.copy_(lease.state.output)
            destination.lse.copy_(lease.state.lse)
            if self._metrics_enabled and self._sync_target_h2d_end_event is not None:
                self._sync_target_h2d_end_event.record(torch.cuda.current_stream())
            nbytes = (destination.output.numel() + destination.lse.numel()) * 4
            self.increment_counter("partial_result_h2d_bytes", nbytes)
            wait_started_ns = time.perf_counter_ns()
            torch.cuda.synchronize(destination.output.device)
            self.increment_counter(
                "target_cpu_wait_us",
                (time.perf_counter_ns() - wait_started_ns) // 1_000,
            )
            if self._metrics_enabled and self._sync_target_h2d_end_event is not None:
                h2d_us = int(
                    self._sync_target_h2d_start_event.elapsed_time(
                        self._sync_target_h2d_end_event
                    )
                    * 1_000
                )
                self.increment_counter("partial_result_h2d_us", h2d_us)
                self.increment_counter("partial_result_h2d_calls", 1)
            destination.is_empty = False
            destination.status.zero_()
            validate_partial_state_values_cuda(destination)
        finally:
            self._cpu_executor.release(lease)

    @property
    def target_result_h2d_event(self) -> torch.cuda.Event:
        return self._target_result_h2d_event

    def compute_cpu_l3_partial_async(
        self,
        round_identity: SpecRound,
        req_id: str,
        layer_name: str,
        query_block: torch.Tensor,
        position_start: int,
        destination: PartialAttentionState,
    ) -> None:
        """Streamed CPU cold-static partial attention for cpu_async target mode.

        Transfer order on the runtime transfer stream: wait ``q_ready``,
        copy the query block into the pooled lease, record ``d2h_done``;
        host-sync the event, copy the pinned query CPU-to-CPU into B2's
        accepted-query journal, then run the CPU ``partial`` job over the
        full retained L3 (``row_indices=l3_scan[:l3_fill]``, B2 P13). A
        non-empty partial copies FP32 output/LSE into ``destination`` and
        records ``result_h2d_done``. Empty L3 still journals the query and
        transfers the fixed empty-state sentinel, but dispatches no CPU task.
        """
        if self._closed:
            raise RuntimeError("SwapAttention runtime is closed")
        if self._cpu_executor is None:
            raise RuntimeError("SwapAttention: CPU partial executor is not initialized")
        if self._config.l3_backend != "cpu_async":
            raise RuntimeError("compute_cpu_l3_partial_async requires cpu_async")
        if self._target_lease is not None:
            raise RuntimeError("SwapAttention: target CPU lease already held")
        _tall0 = time.perf_counter_ns()
        import time as _cs
        _cs0 = _cs.perf_counter_ns()
        slot, li = self._resolve(req_id, layer_name)
        # Host mirror, not the pool cell: the mirror exists precisely so that
        # per-step planning does not host-sync (see _SlotTierMirror), and
        # SWAPATT_MIRROR_CHECK asserts the two agree. Reading the device here
        # forced one full device synchronisation per (request, layer) -- 200.6
        # of them per step, inside the very function whose purpose is to
        # overlap the query D2H with the GPU partials queued just before it.
        l3_fill = self._tier_mirrors[li][slot].l3_fill
        if _PHASE_ON:
            _phase("cs_l3fill", _cs.perf_counter_ns() - _cs0)
        _tlease = _cs.perf_counter_ns()
        lease = self._cpu_executor.lease(query_block.shape[0])
        self._target_lease = lease
        self._target_result_enqueued = False
        if _PHASE_ON:
            _phase("cs_lease", _cs.perf_counter_ns() - _tlease)
        _twe = _cs.perf_counter_ns()
        with torch.cuda.stream(self._transfer_stream):
            self._transfer_stream.wait_event(self._target_q_ready_event)
            if self._metrics_enabled and self._target_d2h_start_event is not None:
                self._target_d2h_start_event.record(self._transfer_stream)
            if _PHASE_ON:
                _phase("cs_we", _cs.perf_counter_ns() - _twe)
                _tcp = _cs.perf_counter_ns()
            lease.query.copy_(query_block)
            if _PHASE_ON:
                _phase("cs_copy", _cs.perf_counter_ns() - _tcp)
            self._target_d2h_done_event.record(self._transfer_stream)
        self.increment_counter(
            "target_query_d2h_bytes",
            query_block.numel() * query_block.element_size(),
        )
        self.increment_counter("target_query_rows_total", query_block.shape[0])
        self.increment_counter(
            "l3_fill_layer_transaction_rows",
            query_block.shape[0] * l3_fill,
        )
        _cs1 = _cs.perf_counter_ns()
        self._target_d2h_done_event.synchronize()
        if _PHASE_ON:
            _phase("cs_sync", _cs.perf_counter_ns() - _cs1)
        if self._metrics_enabled and self._target_d2h_start_event is not None:
            d2h_us = int(
                self._target_d2h_start_event.elapsed_time(self._target_d2h_done_event)
                * 1_000
            )
            self.increment_counter("query_d2h_us", d2h_us)
            self.increment_counter("query_d2h_calls", 1)
        _cs2 = _cs.perf_counter_ns()
        self.record_target_query_journal(
            round_identity,
            req_id,
            layer_name,
            lease.query,
            position_start=position_start,
        )
        if _PHASE_ON:
            _phase("cs_journal", _cs.perf_counter_ns() - _cs2)
        if l3_fill == 0:
            empty_partial_state_(lease.state)
            self._target_pending_l3_fill = 0
        else:
            keys = self._pools["cold_k"][li, slot]
            values = self._pools["cold_v"][li, slot]
            # l3_scan mirror (host) feeds the CPU workers; the device tensor
            # is never read here (saves one D2H per layer per round). The
            # l3_scan prefix only changes when a commit advances the layer's
            # generation, so the materialized index tensor is cached on
            # (layer, slot, generation) instead of being rebuilt on every
            # layer of every round.
            # Generation for the row-index cache key. Read it from the round
            # record, not the device tensor: `_partition_generations[li, slot]`
            # is written only by apply_bootstrap_plan (=1) and commit_barrier
            # (=record.generations + 1), so the record's value IS the device
            # value for the live round -- an invariant the CPU-draft path
            # already asserts (prepare_cpu_draft_round). Reading it with
            # .item() instead cost a full device synchronization per
            # (request, layer): measured 526 of 531 ms per plan at 16k, i.e.
            # 92% of target_total, because the host scalar read drains the
            # whole queue in front of it.
            _rec = self._rounds.get(round_identity)
            if _rec is not None and layer_name in _rec.generations:
                _gen = _rec.generations[layer_name]
                if _PHASE_ON:
                    _phase("csg_host", 1)
            else:
                _gen = int(self._partition_generations[li, slot].item())
                if _PHASE_ON:
                    _phase("csg_device", 1)
            if _mirror_check_enabled():
                _dev = int(self._partition_generations[li, slot].item())
                if _dev != _gen:
                    raise RuntimeError(
                        "partition generation host/device mismatch: "
                        "host=%d device=%d layer=%s slot=%d"
                        % (_gen, _dev, layer_name, slot)
                    )
            row_indices = self.cpu_l3_row_indices(li, slot, l3_fill, _gen)
            num_kv_groups = self._q_heads // self._kv_heads
            scale = self._head_dim**-0.5
            task_started_ns = time.perf_counter_ns()
            try:
                # Publish only: the caller overlaps the worker shards with the
                # layer's independent GPU partial attention and joins through
                # join_cpu_l3_partial_async before merging.
                self._cpu_executor.compute_submit(
                    lease,
                    keys,
                    values,
                    l3_fill,
                    num_kv_groups,
                    scale,
                    row_indices=row_indices,
                )
                if _PHASE_ON:
                    _phase("cs_submit", _cs.perf_counter_ns() - _cs1)
            except BaseException:
                self.increment_counter("cpu_partial_failures")
                # Do not release storage workers may still write after a timeout.
                # Engine-fatal teardown joins the poisoned pool before releasing it.
                raise
            self.increment_counter("cpu_partial_tasks")
            self.increment_counter(
                "target_cpu_task_us",
                (time.perf_counter_ns() - task_started_ns) // 1_000,
            )
            self.increment_counter("target_cpu_task_calls", 1)
            self._target_pending_l3_fill = l3_fill
            self._target_joined = False
            if os.environ.get("SWAPATT_PARTIAL_SYNC_JOIN") == "1":
                # Legacy ordering: complete the CPU shards before the GPU
                # partials, exactly like the pre-split compute_into.
                self._cpu_executor.compute_join(lease)
                self._target_joined = True
        self._target_result_enqueued = False

        if _PHASE_ON:
            _phase("cs_total", time.perf_counter_ns() - _tall0)

    def join_cpu_l3_partial_async(self, destination: PartialAttentionState) -> None:
        """Join the CPU shards and stage the result H2D for the merge."""
        if self._target_lease is None:
            raise RuntimeError("SwapAttention: no cpu_async target transfer in flight")
        l3_fill = self._target_pending_l3_fill
        if l3_fill != 0 and not self._target_joined:
            wait_started_ns = time.perf_counter_ns()
            try:
                self._cpu_executor.compute_join(self._target_lease)
            except BaseException:
                self.increment_counter("cpu_partial_failures")
                raise
            self.increment_counter(
                "target_cpu_join_us",
                (time.perf_counter_ns() - wait_started_ns) // 1_000,
            )
            if _PHASE_ON:
                _split = getattr(self._cpu_executor, "drain_phase_split", None)
                if _split is not None:
                    _wake, _work = _split()
                    _phase("cj_wake", _wake)
                    _phase("cj_work", _work)
        self._target_joined = False
        with torch.cuda.stream(self._transfer_stream):
            if self._metrics_enabled and self._target_h2d_start_event is not None:
                self._target_h2d_start_event.record(self._transfer_stream)
            destination.output.copy_(self._target_lease.state.output)
            destination.lse.copy_(self._target_lease.state.lse)
            self.increment_counter(
                "partial_result_h2d_bytes",
                (destination.output.numel() + destination.lse.numel()) * 4,
            )
            self._target_result_h2d_event.record(self._transfer_stream)
            self._target_result_enqueued = True
        destination.is_empty = l3_fill == 0

    def wait_target_result_h2d(self) -> None:
        """Event-safe release of the target CPU lease after the result H2D."""
        if self._target_lease is None:
            raise RuntimeError("SwapAttention: no cpu_async target transfer in flight")
        wait_started_ns = time.perf_counter_ns()
        self._target_result_h2d_event.synchronize()
        self.increment_counter(
            "target_cpu_wait_us", (time.perf_counter_ns() - wait_started_ns) // 1_000
        )
        if self._metrics_enabled and self._target_h2d_start_event is not None:
            h2d_us = int(
                self._target_h2d_start_event.elapsed_time(self._target_result_h2d_event)
                * 1_000
            )
            self.increment_counter("partial_result_h2d_us", h2d_us)
            self.increment_counter("partial_result_h2d_calls", 1)
        self._cpu_executor.release(self._target_lease)
        self._target_lease = None
        self._target_result_enqueued = False

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def _lease_bytes(self) -> int:
        executor = self._cpu_executor
        leases = getattr(executor, "_leases", None)
        if leases is None:
            return 0
        seen: set[int] = set()
        total = 0
        for lease in leases.values():
            for tensor in (
                lease.query,
                lease.state.output,
                lease.state.lse,
                lease.state.status,
            ):
                storage = tensor.untyped_storage()
                key = storage.data_ptr()
                if key not in seen:
                    seen.add(key)
                    total += storage.nbytes()
        return total

    def _target_workspace_bytes(self) -> int:
        """Unique storage bytes of every partial-attention workspace.

        Both the target workspace and the batched draft workspace are counted,
        keyed by storage pointer so the five state groups each share one output
        buffer and one LSE buffer are not double counted.
        """
        seen: set[int] = set()
        total = 0
        for workspace in (self._target_workspace, self._draft_workspace):
            if workspace is None:
                continue
            for row_states in workspace._states.values():
                for state in (
                    row_states.hot,
                    row_states.block,
                    row_states.cold,
                    row_states.gpu_union,
                    row_states.final,
                ):
                    for tensor in (state.output, state.lse, state.status):
                        storage = tensor.untyped_storage()
                        key = storage.data_ptr()
                        if key not in seen:
                            seen.add(key)
                            total += storage.nbytes()
        return total

    def _memory_inventory(self) -> dict[str, int | dict[str, int]]:
        pool_bytes: dict[str, int] = {}
        tier_bytes = 0
        gpu_bytes = 0
        pinned_bytes = 0
        for name, tensor in self._pools.items():
            nbytes = tensor.numel() * tensor.element_size()
            pool_bytes[name] = nbytes
            if name in _TIER_POOL_NAMES:
                tier_bytes += nbytes
            elif name.startswith("bootstrap_"):
                # Bootstrap score/tail buffers are a separate recorded
                # category, not part of the compact tier aggregates.
                continue
            if tensor.device.type == "cuda":
                gpu_bytes += nbytes
            elif tensor.is_pinned():
                pinned_bytes += nbytes
        bootstrap_tail_bytes = pool_bytes.get("bootstrap_query_tail", 0)
        bootstrap_tail_meta_bytes = pool_bytes.get(
            "bootstrap_tail_start", 0
        ) + pool_bytes.get("bootstrap_tail_fill", 0)
        scratch_bytes = (
            self._retention_scratch.untyped_storage().nbytes()
            if self._retention_scratch is not None
            else 0
        )
        lease_bytes = self._lease_bytes()
        return {
            "tier_pool_bytes": tier_bytes,
            "target_workspace_bytes": self._target_workspace_bytes(),
            "cpu_transfer_lease_bytes": lease_bytes,
            "retention_scratch_bytes": scratch_bytes,
            "bootstrap_chunk_rows": int(
                self._pools["bootstrap_scores"].shape[0]
                if "bootstrap_scores" in self._pools
                else 0
            ),
            "bootstrap_scores_bytes": pool_bytes.get("bootstrap_scores", 0),
            "bootstrap_score_scratch_bytes": pool_bytes.get(
                "bootstrap_score_scratch", 0
            ),
            "bootstrap_scores_host_bytes": pool_bytes.get("bootstrap_scores_host", 0),
            "bootstrap_tail_bytes": bootstrap_tail_bytes + bootstrap_tail_meta_bytes,
            "gpu_compact_pool_bytes": gpu_bytes,
            "cpu_pinned_pool_bytes": pinned_bytes + lease_bytes + scratch_bytes,
            "pool_bytes": pool_bytes,
        }

    def _journal_bytes(self) -> int:
        journal = (
            self._gpu_journal if self._gpu_journal is not None else self._cpu_journal
        )
        if journal is None:
            return 0
        return journal.numel() * journal.element_size()

    def _replay_score_bytes(self) -> int:
        total = 0
        for _arrays, _ in self._replay_cpp_tls.values():
            total += sum(a.nbytes for a in _arrays.values())
        for tensor in (
            self._replay_arena_scores,
            self._replay_row_scores,
            self._replay_status,
        ):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total

    def _inactive_layer_names(self) -> list[str]:
        if not self._layer_names or self._contract is None:
            return []
        num_layers = 28
        for key, value in self._contract.resolved_config:
            if key == "num_hidden_layers":
                num_layers = int(cast(Any, value))
        active_indices = {
            index
            for index in (parse_qwen_layer_index(name) for name in self._layer_names)
            if index is not None
        }
        suffix = "self_attn.attn"
        first_name = self._layer_names[0]
        first_index = parse_qwen_layer_index(first_name)
        if first_index is not None:
            suffix = first_name.split(f"layers.{first_index}.")[1]
        return [
            f"model.layers.{i}.{suffix}"
            for i in range(num_layers)
            if i not in active_indices
        ]

    def snapshot(self) -> dict[str, object]:
        phase_counts: dict[str, int] = {}
        for slot in range(self._max_num_reqs):
            val = int(self._phases[slot].item())
            name = SwapAttentionPhase(val).name.lower()
            phase_counts[name] = phase_counts.get(name, 0) + 1
        inventory = self._memory_inventory()
        topology = getattr(self._cpu_executor, "topology", None)
        contract = self._contract
        counters = self._counters
        self._harvest_cpu_timing_stats()
        live = self.live_counts()
        return {
            "pool_initialized": self.is_allocated,
            "model_path": contract.model_path if contract is not None else None,
            "model_config_sha256": (
                contract.config_sha256 if contract is not None else None
            ),
            "resolved_model_config": (
                dict(contract.resolved_config) if contract is not None else None
            ),
            "projection_shapes": (
                dict(contract.projection_shapes) if contract is not None else None
            ),
            "active_layer_names": list(self._layer_names),
            "inactive_layer_names": self._inactive_layer_names(),
            "active_layer_pool_indices": {
                name: index for index, name in enumerate(self._layer_names)
            },
            "active_layer_count": len(self._layer_names),
            "slot_capacity": self._max_num_reqs,
            "active_slots": len(self._req_id_to_slot),
            "peak_active_slots": self._peak_active_slots,
            "prefilling_slots": phase_counts.get("prefilling", 0),
            "ready_slots": phase_counts.get("ready", 0),
            "compressed_slots": phase_counts.get("compressed", 0),
            "max_draft_tokens": self._max_draft_tokens,
            "max_target_rows": self.max_target_rows,
            "live_counts": live,
            "live_rounds": live["rounds"],
            "live_journals": live["journals"],
            "live_target_plans": live["target_plans"],
            "live_tier_plans": live["tier_plans"],
            "live_provisional_overlays": live["overlays"],
            "live_publications": live["publications"],
            "live_leases": live["leases"],
            "live_score_tasks": live["score_tasks"],
            "live_partial_tasks": live["partial_tasks"],
            "draft_score_slot_bytes": (
                self._score_query_slots.untyped_storage().nbytes()
                if getattr(self, "_score_query_slots", None) is not None
                else 0
            ),
            "score_buffer_bytes": (
                self._score_buf.untyped_storage().nbytes()
                + self._candidate_positions.untyped_storage().nbytes()
                + self._score_sink_positions.untyped_storage().nbytes()
                if getattr(self, "_score_buf", None) is not None
                else 0
            ),
            "requested_cpu_threads": self._config.l3_cpu_threads,
            "aten_threads_before_pool": self._aten_threads_before_pool,
            "aten_threads_active": self._aten_threads_active,
            "aten_threads_forced_one": self._aten_threads_forced_one,
            "peak_l3_fill_rows": self._peak_l3_fill_rows,
            "cold_budget": (
                (self._config.l2_budget if self._config.uses_l2 else 0)
                + (self._config.l3_budget if self._config.uses_l3 else 0)
            ),
            "l2_replica_allocated": "l2_replica_k" in self._pools,
            "l3_backend": self._config.l3_backend,
            "resolved_cpu_threads": (
                topology.resolved_threads if topology is not None else None
            ),
            "resolved_cpu_ids": (
                topology.resolved_cpu_ids if topology is not None else ()
            ),
            "gpu_pci_bus_id": (
                topology.gpu_pci_bus_id if topology is not None else None
            ),
            "gpu_numa_node": (topology.gpu_numa_node if topology is not None else None),
            "cpu_affinity_pinned": (
                topology.affinity_pinned if topology is not None else None
            ),
            "cpu_topology_warnings": (
                topology.warnings if topology is not None else ()
            ),
            "target_query_d2h_bytes": counters.target_query_d2h_bytes,
            "partial_result_h2d_bytes": counters.partial_result_h2d_bytes,
            "complete_l3_h2d_bytes": counters.complete_l3_h2d_bytes,
            "complete_l3_d2h_bytes": counters.complete_l3_d2h_bytes,
            "complete_l3_transfer_bytes": (
                counters.complete_l3_h2d_bytes + counters.complete_l3_d2h_bytes
            ),
            "custom_draft_target_kv_blocks": 0,
            "tier_pool_bytes": inventory["tier_pool_bytes"],
            "target_workspace_bytes": inventory["target_workspace_bytes"],
            "cpu_transfer_lease_bytes": inventory["cpu_transfer_lease_bytes"],
            "retention_scratch_bytes": inventory["retention_scratch_bytes"],
            "journal_bytes": (self._journal_bytes() if self.is_allocated else 0),
            "replay_score_bytes": (
                self._replay_score_bytes() if self.is_allocated else 0
            ),
            "bootstrap_chunk_rows": inventory["bootstrap_chunk_rows"],
            "bootstrap_scores_bytes": inventory["bootstrap_scores_bytes"],
            "bootstrap_score_scratch_bytes": (
                inventory["bootstrap_score_scratch_bytes"]
            ),
            "bootstrap_scores_host_bytes": inventory["bootstrap_scores_host_bytes"],
            "bootstrap_tail_bytes": inventory["bootstrap_tail_bytes"],
            "gpu_compact_pool_bytes": inventory["gpu_compact_pool_bytes"],
            "cpu_pinned_pool_bytes": inventory["cpu_pinned_pool_bytes"],
            "pool_bytes": inventory["pool_bytes"],
            "counters": (
                {
                    "requests_added": counters.requests_added,
                    "requests_removed": counters.requests_removed,
                    "compressions_completed": counters.compressions_completed,
                    "request_restarts": counters.request_restarts,
                    "mixed_prefill_decode_steps": (counters.mixed_prefill_decode_steps),
                    "bootstrap_layer_calls": counters.bootstrap_layer_calls,
                    "compact_decode_layer_calls": (counters.compact_decode_layer_calls),
                    "native_full_attn_layer_calls": (
                        counters.native_full_attn_layer_calls
                    ),
                    "native_full_attn_skipped_layer_calls": (
                        counters.native_full_attn_skipped_layer_calls
                    ),
                    "l3_ingest_d2h_bytes": counters.l3_ingest_d2h_bytes,
                    "l1_eviction_d2h_bytes": counters.l1_eviction_d2h_bytes,
                    "l2_replica_h2d_bytes": counters.l2_replica_h2d_bytes,
                    "target_query_d2h_bytes": counters.target_query_d2h_bytes,
                    "partial_result_h2d_bytes": (counters.partial_result_h2d_bytes),
                    "complete_l3_h2d_bytes": counters.complete_l3_h2d_bytes,
                    "complete_l3_d2h_bytes": counters.complete_l3_d2h_bytes,
                    "complete_l3_transfer_bytes": (
                        counters.complete_l3_h2d_bytes + counters.complete_l3_d2h_bytes
                    ),
                    "cpu_partial_tasks": counters.cpu_partial_tasks,
                    "cpu_partial_failures": counters.cpu_partial_failures,
                    "target_split_attn_layer_calls": (
                        counters.target_split_attn_layer_calls
                    ),
                    "journal_rows": counters.journal_rows,
                    "rounds_aborted": counters.rounds_aborted,
                    "rounds_committed": counters.rounds_committed,
                    "budget_discards": counters.budget_discards,
                    "stale_results_discarded": (counters.stale_results_discarded),
                    "retention_score_calls": counters.retention_score_calls,
                    "promotion_interruptions": counters.promotion_interruptions,
                    "max_k_completions": counters.max_k_completions,
                    "direct_target_tails": counters.direct_target_tails,
                    "draft_tokens_proposed": counters.draft_tokens_proposed,
                    "draft_tokens_accepted": counters.draft_tokens_accepted,
                    "draft_bypass_rounds": counters.draft_bypass_rounds,
                    "draft_tokens_rejected": counters.draft_tokens_rejected,
                    "draft_attn_layer_calls": counters.draft_attn_layer_calls,
                    "draft_rows_batched": counters.draft_rows_batched,
                    "draft_rows_skip_config": counters.draft_rows_skip_config,
                    "draft_rows_skip_schedule": (
                        counters.draft_rows_skip_schedule
                    ),
                    "draft_rows_skip_strides": counters.draft_rows_skip_strides,
                    "draft_rows_skip_empty_hot": (
                        counters.draft_rows_skip_empty_hot
                    ),
                    "draft_rows_skip_width": counters.draft_rows_skip_width,
                    "draft_rows_skip_depth": counters.draft_rows_skip_depth,
                    "evictions": counters.evictions,
                    "draft_score_tasks": counters.draft_score_tasks,
                    "draft_score_failures": counters.draft_score_failures,
                    "stale_draft_score_discards": (counters.stale_draft_score_discards),
                    "draft_score_wait_us": counters.draft_score_wait_us,
                    "draft_score_window_us": counters.draft_score_window_us,
                    "draft_score_overlap_us": counters.draft_score_overlap_us,
                    "draft_score_steps": counters.draft_score_steps,
                    "draft_query_d2h_bytes": counters.draft_query_d2h_bytes,
                    "draft_forward_us": counters.draft_forward_us,
                    "draft_forward_calls": counters.draft_forward_calls,
                    "promotion_score_us": counters.promotion_score_us,
                    "promotion_score_calls": counters.promotion_score_calls,
                    "target_gpu_partial_us": counters.target_gpu_partial_us,
                    "target_gpu_partial_calls": (counters.target_gpu_partial_calls),
                    "target_cpu_task_us": counters.target_cpu_task_us,
                    "target_cpu_task_calls": counters.target_cpu_task_calls,
                    "target_merge_us": counters.target_merge_us,
                    "target_merge_calls": counters.target_merge_calls,
                    "query_d2h_us": counters.query_d2h_us,
                    "query_d2h_calls": counters.query_d2h_calls,
                    "partial_result_h2d_us": counters.partial_result_h2d_us,
                    "partial_result_h2d_calls": (counters.partial_result_h2d_calls),
                    "target_query_rows_total": counters.target_query_rows_total,
                    "l3_fill_layer_transaction_rows": (
                        counters.l3_fill_layer_transaction_rows
                    ),
                    "strict_score_trace_d2h_bytes": (
                        counters.strict_score_trace_d2h_bytes
                    ),
                    "target_cpu_wait_us": counters.target_cpu_wait_us,
                    "target_cpu_join_us": counters.target_cpu_join_us,
                    "plan_partition_us": counters.plan_partition_us,
                    "plan_replay_us": counters.plan_replay_us,
                    "plan_materialize_us": counters.plan_materialize_us,
                    "mat_read_us": counters.mat_read_us,
                    "mat_build_us": counters.mat_build_us,
                    "plan_validate_us": counters.plan_validate_us,
                    "replay_arena_us": counters.replay_arena_us,
                    "accept_batch_calls": counters.accept_batch_calls,
                    "accept_batch_rows": counters.accept_batch_rows,
                    "gather_tolist_us": counters.gather_tolist_us,
                    "gather_loop_us": counters.gather_loop_us,
                    "gather_ring_us": counters.gather_ring_us,
                    "ring_copy_us": counters.ring_copy_us,
                    "ring_score_us": counters.ring_score_us,
                    "replay_tail_us": counters.replay_tail_us,
                    "tail_maps_us": counters.tail_maps_us,
                    "tail_gather_us": counters.tail_gather_us,
                    "tail_select_us": counters.tail_select_us,
                    "cpu_timeout_poisons": counters.cpu_timeout_poisons,
                    "model_runner_step_wall_us": (counters.model_runner_step_wall_us),
                    "model_runner_steps": counters.model_runner_steps,
                    "writes_moves_us": counters.writes_moves_us,
                    "writes_meta_us": counters.writes_meta_us,
                    "writes_copy_us": counters.writes_copy_us,
                    "writes_ring_us": counters.writes_ring_us,
                    "loop_wall_us": counters.loop_wall_us,
                    "loop_plans": counters.loop_plans,
                    "mirror_sync_us": counters.mirror_sync_us,
                    "writes_tail_us": counters.writes_tail_us,
                    "commit_sample_us": counters.commit_sample_us,
                    "commit_plan_us": counters.commit_plan_us,
                    "commit_postprocess_us": counters.commit_postprocess_us,
                    "commit_apply_us": counters.commit_apply_us,
                    "apply_writes_us": counters.apply_writes_us,
                    "apply_replica_us": counters.apply_replica_us,
                    "replica_skipped": counters.replica_skipped,
                    "replica_delta_rows": counters.replica_delta_rows,
                    "commit_barrier_us": counters.commit_barrier_us,
                    "apply_trace_us": counters.apply_trace_us,
                    "apply_release_us": counters.apply_release_us,
                    "commit_propose_us": counters.commit_propose_us,
                    "l1_mirror_boot_rows": counters.l1_mirror_boot_rows,
                    "ring_row_calls": counters.ring_row_calls,
                    "l1_mirror_dec_rows": counters.l1_mirror_dec_rows,
                    "l1_mirror_fills": counters.l1_mirror_fills,
                    "propose_overlay_us": counters.propose_overlay_us,
                    "propose_pack_us": counters.propose_pack_us,
                    "propose_begin_us": counters.propose_begin_us,
                    "propose_boundary_us": counters.propose_boundary_us,
                    "propose_sample_us": counters.propose_sample_us,
                    "propose_meta_us": counters.propose_meta_us,
                    "propose_ctxbuild_us": counters.propose_ctxbuild_us,
                    "propose_fctx_us": counters.propose_fctx_us,
                    "propose_tail_us": counters.propose_tail_us,
                    "propose_resolve_us": counters.propose_resolve_us,
                    "propose_setup_us": counters.propose_setup_us,
                    "propose_compact_us": counters.propose_compact_us,
                }
                if self._metrics_enabled
                else None
            ),
            "trace": [dict(row) for row in self._round_trace],
        }

    def request_snapshot(self, req_id: str) -> dict[str, Any]:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(f"SwapAttention: no state for req_id={req_id}")
        slot, gen = entry
        phase = SwapAttentionPhase(int(self._phases[slot].item())).name
        live = self._live_round_by_slot.get(slot)
        snapshot: dict[str, Any] = {
            "phase": phase,
            "last_processed_tokens": self._last_processed_tokens[slot],
            "round_id": live.round_id if live is not None else -1,
            "proposal_length": (
                self._rounds[live].proposal_length if live is not None else 0
            ),
            "request_slot": slot,
            "request_generation": gen,
        }
        for name, li in self._layer_idx.items():
            l1_fill = (
                int(self._pools["l1_fill"][li, slot].item())
                if "l1_fill" in self._pools
                else 0
            )
            l2_fill = (
                int(self._pools["l2_fill"][li, slot].item())
                if "l2_fill" in self._pools
                else 0
            )
            l3_fill = (
                int(self._pools["l3_fill"][li, slot].item())
                if "l3_fill" in self._pools
                else 0
            )
            cold_valid = (
                int(self._pools["cold_valid"][li, slot].sum().item())
                if "cold_valid" in self._pools
                else 0
            )
            snapshot[f"fills.{name}"] = {
                "l1": l1_fill,
                "l2": l2_fill,
                "l3": l3_fill,
                "cold_valid": cold_valid,
            }
        return snapshot

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> SwapAttentionConfig:
        return self._config

    @property
    def max_target_rows(self) -> int:
        return 1 if self._max_draft_tokens == 0 else self._max_draft_tokens + 1

    @property
    def active_layer_names(self) -> list[str]:
        return list(self._layer_names)

    @property
    def is_allocated(self) -> bool:
        return len(self._pools) > 0

    @property
    def target_workspace(self):
        return self._target_workspace

    def has_request(self, req_id: str) -> bool:
        return req_id in self._req_id_to_slot

    def is_active_layer(self, layer_name: str) -> bool:
        return layer_name in self._layer_idx

    def require_layer_state(
        self, req_id: str, layer_name: str
    ) -> SwapAttentionLayerState:
        if not self.is_active_layer(layer_name):
            raise RuntimeError(
                f"SwapAttention: req_id={req_id} layer={layer_name} "
                f"policy={self._config.policy} phase=UNKNOWN; "
                "layer is not active"
            )
        try:
            return self.get_layer_state(req_id, layer_name)
        except RuntimeError as error:
            raise RuntimeError(
                f"SwapAttention: req_id={req_id} layer={layer_name} "
                f"policy={self._config.policy} phase=UNKNOWN; "
                "missing request state"
            ) from error

    # ------------------------------------------------------------------
    # Round transactions (Section 18)
    # ------------------------------------------------------------------

    def freeze_round(
        self,
        request_slot: int,
        request_generation: int,
        req_id: str | None = None,
    ) -> SpecRound:
        if request_slot < 0 or request_slot >= self._max_num_reqs:
            raise SwapAttentionTransactionError("request_slot out of range")
        if self._slot_generations[request_slot] != request_generation:
            raise SwapAttentionTransactionError(
                f"stale request generation {request_generation} != "
                f"{self._slot_generations[request_slot]}"
            )
        if request_slot in self._live_round_by_slot:
            raise SwapAttentionTransactionError(
                f"live round already exists for slot {request_slot}"
            )
        resolved_req_id = req_id or next(
            (
                request_id
                for request_id, (slot, generation) in self._req_id_to_slot.items()
                if slot == request_slot and generation == request_generation
            ),
            "",
        )
        if not resolved_req_id:
            raise SwapAttentionTransactionError("round has no live request owner")
        round_id = self._round_ids[request_slot]
        self._round_ids[request_slot] = round_id + 1
        spec_round = SpecRound(request_slot, request_generation, round_id)
        spec_round.validate()
        generations = {
            name: int(self._partition_generations[li, request_slot].item())
            for name, li in self._layer_idx.items()
        }
        self._rounds[spec_round] = _RoundRecord(
            phase=RoundPhase.FROZEN,
            req_id=resolved_req_id,
            proposal_length=0,
            generations=generations,
            journal_spans={},
            tier_plans={},
        )
        self._live_round_by_slot[request_slot] = spec_round
        if self._metrics_enabled and self._config.l3_backend in (
            "gpu_async",
            "cpu_async",
        ):
            self.begin_round_trace(spec_round)
        return spec_round

    def set_overlay(self, overlay: SlotOverlay) -> None:
        round_identity = SpecRound(
            overlay.request_slot,
            overlay.request_generation,
            overlay.round_id,
        )
        record = self._require_round(round_identity)
        if overlay.layer_name not in record.generations:
            raise SwapAttentionTransactionError("overlay layer is not active")
        if overlay.physical_slot < 0 or overlay.absolute_position < 0:
            raise SwapAttentionTransactionError("invalid overlay row identity")
        key = (
            overlay.cache_group,
            overlay.layer_name,
            overlay.absolute_position,
        )
        current = self._overlays[overlay.request_slot].get(key)
        if current is None:
            if overlay.state is not OverlayState.DRAFT and (
                overlay.state is not OverlayState.TARGET
            ):
                raise SwapAttentionTransactionError(
                    "first overlay write must be DRAFT or TARGET"
                )
            self._overlays[overlay.request_slot][key] = overlay
        else:
            if (
                current.request_generation != overlay.request_generation
                or current.round_id != overlay.round_id
                or current.physical_slot != overlay.physical_slot
            ):
                raise SwapAttentionTransactionError("overlay owner mismatch")
            apply_overlay_transition(current.state, overlay.state)
            self._overlays[overlay.request_slot][key] = overlay

    def set_proposal_length(self, req_id: str, draft_length: int) -> None:
        if not 0 <= draft_length <= self._max_draft_tokens:
            raise SwapAttentionTransactionError(
                f"proposal length {draft_length} outside [0, {self._max_draft_tokens}]"
            )
        slot, generation = self._req_id_to_slot[req_id]
        round_identity = self._live_round_by_slot.get(slot)
        if round_identity is None or round_identity.request_generation != generation:
            raise SwapAttentionTransactionError(
                "set_proposal_length before freeze_round"
            )
        record = self._require_round(round_identity)
        if record.req_id != req_id or record.phase is not RoundPhase.FROZEN:
            raise SwapAttentionTransactionError(
                "proposal length requires the request's FROZEN round"
            )
        record.proposal_length = draft_length

    def record_target_query_journal(
        self,
        round_id: SpecRound,
        req_id: str,
        layer_name: str,
        query_block: torch.Tensor,
        position_start: int,
    ) -> JournalSpan:
        record = self._require_round(round_id)
        layer_idx = self._layer_idx.get(layer_name)
        if layer_idx is None:
            raise SwapAttentionTransactionError(f"{layer_name} is not active")
        rows = query_block.shape[0]
        if rows < 1 or rows > self.max_target_rows:
            raise SwapAttentionTransactionError(
                f"journal rows {rows} outside [1, {self.max_target_rows}]"
            )
        slot = round_id.request_slot
        span = JournalSpan(
            request_slot=slot,
            request_generation=round_id.request_generation,
            round_id=round_id.round_id,
            layer_name=layer_name,
            partition_generation=record.generations[layer_name],
            position_start=position_start,
            rows=rows,
            storage_index=0,
        )
        global _JOURNAL_WRITE_DIAG_SEEN
        if _journal_diag_enabled() and not _JOURNAL_WRITE_DIAG_SEEN:
            _finite_in = int(torch.isfinite(query_block).sum())
            if _finite_in != query_block.numel():
                _JOURNAL_WRITE_DIAG_SEEN = True
                print(
                    f"[swapatt-journal-write-diag] layer_idx={layer_idx} "
                    f"slot={slot} position_start={position_start} rows={rows} "
                    f"finite_cells={_finite_in}/{query_block.numel()} "
                    f"source={getattr(query_block, 'device', None)} "
                    f"round={round_id.round_id}",
                    flush=True,
                )
        global _JOURNAL_MAG_BUCKET
        if _journal_diag_enabled():
            _bucket = position_start // 16384
            if _bucket != _JOURNAL_MAG_BUCKET:
                _JOURNAL_MAG_BUCKET = _bucket
                _fin = torch.nan_to_num(query_block, nan=0.0, posinf=0.0, neginf=0.0)
                print(
                    f"[swapatt-query-mag] position_start={position_start} "
                    f"absmax={float(_fin.abs().max()):.4g} "
                    f"bad_cells={query_block.numel() - int(torch.isfinite(query_block).sum())}"
                    f"/{query_block.numel()} layer_idx={layer_idx}",
                    flush=True,
                )
        journal = (
            self._gpu_journal if self._gpu_journal is not None else self._cpu_journal
        )
        assert journal is not None
        region = journal[layer_idx, slot, :rows]
        region.copy_(query_block)
        span = replace(span, storage_index=0)
        record.journal_spans[layer_name] = span
        self.increment_counter("journal_rows", rows)
        return span

    def build_target_commit_plan(
        self,
        round_id: SpecRound,
        input_batch,
        sampler_output,
        slot_mapping: torch.Tensor,
    ) -> TargetCommitPlan:
        record = self._require_round(round_id)
        if record.phase is not RoundPhase.FROZEN:
            raise SwapAttentionTransactionError("target plan requires a FROZEN round")
        if sampler_output.num_rejected is None:
            raise SwapAttentionTransactionError(
                "SamplerOutput.num_rejected is required"
            )
        req_ids = list(input_batch.req_ids)
        if req_ids.count(record.req_id) != 1:
            raise SwapAttentionTransactionError(
                "round request must appear exactly once in InputBatch"
            )
        req_index = req_ids.index(record.req_id)
        all_query_lens = np.diff(input_batch.query_start_loc_np).astype(np.int32)
        all_num_rejected = sampler_output.num_rejected.cpu().numpy().astype(np.int32)
        if all_num_rejected.shape != (len(req_ids),):
            raise SwapAttentionTransactionError(
                "num_rejected must be shaped [num_reqs]"
            )
        query_len = int(all_query_lens[req_index])
        if query_len < record.proposal_length + 1:
            raise SwapAttentionTransactionError(
                "target rows must cover proposal_length + 1"
            )
        rejected = int(all_num_rejected[req_index])
        if rejected < 0 or rejected > query_len - 1:
            raise SwapAttentionTransactionError("invalid num_rejected")
        accepted_count = query_len - rejected
        if accepted_count > record.proposal_length + 1:
            raise SwapAttentionTransactionError(
                "accepted prefix exceeds proposal_length + 1"
            )
        start = int(input_batch.query_start_loc_np[req_index])
        end = int(input_batch.query_start_loc_np[req_index + 1])
        positions = input_batch.positions[start:end].cpu().numpy().astype(np.int64)
        slots = slot_mapping[start:end].cpu().numpy().astype(np.int64)
        if positions.shape != (query_len,) or slots.shape != (query_len,):
            raise SwapAttentionTransactionError("target row slice mismatch")
        if query_len > 1 and not np.all(np.diff(positions) == 1):
            raise SwapAttentionTransactionError("target positions not contiguous")
        if np.any(slots < 0):
            raise SwapAttentionTransactionError("target contains PAD slot")
        query_lens = np.asarray([query_len], dtype=np.int32)
        num_rejected = np.asarray([rejected], dtype=np.int32)
        accepted = query_lens - num_rejected
        accepted_count = int(accepted[0])
        kinds = np.full(query_len, int(TargetRowKind.REJECTED_DRAFT), dtype=np.int8)
        kinds[0] = int(TargetRowKind.MANDATORY)
        if accepted_count > 1:
            kinds[1:accepted_count] = int(TargetRowKind.ACCEPTED_DRAFT)
        bonus = np.asarray(
            [int(positions[-1]) + 1 if rejected == 0 else -1],
            dtype=np.int64,
        )
        plan = TargetCommitPlan(
            round=round_id,
            req_ids=[record.req_id],
            request_slots=[round_id.request_slot],
            query_lens=query_lens,
            num_rejected=num_rejected,
            accepted_target_input_counts=accepted,
            row_kinds=kinds,
            absolute_positions=positions,
            physical_slots=slots,
            bonus_positions=bonus,
        )
        plan.validate()
        self._validate_journals_cover_plan(record, plan)
        record.target_plan = plan
        record.phase = RoundPhase.PLANNED
        return plan

    def build_tier_commit_plans(
        self, round_id: SpecRound, req_id: str, layer_names: list[str],
        max_workers: int = 0,
    ) -> list[TierCommitPlan]:
        """Build one round's tier plans across layers, optionally threaded.

        Per-layer builders touch disjoint (layer, slot) state plus the
        shared read-only round record; the shared arena/row scratch is
        indexed per (layer, slot) and never aliased across layers. Order
        is preserved (plans[i] matches layer_names[i]) so validation and
        error precedence are identical to the serial loop. max_workers<=1
        (or unset SWAPATT_PLAN_PAR) keeps the serial path.
        """
        import concurrent.futures as _fut
        import os as _os

        if max_workers == 0:
            try:
                max_workers = int(_os.environ.get("SWAPATT_PLAN_PAR", "0"))
            except ValueError:
                max_workers = 0
        if max_workers <= 1 or len(layer_names) <= 1:
            return [self.build_tier_commit_plan(round_id, req_id, ln)
                    for ln in layer_names]
        workers = min(max_workers, len(layer_names))
        import torch as _torch
        ex = self._plan_pool(workers)
        def _one(ln: str):
            with _torch.inference_mode():
                return self.build_tier_commit_plan(round_id, req_id, ln)
        return list(ex.map(_one, layer_names))

    def _plan_pool(self, workers: int):
        """Persistent plan-executor for the commit phase.

        ``build_tier_commit_plans`` runs once per (request) and used to create
        and tear down a ThreadPoolExecutor every call -- at concurrency that is
        one pool lifecycle per request per round (8 at conc=8), each spinning up
        fresh threads that then contend for the GIL with the rest of the round.
        Reusing one pool per worker count removes the setup/teardown from the
        commit path. Layers are disjoint (layer, slot) state, so sharing a pool
        across requests is safe.
        """
        import concurrent.futures as _fut
        pool = self._plan_pools.get(workers)
        if pool is None:
            pool = _fut.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="swapatt-plan")
            self._plan_pools[workers] = pool
        return pool

    def build_tier_commit_plan(
        self, round_id: SpecRound, req_id: str, layer_name: str
    ) -> TierCommitPlan:
        record = self._require_round(round_id)
        assert record.tier_plans is not None
        if req_id != record.req_id:
            raise SwapAttentionTransactionError("tier plan request mismatch")
        if layer_name not in record.generations:
            raise SwapAttentionTransactionError("tier plan layer is not active")
        if layer_name in (record.tier_plans or {}):
            raise SwapAttentionTransactionError("duplicate tier plan for layer")
        target = record.target_plan
        if target is None:
            span = record.journal_spans.get(layer_name)
            if record.phase is not RoundPhase.FROZEN or span is None:
                raise SwapAttentionTransactionError(
                    "build_tier_commit_plan before build_target_commit_plan"
                )
            accepted_inputs = [
                AcceptedInputRef(index, span.position_start + index)
                for index in range(span.rows)
            ]
        else:
            if record.phase is not RoundPhase.PLANNED:
                raise SwapAttentionTransactionError(
                    "tier plan requires a PLANNED target plan"
                )
            accepted_inputs = self._accepted_input_refs(target, req_id)
            # A chunked-prefill round names one accepted row per scheduled
            # token, but the accepted-query journal only holds the rows staged
            # for this round's target attention (K+1 at decode, nothing new on
            # a prefill chunk). Rows past the journal were never received, so
            # they are not part of the score set: fall back to the journalled
            # rows, the same set the journal-only flow above uses.
            _span0 = record.journal_spans.get(layer_name)
            if _span0 is not None and any(
                ref.index >= _span0.rows for ref in accepted_inputs
            ):
                accepted_inputs = [
                    AcceptedInputRef(index, _span0.position_start + index)
                    for index in range(_span0.rows)
                ]
        if not accepted_inputs:
            raise SwapAttentionTransactionError("no accepted rows for request")
        layer_idx = self._layer_idx[layer_name]
        slot = round_id.request_slot
        _tpart = time.perf_counter_ns()
        partition = self._current_partition(
            layer_idx, slot, record.generations[layer_name]
        )
        if self._metrics_enabled:
            self.increment_counter(
                "plan_partition_us",
                (time.perf_counter_ns() - _tpart) // 1_000)
        if _PHASE_ON:
            _phase("cp_partition", time.perf_counter_ns() - _tpart)
        sink_positions = self._sink_positions() & (
            set(partition.l2_positions) | set(partition.l3_positions)
        )
        # Sink protection applies only to the cold rows the selection
        # actually sees: a pre-bootstrap cold arena (first async commit,
        # journal-only sync flow) has no sink rows to protect yet.
        # Accept-batch prescore: score every accepted query's cold arena in
        # one native dispatch (A accepts x 768 rows, collapse(2) parallel).
        # Each replay step then reuses its row without dispatching. Env-gated
        # (SWAPATT_ACCEPT_BATCH=1 default); falls back to serial dispatches.
        # Bit-identical: same per-(accept,row) accumulation (parity-tested).
        import os as _os_ab
        _ab_on = _os_ab.environ.get("SWAPATT_ACCEPT_BATCH", "1") == "1"
        _ab_rows: torch.Tensor | None = None
        if _ab_on and self._config.uses_cpu_l3 and len(accepted_inputs) > 1:
            try:
                _journal = (
                    self._gpu_journal
                    if self._gpu_journal is not None else self._cpu_journal
                )
                _keys = self._pools["cold_k"][layer_idx, slot]
                _cold_n = int(_keys.shape[0])
                if _journal is not None and _cold_n > 0:
                    _qlist = []
                    _ok = True
                    for _ai in accepted_inputs:
                        _qr = _journal[layer_idx, slot, _ai.index]
                        if _qr.device.type != "cpu":
                            _qr = _qr.cpu()
                        if _qr.dtype != torch.float16:
                            _qr = _qr.half()
                        _qlist.append(_qr.contiguous())
                        _span = record.journal_spans.get(layer_name)
                        if _span is None or _ai.index < 0 or _ai.index >= _span.rows:
                            _ok = False
                            break
                    if _ok:
                        _ab_q = torch.stack(_qlist)
                        _diag_op_input("prescore", _ab_q)
                        _ab_rows = torch.empty(
                            (len(_qlist), _cold_n), dtype=torch.float32,
                            device="cpu")
                        torch.ops._C.swapatt_cpu_retention_scores_accept_batch(
                            _ab_q, _keys.cpu().contiguous(), _ab_rows,
                            _cold_n, float(self._head_dim ** -0.5),
                            self._q_heads // self._kv_heads)
                        _gen = record.generations[layer_name]
                        for _k, _ai in enumerate(accepted_inputs):
                            self._prescored_arenas[
                                (slot, layer_name, _ai.index)] = (
                                    _gen, _ab_rows[_k])
                        if self._metrics_enabled:
                            self.increment_counter("accept_batch_calls", 1)
                            self.increment_counter(
                                "accept_batch_rows", len(_qlist))
            except Exception:
                _ab_rows = None
        selector = ArenaReplayScoreSelector(self, req_id, layer_name)
        _bind_span = record.journal_spans.get(layer_name)
        _journal = (
            self._gpu_journal if self._gpu_journal is not None else self._cpu_journal
        )
        if _bind_span is not None and _journal is not None:
            selector.bind(
                record, _bind_span, _journal, layer_idx, slot)
        _treplay = time.perf_counter_ns()
        _l2b = self._config.l2_budget if self._config.uses_l2 else 0
        _l3b = self._config.l3_budget if self._config.uses_l3 else 0
        if self._config.uses_cpu_l3 and _cpp_replay_enabled():
            # Native ordered replay: the whole (request, layer) plan step in one
            # call instead of ~110 Python candidate objects per accepted row.
            # SWAPATT_CPP_REPLAY=0 restores the Python replay.
            result = self._replay_tier_plan_cpp(
                record,
                layer_name,
                layer_idx,
                slot,
                partition,
                accepted_inputs,
                sink_positions,
                self._config.l1_budget,
                _l2b,
                _l3b,
            )
        else:
            result = replay_accepted_queries(
                partition,
                accepted_inputs,
                selector,
                self._config.l1_budget,
                _l2b,
                _l3b,
                sink_positions,
            )
        if self._metrics_enabled:
            self.increment_counter(
                "plan_replay_us",
                (time.perf_counter_ns() - _treplay) // 1_000)
        if _PHASE_ON:
            _phase("cp_replay", time.perf_counter_ns() - _treplay)
        _tmat = time.perf_counter_ns()
        plan = self._plan_from_replay(
            record, req_id, layer_name, target, result, round_id, accepted_inputs
        )
        if self._metrics_enabled:
            self.increment_counter(
                "plan_materialize_us",
                (time.perf_counter_ns() - _tmat) // 1_000)
        if _PHASE_ON:
            _phase("cp_materialize", time.perf_counter_ns() - _tmat)
        _tval = time.perf_counter_ns()
        plan.validate()
        plan.validate_unique_dispositions(
            self._config.l1_budget,
            self._config.l2_budget,
            self._config.l3_budget,
        )
        if self._metrics_enabled:
            self.increment_counter(
                "plan_validate_us",
                (time.perf_counter_ns() - _tval) // 1_000)
        if _PHASE_ON:
            _phase("cp_validate", time.perf_counter_ns() - _tval)
        record.tier_plans[layer_name] = plan
        # Drop this layer's prescored rows (consumed by the replay above;
        # the store is per-plan-build scratch, never cross-round state).
        for _ai in accepted_inputs:
            self._prescored_arenas.pop((slot, layer_name, _ai.index), None)
        if target is None:
            # Journal-only sync flow: the tier plan itself is the PLANNED
            # marker (no scheduler target plan exists).
            record.phase = RoundPhase.PLANNED
        return plan

    def mark_target_postprocess_done(self, round_id: SpecRound) -> None:
        record = self._require_round(round_id)
        if record.phase is not RoundPhase.PLANNED:
            raise SwapAttentionTransactionError(
                "postprocess marker requires a PLANNED round"
            )
        journaled = set(record.journal_spans or {})
        planned = set(record.tier_plans or {})
        if planned != journaled:
            raise SwapAttentionTransactionError(
                "every journaled active layer requires a validated tier plan"
            )
        assert record.tier_plans is not None
        if not all(plan.validated for plan in record.tier_plans.values()):
            raise SwapAttentionTransactionError("unvalidated tier plan")
        record.phase = RoundPhase.POSTPROCESSED

    def apply_tier_writes(
        self,
        plan: TierCommitPlan,
        source_rows: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        defer_arena_barrier: bool = False,
    ) -> None:
        record = self._require_round(plan.round)
        if record.phase is not RoundPhase.POSTPROCESSED:
            raise SwapAttentionTransactionError(
                "apply_tier_writes before mark_target_postprocess_done"
            )
        assert record.tier_plans is not None
        if record.tier_plans.get(plan.layer_name) is not plan:
            raise SwapAttentionTransactionError("tier plan identity mismatch")
        if plan.layer_name in record.applied_layers:
            raise SwapAttentionTransactionError("tier writes already applied")
        layer_idx = self._layer_idx[plan.layer_name]
        slot = plan.round.request_slot
        kv_heads = self._kv_heads
        head_dim = self._head_dim
        row_bytes = kv_heads * head_dim * 2 * 2
        l1_k = self._pools["l1_k"][layer_idx, slot]
        l1_v = self._pools["l1_v"][layer_idx, slot]
        cold_k = self._pools["cold_k"][layer_idx, slot]
        cold_v = self._pools["cold_v"][layer_idx, slot]
        l1_seq = self._pools["l1_seq"][layer_idx, slot]
        cold_seq = self._pools["cold_seq"][layer_idx, slot]
        cold_pos = self._pools["cold_pos"][layer_idx, slot]
        cold_tier = self._pools["cold_tier"][layer_idx, slot]
        cold_valid = self._pools["cold_valid"][layer_idx, slot]
        cold_sink = self._pools["cold_sink"][layer_idx, slot]
        l2_scan = self._pools["l2_scan"][layer_idx, slot]
        l3_scan = (
            self._pools["l3_scan"][layer_idx, slot]
            if "l3_scan" in self._pools
            else None
        )
        # Copy every displaced L1/TARGET row into its final cold destination
        # before accepted target rows overwrite the L1 ring. Batch the CPU
        # metadata writes (tier/seq/pos/valid/sink) into one vectorized
        # assignment; the per-move __setitem__ loop dominated this method.
        sink_positions = self._sink_positions()
        _tier_rows: list[int] = []
        _tier_vals: list[int] = []
        _seq_vals: list[int] = []
        _pos_vals: list[int] = []
        _sink_vals: list[bool] = []
        copy_moves: list[TierMove] = []
        _copy_rows: list[int] = []
        _ret_rows: list[int] = []
        _copy_idx: list[int] = []
        _ret_idx: list[int] = []
        _tmoves = time.perf_counter_ns()
        for move in plan.moves:
            if move.destination is TierDisposition.EVICTED:
                self.increment_counter("evictions", 1)
                continue
            _tier_rows.append(move.destination_row)
            _tier_vals.append(0 if move.destination is TierDisposition.L2 else 1)
            _seq_vals.append(move.sequence)
            _pos_vals.append(move.absolute_position)
            _sink_vals.append(move.absolute_position in sink_positions)
            if move.copy_required:
                copy_moves.append(move)
                _copy_rows.append(move.destination_row)
                _copy_idx.append(len(_tier_rows) - 1)
            else:
                _ret_rows.append(move.destination_row)
                _ret_idx.append(len(_tier_rows) - 1)
        if self._metrics_enabled:
            self.increment_counter(
                "writes_moves_us",
                (time.perf_counter_ns() - _tmoves) // 1_000)
        if _PHASE_ON:
            _phase("aw_moves", time.perf_counter_ns() - _tmoves)
        _tmeta = time.perf_counter_ns()
        if _tier_rows:
            # Retained (non-copy) rows keep seq/pos/valid/sink by construction
            # (same row, same sequence; validity monotonic; sink is a pure
            # function of position); only their TIER can flip (promotion /
            # demotion). New (copy) rows need all five fields. Split the
            # scatters accordingly: 1 tier scatter for retained + full writes
            # for new rows. Bit-identical: retained fields rewritten with the
            # same values they already hold.
            if _copy_rows:
                cold_tier[_copy_rows] = torch.tensor(
                    [_tier_vals[i] for i in _copy_idx],
                    dtype=torch.int8)
                cold_seq[_copy_rows] = torch.tensor(
                    [_seq_vals[i] for i in _copy_idx],
                    dtype=torch.int64)
                cold_pos[_copy_rows] = torch.tensor(
                    [_pos_vals[i] for i in _copy_idx],
                    dtype=torch.int64)
                cold_valid[_copy_rows] = True
                cold_sink[_copy_rows] = torch.tensor(
                    [_sink_vals[i] for i in _copy_idx],
                    dtype=torch.bool)
            if _ret_rows:
                cold_tier[_ret_rows] = torch.tensor(
                    [_tier_vals[i] for i in _ret_idx],
                    dtype=torch.int8)
        if self._metrics_enabled:
            self.increment_counter(
                "writes_meta_us",
                (time.perf_counter_ns() - _tmeta) // 1_000)
        if _PHASE_ON:
            _phase("aw_meta", time.perf_counter_ns() - _tmeta)
        _tcopy = time.perf_counter_ns()
        for move in copy_moves:
            destination_row = move.destination_row
            if move.source is TierMoveSource.ARENA_ROW:
                raise SwapAttentionTransactionError(
                    "ARENA_ROW destinations must remain in place"
                )
            if move.source is TierMoveSource.L1_RING:
                self._copy_arena_row_from_ring(
                    l1_k,
                    l1_v,
                    cold_k,
                    cold_v,
                    move.source_physical,
                    destination_row,
                    row_bytes,
                )
            else:
                k, v = self._paged_row_kv(move.source_physical, layer_idx, slot)
                self._copy_arena_row_from_dense(
                    k,
                    v,
                    cold_k,
                    cold_v,
                    destination_row,
                    row_bytes,
                )
        if (
            self._config.uses_cpu_l3
            and self._arena_d2h_pending
            and not defer_arena_barrier
        ):
            # One barrier drains every arena row D2H issued by the loop above,
            # so the rows are host-visible before apply_tier_writes returns --
            # the guarantee the per-row synchronizations used to give.
            self.drain_arena_d2h()
        if self._metrics_enabled:
            self.increment_counter(
                "writes_copy_us",
                (time.perf_counter_ns() - _tcopy) // 1_000)
        if _PHASE_ON:
            _phase("aw_copy", time.perf_counter_ns() - _tcopy)
        _tring = time.perf_counter_ns()
        # One sequence->paged-slot map for the whole plan instead of a numpy
        # scan per written row.
        _writes = plan.l1_ring_writes
        if source_rows is None and _writes:
            # Decode path: every row comes from the paged cache. One indexed
            # read per plane plus one indexed write per plane replaces two
            # launches per row (~28 small copies for a 14-row step), which is
            # the same bytes moved with a quarter of the dispatches. The writes
            # are pure copies, so the stored bytes are unchanged.
            seq_to_slot, slot_counts = self._paged_slot_map(plan)
            for _sequence in (seq for _, seq in _writes):
                if slot_counts.get(_sequence) != 1:
                    raise SwapAttentionTransactionError(
                        f"no unique paged slot for sequence {_sequence}"
                    )
            self._write_ring_rows_batched(
                _writes, layer_idx, seq_to_slot, l1_k, l1_v, l1_seq
            )
        else:
            ring_slots: dict[int, int] | None = None
            ring_counts: dict[int, int] = {}
            for ring_slot, sequence in _writes:
                if source_rows is not None and sequence in source_rows:
                    k, v = source_rows[sequence]
                    l1_k[ring_slot].copy_(k)
                    l1_v[ring_slot].copy_(v)
                else:
                    if ring_slots is None:
                        ring_slots, ring_counts = self._paged_slot_map(plan)
                    if ring_counts.get(sequence) != 1:
                        raise SwapAttentionTransactionError(
                            f"no unique paged slot for sequence {sequence}"
                        )
                    self._copy_paged_row_into(
                        ring_slots[sequence],
                        l1_k[ring_slot],
                        l1_v[ring_slot],
                        layer_idx,
                        slot,
                    )
                l1_seq[ring_slot] = sequence
        if _PHASE_ON:
            _phase("aw_ring_writes", time.perf_counter_ns() - _tring)
            _tmir = time.perf_counter_ns()
        # Write-through to the CPU L1 mirror: batch the just-written ring
        # rows into the pinned mirror (amortized sync) instead of per-row
        # syncs at score time. Source_rows (GPU tensors) copy directly;
        # paged rows re-read from the GPU ring.
        #
        # The destination must be a *view of* the pinned pool. An
        # advanced-index expression (`mirror[idx]`) evaluates to a fresh
        # unpinned host temporary, so `mirror[idx].copy_(...)` wrote into a
        # buffer that was then discarded -- the mirror stayed at its
        # allocation contents -- and, the temporary not being pinned, the
        # copy also ran synchronously (a blocking D2H waits for the whole
        # queued stream: measured 12.5 ms against a busy stream, vs 27 us
        # non-blocking into pinned memory).
        if "l1_mirror_k" in self._pools and plan.l1_ring_writes:
            # No explicit sync: these copies are stream-ordered after the
            # ring writes, and mirror rows are first read at the NEXT
            # round's replay -- the single barrier in sync_mirror_d2h
            # covers the whole batch. A per-layer full sync here cost
            # 5ms/token waiting for unrelated queued GPU work.
            _mk = self._pools["l1_mirror_k"][layer_idx, slot]
            _mv = self._pools["l1_mirror_v"][layer_idx, slot]
            if source_rows is not None:
                for ring_slot, sequence in plan.l1_ring_writes:
                    if sequence in source_rows:
                        _k, _v = source_rows[sequence]
                        # A host-side source is copied directly; a device
                        # source goes through the deferred path.
                        _defer = _k.device.type != "cpu"
                        _mk[ring_slot].copy_(_k, non_blocking=_defer)
                        _mv[ring_slot].copy_(_v, non_blocking=_defer)
                    else:
                        _mk[ring_slot].copy_(
                            l1_k[ring_slot], non_blocking=True)
                        _mv[ring_slot].copy_(
                            l1_v[ring_slot], non_blocking=True)
            else:
                # Deferred-batch D2H: non-blocking copies into the pinned
                # mirror (same-stream ordered after the ring writes); the
                # host blocks ONCE at sync_mirror_d2h after all layers
                # instead of once per layer (24 stalls/round -> 1).
                for ring_slot, _sequence in plan.l1_ring_writes:
                    _mk[ring_slot].copy_(l1_k[ring_slot], non_blocking=True)
                    _mv[ring_slot].copy_(l1_v[ring_slot], non_blocking=True)
                self.increment_counter(
                    "l1_mirror_dec_rows", len(plan.l1_ring_writes))
            self._mirror_d2h_pending = True
        if _PHASE_ON:
            _phase("aw_ring_mirror", time.perf_counter_ns() - _tmir)
        if self._metrics_enabled:
            self.increment_counter(
                "writes_ring_us",
                (time.perf_counter_ns() - _tring) // 1_000)
        if _PHASE_ON:
            _phase("aw_ring", time.perf_counter_ns() - _tring)
        _ttail = time.perf_counter_ns()
        # Steady-state skip: the cold arena (L2+L3 = cold_budget rows) is
        # full in decode, so no row needs clearing. The full 768-row scan +
        # set build per layer is pure waste when fills cover the arena.
        if plan.new_l2_fill + plan.new_l3_fill >= cold_k.shape[0]:
            clear_rows = []
        else:
            final_cold_rows = set(plan.l2_scan) | set(plan.l3_scan)
            clear_rows = [
                row for row in range(cold_k.shape[0]) if row not in final_cold_rows
            ]
        if clear_rows:
            cold_k[clear_rows] = 0
            cold_v[clear_rows] = 0
            cold_seq[clear_rows] = 0
            cold_pos[clear_rows] = 0
            cold_tier[clear_rows] = 0
            cold_valid[clear_rows] = False
            cold_sink[clear_rows] = False

        self._pools["l1_start"][layer_idx, slot] = plan.new_l1_start
        self._pools["l1_fill"][layer_idx, slot] = plan.new_l1_fill
        if "l2_fill" in self._pools:
            self._pools["l2_fill"][layer_idx, slot] = plan.new_l2_fill
        if "l3_fill" in self._pools:
            self._pools["l3_fill"][layer_idx, slot] = plan.new_l3_fill
            if _DEBUG_TIERS:
                _tier_commit_diag(plan.new_l3_fill)
        l2_scan[: plan.new_l2_fill].copy_(
            torch.tensor(plan.l2_scan, dtype=torch.int64, device=l2_scan.device)
        )
        if plan.new_l2_fill < l2_scan.shape[0]:
            l2_scan[plan.new_l2_fill :] = 0
        if l3_scan is not None:
            if plan.new_l3_fill > 0:
                l3_scan[: plan.new_l3_fill].copy_(
                    torch.tensor(plan.l3_scan, dtype=torch.int64, device=l3_scan.device)
                )
            if plan.new_l3_fill < l3_scan.shape[0]:
                l3_scan[plan.new_l3_fill :] = 0
        self._mirror_apply_plan(layer_idx, slot, plan, clear_rows)
        record.applied_layers.add(plan.layer_name)
        if self._metrics_enabled:
            self.increment_counter(
                "writes_tail_us",
                (time.perf_counter_ns() - _ttail) // 1_000)
        if _PHASE_ON:
            _phase("aw_tail", time.perf_counter_ns() - _ttail)

    def apply_tier_writes_many(
        self,
        plans: list[TierCommitPlan],
        source_rows: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        max_workers: int = 0,
    ) -> None:
        """Apply one round's tier plans across layers in parallel threads.

        Plans touch disjoint (layer, slot) state; the only shared mutation
        is ``record.applied_layers.add`` under the GIL plus per-tensor CUDA
        copies on distinct streams of work. Ordering between layers is
        irrelevant (commit_barrier enforces the all-layers gate after).
        Falls back to serial apply for a single plan or max_workers<=1.
        """
        if len(plans) <= 1 or max_workers == 1:
            for plan in plans:
                self.apply_tier_writes(plan, source_rows)
            return
        import concurrent.futures as _fut

        workers = max_workers if max_workers > 0 else min(8, len(plans))
        with _fut.ThreadPoolExecutor(max_workers=workers,
                                     thread_name_prefix="swapatt-apply") as ex:
            def _one(p: TierCommitPlan) -> None:
                with torch.inference_mode():
                    self.apply_tier_writes(p, source_rows)
            list(ex.map(_one, plans))
    def publish_l2_replica_many(
        self,
        plans: list[TierCommitPlan],
        max_workers: int = 0,
    ) -> None:
        """Publish L2 replicas across layers in parallel threads."""
        if len(plans) <= 1 or max_workers == 1:
            for plan in plans:
                self.publish_l2_replica(plan)
            return
        import concurrent.futures as _fut

        workers = max_workers if max_workers > 0 else min(8, len(plans))
        with _fut.ThreadPoolExecutor(max_workers=workers,
                                     thread_name_prefix="swapatt-pub") as ex:
            def _one(p: TierCommitPlan) -> None:
                with torch.inference_mode():
                    self.publish_l2_replica(p)
            list(ex.map(_one, plans))

    def publish_l2_replica(self, plan: TierCommitPlan) -> None:
        record = self._require_round(plan.round)
        if record.phase is not RoundPhase.POSTPROCESSED:
            raise SwapAttentionTransactionError("publish_l2_replica before postprocess")
        if plan.layer_name not in record.applied_layers:
            raise SwapAttentionTransactionError("publish before tier writes")
        if plan.layer_name in record.published_layers:
            raise SwapAttentionTransactionError("layer already published")
        if not self._config.uses_cpu_l3:
            record.published_layers.add(plan.layer_name)
            return
        layer_idx = self._layer_idx[plan.layer_name]
        slot = plan.round.request_slot
        cold_k = self._pools["cold_k"][layer_idx, slot]
        cold_v = self._pools["cold_v"][layer_idx, slot]
        replica_k = self._pools["l2_replica_k"][layer_idx, slot]
        replica_v = self._pools["l2_replica_v"][layer_idx, slot]
        row_bytes = self._kv_heads * self._head_dim * 2 * 2
        gen = self._slot_generations[slot]
        _full = (
            self._replica_pub_gen[layer_idx][slot] != gen
            or os.environ.get("SWAPATT_REPLICA_FULL") == "1"
        )
        if _full:
            scan = plan.l2_scan
        else:
            scan = [plan.l2_scan[i] for i in plan.l2_replica_rows
                    if i < len(plan.l2_scan)]
        if not scan:
            self.increment_counter("replica_skipped", 1)
        else:
            self.increment_counter("replica_delta_rows", len(scan))
        if scan:
            # Staged H2D through preallocated pinned staging (no per-round
            # pageable temporaries): cold rows -> staging (CPU gather), then
            # one H2D + index_copy_ per tensor. Bit-identical bytes.
            _stk = self._pools["l2_staging_k"]
            _stv = self._pools["l2_staging_v"]
            _sidx = self._pools["l2_staging_idx"]
            _n = len(scan)
            _sidx[:_n].copy_(torch.tensor(scan, dtype=torch.int64))
            _stk[:_n].copy_(cold_k[_sidx[:_n]])
            _stv[:_n].copy_(cold_v[_sidx[:_n]])
            pos = (list(range(len(scan))) if _full else
                   [i for i in plan.l2_replica_rows if i < len(plan.l2_scan)])
            pos_t = torch.tensor(pos, dtype=torch.int64, device=replica_k.device)
            replica_k.index_copy_(0, pos_t, _stk[:_n].to(
                replica_k.device, non_blocking=True))
            replica_v.index_copy_(0, pos_t, _stv[:_n].to(
                replica_v.device, non_blocking=True))
            self.increment_counter("l2_replica_h2d_bytes", len(scan) * row_bytes)
        self._replica_pub_gen[layer_idx][slot] = gen
        if plan.new_l2_fill < replica_k.shape[0]:
            replica_k[plan.new_l2_fill :].zero_()
            replica_v[plan.new_l2_fill :].zero_()
        record.published_layers.add(plan.layer_name)

    def drain_partial_status(self) -> None:
        """Read every pooled partial-attention status plane once per step.

        With ``SWAPATT_PARTIAL_CHECK`` on (the default), pooled states latch
        their non-finite flag instead of being read and cleared per launch, so
        this single readback -- issued where the step already synchronizes for
        the deferred mirror D2Hs -- carries the same coverage at one device
        synchronization per step rather than one per partial-attention launch.
        """
        if not _PARTIAL_STATUS_CHECK:
            return
        for workspace in (self._target_workspace, self._draft_workspace):
            if workspace is not None:
                workspace.read_status()

    def drain_arena_d2h(self) -> None:
        """Block once for every deferred arena row D2H issued since the last call.

        A caller that applies several layers back to back (the commit loop runs
        one plan per active layer) can pass ``defer_arena_barrier=True`` on each
        and call this once, turning N device-wide barrier stalls per request
        into one. The barrier must still precede the first *host* reader of the
        cold rows, which is ``publish_l2_replica`` (it gathers cold rows into
        pinned staging on the CPU), so the commit loop drains between its apply
        sweep and its publish sweep.
        """
        if self._arena_d2h_pending:
            torch.cuda.synchronize()
            self._arena_d2h_pending = False

    def sync_mirror_d2h(self) -> None:
        """Block once for all deferred mirror D2Hs issued since the last call.

        apply_tier_writes issues non-blocking ring->mirror copies per layer;
        the mirror is first read by the NEXT round's replay, so one barrier
        here (after all layers) preserves ordering with 1 stall not 24.
        """
        if self._mirror_d2h_pending:
            torch.cuda.synchronize()
            self._mirror_d2h_pending = False

    def refresh_l1_mirrors(self) -> None:
        """Mirror the whole L1 ring plane for requests entering a generation.

        apply_tier_writes writes through only the ring rows a round
        displaces, so ring rows that predate that write-through -- bootstrap
        and prefill fills -- have no other writer, and the replay reads the
        mirror for displaced rows. Call at a step boundary that has already
        drained outstanding work (the previous step's sync_mirror_d2h), so
        the ring is quiesced and the copies need no extra barrier.
        """
        if "l1_mirror_k" not in self._pools:
            return
        filled = False
        for slot, round_identity in self._live_round_by_slot.items():
            generation = round_identity.request_generation
            if self._mirror_filled_generation.get(slot) == generation:
                continue
            nlayers = self._pools["l1_k"].shape[0]
            for layer_idx in range(nlayers):
                self._pools["l1_mirror_k"][layer_idx, slot].copy_(
                    self._pools["l1_k"][layer_idx, slot], non_blocking=True)
                self._pools["l1_mirror_v"][layer_idx, slot].copy_(
                    self._pools["l1_v"][layer_idx, slot], non_blocking=True)
            self._mirror_filled_generation[slot] = generation
            self.increment_counter("l1_mirror_fills", nlayers)
            filled = True
        # The mirrors are read by this step's replay, so the copies must land
        # before it runs. Only the step that actually enqueued copies needs the
        # barrier: a steady-state step fills nothing (the slot's generation is
        # already mirrored), and its own replay only reads the rows that
        # apply_tier_writes wrote through, which sync_mirror_d2h already
        # drained. Blocking unconditionally here drained the whole device every
        # step for no ordering benefit.
        if filled:
            torch.cuda.synchronize()

    def commit_barrier(self, round_id: SpecRound) -> None:
        record = self._require_round(round_id)
        if record.phase is not RoundPhase.POSTPROCESSED:
            raise SwapAttentionTransactionError(
                "commit_barrier before mark_target_postprocess_done"
            )
        expected_layers = set(record.journal_spans or {})
        if record.applied_layers != expected_layers:
            raise SwapAttentionTransactionError("not all tier writes applied")
        if record.published_layers != expected_layers:
            raise SwapAttentionTransactionError("not all layers published")
        for layer_name, li in self._layer_idx.items():
            self._partition_generations[li, round_id.request_slot] = (
                record.generations[layer_name] + 1
            )
        self._publish_overlays(record)
        del self._rounds[round_id]
        del self._live_round_by_slot[round_id.request_slot]
        self._cpu_prepared_rounds.discard(round_id)
        self.increment_counter("rounds_committed")

    def _require_round(self, round_id: SpecRound) -> _RoundRecord:
        live = self._live_round_by_slot.get(round_id.request_slot)
        if live != round_id:
            raise SwapAttentionTransactionError(f"no live round {round_id}")
        record = self._rounds.get(round_id)
        if record is None:
            raise SwapAttentionTransactionError(f"round {round_id} has no record")
        return record

    def _sink_positions(self) -> frozenset[int]:
        if not self._config.uses_sink:
            return frozenset()
        return frozenset(range(self._config.num_sink_tokens))

    def _cold_row_of(self, layer_idx: int, slot: int, position: int) -> int:
        cold_pos = self._pools["cold_pos"][layer_idx, slot]
        cold_valid = self._pools["cold_valid"][layer_idx, slot]
        matches = (cold_pos == position).logical_and(cold_valid).nonzero()
        if matches.numel() != 1:
            raise SwapAttentionTransactionError(
                f"position {position} not in the cold arena"
            )
        return int(matches[0].item())

    def abort_round(self, round_id: SpecRound, reason: str) -> None:
        record = self._require_round(round_id)
        if record.phase is RoundPhase.POSTPROCESSED:
            raise SwapAttentionTransactionError(
                f"cannot abort after postprocess: {reason}"
            )
        self._return_overlays_to_reserved(round_id)
        del self._rounds[round_id]
        del self._live_round_by_slot[round_id.request_slot]
        self.drop_round_trace(round_id)
        self._cpu_prepared_rounds.discard(round_id)
        self.increment_counter("rounds_aborted")

    # ------------------------------------------------------------------
    # Bounded in-memory round trace (Subproject D, Task 9)
    # ------------------------------------------------------------------

    def begin_round_trace(self, round_identity: SpecRound) -> None:
        if (
            round_identity in self._round_trace_accumulators
            or round_identity in self._pending_round_trace
        ):
            raise RuntimeError("duplicate round trace identity")
        self._round_trace_accumulators[round_identity] = _RoundTraceAccumulator()

    def record_round_trace_step(
        self,
        round_identity: SpecRound,
        *,
        step: int,
        layer_scores: list[torch.Tensor],
        layer_triggers: list[int],
    ) -> None:
        # The round trace exists only to serve metrics, and the accumulator it
        # writes into is created by begin_round_trace, which is itself gated on
        # metrics_enabled. Without this guard a metrics-off run raised
        # KeyError(SpecRound(...)) from wait_draft_token_barrier.
        if not self._metrics_enabled:
            return
        acc = self._round_trace_accumulators[round_identity]
        if step != acc.draft_steps + 1:
            raise RuntimeError("round trace steps must be contiguous")
        if len(layer_scores) != len(self._layer_names):
            raise RuntimeError("round trace score layer count mismatch")
        if len(layer_triggers) != len(self._layer_names):
            raise RuntimeError("round trace trigger layer count mismatch")
        cold = self._config.l2_budget + self._config.l3_budget
        for li, (scores, trigger) in enumerate(
            zip(layer_scores, layer_triggers, strict=True)
        ):
            if (
                scores.device.type != "cpu"
                or scores.dtype != torch.float32
                or scores.numel() != cold
                or not scores.is_contiguous()
            ):
                raise RuntimeError("invalid round trace score buffer")
            if trigger not in (0, 1):
                raise RuntimeError("invalid round trace trigger bit")
            acc.scores.update(struct.pack("<III", step, li, cold))
            acc.scores.update(scores.numpy().tobytes())
            acc.triggers.update(struct.pack("<IIB", step, li, trigger))
        acc.draft_steps = step

    def prepare_round_trace(
        self,
        round_identity: SpecRound,
        *,
        num_speculative_tokens: int,
        proposal_length: int,
        first_trigger_step: int,
        num_rejected: int,
        accepted_count: int,
        discarded_draft_count: int,
        tier_dispositions: list[tuple[str, int, str]],
        emitted_token_ids: list[int],
    ) -> None:
        acc = self._round_trace_accumulators[round_identity]
        normal_round = acc.draft_steps == proposal_length and discarded_draft_count == 0
        discarded_round = (
            proposal_length == 0
            and acc.draft_steps > 0
            and discarded_draft_count == acc.draft_steps
        )
        # The engine warmup decode pre-fills K draft tokens into the dummy
        # input batch even for requests whose p+k lacks output headroom, so
        # their round commits with a scheduler-provided proposal and zero
        # speculator forwards. The real scheduler can never produce this
        # shape: a direct round carries proposal 0, and a nonzero proposal
        # always comes from the propose loop, which records its steps. The
        # acceptance is narrowed to the warmup dummy batch (the first
        # generation of every slot); any later generation with the same
        # shape is a trace-integrity violation.
        prefilled_round = (
            acc.draft_steps == 0
            and proposal_length > 0
            and discarded_draft_count == 0
            and round_identity.request_generation == 1
        )
        if not (normal_round or discarded_round or prefilled_round):
            raise RuntimeError(
                "draft/proposal/discard trace mismatch: "
                f"round={round_identity} draft_steps={acc.draft_steps} "
                f"proposal_length={proposal_length} "
                f"discarded_draft_count={discarded_draft_count}"
            )
        if not 0 <= num_rejected <= proposal_length:
            raise RuntimeError("invalid trace rejection count")
        if accepted_count != proposal_length + 1 - num_rejected:
            raise RuntimeError("invalid trace accepted count")
        if first_trigger_step not in (0, acc.draft_steps):
            raise RuntimeError("invalid trace first-trigger step")
        ordered = sorted(
            tier_dispositions,
            key=lambda item: (self._layer_idx[item[0]], item[1]),
        )
        disposition_bytes = json.dumps(
            ordered, ensure_ascii=True, separators=(",", ":")
        ).encode("ascii")
        row = {
            "request_slot": round_identity.request_slot,
            "request_generation": round_identity.request_generation,
            "round_id": round_identity.round_id,
            "num_speculative_tokens": num_speculative_tokens,
            "draft_steps": acc.draft_steps,
            "proposal_length": proposal_length,
            "first_trigger_step": first_trigger_step,
            "num_rejected": num_rejected,
            "accepted_count": accepted_count,
            "score_bits_sha256": acc.scores.hexdigest(),
            "layer_trigger_bits_sha256": acc.triggers.hexdigest(),
            "tier_disposition_sha256": hashlib.sha256(disposition_bytes).hexdigest(),
            "emitted_token_ids": [int(token) for token in emitted_token_ids],
        }
        if len(row) != 13:
            raise AssertionError("round trace schema drift")
        self._pending_round_trace[round_identity] = row

    def publish_round_trace(self, round_identity: SpecRound) -> None:
        row = self._pending_round_trace.pop(round_identity)
        self._round_trace_accumulators.pop(round_identity)
        self._round_trace.append(row)

    def drop_round_trace(self, round_identity: SpecRound) -> None:
        self._pending_round_trace.pop(round_identity, None)
        self._round_trace_accumulators.pop(round_identity, None)

    def drain_round_trace(self) -> list[dict]:
        """Drain and clear committed rows; live/pending rounds are not exposed."""
        rows = list(self._round_trace)
        self._round_trace.clear()
        return rows

    def live_counts(self) -> dict[str, int]:
        counts = {
            "rounds": len(self._rounds),
            "journals": sum(len(r.journal_spans) for r in self._rounds.values()),
            "target_plans": sum(
                1 for r in self._rounds.values() if r.target_plan is not None
            ),
            "tier_plans": sum(len(r.tier_plans or {}) for r in self._rounds.values()),
            "overlays": sum(len(v) for v in self._overlays.values()),
            "publications": sum(len(r.published_layers) for r in self._rounds.values()),
            "leases": (
                getattr(self._cpu_executor, "held_count", 0)
                if self._cpu_executor is not None
                else 0
            ),
        }
        counts["score_tasks"] = (
            getattr(self._cpu_executor, "pending_score_count", 0)
            if self._cpu_executor is not None
            else 0
        )
        counts["partial_tasks"] = 1 if self._target_lease is not None else 0
        return counts

    # ------------------------------------------------------------------
    # Replay score provider
    # ------------------------------------------------------------------

    def score_replay_candidates(
        self,
        req_id: str,
        layer_name: str,
        query: AcceptedInputRef,
        candidates: list[CandidateRef],
        current_l3_positions: frozenset[int],
    ) -> StableSelection:
        self.increment_counter("retention_score_calls")
        layer_idx = self._layer_idx.get(layer_name)
        if layer_idx is None:
            raise SwapAttentionTransactionError(f"{layer_name} is not active")
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise SwapAttentionTransactionError(f"no request state for {req_id}")
        slot, _generation = entry
        round_identity = self._live_round_by_slot.get(slot)
        if round_identity is None:
            self.increment_counter("stale_results_discarded")
            raise SwapAttentionTransactionError("score requires a live round")
        record = self._require_round(round_identity)
        span = record.journal_spans.get(layer_name)
        if span is None:
            raise SwapAttentionTransactionError(
                f"no journal span for layer {layer_name}"
            )
        if query.index < 0 or query.index >= span.rows:
            raise SwapAttentionTransactionError(
                f"accepted query index {query.index} outside journal span"
            )
        journal = (
            self._gpu_journal if self._gpu_journal is not None else self._cpu_journal
        )
        assert journal is not None
        return self._score_replay_candidates_inner(
            record, span, journal, layer_idx, slot, req_id, layer_name,
            query, candidates, current_l3_positions)

    def score_replay_candidates_direct(
        self, record, span, journal, layer_idx: int, slot: int,
        query, candidates: list, current_l3_positions,
    ) -> StableSelection:
        """Score one replay step with caller-validated context (fast path).

        Identical to :meth:`score_replay_candidates` minus the per-step
        identity preamble (slot/generation/round/span/bounds checks), which
        the bound plan-build context already validated once: same record,
        span, journal, layer and slot for every step of this replay.
        Candidates still arrive per step (selection-dependent).
        """
        self.increment_counter("retention_score_calls")
        layer_name = self._layer_names[layer_idx]
        return self._score_replay_candidates_inner(
            record, span, journal, layer_idx, slot, record.req_id, layer_name,
            query, candidates, current_l3_positions)

    def _replay_arena_for_thread(self) -> torch.Tensor | None:
        """Arena scratch for the calling thread (plan-parallel safe).

        Main thread uses the shared buffer (identical to legacy behavior);
        worker threads get lazily allocated same-shape slots. Only used
        when SWAPATT_PLAN_PAR_OK=1 enables the threaded plan builder.
        """
        import os as _os

        if _os.environ.get("SWAPATT_PLAN_PAR_OK", "0") != "1":
            return self._replay_arena_scores
        ident = threading.get_ident()
        buf = self._replay_arena_tls.get(ident)
        if buf is None:
            base = self._replay_arena_scores
            assert base is not None
            buf = torch.zeros_like(base)
            with self._replay_arena_tls_lock:
                self._replay_arena_tls[ident] = buf
        return buf

    def _score_replay_candidates_inner(
        self, record, span, journal, layer_idx: int, slot: int,
        req_id: str, layer_name: str, query, candidates,
        current_l3_positions,
    ):
        query_row = journal[layer_idx, slot, query.index]
        global _JOURNAL_DIAG_SEEN
        if not _JOURNAL_DIAG_SEEN and _journal_diag_enabled():
            _finite_cells = int(torch.isfinite(query_row).sum())
            if (
                query.index < 0
                or query.index >= span.rows
                or _finite_cells != query_row.numel()
            ):
                _JOURNAL_DIAG_SEEN = True
                _jregion = journal[layer_idx, slot, : span.rows]
                _region_finite_rows = int(
                    torch.isfinite(_jregion).all(dim=-1).all(dim=-1).sum()
                )
                print(
                    f"[swapatt-journal-diag] layer_idx={layer_idx} slot={slot} "
                    f"query.index={query.index} span.rows={span.rows} "
                    f"span.position_start={span.position_start} "
                    f"abs_position={getattr(query, 'abs_position', None)} "
                    f"row_finite_cells={_finite_cells}/{query_row.numel()} "
                    f"journal.shape={tuple(journal.shape)} "
                    f"journal_finite_rows={_region_finite_rows}/{span.rows} "
                    f"n_candidates={len(candidates)}",
                    flush=True,
                )
        scale = self._head_dim**-0.5
        _pre_key = (slot, layer_name, query.index)
        _pre_entry = self._prescored_arenas.get(_pre_key)
        if _pre_entry is not None:
            # Batch-prescored arena for this accepted query (produced in
            # build_tier_commit_plan for this slot+generation): identical
            # scores without a native dispatch; the tail runs unchanged.
            _pre_gen, _pre = _pre_entry
            if _pre_gen != record.generations.get(layer_name):
                _pre = None
        else:
            _pre = None
        if _pre is not None:
            arena_scores = _pre
            row_scores = self._replay_row_scores_for_thread()
            assert row_scores is not None
            cold_budget = arena_scores.shape[0]
            keys = self._pools["cold_k"][layer_idx, slot]
            full_span = IndexedKeySpan(0, cold_budget)
            _tarena = time.perf_counter_ns()
            if self._metrics_enabled:
                self.increment_counter(
                    "replay_arena_us",
                    (time.perf_counter_ns() - _tarena) // 1_000)
        else:
            arena_scores = self._replay_arena_for_thread()
            row_scores = self._replay_row_scores_for_thread()
            assert row_scores is not None
            cold_budget = arena_scores.shape[0] if arena_scores is not None else 0
            keys = self._pools["cold_k"][layer_idx, slot]
            full_span = IndexedKeySpan(0, cold_budget)
            _tarena = time.perf_counter_ns()
            if cold_budget > 0:
                if self._config.uses_cpu_l3:
                    cpu_retention_scores_into(
                        arena_scores, query_row, keys, full_span, scale,
                        self._q_heads // self._kv_heads,
                    )
                else:
                    cuda_retention_scores_into(
                        arena_scores,
                        query_row,
                        keys,
                        full_span,
                        scale,
                        self._q_heads // self._kv_heads,
                        status=self._replay_status,
                    )
            if self._metrics_enabled:
                self.increment_counter(
                    "replay_arena_us",
                    (time.perf_counter_ns() - _tarena) // 1_000)
        _ttail = time.perf_counter_ns()
        _tmaps = time.perf_counter_ns()
        mirror = self._tier_mirrors[layer_idx][slot]
        # The mirror only changes at commit (a new plan generation), while one
        # plan build replays every accepted row against the same frozen
        # partition. Cache the derived position maps per generation instead of
        # rebuilding two O(budget) Python dicts per replay call.
        _map_key = (layer_idx, slot, record.generations.get(layer_name))
        _map_cached = self._replay_map_cache.get(_map_key)
        if _map_cached is None:
            _l1_seq = list(mirror.l1_seq)
            _l1_fill = mirror.l1_fill
            _l1_start = mirror.l1_start
            _budget = len(_l1_seq)
            ring_map: dict[int, int] = {}
            for _j in range(_l1_fill):
                _rs = (_l1_start + _j) % _budget
                ring_map[_l1_seq[_rs]] = _rs

            cold_row_map: dict[int, int] = {}
            if cold_budget > 0:
                _cold_pos = mirror.cold_pos
                _cold_valid = mirror.cold_valid
                for _row in range(cold_budget):
                    if _cold_valid[_row]:
                        cold_row_map[_cold_pos[_row]] = _row
            self._replay_map_cache = {_map_key: (ring_map, cold_row_map)}
        else:
            ring_map, cold_row_map = _map_cached
        # (maps above come from the validated host mirror; tensors stay
        # the source of truth for K/V and scores.)
        # The replay's sink set is the configured sinks restricted to the
        # current cold rows (mirrors build_tier_commit_plan): a pre-bootstrap
        # cold arena has no sink rows to protect yet.
        sink_positions = self._sink_positions() & {
            c.abs_position for c in candidates if c.source is CandidateSource.COLD
        }
        l2_budget = self._config.l2_budget if self._config.uses_l2 else 0
        l3_budget = self._config.l3_budget if self._config.uses_l3 else 0
        # The native on-device selection adds multiple D2H syncs (read_selection
        # counts+indices) plus gather/tensor-construction launches that outweigh
        # the Python loop+sort in eager mode even with the native half2float
        # scoring. Keep the single arena_scores .tolist() + CPU sort for every
        # backend (bit-identical).
        _tgather = time.perf_counter_ns()
        _tlist = time.perf_counter_ns()
        # Random row access only: a zero-copy numpy view is much cheaper than
        # materializing a Python list of every arena score. Values are the
        # same FP32 bits; ``float()`` reads the identical double.
        scores_cpu = (
            (
                arena_scores.numpy()
                if arena_scores.device.type == "cpu"
                else arena_scores.cpu().numpy()
            )
            if cold_budget > 0
            else None
        )
        if self._metrics_enabled:
            self.increment_counter(
                "gather_tolist_us",
                (time.perf_counter_ns() - _tlist) // 1_000)
        _tloop = time.perf_counter_ns()
        # Batched ring scoring: ring-resident candidates (COLD-displaced +
        # L1) score in ONE native call over a stacked key batch instead of
        # one C++ dispatch per row (~36 dispatches/tail -> 1). Bit-identical:
        # the kernel scores rows independently (raw scaled dots, no cross-row
        # norm) with the same per-row FP32 accumulation; the stacked batch
        # holds the same key bytes the per-row copies held.
        _tbatch0 = time.perf_counter_ns()
        _ring_hits: list[tuple[int, int]] = []  # (out index, ring slot)
        _use_batch = (
            self._config.uses_cpu_l3 and "l1_mirror_k" in self._pools
            and os.environ.get("SWAPATT_RING_SCORE_LEGACY") != "1")
        if _use_batch:
            _mk = self._pools["l1_mirror_k"][layer_idx, slot]
        _round_now = self._live_round_by_slot.get(slot)
        _gen_now = (_round_now.request_generation
                    if _round_now is not None else None)
        _fkey = (layer_idx, slot)
        if _use_batch and _gen_now is not None and self._l1_mirror_filled.get(_fkey) != _gen_now:
            _l1k = self._pools["l1_k"][layer_idx, slot]
            _mk.copy_(_l1k.cpu())
            self._l1_mirror_filled[_fkey] = _gen_now
            self.increment_counter("l1_mirror_fills", 1)
        # Native selection reads its score vector out of its own buffer, so
        # the gather writes into a numpy view of that buffer directly and the
        # list -> tensor copy disappears. Falls back to a list otherwise.
        _sel_bufs = getattr(self, "_score_selection", None)
        _sel_cap = (
            _sel_bufs[layer_idx][slot].capacity
            if _sel_bufs is not None else -1)
        _native_sel = (
            os.environ.get("SWAPATT_NATIVE_SELECT", "1") == "1"
            and _sel_bufs is not None
            and len(candidates) <= _sel_cap
        )
        _out_view = (
            _sel_bufs[layer_idx][slot].scores[: len(candidates)].numpy()
            if _native_sel else None)
        out: list[float] = (
            _out_view if _out_view is not None else [0.0] * len(candidates))
        _tring_total = 0
        for _ci, cand in enumerate(candidates):
                if cand.source is CandidateSource.COLD:
                    ring_slot = ring_map.get(cand.abs_position)
                    if ring_slot is not None:
                        # The replay's in-flight partition moved a displaced
                        # L1 row into cold before the commit; physically it
                        # still lives in the ring, so score it from there.
                        _ring_hits.append((_ci, ring_slot))
                        continue
                    row = cold_row_map.get(cand.abs_position)
                    if row is None:
                        raise SwapAttentionTransactionError(
                            "COLD candidate without a cold arena"
                        )
                    assert scores_cpu is not None
                    out[_ci] = float(scores_cpu[row])
                elif cand.source is CandidateSource.L1:
                    ring_slot = ring_map.get(cand.abs_position)
                    if ring_slot is None:
                        ring_slot = self._ring_slot_of(
                            layer_idx, slot, cand.abs_position
                        )
                    _ring_hits.append((_ci, ring_slot))
                elif cand.source is CandidateSource.TARGET:
                    out[_ci] = self._score_paged_target_row(
                        record, cand.abs_position, query_row, scale
                    )
                else:
                    raise SwapAttentionTransactionError(
                        f"unknown candidate source {cand.source}"
                    )
        if _ring_hits and not _use_batch:
            # Non-CPU-L3 fallback: per-row scoring (preserves the
            # scratch+sync / CUDA branches inside _score_ring_row).
            _tr0 = time.perf_counter_ns()
            for (_ci, _rs) in _ring_hits:
                out[_ci] = self._score_ring_row(
                    query_row, layer_idx, slot, _rs)
            _tring_total += time.perf_counter_ns() - _tr0
        if _ring_hits and _use_batch:
            _tr0 = time.perf_counter_ns()
            _slots = [rs for _, rs in _ring_hits]
            _n = len(_slots)
            _idx, _kbuf, _sbuf = self._ring_batch_for_thread(_mk)
            _idx_np = _idx.numpy()
            _idx_np[:_n] = _slots
            _tcopy = time.perf_counter_ns()
            _keys_batch = _kbuf[:_n]
            torch.index_select(_mk, 0, _idx[:_n], out=_keys_batch)
            if self._metrics_enabled:
                self.increment_counter(
                    "ring_copy_us",
                    (time.perf_counter_ns() - _tcopy) // 1_000)
            _tscore = time.perf_counter_ns()
            _sview = _sbuf[:_n]
            cpu_retention_scores_into(
                _sview,
                query_row,
                _keys_batch,
                IndexedKeySpan(0, _n),
                scale,
                self._q_heads // self._kv_heads,
            )
            if self._metrics_enabled:
                self.increment_counter(
                    "ring_score_us",
                    (time.perf_counter_ns() - _tscore) // 1_000)
            self.increment_counter("ring_row_calls", _n)
            _sv_np = _sview.numpy()
            for _j, (_ci, _) in enumerate(_ring_hits):
                out[_ci] = _sv_np[_j]
            _tring_total += time.perf_counter_ns() - _tr0
        if self._metrics_enabled:
            _tnow = time.perf_counter_ns()
            self.increment_counter(
                "gather_ring_us", _tring_total // 1_000)
            self.increment_counter(
                "gather_loop_us", (_tnow - _tloop - _tring_total) // 1_000)
        if self._metrics_enabled:
            self.increment_counter(
                "tail_gather_us",
                (time.perf_counter_ns() - _tgather) // 1_000)
        _tsel = time.perf_counter_ns()
        if _native_sel:
            _bufs0 = _sel_bufs[layer_idx][slot]
            # Native stable selection on reused per-(layer,slot) buffers:
            # scores were written directly into buffers.scores by the gather
            # loop above (no out-list, no Python sort). Bit-identical to
            # select_retention (parity-tested); the C++ op enforces the full
            # error contract (finite/dup/negative/sink-membership/budgets).
            # Fast op: structural validity holds here (see proof below);
            # score finiteness is still enforced inside the op.
            # Proof: candidates derive from sorted(l2|l3) (a position SET,
            # hence unique) plus at most one displaced row, and replay.py
            # raises if the displaced row is already retained; absolute
            # positions are prompt offsets (>= 0); sink_positions is
            # intersected with the cold candidate positions (subset).
            _bufs = _bufs0
            _cpos = torch.tensor(
                [c.abs_position for c in candidates], dtype=torch.int64)
            # ``sink_positions`` is a pure function of the config and
            # ``current_l3_positions`` is the frozen partition's L3 set, both of
            # which are constant across every replay of one plan build. They
            # were being rebuilt (two sorted() + two tensor constructions) on
            # each of the ~A x 24 calls per round.
            _pos_key = (layer_idx, slot, record.generations.get(layer_name))
            _pos_t = self._select_pos_cache.get(_pos_key)
            if _pos_t is None:
                _pos_t = (
                    torch.tensor(sorted(sink_positions), dtype=torch.int64),
                    torch.tensor(sorted(current_l3_positions), dtype=torch.int64),
                )
                self._select_pos_cache = {_pos_key: _pos_t}
            _sink, _cur3 = _pos_t
            cpu_select_retention_fast_into(_bufs, _cpos, _sink, _cur3)
            _sel = read_selection(_bufs)
        else:
            _sel = select_retention(
                candidates,
                out if _out_view is None else out.tolist(),
                sink_positions,
                l2_budget,
                l3_budget,
                current_l3_positions,
            )
        if self._metrics_enabled:
            self.increment_counter(
                "tail_select_us",
                (time.perf_counter_ns() - _tsel) // 1_000)
            self.increment_counter(
                "replay_tail_us",
                (time.perf_counter_ns() - _ttail) // 1_000)
        return _sel

    def _mirror_row_keys_for_thread(self, mirror: torch.Tensor) -> torch.Tensor:
        """Per-thread [1, kv, dim] staging for mirror ring-row scores.

        The shared staging buffer races under plan-parallel replays (two
        threads copy different rows into it concurrently); thread-local
        slots mirror the existing _replay_arena_tls pattern.
        """
        import os as _os_t
        if _os_t.environ.get("SWAPATT_PLAN_PAR_OK", "0") != "1":
            if self._mirror_row_keys is None:
                self._mirror_row_keys = torch.empty(
                    (1, mirror.shape[1], mirror.shape[2]), dtype=mirror.dtype)
            return self._mirror_row_keys
        ident = threading.get_ident()
        buf = self._mirror_row_tls.get(ident)
        if buf is None:
            buf = torch.empty(
                (1, mirror.shape[1], mirror.shape[2]), dtype=mirror.dtype)
            with self._mirror_row_tls_lock:
                self._mirror_row_tls[ident] = buf
        return buf

    def _ring_batch_for_thread(
        self, mirror: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-thread (index, key batch, score) buffers for ring-row scoring.

        Reused across replay calls: the batched ring gather used to allocate a
        fresh index map, key batch, and score vector per call (~156/round),
        which dominated the call's cost for the ~3 rows it typically holds.
        Capacity covers the full L1 ring, so any replay's ring hits fit.
        """
        cap = mirror.shape[0]
        ident = threading.get_ident()
        entry = self._ring_batch_tls.get(ident)
        if entry is None or entry[0].shape[0] != cap:
            entry = (
                torch.empty(cap, dtype=torch.int64),
                torch.empty(
                    (cap, mirror.shape[1], mirror.shape[2]), dtype=mirror.dtype),
                torch.empty(cap, dtype=torch.float32),
            )
            with self._ring_batch_tls_lock:
                self._ring_batch_tls[ident] = entry
        return entry

    def _replay_row_scores_for_thread(self) -> torch.Tensor:
        """Per-thread [1] FP32 row-score buffer (plan-parallel safe).

        The shared ``_replay_row_scores`` races when two plan threads score
        ring rows concurrently (both dispatch into it, then read); thread-
        local slots mirror the existing arena pattern.
        """
        import os as _os_r
        if _os_r.environ.get("SWAPATT_PLAN_PAR_OK", "0") != "1":
            assert self._replay_row_scores is not None
            return self._replay_row_scores
        ident = threading.get_ident()
        buf = self._replay_row_tls.get(ident)
        if buf is None:
            base = self._replay_row_scores
            assert base is not None
            buf = torch.zeros_like(base)
            with self._replay_row_tls_lock:
                self._replay_row_tls[ident] = buf
        return buf

    def _score_ring_row(
        self, query_row: torch.Tensor, layer_idx: int, slot: int, ring_slot: int
    ) -> float:
        self.increment_counter("ring_row_calls", 1)
        row_scores = self._replay_row_scores_for_thread()
        assert row_scores is not None
        scale = self._head_dim**-0.5
        if (self._config.uses_cpu_l3 and "l1_mirror_k" in self._pools
                and os.environ.get("SWAPATT_RING_SCORE_LEGACY") != "1"):
            # CPU-mirror fast path: score the ring row straight from pinned
            # host memory (no GPU copy, no device sync). The full ring is
            # filled lazily once per request generation (streams drained by
            # first-score time); decode deltas ride write-through in
            # apply_tier_writes. SWAPATT_L1_MIRROR_CHECK byte-compares.
            import os as _os
            _mk = self._pools["l1_mirror_k"][layer_idx, slot]
            _round_now = self._live_round_by_slot.get(slot)
            _gen_now = (_round_now.request_generation
                        if _round_now is not None else None)
            _fkey = (layer_idx, slot)
            if _gen_now is not None and self._l1_mirror_filled.get(_fkey) != _gen_now:
                _l1k = self._pools["l1_k"][layer_idx, slot]
                _mk.copy_(_l1k.cpu())
                self._l1_mirror_filled[_fkey] = _gen_now
                self.increment_counter("l1_mirror_fills", 1)
            _tcopy = time.perf_counter_ns()
            _keys = self._mirror_row_keys_for_thread(_mk)
            _keys[0].copy_(_mk[ring_slot])
            if self._metrics_enabled:
                self.increment_counter(
                    "ring_copy_us",
                    (time.perf_counter_ns() - _tcopy) // 1_000)
            _tscore = time.perf_counter_ns()
            cpu_retention_scores_into(
                row_scores,
                query_row,
                _keys,
                IndexedKeySpan(0, 1),
                scale,
                self._q_heads // self._kv_heads,
            )
            if self._metrics_enabled:
                self.increment_counter(
                    "ring_score_us",
                    (time.perf_counter_ns() - _tscore) // 1_000)
            if _os.environ.get("SWAPATT_L1_MIRROR_CHECK") == "1":
                # Byte-compare only: re-scoring is invalid as a check because
                # the pinned query journal can race an in-flight target D2H
                # (proven: 3 scores from identical key bytes). Key bytes are
                # stable (ring pools quiesce before replay).
                l1_k = self._pools["l1_k"][layer_idx, slot]
                _g = l1_k[ring_slot].cpu()
                _m = _mk[ring_slot].cpu()
                assert torch.equal(
                    _g.half() if _g.dtype != torch.float16 else _g, _m), (
                    layer_idx, slot, ring_slot)
            return float(row_scores[0].item())
        l1_k = self._pools["l1_k"][layer_idx, slot]
        row_scores = self._replay_row_scores_for_thread()
        assert row_scores is not None
        scale = self._head_dim**-0.5
        if self._config.uses_cpu_l3:
            alias = self._retention_scratch_alias
            scratch = self._retention_scratch
            assert alias is not None and scratch is not None
            l1_v = self._pools["l1_v"][layer_idx, slot]
            copy_ring_row_to_transfer_scratch(l1_k, l1_v, alias[0], alias[1], ring_slot)
            torch.cuda.synchronize()
            cpu_retention_scores_into(
                row_scores,
                query_row,
                scratch[0:1, : self._kv_heads, : self._head_dim],
                IndexedKeySpan(0, 1),
                scale,
                self._q_heads // self._kv_heads,
            )
        else:
            cuda_retention_scores_into(
                row_scores,
                query_row,
                l1_k[ring_slot : ring_slot + 1],
                IndexedKeySpan(0, 1),
                scale,
                self._q_heads // self._kv_heads,
                status=self._replay_status,
            )
        return float(row_scores[0].item())
    def _ring_slot_of(self, layer_idx: int, slot: int, position: int) -> int:
        mirror = self._tier_mirrors[layer_idx][slot]
        budget = len(mirror.l1_seq)
        for j in range(mirror.l1_fill):
            ring_slot = (mirror.l1_start + j) % budget
            if mirror.l1_seq[ring_slot] == position:
                return ring_slot
        raise SwapAttentionTransactionError(f"position {position} not in the L1 ring")

    def _try_ring_slot_of(self, layer_idx: int, slot: int, position: int) -> int | None:
        mirror = self._tier_mirrors[layer_idx][slot]
        budget = len(mirror.l1_seq)
        for j in range(mirror.l1_fill):
            ring_slot = (mirror.l1_start + j) % budget
            if mirror.l1_seq[ring_slot] == position:
                return ring_slot
        return None

    def _score_ring_rows(
        self, query_row: torch.Tensor, layer_idx: int, slot: int,
        ring_slots: list[int],
    ) -> list[float]:
        """Score several L1 ring rows against one query with one sync.

        The single-row path pays a Triton copy launch + full-device sync +
        native score dispatch per row (~104us, half of it the sync). Batching
        gathers all rows with one index_select + one sync (~3us/row), then
        scores them with one native batch call over the n independent
        (query, single-row) pairs. Bit-identical: same per-row accumulation
        as the single-row path (proven: batch == singles bit-exact).
        NOTE (2026-09-10): wired into the replay gather as two-pass batching
        and measured - SLOWER. Per-call ring sets are n=1-2, where the batch
        overhead (extra launches, .cpu(), expand, allocs) exceeds the saved
        syncs (microbench: batch wins 8x only at n=8). The gather keeps the
        serial loop; this helper stays as a tested primitive for n>=4 use.
        """
        from vllm.v1.attention.backends.swap_attn.retention_scores import (
            cpu_retention_scores_batch_into,
        )
        n = len(ring_slots)
        assert n >= 1
        if not self._config.uses_cpu_l3:
            return [
                self._score_ring_row(query_row, layer_idx, slot, rs)
                for rs in ring_slots
            ]
        l1_k = self._pools["l1_k"][layer_idx, slot]
        scale = self._head_dim**-0.5
        idx = torch.tensor(ring_slots, dtype=torch.int64, device=l1_k.device)
        staged = torch.index_select(l1_k, 0, idx).cpu()
        torch.cuda.synchronize()
        q = query_row.cpu()
        if q.dtype != torch.float16:
            q = q.half()
        qs = q.unsqueeze(0).expand(n, -1, -1).contiguous()
        bk = staged.reshape(n, 1, staged.shape[1], staged.shape[2]).contiguous()
        out = torch.empty((n, 1), dtype=torch.float32, device="cpu")
        cpu_retention_scores_batch_into(
            out, qs, bk, 1, scale, self._q_heads // self._kv_heads
        )
        return [float(out[i, 0].item()) for i in range(n)]

    def _score_paged_target_row(
        self,
        record: _RoundRecord,
        position: int,
        query_row: torch.Tensor,
        scale: float,
    ) -> float:
        target = record.target_plan
        if target is None:
            raise SwapAttentionTransactionError(
                "TARGET candidate before the target plan"
            )
        matches = np.flatnonzero(target.absolute_positions == position)
        if matches.shape[0] != 1:
            raise SwapAttentionTransactionError(
                f"no unique target row for position {position}"
            )
        raise SwapAttentionTransactionError(
            "TARGET scoring requires a scheduler paged-KV binding (Subprojects C/D)"
        )

    def _current_partition(
        self, layer_idx: int, slot: int, generation: int
    ) -> RetentionPartition:
        # Mirror-fast path: the host mirror shadows all index state the
        # partition needs (l1 ring + l2/l3 scans as Python lists). The pool
        # tensors are device-side truth but reading them costs 5+ D2H syncs
        # per layer per round (.item x2, .tolist x3); the mirror is updated
        # atomically by _mirror_apply_plan on every commit path, so it is
        # authoritative here. Bit-identical: same values, zero syncs.
        mirror_p = self._tier_mirrors[layer_idx][slot]
        _l1_seq_list = mirror_p.l1_seq
        l1_fill = mirror_p.l1_fill
        l1_start = mirror_p.l1_start
        budget = len(_l1_seq_list)
        l1_positions = tuple(
            _l1_seq_list[(l1_start + j) % budget] for j in range(l1_fill)
        )
        l2_positions = tuple(
            mirror_p.cold_pos[r] for r in mirror_p.l2_scan[:mirror_p.l2_fill])
        l3_positions = tuple(
            mirror_p.cold_pos[r] for r in mirror_p.l3_scan[:mirror_p.l3_fill])
        sinks = self._sink_positions()
        if (l2_positions or l3_positions) and not sinks <= (
            set(l2_positions) | set(l3_positions)
        ):
            raise SwapAttentionTransactionError("sink row is not a current cold row")
        return RetentionPartition(
            l1_positions=l1_positions,
            l2_positions=l2_positions,
            l3_positions=l3_positions,
            evicted_positions=frozenset(),
            generation=generation,
        )

    def _scan_positions(
        self,
        layer_idx: int,
        slot: int,
        cold_pos: torch.Tensor,
        l2_fill: int | None,
        l3_fill: int | None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        cold_tier = self._pools["cold_tier"][layer_idx, slot]
        cold_valid = self._pools["cold_valid"][layer_idx, slot]

        _cold_pos_list = cold_pos.tolist()
        _cold_valid_list = cold_valid.tolist()
        _cold_tier_list = cold_tier.tolist()
        _n_cold = len(_cold_pos_list)

        def read(scan: torch.Tensor | None, fill: int, expected_tier: int) -> tuple:
            if scan is None:
                return ()
            positions: list[int] = []
            seen: set[int] = set()
            for row in scan[:fill].tolist():
                if row < 0 or row >= _n_cold:
                    raise SwapAttentionTransactionError("scan row out of range")
                if row in seen:
                    raise SwapAttentionTransactionError("duplicate scan row")
                seen.add(row)
                if not _cold_valid_list[row] or _cold_tier_list[row] != expected_tier:
                    raise SwapAttentionTransactionError("scan row metadata mismatch")
                positions.append(_cold_pos_list[row])
            return tuple(positions)

        if l2_fill is None or l3_fill is None:
            l2_fill = (
                int(self._pools["l2_fill"][layer_idx, slot].item())
                if "l2_fill" in self._pools
                else 0
            )
            l3_fill = (
                int(self._pools["l3_fill"][layer_idx, slot].item())
                if "l3_fill" in self._pools
                else 0
            )
        l2_scan = self._pools["l2_scan"][layer_idx, slot]
        l3_scan = (
            self._pools["l3_scan"][layer_idx, slot]
            if "l3_scan" in self._pools
            else None
        )
        return (
            read(l2_scan, l2_fill, 0),
            read(l3_scan, l3_fill, 1),
        )

    def _accepted_input_refs(
        self, target: TargetCommitPlan, req_id: str
    ) -> list[AcceptedInputRef]:
        accepted: list[AcceptedInputRef] = []
        index = 0
        for row in range(target.absolute_positions.shape[0]):
            kind = int(target.row_kinds[row])
            if kind in (
                int(TargetRowKind.MANDATORY),
                int(TargetRowKind.ACCEPTED_DRAFT),
            ):
                accepted.append(
                    AcceptedInputRef(index, int(target.absolute_positions[row]))
                )
                index += 1
        return accepted

    def _test_sync_mirror_from_pools(self, layer_idx: int, slot: int) -> None:
        """Copy pool index state into the mirror (tests that seed pools)."""
        if not self._tier_mirrors:
            return
        m = self._tier_mirrors[layer_idx][slot]
        pools = self._pools
        m.l1_fill = int(pools["l1_fill"][layer_idx, slot].item())
        m.l1_start = int(pools["l1_start"][layer_idx, slot].item())
        if "l2_fill" in pools:
            m.l2_fill = int(pools["l2_fill"][layer_idx, slot].item())
        if "l3_fill" in pools:
            m.l3_fill = int(pools["l3_fill"][layer_idx, slot].item())
        m.l1_seq = pools["l1_seq"][layer_idx, slot].tolist()
        m.cold_seq = pools["cold_seq"][layer_idx, slot].tolist()
        m.cold_pos = pools["cold_pos"][layer_idx, slot].tolist()
        m.cold_valid = pools["cold_valid"][layer_idx, slot].tolist()
        m.l2_scan = pools["l2_scan"][layer_idx, slot].tolist()
        m.l3_scan = pools["l3_scan"][layer_idx, slot].tolist()

    def _mirror_apply_plan(
        self, layer_idx: int, slot: int,
        plan: TierCommitPlan, clear_rows: list[int],
    ) -> None:
        """Shadow one apply (bootstrap or tier-writes) from plan fields."""
        if not self._tier_mirrors:
            return
        self._tier_mirrors[layer_idx][slot].apply_plan(plan, clear_rows)

    def _mirror_reset_slot(self, slot: int) -> None:
        for layer_mirrors in self._tier_mirrors:
            if 0 <= slot < len(layer_mirrors):
                layer_mirrors[slot].reset()
        # A reset mutates the mirror without a partition-generation bump, so
        # the staged draft-score scans and cached replay maps for this slot
        # are stale.
        for key in [k for k in self._draft_stage_cache if k[1] == slot]:
            del self._draft_stage_cache[key]
        for key in [k for k in self._replay_map_cache if k[1] == slot]:
            del self._replay_map_cache[key]
        for key in [k for k in self._l3_row_indices_cache if k[1] == slot]:
            del self._l3_row_indices_cache[key]
        for key in [k for k in self._select_pos_cache if k[1] == slot]:
            del self._select_pos_cache[key]

    def _mirror_check(self, layer_idx: int, slot: int) -> None:
        """Cross-check mirror against tensors; env-gated debug only."""
        if os.environ.get("SWAPATT_MIRROR_CHECK") != "1":
            return
        if not self._tier_mirrors:
            return
        m = self._tier_mirrors[layer_idx][slot]
        pools = self._pools
        assert m.l1_fill == int(pools["l1_fill"][layer_idx, slot].item()), \
            (layer_idx, slot, m.l1_fill)
        assert m.l1_start == int(pools["l1_start"][layer_idx, slot].item()), \
            (layer_idx, slot, m.l1_start)
        if "l2_fill" in pools:
            assert m.l2_fill == int(pools["l2_fill"][layer_idx, slot].item()), \
                (layer_idx, slot, m.l2_fill)
        if "l3_fill" in pools:
            assert m.l3_fill == int(pools["l3_fill"][layer_idx, slot].item()), \
                (layer_idx, slot, m.l3_fill)
        assert m.l1_seq == pools["l1_seq"][layer_idx, slot].tolist(), \
            (layer_idx, slot)
        assert m.cold_seq == pools["cold_seq"][layer_idx, slot].tolist(), \
            (layer_idx, slot)
        assert m.cold_pos == pools["cold_pos"][layer_idx, slot].tolist(), \
            (layer_idx, slot)
        assert m.cold_valid == pools["cold_valid"][layer_idx, slot].tolist(), \
            (layer_idx, slot)
        assert m.l2_scan == pools["l2_scan"][layer_idx, slot].tolist(), \
            (layer_idx, slot)
        assert m.l3_scan == pools["l3_scan"][layer_idx, slot].tolist(), \
            (layer_idx, slot)

    def _replay_cpp_buffers(self, sizes: dict[str, int]):
        """Grow-only host buffers for the native ordered-replay op.

        The op's operands used to be rebuilt as fresh tensors on every
        (request, layer): six ``torch.tensor(list)`` constructions, four
        ``torch.empty`` outputs, six ``int(cnt[i])`` reads and four
        ``.tolist()`` reads. On buffers of a few hundred int64s the dispatcher
        cost dominates the data, and it was paid per (request x layer) -- 322
        times per round at conc=16. One grow-only set of buffers turns each of
        those into a write into storage that already exists; every byte handed
        to the op is identical. The numpy arrays are the storage and the torch
        tensors are zero-copy views of them, so output reads are plain numpy
        indexing.
        """
        # One buffer set per thread. build_tier_commit_plans runs this across
        # a thread pool, and the shared version of these buffers made the op's
        # operands race between layers -- the original per-call tensors were
        # implicitly thread-safe, so reusing them requires per-thread storage
        # (the same reason _replay_arena_tls exists above).
        key_t = threading.get_ident()
        entry = self._replay_cpp_tls.get(key_t)
        if entry is None:
            entry = ({}, {})
            self._replay_cpp_tls[key_t] = entry
        arrays, tensors = entry
        for key, need in sizes.items():
            have = arrays.get(key)
            if have is None or have.size < need:
                arrays[key] = np.empty(max(need, 1), dtype=np.int64)
                tensors[key] = torch.from_numpy(arrays[key])
        return arrays, tensors

    def _replay_tier_plan_cpp(
        self,
        record: _RoundRecord,
        layer_name: str,
        layer_idx: int,
        slot: int,
        partition: RetentionPartition,
        accepted_inputs: list[AcceptedInputRef],
        sink_positions: frozenset[int],
        l1_budget: int,
        l2_budget: int,
        l3_budget: int,
    ):
        """C++-backed ordered replay: one native call per (request, layer).

        The Python replay built ~110 ``CandidateRef`` objects per accepted row,
        gathered their scores through a dict/numpy path, dispatched the native
        selection, then rebuilt three Python sets -- all GIL-bound, and all
        repeated per (request x layer) per round. This assembles the closed
        candidate universe once, fills one score row per accepted input, and
        runs the entire ordered replay in ``swapatt_cpu_replay_tier_plan``.

        Score contract for the native op: for a position that physically lives
        in the L1 ring the score is the ring score, otherwise the cold-arena row
        score. The universe is exactly the L1 ring plus the cold arena -- the
        rows a candidate can resolve to -- and both score sources are computed
        here, so the op only reads the table.

        Bit-exact with the Python replay. Parity over random partitions:
        ``/tmp/swapatt_bench/replay_parity.py`` (400/400 exact).
        """
        from vllm.v1.attention.backends.swap_attn.retention import (
            RetentionReplayResult,
        )

        _rp0 = time.perf_counter_ns()
        mirror = self._tier_mirrors[layer_idx][slot]
        _l1_seq = mirror.l1_seq
        l1_fill = mirror.l1_fill
        l1_start = mirror.l1_start
        l1_cap = len(_l1_seq)
        cold_budget = len(mirror.cold_pos)

        _map_key = (layer_idx, slot, record.generations.get(layer_name))
        _cached = self._replay_map_cache.get(_map_key)
        if _cached is None:
            # Only ``cold_row_map`` is consumed downstream (the universe and
            # the per-position cold row lookup); the L1 ring map the Python
            # replay used is not read by this path, so rebuilding its 128
            # entries per call was pure waste.
            cold_row_map: dict[int, int] = {}
            if cold_budget > 0:
                _cold_pos = mirror.cold_pos
                _cold_valid = mirror.cold_valid
                for _row in range(cold_budget):
                    if _cold_valid[_row]:
                        cold_row_map[_cold_pos[_row]] = _row
            self._replay_map_cache = {_map_key: cold_row_map}
        else:
            cold_row_map = _cached

        if _PHASE_ON:
            _phase("rp_maps", time.perf_counter_ns() - _rp0)
            _tp = time.perf_counter_ns()
        n_acc = len(accepted_inputs)
        _journal = (
            self._gpu_journal if self._gpu_journal is not None else self._cpu_journal
        )
        assert _journal is not None
        scale = self._head_dim**-0.5
        generation = record.generations.get(layer_name)

        # --- arena score rows: reuse the batch prescore when present ---
        arena = torch.empty((n_acc, max(1, cold_budget)), dtype=torch.float32)
        _unscored: list[int] = []
        for _i, _ai in enumerate(accepted_inputs):
            _entry = self._prescored_arenas.get((slot, layer_name, _ai.index))
            if _entry is not None and _entry[0] == generation:
                arena[_i] = _entry[1]
            else:
                _unscored.append(_i)
        if _unscored and cold_budget > 0:
            # Same batched scorer as the ring rows: the rows all score the same
            # cold arena, so one call replaces one per row and the accumulation
            # order (and therefore every score bit) is unchanged.
            _cold_keys = self._pools["cold_k"][layer_idx, slot]
            _arena_q = [
                _journal[layer_idx, slot, accepted_inputs[_i].index]
                for _i in _unscored
            ]
            if os.environ.get("SWAPATT_DIAG_JOURNAL") == "1":
                _sp = record.journal_spans.get(layer_name)
                _fin = [
                    (
                        accepted_inputs[_i].index,
                        bool(torch.isfinite(_arena_q[_k].float()).all()),
                        str(_arena_q[_k].dtype),
                    )
                    for _k, _i in enumerate(_unscored)
                ]
                print(
                    f"[diag-journal] layer={layer_name}({layer_idx}) slot={slot} "
                    f"span_rows={None if _sp is None else _sp.rows} n_acc={n_acc} "
                    f"cold_budget={cold_budget} unscored={len(_unscored)} "
                    f"idx={[accepted_inputs[_i].index for _i in _unscored]} "
                    f"finite={_fin} gen={generation} phase={record.phase}",
                    flush=True,
                )
            for _k, _qr in enumerate(_arena_q):
                if _qr.dtype != torch.float16:
                    _arena_q[_k] = _qr.half()
            _arena_rows = torch.empty(
                (len(_unscored), cold_budget), dtype=torch.float32
            )
            _arena_stack = torch.stack(_arena_q)
            _diag_op_input("arena", _arena_stack)
            torch.ops._C.swapatt_cpu_retention_scores_accept_batch(
                _arena_stack,
                _cold_keys,
                _arena_rows,
                cold_budget,
                float(scale),
                self._q_heads // self._kv_heads,
            )
            for _k, _i in enumerate(_unscored):
                arena[_i] = _arena_rows[_k]

        if _PHASE_ON:
            _phase("rp_arena", time.perf_counter_ns() - _tp)
            _tr = time.perf_counter_ns()
        # --- ring score rows: ONLY the displaced prefix ---
        # Candidates are sorted(l2|l3) plus the row displaced out of L1 this
        # round; l2/l3 positions are cold-resident, and the replay raises if
        # the displaced position is already retained, so the only ring-resident
        # candidate is the displaced row itself. L1 is a FIFO queue, so those
        # are exactly the first `displaced` entries of the queue -- at most one
        # per accepted row. Scoring the whole L1 ring (up to 128 rows) instead
        # was ~16x more arithmetic than the replay can consume.
        _pd_l1 = list(partition.l1_positions)
        _disp_n = max(0, len(_pd_l1) + n_acc - l1_cap)
        _disp_pos = [
            _pd_l1[_k] for _k in range(min(_disp_n, len(_pd_l1)))
        ]
        _ring_pos_col: dict[int, int] = {}
        _t1 = time.perf_counter_ns()
        _t2 = _t1
        if _disp_pos:
            _mk = self._pools["l1_mirror_k"][layer_idx, slot]
            # The displaced rows are the queue head; their physical ring slots
            # follow from the queue start.
            _disp_slots = [(l1_start + _k) % l1_cap for _k in range(len(_disp_pos))]
            _t0 = time.perf_counter_ns()
            _idx, _kbuf, _sbuf = self._ring_batch_for_thread(_mk)
            _idx_np = _idx.numpy()
            _idx_np[: len(_disp_slots)] = _disp_slots
            _keys = _kbuf[: len(_disp_slots)]
            torch.index_select(_mk, 0, _idx[: len(_disp_slots)], out=_keys)
            if os.environ.get("SWAPATT_L1_MIRROR_CHECK") == "1":
                # The ring scores below are read out of the pinned host mirror,
                # which apply_tier_writes writes through (deferred D2H). Byte-
                # compare the gathered batch against the GPU ring -- the
                # execution source of truth -- at the one place the mirror is
                # actually read. The counter proves this branch was reached.
                self.increment_counter("l1_mirror_checks", 1)
                _gpu_rows = torch.index_select(
                    self._pools["l1_k"][layer_idx, slot], 0,
                    _idx[: len(_disp_slots)].to(
                        self._pools["l1_k"].device))
                _host_rows = _keys.cpu()
                assert torch.equal(_gpu_rows.cpu(), _host_rows), (
                    "L1 mirror out of sync with the GPU ring",
                    layer_name, slot, _disp_slots)
            if _PHASE_ON:
                _phase("rr_gather", time.perf_counter_ns() - _t0)
            _ring_scores = torch.empty(
                (n_acc, len(_disp_slots)), dtype=torch.float32)
            # One batched scorer call for all accepted rows against this one
            # key buffer. The per-row loop cost ~60 us per call and, because
            # the Python wrapper holds the GIL, ~7x that when the plan workers
            # run concurrently -- measured rr_score at 670 us/call at
            # SWAPATT_PLAN_PAR=1 versus 4720 us/call at 8, for identical work.
            # merge/accept-batch share the single-row scorer's accumulation
            # order, so the scores are bit-identical.
            _ring_q = [_journal[layer_idx, slot, _ai.index]
                       for _ai in accepted_inputs]
            if os.environ.get("SWAPATT_DIAG_JOURNAL") == "1":
                _rsp = record.journal_spans.get(layer_name)
                _rfin = [
                    (
                        _ai.index,
                        bool(torch.isfinite(_qr.float()).all()),
                    )
                    for _ai, _qr in zip(accepted_inputs, _ring_q)
                ]
                print(
                    f"[diag-journal-ring] layer={layer_name}({layer_idx}) "
                    f"slot={slot} span_rows={None if _rsp is None else _rsp.rows} "
                    f"n_acc={n_acc} l3_fill={l3_fill} "
                    f"finite={_rfin} phase={record.phase}",
                    flush=True,
                )
            for _k, _qr in enumerate(_ring_q):
                if _qr.dtype != torch.float16:
                    _ring_q[_k] = _qr.half()
            _ring_stack = torch.stack(_ring_q)
            _diag_op_input("ring", _ring_stack)
            torch.ops._C.swapatt_cpu_retention_scores_accept_batch(
                _ring_stack,
                _keys,
                _ring_scores,
                len(_disp_slots),
                float(scale),
                self._q_heads // self._kv_heads,
            )
            if _PHASE_ON:
                _phase("rr_score", time.perf_counter_ns() - _t1)
                _t2 = time.perf_counter_ns()
            # Keep the ring scores as the [n_acc, n_disp] array they already
            # are: the per-row dicts this used to build were only ever read
            # back position-by-position in the universe fill below.
            _rnp = _ring_scores.numpy()
            _ring_pos_col = {_pos: _j for _j, _pos in enumerate(_disp_pos)}

        if _PHASE_ON:
            _phase("rp_ring", time.perf_counter_ns() - _tr)
            _tu = time.perf_counter_ns()
        if _PHASE_ON:
            _phase("rr_dicts", time.perf_counter_ns() - _t2)
        # --- closed candidate universe ---
        # Exactly the rows a candidate can resolve to: the L1 ring (an L1 row,
        # or a cold row displaced out of the ring this round -- which is why
        # the ring takes precedence in the score lookup) and the cold arena.
        # An accepted row that is in neither is a TARGET-only candidate, which
        # the Python selector rejects outright (no scheduler paged-KV binding),
        # so it is deliberately absent here and the native op raises the same
        # way if the replay ever asks for its score.
        universe = sorted(set(_disp_pos) | set(cold_row_map))
        _anp = arena.numpy()
        universe_scores = torch.empty(
            (n_acc, len(universe)), dtype=torch.float32)
        _unp = universe_scores.numpy()
        # Fill the cold scores in one fancy index instead of a Python loop over
        # n_acc x len(universe) (~1600 iterations per (request, layer)), then
        # overwrite the columns that are ring-resident -- at most one per
        # displaced row, the same precedence the Python selector applies. Both
        # writes are float32-to-float32, so the table is bit-identical.
        # A universe position is either cold-resident or ring-resident; the
        # ring columns are overwritten below, so they get a placeholder row
        # here (the original loop likewise only consulted cold_row_map on the
        # non-ring branch).
        _cold_rows = np.fromiter(
            (cold_row_map.get(_p, 0) for _p in universe),
            dtype=np.intp,
            count=len(universe),
        )
        _unp[:, :] = _anp[:, _cold_rows]
        if _ring_pos_col:
            _uni_col = {_p: _u for _u, _p in enumerate(universe)}
            for _pos, _j in _ring_pos_col.items():
                _u = _uni_col.get(_pos)
                if _u is not None:
                    _unp[:, _u] = _rnp[:, _j]

        if _PHASE_ON:
            _phase("rp_universe", time.perf_counter_ns() - _tu)
            _tc = time.perf_counter_ns()
        # --- native ordered replay ---
        _n_l1p = len(partition.l1_positions)
        _n_l2p = len(partition.l2_positions)
        _n_l3p = len(partition.l3_positions)
        _n_evp = len(partition.evicted_positions)
        _arrays, _views = self._replay_cpp_buffers({
            "acc": n_acc,
            "uni": len(universe),
            "l1p": _n_l1p,
            "l2p": _n_l2p,
            "l3p": _n_l3p,
            "sink": len(sink_positions),
            "evp": _n_evp,
            # The op requires each output to be at least its budget wide.
            "l1o": max(1, l1_cap),
            "l2o": max(1, l2_budget),
            "l3o": max(1, l3_budget),
            "evo": cold_budget + n_acc + _n_evp,
            "cnt": 6,
        })
        _arrays["acc"][:n_acc] = np.fromiter(
            (a.abs_position for a in accepted_inputs),
            dtype=np.int64,
            count=n_acc,
        )
        _arrays["uni"][: len(universe)] = universe
        _arrays["l1p"][:_n_l1p] = partition.l1_positions
        _arrays["l2p"][:_n_l2p] = partition.l2_positions
        _arrays["l3p"][:_n_l3p] = partition.l3_positions
        _arrays["sink"][: len(sink_positions)] = sorted(sink_positions)
        _arrays["evp"][:_n_evp] = sorted(partition.evicted_positions)
        # The op writes only the first `fill` rows of each output, and the
        # reads below slice by the returned fills, so the buffers must be clean
        # where the previous call stopped writing. Freshly allocated memory is
        # already zero, which is why this was invisible until the buffers were
        # made reusable -- and why the failure appeared as a phantom position
        # being treated as retained.
        torch.ops._C.swapatt_cpu_replay_tier_plan(
            _views["acc"][:n_acc],
            _views["uni"][: len(universe)],
            universe_scores,
            _views["l1p"][:_n_l1p],
            _views["l2p"][:_n_l2p],
            _views["l3p"][:_n_l3p],
            _views["sink"][: len(sink_positions)],
            _views["evp"][:_n_evp],
            _views["l1o"][: max(1, l1_cap)],
            _views["l2o"][: max(1, l2_budget)],
            _views["l3o"][: max(1, l3_budget)],
            _views["evo"][: cold_budget + n_acc + _n_evp],
            _views["cnt"][:6],
            l1_cap,
            l2_budget,
            l3_budget,
        )
        if _PHASE_ON:
            _phase("rp_cpp", time.perf_counter_ns() - _tc)
        _cnt = _arrays["cnt"]
        l1_fill_out = int(_cnt[0])
        l2_fill_out = int(_cnt[1])
        l3_fill_out = int(_cnt[2])
        ev_fill_out = int(_cnt[3])
        final = RetentionPartition(
            l1_positions=tuple(_arrays["l1o"][:l1_fill_out].tolist()),
            l2_positions=tuple(_arrays["l2o"][:l2_fill_out].tolist()),
            l3_positions=tuple(_arrays["l3o"][:l3_fill_out].tolist()),
            evicted_positions=frozenset(_arrays["evo"][:ev_fill_out].tolist()),
            generation=partition.generation + 1,
        )
        return RetentionReplayResult(
            final=final,
            steps=(),
            confirmed_promotions=int(_cnt[4]),
            demotions=int(_cnt[5]),
            evictions=0,
        )

    def _plan_from_replay(
        self,
        record: _RoundRecord,
        req_id: str,
        layer_name: str,
        target: TargetCommitPlan | None,
        result,
        round_id: SpecRound,
        accepted_inputs: list[AcceptedInputRef],
    ) -> TierCommitPlan:
        import time as _time_m
        _tmat_read = _time_m.perf_counter_ns()
        layer_idx = self._layer_idx[layer_name]
        slot = round_id.request_slot
        l1_budget = self._config.l1_budget
        self._mirror_check(layer_idx, slot)
        mirror = self._tier_mirrors[layer_idx][slot]
        l1_fill = mirror.l1_fill
        l1_start = mirror.l1_start
        l2_fill = mirror.l2_fill
        l3_fill = mirror.l3_fill
        _cold_pos_list = list(mirror.cold_pos)
        _cold_seq_list = list(mirror.cold_seq)
        _l1_seq_list = list(mirror.l1_seq)
        old_l2_rows = list(mirror.l2_scan[:l2_fill])
        old_l3_rows = list(mirror.l3_scan[:l3_fill])
        cold_budget = len(_cold_pos_list)
        old_cold_rows = old_l2_rows + old_l3_rows
        # Single-pass inversion (row_to_pos was dead: only fed the line
        # below). Identical mapping, one fewer 768-entry dict build.
        pos_to_row = {_cold_pos_list[row]: row for row in old_cold_rows}
        # Fused ring map (the intermediate position list was dead).
        # Identical mapping, one fewer 128-entry list + enumerate pass.
        l1_ring_by_pos = {
            _l1_seq_list[(l1_start + j) % l1_budget]: (l1_start + j) % l1_budget
            for j in range(l1_fill)
        }
        target_positions = (
            {
                int(position): int(paged_slot)
                for position, paged_slot in zip(
                    target.absolute_positions, target.physical_slots
                )
            }
            if target is not None
            else {}
        )
        final = result.final
        if self._metrics_enabled:
            self.increment_counter(
                "mat_read_us",
                (_time_m.perf_counter_ns() - _tmat_read) // 1_000)
        _tmat_build = _time_m.perf_counter_ns()
        moves: list[TierMove] = []
        retained_rows: set[int] = set()
        pending_new: list[tuple[int, TierDisposition]] = []
        for position in final.l2_positions:
            row = pos_to_row.get(position)
            if row is None:
                pending_new.append((position, TierDisposition.L2))
            else:
                retained_rows.add(row)
                moves.append(
                    TierMove(
                        _cold_seq_list[row],
                        position,
                        TierMoveSource.ARENA_ROW,
                        row,
                        TierDisposition.L2,
                        row,
                        False,
                    )
                )
        for position in final.l3_positions:
            row = pos_to_row.get(position)
            if row is None:
                pending_new.append((position, TierDisposition.L3))
            else:
                retained_rows.add(row)
                moves.append(
                    TierMove(
                        _cold_seq_list[row],
                        position,
                        TierMoveSource.ARENA_ROW,
                        row,
                        TierDisposition.L3,
                        row,
                        False,
                    )
                )
        # Early-break hole scan: zip(pending_new, holes) only consumes
        # len(pending_new) holes; scanning all 768 rows to confirm emptiness
        # of the tail wastes ~37K iterations/round. Stop at need.
        _need = len(pending_new)
        if _need:
            holes = []
            for row in range(cold_budget):
                if row not in retained_rows:
                    holes.append(row)
                    if len(holes) >= _need:
                        break
        else:
            holes = []
        if len(pending_new) > len(holes):
            raise SwapAttentionTransactionError(
                "cold arena has no hole for every newly retained row"
            )
        destination_of: dict[int, int] = {}
        for (position, disposition), hole in zip(pending_new, holes):
            if position in target_positions:
                source = TierMoveSource.PAGED_SLOT
                source_physical = target_positions[position]
                sequence = position
            elif position in l1_ring_by_pos:
                ring_slot = l1_ring_by_pos[position]
                source = TierMoveSource.L1_RING
                source_physical = ring_slot
                sequence = _l1_seq_list[ring_slot]
            else:
                raise SwapAttentionTransactionError(
                    f"newly retained position {position} has no source"
                )
            moves.append(
                TierMove(
                    sequence,
                    position,
                    source,
                    source_physical,
                    disposition,
                    hole,
                    True,
                )
            )
            destination_of[position] = hole
        evicted_sequences: list[int] = []
        for position in sorted(final.evicted_positions):
            if position in pos_to_row:
                row = pos_to_row[position]
                source = TierMoveSource.ARENA_ROW
                source_physical = row
                sequence = _cold_seq_list[row]
            elif position in target_positions:
                source = TierMoveSource.PAGED_SLOT
                source_physical = target_positions[position]
                sequence = position
            elif position in l1_ring_by_pos:
                ring_slot = l1_ring_by_pos[position]
                source = TierMoveSource.L1_RING
                source_physical = ring_slot
                sequence = _l1_seq_list[ring_slot]
            else:
                raise SwapAttentionTransactionError(
                    f"evicted position {position} has no source"
                )
            moves.append(
                TierMove(
                    sequence,
                    position,
                    source,
                    source_physical,
                    TierDisposition.EVICTED,
                    -1,
                    False,
                )
            )
            evicted_sequences.append(sequence)
        accepted = accepted_inputs
        num_accepted = len(accepted)
        displaced = max(0, l1_fill + num_accepted - l1_budget)
        displaced_old = min(displaced, l1_fill)
        surviving = num_accepted - max(0, displaced - l1_fill)
        accepted_positions = [a.abs_position for a in accepted]
        l1_ring_writes = [
            (
                (l1_start + l1_fill + index) % l1_budget,
                accepted_positions[index],
            )
            for index in range(num_accepted - surviving, num_accepted)
        ]
        new_l1_start = (l1_start + displaced_old) % l1_budget
        new_l1_fill = l1_fill + num_accepted - displaced
        if new_l1_fill != len(final.l1_positions):
            raise SwapAttentionTransactionError("replay L1 length mismatch")
        if len({ring_slot for ring_slot, _ in l1_ring_writes}) != len(l1_ring_writes):
            raise SwapAttentionTransactionError("ring write slot collision")

        def scan_row(position: int) -> int:
            row = pos_to_row.get(position)
            if row is None:
                row = destination_of[position]
            return row

        new_l2_scan = [scan_row(position) for position in final.l2_positions]
        new_l3_scan = [scan_row(position) for position in final.l3_positions]
        l2_replica_rows = [
            index
            for index in range(len(new_l2_scan))
            if index >= len(old_l2_rows) or old_l2_rows[index] != new_l2_scan[index]
        ]
        for destination_row in destination_of.values():
            if destination_row in retained_rows:
                raise SwapAttentionTransactionError("write clobbers a retained source")
        generation = record.generations[layer_name]
        if self._metrics_enabled:
            self.increment_counter(
                "mat_build_us",
                (_time_m.perf_counter_ns() - _tmat_build) // 1_000)
        return TierCommitPlan(
            round=round_id,
            req_id=req_id,
            layer_name=layer_name,
            generation=generation,
            next_generation=generation + 1,
            moves=moves,
            evicted_sequences=evicted_sequences,
            new_l1_start=new_l1_start,
            new_l1_fill=new_l1_fill,
            new_l2_fill=len(final.l2_positions),
            new_l3_fill=len(final.l3_positions),
            l1_ring_writes=l1_ring_writes,
            l2_scan=new_l2_scan,
            l3_scan=new_l3_scan,
            l2_replica_rows=l2_replica_rows,
        )

    def _publish_overlays(self, record: _RoundRecord) -> None:
        plan = record.target_plan
        if plan is None:
            return
        round_id = plan.round
        accepted_count = int(plan.accepted_target_input_counts[0])
        accepted_positions = frozenset(
            int(position) for position in plan.absolute_positions[:accepted_count]
        )
        slot_records = self._overlays[round_id.request_slot]
        for key in list(slot_records.keys()):
            overlay = slot_records[key]
            if (
                overlay.request_generation != round_id.request_generation
                or overlay.round_id != round_id.round_id
                or overlay.layer_name not in record.generations
            ):
                continue
            final_state = (
                OverlayState.ACCEPTED_PAGED
                if overlay.absolute_position in accepted_positions
                else OverlayState.RESERVED
            )
            if overlay.state is not final_state:
                apply_overlay_transition(overlay.state, final_state)
            del slot_records[key]

    def _return_overlays_to_reserved(self, round_id: SpecRound) -> None:
        slot_records = self._overlays.get(round_id.request_slot, {})
        for key in list(slot_records.keys()):
            overlay = slot_records[key]
            if (
                overlay.request_generation != round_id.request_generation
                or overlay.round_id != round_id.round_id
            ):
                continue
            if overlay.state is not OverlayState.RESERVED:
                apply_overlay_transition(overlay.state, OverlayState.RESERVED)
            del slot_records[key]

    def _validate_journals_cover_plan(
        self, record: _RoundRecord, plan: TargetCommitPlan
    ) -> None:
        accepted_count = int(plan.accepted_target_input_counts[0])
        for layer_name in record.generations:
            span = record.journal_spans.get(layer_name)
            if span is None:
                raise SwapAttentionTransactionError(
                    f"no journal span for layer {layer_name}"
                )
            if span.partition_generation != record.generations[layer_name]:
                self.increment_counter("stale_results_discarded")
                raise SwapAttentionTransactionError(
                    f"journal generation mismatch for layer {layer_name}"
                )
            if accepted_count < 1 or span.rows < accepted_count:
                raise SwapAttentionTransactionError(
                    "journal covers fewer rows than the accepted prefix"
                )
            if span.position_start != int(plan.absolute_positions[0]):
                raise SwapAttentionTransactionError("journal position range mismatch")

    def bind_paged_kv(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Bind the scheduler paged-KV caches for the async commit path.

        ``apply_tier_writes(plan)`` without ``source_rows`` (async flow)
        reads the accepted target rows from the scheduler paged cache.
        """
        self._paged_kv_cache = kv_caches

    def paged_kv_cache(self, layer_name: str) -> torch.Tensor:
        """Return the bound scheduler paged-KV cache of one active layer."""
        if self._paged_kv_cache is None:
            raise RuntimeError("SwapAttention: paged KV not bound")
        return self._paged_kv_cache[layer_name]

    def _paged_row_kv(self, source_physical: int, layer_idx: int, slot: int):
        assert self._paged_kv_cache is not None
        kv_cache = self._paged_kv_cache[self._layer_names[layer_idx]]
        block_size = kv_cache.shape[2]
        block_id = source_physical // block_size
        offset = source_physical % block_size
        return kv_cache[block_id, 0, offset], kv_cache[block_id, 1, offset]

    def _copy_paged_row_into(
        self,
        paged_slot: int,
        k_dest: torch.Tensor,
        v_dest: torch.Tensor,
        layer_idx: int,
        slot: int,
    ) -> None:
        k, v = self._paged_row_kv(paged_slot, layer_idx, slot)
        k_dest.copy_(k)
        v_dest.copy_(v)

    def _write_ring_rows_batched(
        self,
        writes,
        layer_idx: int,
        seq_to_slot: dict[int, int],
        l1_k: torch.Tensor,
        l1_v: torch.Tensor,
        l1_seq: torch.Tensor,
    ) -> None:
        """Write every ring row of one plan with four indexed launches.

        The rows all live in the layer's paged cache, so the gather is one
        advanced-index read per plane and the scatter is one ``index_copy_``
        per plane; ``l1_seq`` is host-resident and keeps its per-row assignment.
        """
        assert self._paged_kv_cache is not None
        cache = self._paged_kv_cache[self._layer_names[layer_idx]]
        block_size = cache.shape[2]
        device = cache.device
        physical = torch.tensor(
            [seq_to_slot[sequence] for _, sequence in writes],
            dtype=torch.int64,
            device=device,
        )
        block_ids = torch.div(physical, block_size, rounding_mode="floor")
        offsets = physical % block_size
        ring_slots = torch.tensor(
            [ring_slot for ring_slot, _ in writes],
            dtype=torch.int64,
            device=device,
        )
        l1_k.index_copy_(0, ring_slots, cache[block_ids, 0, offsets])
        l1_v.index_copy_(0, ring_slots, cache[block_ids, 1, offsets])
        for ring_slot, sequence in writes:
            l1_seq[ring_slot] = sequence

    def _paged_slot_map(
        self, plan: TierCommitPlan
    ) -> tuple[dict[int, int], dict[int, int]]:
        """Return (sequence -> paged slot, sequence -> occurrence count).

        ``_paged_slot_of`` scanned the target plan's whole position array with
        ``np.flatnonzero`` once per written ring row -- ~14 numpy passes per
        (request, layer) on arrays that only shrink. Building the map once per
        plan makes each lookup a dict hit; the occurrence counts carry the
        original uniqueness contract across unchanged.
        """
        record = self._require_round(plan.round)
        target = record.target_plan
        if target is None:
            raise SwapAttentionTransactionError("tier write before target plan")
        slots: dict[int, int] = {}
        counts: dict[int, int] = {}
        for position, physical in zip(
            target.absolute_positions.tolist(), target.physical_slots.tolist()
        ):
            key = int(position)
            counts[key] = counts.get(key, 0) + 1
            slots[key] = int(physical)
        return slots, counts

    def _paged_slot_of(self, plan: TierCommitPlan, sequence: int) -> int:
        record = self._require_round(plan.round)
        target = record.target_plan
        if target is None:
            raise SwapAttentionTransactionError("tier write before target plan")
        matches = np.flatnonzero(target.absolute_positions == sequence)
        if matches.shape[0] != 1:
            raise SwapAttentionTransactionError(
                f"no unique paged slot for sequence {sequence}"
            )
        return int(target.physical_slots[int(matches[0])])

    def _copy_arena_row_from_ring(
        self,
        l1_k: torch.Tensor,
        l1_v: torch.Tensor,
        cold_k: torch.Tensor,
        cold_v: torch.Tensor,
        source_physical: int,
        destination_row: int,
        row_bytes: int,
    ) -> None:
        # The cold arena is pinned host memory, so a row moves with one
        # non-blocking D2H per tensor. The staged form (GPU->GPU into the
        # shared scratch, a full device synchronization, then a host memcpy out
        # of it) moved the same bytes but paid one device synchronization per
        # row; at decode the queue is deep, so each of those waits on the whole
        # batch's outstanding work. The copies below are stream-ordered and
        # every row has a distinct destination, so a single barrier after the
        # copy loop gives the same visibility.
        if self._config.uses_cpu_l3:
            # One non-blocking host copy per tensor; the barrier for all of
            # them is taken once after the copy loop.
            cold_k[destination_row].copy_(
                l1_k[source_physical], non_blocking=True
            )
            cold_v[destination_row].copy_(
                l1_v[source_physical], non_blocking=True
            )
            self.increment_counter("l1_eviction_d2h_bytes", row_bytes)
            self._arena_d2h_pending = True
        else:
            cold_k[destination_row].copy_(l1_k[source_physical])
            cold_v[destination_row].copy_(l1_v[source_physical])

    def _copy_arena_row_from_dense(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        cold_k: torch.Tensor,
        cold_v: torch.Tensor,
        destination_row: int,
        row_bytes: int,
    ) -> None:
        # Direct non-blocking D2H into pinned cold storage; see
        # _copy_arena_row_from_ring for why the staged form was slower.
        if self._config.uses_cpu_l3:
            cold_k[destination_row].copy_(k, non_blocking=True)
            cold_v[destination_row].copy_(v, non_blocking=True)
            self.increment_counter("l3_ingest_d2h_bytes", row_bytes)
            self._arena_d2h_pending = True
        else:
            cold_k[destination_row].copy_(k)
            cold_v[destination_row].copy_(v)
