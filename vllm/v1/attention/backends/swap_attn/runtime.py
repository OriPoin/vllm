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
import heapq
import json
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
    CpuTopology,
)
from vllm.v1.attention.backends.swap_attn.model_contract import Qwen3ModelContract
from vllm.v1.attention.backends.swap_attn.ops import copy_ring_row_to_transfer_scratch
from vllm.v1.attention.backends.swap_attn.partial_attention import (
    KvSpan,
    PartialAttentionState,
    TargetAttentionStates,
    TargetAttentionWorkspace,
    allocate_target_attention_workspace,
    empty_partial_state_,
    validate_partial_state_values_cuda,
    warm_target_attention_kernels,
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
    cpu_retention_scores_into,
    cpu_select_retention_into,
    cuda_paged_retention_scores_into,
    cuda_retention_scores_into,
    read_selection,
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
    draft_trigger_status_d2h_bytes: int = 0
    direct_target_tails: int = 0
    promotion_interruptions: int = 0
    max_k_completions: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0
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
    cpu_timeout_poisons: int = 0
    model_runner_step_wall_us: int = 0
    model_runner_steps: int = 0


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


def _workspace_bytes_for(max_target_rows: int, q_heads: int, head_dim: int) -> int:
    from vllm.v1.attention.backends.swap_attn.partial_attention import (
        workspace_storage_bytes,
    )

    return workspace_storage_bytes(max_target_rows, q_heads, head_dim)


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
    target_workspace = _workspace_bytes_for(max_target_rows, q_heads, head_dim)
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
        self._retention_scratch: torch.Tensor | None = None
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
        self._target_result_enqueued: bool = False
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
        self._bootstrap_status: torch.Tensor | None = None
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

            journal_shape = (nlayers, cap, self.max_target_rows, q_heads, head_dim)
            if self._config.uses_cpu_l3:
                if executor is None:
                    raise RuntimeError(
                        "SwapAttention: backend "
                        f"{self._config.l3_backend} requires a cpu_topology"
                    )
                self._gpu_journal = None
                self._cpu_journal = executor.allocate_pinned(journal_shape, dtype)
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
            self._replay_status = torch.zeros(1, dtype=torch.int32, device=op_device)
            self._bootstrap_status = torch.zeros(1, dtype=torch.int32, device=device)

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
            )
            self._target_workspace = target_workspace
            warm_target_attention_kernels(target_workspace)

            self._pools = new_pools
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
        self._score_selection = [
            [
                RetentionSelectionBuffers.make(
                    torch.device("cpu"),
                    self._config.l2_budget,
                    self._config.l3_budget,
                    cold,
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
            current_generation = int(self._partition_generations[li, slot].item())
            if record.generations[layer_name] != current_generation:
                raise RuntimeError("CPU draft partition generation mismatch")
            l2_fill = int(self._pools["l2_fill"][li, slot].item())
            l3_fill = int(self._pools["l3_fill"][li, slot].item())
            l2_rows = self._pools["l2_scan"][li, slot, :l2_fill]
            l3_rows = self._pools["l3_scan"][li, slot, :l3_fill]
            rows = torch.cat((l2_rows, l3_rows))
            row_ids = [int(row) for row in rows.tolist()]
            if len(set(row_ids)) != len(row_ids):
                raise RuntimeError("CPU draft scan contains duplicate arena row")
            if any(row < 0 or row >= cold for row in row_ids):
                raise RuntimeError("CPU draft scan arena row out of range")
            valid = self._pools["cold_valid"][li, slot]
            tier = self._pools["cold_tier"][li, slot]
            for row in row_ids[:l2_fill]:
                if not bool(valid[row]) or int(tier[row]) != 0:
                    raise RuntimeError("CPU draft L2 scan metadata mismatch")
            for row in row_ids[l2_fill:]:
                if not bool(valid[row]) or int(tier[row]) != 1:
                    raise RuntimeError("CPU draft L3 scan metadata mismatch")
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

    def dispatch_draft_score_jobs(self, layer_name: str) -> None:
        """Publish one arena-span score job per (request, layer).

        The job scores the frozen B2 cold arena rows ``[0, cold_budget)``;
        candidate/sink positions are compacted from ``l2_scan``/``l3_scan``
        through ``cold_pos``/``cold_sink`` into the pinned scratch with
        bounded ``index_select`` temporaries (the same indexing order the
        GPU path performs with its B2 selection buffers).
        """
        step = self._draft_step
        if step is None:
            raise RuntimeError("SwapAttention: dispatch outside a draft step")
        li = self._layer_idx.get(layer_name)
        if li is None:
            raise RuntimeError(f"SwapAttention: layer {layer_name} is not active")
        self._d2h_done_events[li].synchronize()
        num_kv_groups = self._q_heads // self._kv_heads
        scale = self._head_dim**-0.5
        published = 0
        cold_rows = self._config.l2_budget + self._config.l3_budget
        for req_id, round_identity in step.rounds.items():
            slot = round_identity.request_slot
            l2_fill = int(self._pools["l2_fill"][li, slot].item())
            l3_fill = int(self._pools["l3_fill"][li, slot].item())
            kv_rows = l2_fill + l3_fill
            partition_generation = int(self._partition_generations[li, slot].item())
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
                )
                published += 1
            if kv_rows > 0:
                scans = torch.cat(
                    [
                        self._pools["l2_scan"][li, slot, :l2_fill],
                        self._pools["l3_scan"][li, slot, :l3_fill],
                    ]
                ).cpu()
                candidates = self._candidate_positions[li, slot, :kv_rows]
                candidates.copy_(
                    self._pools["cold_pos"][li, slot].index_select(0, scans)
                )
                l2_scan = self._pools["l2_scan"][li, slot, :l2_fill].cpu()
                l2_sink = self._pools["cold_sink"][li, slot].index_select(0, l2_scan)
                sink_rows = l2_scan[l2_sink]
                self._score_sink_positions[li, slot, : sink_rows.shape[0]].copy_(
                    self._pools["cold_pos"][li, slot].index_select(0, sink_rows)
                )
                self._sink_fill[li, slot] = sink_rows.shape[0]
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
                triggered = False
                layer_scores: list[torch.Tensor] = []
                layer_triggers: list[int] = []
                for li in range(len(self._layer_names)):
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
                        scans = torch.cat(
                            [
                                self._pools["l2_scan"][li, slot, : exp.l2_fill],
                                self._pools["l3_scan"][li, slot, : exp.l3_fill],
                            ]
                        ).cpu()
                        buffers.scores[:kv_rows].copy_(scores.index_select(0, scans))
                        candidates = self._candidate_positions[li, slot, :kv_rows]
                        sinks = self._score_sink_positions[
                            li, slot, : int(self._sink_fill[li, slot])
                        ]
                        l3_view = self._candidate_positions[
                            li, slot, exp.l2_fill : kv_rows
                        ]
                        selection_started_ns = time.perf_counter_ns()
                        cpu_select_retention_into(buffers, candidates, sinks, l3_view)
                        layer_trigger = int(read_selection(buffers).trigger)
                        self.increment_counter(
                            "promotion_score_us",
                            (time.perf_counter_ns() - selection_started_ns) // 1_000,
                        )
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
        for key in ("cold_tier",):
            if key in self._pools:
                self._pools[key][:, slot] = 0
        for key in ("cold_valid", "cold_sink"):
            if key in self._pools:
                self._pools[key][:, slot] = False
        for key in ("l1_k", "l1_v", "cold_k", "cold_v", "l2_replica_k", "l2_replica_v"):
            if key in self._pools:
                self._pools[key][:, slot].zero_()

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

        shutdown_error: BaseException | None = None
        if self._cpu_executor is not None:
            executor = self._cpu_executor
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
        host_store = self._pools["bootstrap_scores_host"]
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

        for abs_start in range(0, earlier, chunk_rows):
            count = min(chunk_rows, earlier - abs_start)
            accumulator = accumulator_store[:count]
            scratch = scratch_store[:count]
            for q_idx in range(nq):
                query_row = tail[(tail_start + q_idx) % tail.shape[0]]
                cuda_paged_retention_scores_into(
                    scratch,
                    query_row,
                    kv_cache,
                    block_table,
                    abs_start,
                    count,
                    self._head_dim**-0.5,
                    self._q_heads // self._kv_heads,
                    status,
                )
                if q_idx == 0:
                    accumulator.copy_(scratch)
                else:
                    accumulator.add_(scratch)
            accumulator.div_(float(nq))
            host_store[:count].copy_(accumulator, non_blocking=False)
            for offset in range(count):
                position = abs_start + offset
                score = float(host_store[offset].item())
                if position in sinks:
                    sink_scores[position] = score
                    continue
                item = (score, -position, position)
                if len(best_non_sinks) < non_sink_limit:
                    heapq.heappush(best_non_sinks, item)
                elif non_sink_limit and item[:2] > best_non_sinks[0][:2]:
                    heapq.heapreplace(best_non_sinks, item)

        compact_scores = dict(sink_scores)
        compact_scores.update(
            (position, score) for score, _neg_position, position in best_non_sinks
        )
        compact_positions = sorted(compact_scores)
        candidates = [
            CandidateRef(CandidateSource.COLD, position)
            for position in compact_positions
        ]
        selection = select_retention(
            candidates,
            [compact_scores[position] for position in compact_positions],
            sinks,
            eff_l2,
            eff_l3,
            frozenset(),
        )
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
        if plan.new_l1_fill < l1_seq.shape[0]:
            l1_seq[plan.new_l1_fill :] = 0

        self._pools["l1_start"][layer_idx, slot] = plan.new_l1_start
        self._pools["l1_fill"][layer_idx, slot] = plan.new_l1_fill
        if "l2_fill" in self._pools:
            self._pools["l2_fill"][layer_idx, slot] = plan.new_l2_fill
        if "l3_fill" in self._pools:
            self._pools["l3_fill"][layer_idx, slot] = plan.new_l3_fill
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

        self._partition_generations[layer_idx, slot] = 1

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
            "draft_trigger_status_d2h_bytes",
            "direct_target_tails",
            "promotion_interruptions",
            "max_k_completions",
            "draft_tokens_proposed",
            "draft_tokens_accepted",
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
            "cpu_timeout_poisons",
            "model_runner_step_wall_us",
            "model_runner_steps",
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

    def acquire_target_states(self, rows: int) -> TargetAttentionStates:
        if self._target_workspace is None:
            raise RuntimeError("SwapAttention: target workspace not initialized")
        return self._target_workspace.states(rows)

    def release_target_states(self) -> None:
        if self._target_workspace is None:
            raise RuntimeError("SwapAttention: target workspace not initialized")
        self._target_workspace.release()

    # ------------------------------------------------------------------
    # CPU partial bridge
    # ------------------------------------------------------------------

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
        slot, li = self._resolve(req_id, layer_name)
        l3_fill = int(self._pools["l3_fill"][li, slot].item())
        lease = self._cpu_executor.lease(query_block.shape[0])
        self._target_lease = lease
        self._target_result_enqueued = False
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
        self.increment_counter("target_query_rows_total", query_block.shape[0])
        self.increment_counter(
            "l3_fill_layer_transaction_rows",
            query_block.shape[0] * l3_fill,
        )
        self._target_d2h_done_event.synchronize()
        if self._metrics_enabled and self._target_d2h_start_event is not None:
            d2h_us = int(
                self._target_d2h_start_event.elapsed_time(self._target_d2h_done_event)
                * 1_000
            )
            self.increment_counter("query_d2h_us", d2h_us)
            self.increment_counter("query_d2h_calls", 1)
        self.record_target_query_journal(
            round_identity,
            req_id,
            layer_name,
            lease.query,
            position_start=position_start,
        )
        if l3_fill == 0:
            empty_partial_state_(lease.state)
        else:
            keys = self._pools["cold_k"][li, slot]
            values = self._pools["cold_v"][li, slot]
            # l3_scan lives on the device; the CPU workers index pinned
            # cold K/V with these row ids, so fetch the small slice host-side
            # (same per-round D2H metadata pattern as prepare_cpu_draft_round).
            row_indices = self._pools["l3_scan"][li, slot, :l3_fill].cpu()
            num_kv_groups = self._q_heads // self._kv_heads
            scale = self._head_dim**-0.5
            task_started_ns = time.perf_counter_ns()
            try:
                self._cpu_executor.compute_into(
                    lease,
                    keys,
                    values,
                    l3_fill,
                    num_kv_groups,
                    scale,
                    row_indices=row_indices,
                )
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
        with torch.cuda.stream(self._transfer_stream):
            if self._metrics_enabled and self._target_h2d_start_event is not None:
                self._target_h2d_start_event.record(self._transfer_stream)
            destination.output.copy_(lease.state.output)
            destination.lse.copy_(lease.state.lse)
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
        workspace = self._target_workspace
        if workspace is None:
            return 0
        seen: set[int] = set()
        total = 0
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
                    "draft_tokens_rejected": counters.draft_tokens_rejected,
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
                    "cpu_timeout_poisons": counters.cpu_timeout_poisons,
                    "model_runner_step_wall_us": (counters.model_runner_step_wall_us),
                    "model_runner_steps": counters.model_runner_steps,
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
        if not accepted_inputs:
            raise SwapAttentionTransactionError("no accepted rows for request")
        layer_idx = self._layer_idx[layer_name]
        slot = round_id.request_slot
        partition = self._current_partition(
            layer_idx, slot, record.generations[layer_name]
        )
        sink_positions = self._sink_positions() & (
            set(partition.l2_positions) | set(partition.l3_positions)
        )
        # Sink protection applies only to the cold rows the selection
        # actually sees: a pre-bootstrap cold arena (first async commit,
        # journal-only sync flow) has no sink rows to protect yet.
        selector = ArenaReplayScoreSelector(self, req_id, layer_name)
        result = replay_accepted_queries(
            partition,
            accepted_inputs,
            selector,
            self._config.l1_budget,
            self._config.l2_budget if self._config.uses_l2 else 0,
            self._config.l3_budget if self._config.uses_l3 else 0,
            sink_positions,
        )
        plan = self._plan_from_replay(
            record, req_id, layer_name, target, result, round_id, accepted_inputs
        )
        plan.validate()
        plan.validate_unique_dispositions(
            self._config.l1_budget,
            self._config.l2_budget,
            self._config.l3_budget,
        )
        record.tier_plans[layer_name] = plan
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
        if _tier_rows:
            cold_tier[_tier_rows] = torch.tensor(_tier_vals, dtype=torch.int8)
            cold_seq[_tier_rows] = torch.tensor(_seq_vals, dtype=torch.int64)
            cold_pos[_tier_rows] = torch.tensor(_pos_vals, dtype=torch.int64)
            cold_valid[_tier_rows] = True
            cold_sink[_tier_rows] = torch.tensor(_sink_vals, dtype=torch.bool)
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
                    kv_heads,
                    head_dim,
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
                    kv_heads,
                    head_dim,
                    row_bytes,
                )

        for ring_slot, sequence in plan.l1_ring_writes:
            if source_rows is not None and sequence in source_rows:
                k, v = source_rows[sequence]
                l1_k[ring_slot].copy_(k)
                l1_v[ring_slot].copy_(v)
            else:
                self._copy_paged_row_into(
                    self._paged_slot_of(plan, sequence),
                    l1_k[ring_slot],
                    l1_v[ring_slot],
                    layer_idx,
                    slot,
                )
            l1_seq[ring_slot] = sequence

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
        record.applied_layers.add(plan.layer_name)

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
        for position, arena_row in enumerate(plan.l2_scan):
            replica_k[position].copy_(cold_k[arena_row])
            replica_v[position].copy_(cold_v[arena_row])
            self.increment_counter(
                "l2_replica_h2d_bytes",
                self._kv_heads * self._head_dim * 2 * 2,
            )
        if plan.new_l2_fill < replica_k.shape[0]:
            replica_k[plan.new_l2_fill :].zero_()
            replica_v[plan.new_l2_fill :].zero_()
        record.published_layers.add(plan.layer_name)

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
            "leases": (getattr(self._cpu_executor, "_held_lease", None) is not None)
            and 1
            or 0,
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
        query_row = journal[layer_idx, slot, query.index]
        scale = self._head_dim**-0.5
        arena_scores = self._replay_arena_scores
        row_scores = self._replay_row_scores
        assert row_scores is not None
        cold_budget = arena_scores.shape[0] if arena_scores is not None else 0
        keys = self._pools["cold_k"][layer_idx, slot]
        if cold_budget > 0:
            span_all = IndexedKeySpan(0, cold_budget)
            if self._config.uses_cpu_l3:
                cpu_retention_scores_into(
                    arena_scores, query_row, keys, span_all, scale, 2
                )
            else:
                cuda_retention_scores_into(
                    arena_scores,
                    query_row,
                    keys,
                    span_all,
                    scale,
                    2,
                    status=self._replay_status,
                )
        # Precompute position -> physical-row maps ONCE per call. The old
        # per-candidate loop re-scanned the L1 ring (O(l1_fill)) and the
        # cold arena (O(cold_budget)) for every candidate -- O(candidates x
        # budgets) Python/vectorized work that dominated decode (~47% of the
        # model_runner step time).
        _l1_seq = self._pools["l1_seq"][layer_idx, slot].tolist()
        _l1_fill = int(self._pools["l1_fill"][layer_idx, slot].item())
        _l1_start = int(self._pools["l1_start"][layer_idx, slot].item())
        _budget = len(_l1_seq)
        ring_map: dict[int, int] = {}
        for _j in range(_l1_fill):
            _rs = (_l1_start + _j) % _budget
            ring_map[_l1_seq[_rs]] = _rs
        cold_row_map: dict[int, int] = {}
        if cold_budget > 0:
            _cold_pos = self._pools["cold_pos"][layer_idx, slot].tolist()
            _cold_valid = self._pools["cold_valid"][layer_idx, slot].tolist()
            for _row in range(cold_budget):
                if _cold_valid[_row]:
                    cold_row_map[_cold_pos[_row]] = _row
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
        scores_cpu = arena_scores.cpu().tolist() if cold_budget > 0 else None
        out: list[float] = []
        for cand in candidates:
            if cand.source is CandidateSource.COLD:
                ring_slot = ring_map.get(cand.abs_position)
                if ring_slot is not None:
                    # The replay's in-flight partition moved a displaced
                    # L1 row into cold before the commit; physically it
                    # still lives in the ring, so score it from there.
                    out.append(
                        self._score_ring_row(
                            query_row, layer_idx, slot, ring_slot
                        )
                    )
                    continue
                row = cold_row_map.get(cand.abs_position)
                if row is None:
                    raise SwapAttentionTransactionError(
                        "COLD candidate without a cold arena"
                    )
                assert scores_cpu is not None
                out.append(scores_cpu[row])
            elif cand.source is CandidateSource.L1:
                ring_slot = ring_map.get(cand.abs_position)
                if ring_slot is None:
                    ring_slot = self._ring_slot_of(
                        layer_idx, slot, cand.abs_position
                    )
                out.append(
                    self._score_ring_row(query_row, layer_idx, slot, ring_slot)
                )
            elif cand.source is CandidateSource.TARGET:
                out.append(
                    self._score_paged_target_row(
                        record, cand.abs_position, query_row, scale
                    )
                )
            else:
                raise SwapAttentionTransactionError(
                    f"unknown candidate source {cand.source}"
                )
        return select_retention(
            candidates,
            out,
            sink_positions,
            l2_budget,
            l3_budget,
            current_l3_positions,
        )

    # ------------------------------------------------------------------
    # Transaction helpers
    # ------------------------------------------------------------------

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

    def _ring_slot_of(self, layer_idx: int, slot: int, position: int) -> int:
        l1_seq = self._pools["l1_seq"][layer_idx, slot]
        l1_fill = int(self._pools["l1_fill"][layer_idx, slot].item())
        l1_start = int(self._pools["l1_start"][layer_idx, slot].item())
        budget = l1_seq.shape[0]
        _l1_seq_list = l1_seq.tolist()
        for j in range(l1_fill):
            ring_slot = (l1_start + j) % budget
            if _l1_seq_list[ring_slot] == position:
                return ring_slot
        raise SwapAttentionTransactionError(f"position {position} not in the L1 ring")

    def _try_ring_slot_of(self, layer_idx: int, slot: int, position: int) -> int | None:
        l1_seq = self._pools["l1_seq"][layer_idx, slot]
        l1_fill = int(self._pools["l1_fill"][layer_idx, slot].item())
        l1_start = int(self._pools["l1_start"][layer_idx, slot].item())
        budget = l1_seq.shape[0]
        _l1_seq_list = l1_seq.tolist()
        for j in range(l1_fill):
            ring_slot = (l1_start + j) % budget
            if _l1_seq_list[ring_slot] == position:
                return ring_slot
        return None

    def _score_ring_row(
        self, query_row: torch.Tensor, layer_idx: int, slot: int, ring_slot: int
    ) -> float:
        l1_k = self._pools["l1_k"][layer_idx, slot]
        row_scores = self._replay_row_scores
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
                2,
            )
        else:
            cuda_retention_scores_into(
                row_scores,
                query_row,
                l1_k[ring_slot : ring_slot + 1],
                IndexedKeySpan(0, 1),
                scale,
                2,
                status=self._replay_status,
            )
        return float(row_scores[0].item())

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
        l1_seq = self._pools["l1_seq"][layer_idx, slot]
        l1_fill = int(self._pools["l1_fill"][layer_idx, slot].item())
        l1_start = int(self._pools["l1_start"][layer_idx, slot].item())
        budget = l1_seq.shape[0]
        _l1_seq_list = l1_seq.tolist()
        l1_positions = tuple(
            _l1_seq_list[(l1_start + j) % budget] for j in range(l1_fill)
        )
        cold_pos = self._pools["cold_pos"][layer_idx, slot]
        l2_positions, l3_positions = self._scan_positions(
            layer_idx, slot, cold_pos, l2_fill=None, l3_fill=None
        )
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
        layer_idx = self._layer_idx[layer_name]
        slot = round_id.request_slot
        l1_budget = self._config.l1_budget
        l1_seq = self._pools["l1_seq"][layer_idx, slot]
        l1_fill = int(self._pools["l1_fill"][layer_idx, slot].item())
        l1_start = int(self._pools["l1_start"][layer_idx, slot].item())
        cold_pos = self._pools["cold_pos"][layer_idx, slot]
        cold_seq = self._pools["cold_seq"][layer_idx, slot]
        cold_budget = cold_pos.shape[0]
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
        _cold_pos_list = cold_pos.tolist()
        _cold_seq_list = cold_seq.tolist()
        _l1_seq_list = l1_seq.tolist()
        old_l2_rows = self._pools["l2_scan"][layer_idx, slot][:l2_fill].tolist()
        old_l3_rows = self._pools["l3_scan"][layer_idx, slot][:l3_fill].tolist()
        old_cold_rows = old_l2_rows + old_l3_rows
        row_to_pos = {row: _cold_pos_list[row] for row in old_cold_rows}
        pos_to_row = {position: row for row, position in row_to_pos.items()}
        old_l1_positions = [
            _l1_seq_list[(l1_start + j) % l1_budget] for j in range(l1_fill)
        ]
        l1_ring_by_pos = {
            position: (l1_start + j) % l1_budget
            for j, position in enumerate(old_l1_positions)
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
        holes = [row for row in range(cold_budget) if row not in retained_rows]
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
        kv_heads: int,
        head_dim: int,
        row_bytes: int,
    ) -> None:
        if self._config.uses_cpu_l3:
            scratch = self._retention_scratch
            alias = self._retention_scratch_alias
            assert scratch is not None and alias is not None
            copy_ring_row_to_transfer_scratch(
                l1_k, l1_v, alias[0], alias[1], source_physical
            )
            torch.cuda.synchronize()
            self.increment_counter("l1_eviction_d2h_bytes", row_bytes)
            cold_k[destination_row].copy_(scratch[0, :kv_heads, :head_dim])
            cold_v[destination_row].copy_(scratch[1, :kv_heads, :head_dim])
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
        kv_heads: int,
        head_dim: int,
        row_bytes: int,
    ) -> None:
        if self._config.uses_cpu_l3:
            scratch = self._retention_scratch
            alias = self._retention_scratch_alias
            assert scratch is not None and alias is not None
            alias[0].copy_(k)
            alias[1].copy_(v)
            torch.cuda.synchronize()
            self.increment_counter("l3_ingest_d2h_bytes", row_bytes)
            cold_k[destination_row].copy_(scratch[0, :kv_heads, :head_dim])
            cold_v[destination_row].copy_(scratch[1, :kv_heads, :head_dim])
        else:
            cold_k[destination_row].copy_(k)
            cold_v[destination_row].copy_(v)
