# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention per-request runtime state management.

Task 5 replaces the cadence runtime with synchronous workspaces: the fixed
CPU partial-attention pool owns all pinned transfer storage, every tier is
allocated and first-touched before the CUDA target workspace, and decode
acquires/releases prebuilt leases instead of staging epochs.
"""

import threading
from dataclasses import dataclass
from enum import Enum, auto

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
from vllm.v1.attention.backends.swap_attn.partial_attention import (
    KvSpan,
    PartialAttentionState,
    TargetAttentionStates,
    allocate_target_attention_workspace,
    empty_partial_state_,
    validate_partial_state_values_cuda,
    warm_target_attention_kernels,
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
        return (
            pinned_cold + self.cpu_transfer_lease_bytes + self.retention_scratch_bytes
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
    """Return the expected pool bytes before any tier allocation."""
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
        self._target_workspace = None
        self._retention_scratch: torch.Tensor | None = None
        self._retention_scratch_alias: torch.Tensor | None = None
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
        self._saved_torch_threads: int | None = None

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
                self._cpu_executor = CpuPartialAttentionPool(
                    topology=cpu_topology,
                    max_target_rows=self.max_target_rows,
                    q_heads=q_heads,
                    kv_heads=kv_heads,
                    head_dim=head_dim,
                )
            executor = self._cpu_executor

            new_pools: dict[str, torch.Tensor] = {}
            new_pools["l1_fill"] = torch.zeros(nlayers, cap, dtype=torch.int32)
            new_pools["l1_start"] = torch.zeros(nlayers, cap, dtype=torch.int32)
            new_pools["l1_seq"] = torch.zeros(nlayers, cap, l1, dtype=torch.int64)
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

            if executor is not None:
                pinned_tensors = [
                    tensor
                    for tensor in new_pools.values()
                    if tensor.device.type == "cpu" and tensor.is_pinned()
                ]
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
            self._target_workspace = allocate_target_attention_workspace(
                max_target_rows=self.max_target_rows,
                max_kv_rows=max_kv_rows,
                q_heads=q_heads,
                head_dim=head_dim,
                device=device,
                num_kv_groups=q_heads // kv_heads,
            )
            warm_target_attention_kernels(self._target_workspace)

            self._pools = new_pools
            self._layer_names = active_layers
            self._layer_idx = {name: i for i, name in enumerate(active_layers)}
            self._contract = contract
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

    def _sync_layer_phases(self, slot: int) -> None:
        if not self._layer_states:
            return
        phase = SwapAttentionPhase(int(self._phases[slot].item()))
        for layer_states in self._layer_states:
            layer_states[slot].phase = phase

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

        self._free_slots.append(slot)
        self._last_processed_tokens[slot] = 0

        for marks_dict in (self._step_layer_ready, self._step_layer_compressed):
            for layer_marks in marks_dict.values():
                layer_marks.discard(slot)

        self._phases[slot] = SwapAttentionPhase.PREFILLING.value
        self._sync_layer_phases(slot)
        self.increment_counter("requests_removed")

    def close(self) -> None:
        """Close the executor exactly once and restore the saved ATen count."""
        if self._closed:
            return
        self._closed = True

        if self._cpu_executor is not None:
            try:
                self._cpu_executor.close()
            except Exception:
                logger.warning(
                    "SwapAttention: error closing CPU partial pool",
                    exc_info=True,
                )
            self._cpu_executor = None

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

    def save_torch_threads(self, count: int) -> None:
        self._saved_torch_threads = count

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

    def snapshot_and_drain_counter_deltas(self) -> dict[str, int] | None:
        if not self._metrics_enabled:
            return None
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

        lease = self._cpu_executor.lease(query.shape[0])
        try:
            lease.query.copy_(query)
            self.increment_counter(
                "target_query_d2h_bytes", query.numel() * query.element_size()
            )
            torch.cuda.synchronize(query.device)

            l2_budget = self._config.l2_budget
            keys = self._pools["cold_k"][
                layer_idx, slot, l2_budget : l2_budget + l3_fill
            ]
            values = self._pools["cold_v"][
                layer_idx, slot, l2_budget : l2_budget + l3_fill
            ]
            num_kv_groups = self._q_heads // self._kv_heads
            scale = self._head_dim**-0.5
            try:
                self._cpu_executor.compute_into(
                    lease, keys, values, l3_fill, num_kv_groups, scale
                )
            except BaseException:
                self.increment_counter("cpu_partial_failures")
                raise
            self.increment_counter("cpu_partial_tasks")

            destination.output.copy_(lease.state.output)
            destination.lse.copy_(lease.state.lse)
            nbytes = (destination.output.numel() + destination.lse.numel()) * 4
            self.increment_counter("partial_result_h2d_bytes", nbytes)
            torch.cuda.synchronize(destination.output.device)
            destination.is_empty = False
            destination.status.zero_()
            validate_partial_state_values_cuda(destination)
        finally:
            self._cpu_executor.release(lease)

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

    def _memory_inventory(self) -> dict[str, int]:
        pool_bytes: dict[str, int] = {}
        tier_bytes = 0
        gpu_bytes = 0
        pinned_bytes = 0
        for name, tensor in self._pools.items():
            nbytes = tensor.numel() * tensor.element_size()
            pool_bytes[name] = nbytes
            if name in _TIER_POOL_NAMES:
                tier_bytes += nbytes
            if tensor.device.type == "cuda":
                gpu_bytes += nbytes
            elif tensor.is_pinned():
                pinned_bytes += nbytes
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
            "gpu_compact_pool_bytes": gpu_bytes,
            "cpu_pinned_pool_bytes": pinned_bytes + lease_bytes + scratch_bytes,
            "pool_bytes": pool_bytes,
        }

    def _inactive_layer_names(self) -> list[str]:
        if not self._layer_names or self._contract is None:
            return []
        num_layers = 28
        for key, value in self._contract.resolved_config:
            if key == "num_hidden_layers":
                num_layers = int(value)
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
                }
                if self._metrics_enabled
                else None
            ),
        }

    def request_snapshot(self, req_id: str) -> dict[str, object]:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(f"SwapAttention: no state for req_id={req_id}")
        slot, _gen = entry
        phase = SwapAttentionPhase(int(self._phases[slot].item())).name
        snapshot: dict[str, object] = {
            "phase": phase,
            "last_processed_tokens": self._last_processed_tokens[slot],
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
