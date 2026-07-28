# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention per-request runtime state management."""

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import Iterator

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
    CpuL3Batch,
    CpuL3Key,
    CpuL3PolicyResult,
    CpuL3Publication,
    CpuL3State,
    CpuL3Task,
    CpuL3Worker,
    CpuL3WorkerStats,
    allocate_cpu_l3_scratch,
    apply_cpu_l3_policy,
)

logger = init_logger(__name__)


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
    l3_score_checks: int = 0
    l3_triggered_rebalances: int = 0
    l3_h2d_bytes: int = 0
    l3_d2h_bytes: int = 0
    cpu_l3_query_d2h_bytes: int = 0
    cpu_l3_candidate_d2h_bytes: int = 0
    cpu_l3_bootstrap_d2h_bytes: int = 0
    cpu_l3_publication_h2d_bytes: int = 0
    cpu_l3_tasks_submitted: int = 0
    cpu_l3_sync_drains: int = 0
    cpu_l3_shutdown_timeouts: int = 0
    cpu_l3_tasks_stale: int = 0
    cpu_l3_tasks_completed: int = 0
    cpu_l3_publications_applied: int = 0
    cpu_l3_mailbox_coalesced: int = 0
    cpu_l3_tasks_cancelled: int = 0
    cpu_l3_max_observed_lag_steps: int = 0
    cpu_l3_worker_score_ns: int = 0
    cpu_l3_worker_queue_ns: int = 0
    cpu_l3_publication_apply_ns: int = 0
    cpu_l3_worker_errors: int = 0


@dataclass
class _CpuL3EpochState:
    decode_step: int = 0
    next_epoch: int = 0
    ring_head: int = 0
    ring_size: int = 0
    last_candidate_sequence: int = -1
    submitted_through_sequence: int = -1
    outstanding_epoch: int | None = None
    release_step: int | None = None
    candidate_ready_event: torch.cuda.Event | None = None
    ingress_ready_event: torch.cuda.Event | None = None
    publication_h2d_event: torch.cuda.Event | None = None
    staged_task: CpuL3Task | None = None
    bootstrap_ready_event: torch.cuda.Event | None = None
    cpu_bootstrap_ready: bool = False


@dataclass(frozen=True)
class SwapAttentionBatchContext:
    req_ids: tuple[str, ...]
    query_start_loc: torch.Tensor
    num_scheduled_tokens: np.ndarray
    num_computed_tokens: np.ndarray
    prefill_lens: np.ndarray
    is_prefilling: np.ndarray
    runtime: "SwapAttentionRuntime"


@dataclass
class SwapAttentionLayerState:
    l1_k: torch.Tensor | None = None
    l1_v: torch.Tensor | None = None
    l2_k: torch.Tensor | None = None
    l2_v: torch.Tensor | None = None
    tail_q: torch.Tensor | None = None
    phase: SwapAttentionPhase = SwapAttentionPhase.PREFILLING


class SwapAttentionRuntime:
    def __init__(
        self,
        max_num_reqs: int,
        config: SwapAttentionConfig,
        metrics_enabled: bool = False,
    ):
        self._max_num_reqs = max_num_reqs
        self._config = config
        self._req_id_to_slot: dict[str, tuple[int, int]] = {}
        self._free_slots: list[int] = list(range(max_num_reqs))
        self._pools: dict[str, torch.Tensor] = {}
        self._layer_names: list[str] = []
        self._layer_idx: dict[str, int] = {}
        self._batch_ctx: SwapAttentionBatchContext | None = None
        self._step_layer_ready: dict[str, set[int]] = {}
        self._step_layer_compressed: dict[str, set[int]] = {}
        self._phases: torch.Tensor = torch.full(
            (max_num_reqs,), SwapAttentionPhase.PREFILLING.value, dtype=torch.int32
        )
        self._metrics_enabled = metrics_enabled
        self._counters = SwapAttentionRuntimeCounters()
        self._last_processed_tokens: list[int] = [0] * max_num_reqs
        self._pending_restarts: dict[str, None] = {}
        self._peak_active_slots: int = 0
        self._slot_generations: list[int] = [0] * max_num_reqs
        self._generation_lock = threading.Lock()
        self._closed: bool = False
        self._saved_torch_threads: int | None = None
        self._l3_scratch = None
        self._transfer_events: dict = {}
        self._transfer_stream: torch.cuda.Stream | None = None
        self._cpu_l3_epochs: dict[CpuL3Key, _CpuL3EpochState] = {}
        self._step_ingress_checkpoints: dict[CpuL3Key, tuple[int, int, int, int, int]] = {}
        self._staged_cpu_l3_tasks: list[CpuL3Task] = []
        self._cpu_sync_publications: dict[CpuL3Key, CpuL3Publication] = {}
        self._worker: CpuL3Worker | None = None
        self._pending_high_watermark: int = 0
        self._outstanding_epoch_count: int = 0
        self._last_drained = SwapAttentionRuntimeCounters()
        self._max_observed_lag_steps: int = 0

    def initialize_pool(
        self,
        active_layers: list[str],
        kv_heads: int,
        head_dim: int,
        q_heads: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if self._closed:
            raise RuntimeError("SwapAttention runtime is closed")
        cap = self._max_num_reqs
        nlayers = len(active_layers)
        l1 = self._config.l1_budget
        l2 = self._config.l2_budget
        l3 = self._config.l3_budget
        cpu_l3 = self._config.uses_cpu_l3
        pin = device.type == "cuda"

        new_pools: dict[str, torch.Tensor] = {}

        new_pools["tail_q"] = torch.zeros(
            nlayers, cap, l1, q_heads, head_dim, dtype=dtype, device=device
        )
        new_pools["tail_q_fill"] = torch.zeros(
            nlayers, cap, dtype=torch.int32, device="cpu"
        )
        new_pools["l1_fill"] = torch.zeros(
            nlayers, cap, dtype=torch.int32, device="cpu"
        )
        new_pools["l1_k"] = torch.zeros(
            nlayers, cap, l1, kv_heads, head_dim, dtype=dtype, device=device
        )
        new_pools["l1_v"] = torch.zeros(
            nlayers, cap, l1, kv_heads, head_dim, dtype=dtype, device=device
        )
        if self._config.uses_l2:
            new_pools["l2_k"] = torch.zeros(
                nlayers, cap, l2, kv_heads, head_dim, dtype=dtype, device=device
            )
            new_pools["l2_v"] = torch.zeros(
                nlayers, cap, l2, kv_heads, head_dim, dtype=dtype, device=device
            )

        if self._config.uses_l2:
            new_pools["l2_fill"] = torch.zeros(
                nlayers, cap, dtype=torch.int32, device="cpu"
            )

        if self._config.uses_l3:
            new_pools["l3_k"] = torch.zeros(
                nlayers, cap, l3, kv_heads, head_dim, dtype=dtype, pin_memory=pin
            )
            new_pools["l3_v"] = torch.zeros(
                nlayers, cap, l3, kv_heads, head_dim, dtype=dtype, pin_memory=pin
            )
            new_pools["l3_fill"] = torch.zeros(
                nlayers, cap, dtype=torch.int32, device="cpu"
            )
            if not cpu_l3:
                new_pools["l3_staging"] = torch.zeros(
                    cap, 2, l3, kv_heads, head_dim, dtype=dtype, device=device
                )

        if cpu_l3 and self._config.uses_l3:
            pending = self._config.resolved_pending_capacity
            new_pools["l1_seq"] = torch.zeros(
                nlayers, cap, l1, dtype=torch.int64, device="cpu"
            )
            new_pools["cpu_l2_k"] = torch.zeros(
                nlayers, cap, l2, kv_heads, head_dim, dtype=dtype, pin_memory=pin
            )
            new_pools["cpu_l2_v"] = torch.zeros(
                nlayers, cap, l2, kv_heads, head_dim, dtype=dtype, pin_memory=pin
            )
            new_pools["cpu_l2_seq"] = torch.zeros(
                nlayers, cap, l2, dtype=torch.int64, device="cpu"
            )
            new_pools["cpu_l2_sink"] = torch.zeros(
                nlayers, cap, l2, dtype=torch.bool, device="cpu"
            )
            new_pools["l3_seq"] = torch.zeros(
                nlayers, cap, l3, dtype=torch.int64, device="cpu"
            )
            new_pools["pending_gpu_k"] = torch.zeros(
                nlayers, cap, pending, kv_heads, head_dim, dtype=dtype, device=device
            )
            new_pools["pending_gpu_v"] = torch.zeros(
                nlayers, cap, pending, kv_heads, head_dim, dtype=dtype, device=device
            )
            new_pools["pending_cpu_k"] = torch.zeros(
                nlayers, cap, pending, kv_heads, head_dim, dtype=dtype, pin_memory=pin
            )
            new_pools["pending_cpu_v"] = torch.zeros(
                nlayers, cap, pending, kv_heads, head_dim, dtype=dtype, pin_memory=pin
            )
            new_pools["pending_seq"] = torch.zeros(
                nlayers, cap, pending, dtype=torch.int64, device="cpu"
            )
            new_pools["query_staging"] = torch.zeros(
                nlayers, cap, q_heads, head_dim, dtype=dtype, device=device
            )
            new_pools["query_cpu"] = torch.zeros(
                nlayers, cap, q_heads, head_dim, dtype=dtype, pin_memory=pin
            )

            scratch = allocate_cpu_l3_scratch(
                l2_budget=l2,
                l3_budget=l3,
                pending_capacity=pending,
                kv_heads=kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                pin_memory=pin,
            )
            self._l3_scratch = scratch

            if device.type == "cuda":
                self._transfer_stream = torch.cuda.Stream(device=device)
            else:
                self._transfer_stream = None

        self._pools = new_pools
        self._layer_names = active_layers
        self._layer_idx = {name: i for i, name in enumerate(active_layers)}

        total_bytes = sum(t.numel() * t.element_size() for t in self._pools.values())
        logger.info(
            "SwapAttention runtime pool: %d layers, %d slots, %.1f MiB GPU",
            nlayers,
            cap,
            total_bytes / (1024 * 1024),
        )

    def add_request(self, req_id: str) -> None:
        if self._closed:
            raise RuntimeError("SwapAttention runtime is closed")
        if req_id in self._req_id_to_slot:
            raise RuntimeError(
                f"SwapAttention: req_id={req_id} already added"
            )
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

    def remove_request(
        self, req_id: str, *, preempted: bool = False
    ) -> None:
        self._pending_restarts.pop(req_id, None)
        if preempted:
            self._remember_pending_restart(req_id)
        entry = self._req_id_to_slot.pop(req_id, None)
        if entry is None:
            return
        slot, _gen = entry
        with self._generation_lock:
            self._slot_generations[slot] += 1

        if self._worker is not None:
            self._worker.cancel_slot(slot, timeout_s=2.0)

        keys_to_remove = [
            k for k in self._cpu_l3_epochs if k.slot == slot
        ]
        for k in keys_to_remove:
            self._cpu_sync_publications.pop(k, None)
            self._cpu_l3_epochs.pop(k, None)
            self._step_ingress_checkpoints.pop(k, None)

        self._free_slots.append(slot)
        self._last_processed_tokens[slot] = 0

        for marks_dict in (self._step_layer_ready, self._step_layer_compressed):
            for layer_marks in marks_dict.values():
                layer_marks.discard(slot)

        self._phases[slot] = SwapAttentionPhase.PREFILLING.value

        if "tail_q" in self._pools:
            self._pools["tail_q"][:, slot].zero_()
        if "tail_q_fill" in self._pools:
            self._pools["tail_q_fill"][:, slot] = 0
        if "l1_fill" in self._pools:
            self._pools["l1_fill"][:, slot] = 0
        for key in ["l1_k", "l1_v", "l2_k", "l2_v", "l3_k", "l3_v"]:
            if key in self._pools:
                self._pools[key][:, slot].zero_()
        for key in ["l2_fill", "l3_fill"]:
            if key in self._pools:
                self._pools[key][:, slot] = 0
        if "l3_staging" in self._pools:
            self._pools["l3_staging"][slot].zero_()

        for key in [
            "l1_seq", "cpu_l2_k", "cpu_l2_v", "cpu_l2_seq",
            "cpu_l2_sink", "l3_seq", "pending_gpu_k", "pending_gpu_v",
            "pending_cpu_k", "pending_cpu_v", "pending_seq",
            "query_staging", "query_cpu",
        ]:
            if key in self._pools:
                tensor = self._pools[key]
                if tensor.ndim >= 2 and tensor.shape[1] == self._max_num_reqs:
                    tensor[:, slot].zero_()
                elif tensor.ndim >= 1 and tensor.shape[0] == self._max_num_reqs:
                    tensor[slot].zero_()
                else:
                    tensor[:, slot].zero_()

        self.increment_counter("requests_removed")

    def close(self, timeout_s: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True

        if self._worker is not None:
            try:
                ws = self._worker.snapshot_and_drain_stats()
                self._merge_worker_stats(ws)
            except Exception:
                logger.warning(
                    "SwapAttention: error draining worker stats on close",
                    exc_info=True,
                )

        with self._generation_lock:
            for slot in range(self._max_num_reqs):
                self._slot_generations[slot] += 1

        if self._worker is not None:
            try:
                self._worker.close(timeout_s=timeout_s)
                if self._worker._thread is not None and self._worker._thread.is_alive():
                    self.increment_counter("cpu_l3_shutdown_timeouts")
                    logger.warning(
                        "SwapAttention: CPU L3 worker did not stop within "
                        "timeout_s=%.1f", timeout_s
                    )
            except Exception:
                logger.warning(
                    "SwapAttention: error closing CPU L3 worker", exc_info=True
                )
            self._worker = None

        if self._transfer_stream is not None:
            try:
                self._transfer_stream.synchronize()
            except Exception:
                pass

        for epoch in list(self._cpu_l3_epochs.values()):
            for attr in (
                "candidate_ready_event",
                "ingress_ready_event",
                "publication_h2d_event",
                "bootstrap_ready_event",
            ):
                event = getattr(epoch, attr, None)
                if isinstance(event, torch.cuda.Event):
                    try:
                        event.synchronize()
                    except Exception:
                        pass

        self._cpu_l3_epochs.clear()
        self._cpu_sync_publications.clear()
        self._step_ingress_checkpoints.clear()
        self._staged_cpu_l3_tasks.clear()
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

    def get_layer_state(
        self, req_id: str, layer_name: str
    ) -> SwapAttentionLayerState:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        if layer_name not in self._layer_idx:
            raise RuntimeError(
                f"SwapAttention: layer {layer_name} not in active layers"
            )
        li = self._layer_idx[layer_name]

        l1_k = self._pools.get("l1_k")
        l1_v = self._pools.get("l1_v")
        l2_k = self._pools.get("l2_k")
        l2_v = self._pools.get("l2_v")
        tail_q = self._pools.get("tail_q")

        phase_val = int(self._phases[slot].item())
        phase = SwapAttentionPhase(phase_val)

        return SwapAttentionLayerState(
            l1_k=l1_k[li, slot] if l1_k is not None else None,
            l1_v=l1_v[li, slot] if l1_v is not None else None,
            l2_k=l2_k[li, slot] if l2_k is not None else None,
            l2_v=l2_v[li, slot] if l2_v is not None else None,
            tail_q=tail_q[li, slot] if tail_q is not None else None,
            phase=phase,
        )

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

    # ------------------------------------------------------------------
    # Generation isolation
    # ------------------------------------------------------------------

    def current_key(self, req_id: str, layer_name: str) -> CpuL3Key:
        slot, layer_idx = self._resolve(req_id, layer_name)
        generation = self._req_id_to_slot[req_id][1]
        return CpuL3Key(slot, generation, layer_idx)

    def is_generation_current(self, key: CpuL3Key) -> bool:
        with self._generation_lock:
            return self._slot_generations[key.slot] == key.generation

    def require_current_key(self, key: CpuL3Key) -> None:
        if not self.is_generation_current(key):
            raise RuntimeError(
                "SwapAttention CPU L3 stale slot generation: "
                f"slot={key.slot} generation={key.generation}"
            )

    @contextmanager
    def generation_commit_guard(self, key: CpuL3Key) -> Iterator[bool]:
        with self._generation_lock:
            yield self._slot_generations[key.slot] == key.generation

    def state_error(
        self, req_id: str, layer_name: str, detail: str
    ) -> RuntimeError:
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
        self._set_fill(
            "l1_fill", req_id, layer_name, fill, self._config.l1_budget
        )

    def get_tail_q_fill(self, req_id: str, layer_name: str) -> int:
        slot, layer_idx = self._resolve(req_id, layer_name)
        return int(self._pools["tail_q_fill"][layer_idx, slot].item())

    def set_tail_q_fill(self, req_id: str, layer_name: str, fill: int) -> None:
        self._set_fill(
            "tail_q_fill", req_id, layer_name, fill, self._config.l1_budget
        )

    def get_l2_fill(self, req_id: str, layer_name: str) -> int:
        slot, layer_idx = self._resolve(req_id, layer_name)
        return int(self._pools["l2_fill"][layer_idx, slot].item())

    def set_l2_fill(self, req_id: str, layer_name: str, fill: int) -> None:
        self._set_fill(
            "l2_fill", req_id, layer_name, fill, self._config.l2_budget
        )

    def get_l3_fill(self, req_id: str, layer_name: str) -> int:
        slot, layer_idx = self._resolve(req_id, layer_name)
        return int(self._pools["l3_fill"][layer_idx, slot].item())

    def set_l3_fill(self, req_id: str, layer_name: str, fill: int) -> None:
        self._set_fill(
            "l3_fill", req_id, layer_name, fill, self._config.l3_budget
        )

    # ------------------------------------------------------------------
    # Phase accessors
    # ------------------------------------------------------------------

    def set_phase(self, req_id: str, phase: SwapAttentionPhase) -> None:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        self._phases[slot] = phase.value

    def get_phase(self, req_id: str) -> SwapAttentionPhase:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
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

    def increment_counter(
        self, name: str, value: int = 1
    ) -> None:
        if not self._metrics_enabled:
            return
        current = getattr(self._counters, name, None)
        if current is not None:
            setattr(self._counters, name, current + value)

    def _merge_worker_stats(self, worker_stats: "CpuL3WorkerStats") -> None:
        if not self._metrics_enabled:
            return
        self.increment_counter("cpu_l3_tasks_submitted", worker_stats.tasks_submitted)
        self.increment_counter("cpu_l3_tasks_completed", worker_stats.tasks_completed)
        self.increment_counter("cpu_l3_mailbox_coalesced", worker_stats.mailbox_coalesced)
        self.increment_counter("cpu_l3_tasks_stale", worker_stats.tasks_stale)
        self.increment_counter("cpu_l3_tasks_cancelled", worker_stats.tasks_cancelled)
        self.increment_counter("cpu_l3_worker_errors", worker_stats.worker_errors)
        self.increment_counter("cpu_l3_worker_queue_ns", worker_stats.worker_queue_ns)
        self.increment_counter("cpu_l3_worker_score_ns", worker_stats.worker_score_ns)

    def snapshot_and_drain_counter_deltas(self) -> dict[str, int] | None:
        if not self._metrics_enabled:
            return None
        if self._worker is not None:
            ws = self._worker.snapshot_and_drain_stats()
            self._merge_worker_stats(ws)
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
            "l3_score_checks",
            "l3_triggered_rebalances",
            "l3_h2d_bytes",
            "l3_d2h_bytes",
            "cpu_l3_query_d2h_bytes",
            "cpu_l3_candidate_d2h_bytes",
            "cpu_l3_bootstrap_d2h_bytes",
            "cpu_l3_publication_h2d_bytes",
            "cpu_l3_tasks_submitted",
            "cpu_l3_tasks_completed",
            "cpu_l3_publications_applied",
            "cpu_l3_mailbox_coalesced",
            "cpu_l3_tasks_stale",
            "cpu_l3_tasks_cancelled",
            "cpu_l3_sync_drains",
            "cpu_l3_shutdown_timeouts",
            "cpu_l3_worker_score_ns",
            "cpu_l3_worker_queue_ns",
            "cpu_l3_publication_apply_ns",
            "cpu_l3_worker_errors",
        ):
            total = getattr(counters, field_name, 0)
            prev = getattr(last, field_name, 0)
            delta = max(0, total - prev)
            setattr(last, field_name, total)
            if delta != 0:
                deltas[field_name] = delta
        hwm = self._pending_high_watermark
        prev_hwm = getattr(last, "cpu_l3_pending_high_watermark", 0)
        if hwm != prev_hwm:
            deltas["cpu_l3_pending_high_watermark"] = hwm
        setattr(last, "cpu_l3_pending_high_watermark", hwm)
        max_lag = self._max_observed_lag_steps
        prev_lag = getattr(last, "cpu_l3_max_observed_lag_steps", 0)
        if max_lag != prev_lag:
            deltas["cpu_l3_max_observed_lag_steps"] = max_lag
        setattr(last, "cpu_l3_max_observed_lag_steps", max_lag)
        return deltas

    def begin_step(self, batch: SwapAttentionBatchContext) -> None:
        if self._batch_ctx is not None:
            self.end_step()
        self._batch_ctx = batch
        has_prefill = any(bool(v) for v in batch.is_prefilling)
        has_decode = any(not bool(v) for v in batch.is_prefilling)
        if has_prefill and has_decode:
            self.increment_counter("mixed_prefill_decode_steps")

    def _require_current_step_request(
        self, req_id: str, layer_name: str
    ) -> None:
        if self._batch_ctx is None:
            raise self.state_error(
                req_id, layer_name, "layer mark without begin_step"
            )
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
        self._record_layer_mark(
            self._step_layer_ready, req_id, layer_name, slot
        )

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
        self._record_layer_mark(
            self._step_layer_compressed, req_id, layer_name, slot
        )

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
        compressed_slots = self._marked_in_every_layer(
            self._step_layer_compressed
        )
        partial_ready = (
            self._marked_in_any_layer(self._step_layer_ready) - ready_slots
        )
        partial_compressed = (
            self._marked_in_any_layer(self._step_layer_compressed)
            - compressed_slots
        )
        slot_to_req = {
            slot: req_id
            for req_id, (slot, _generation) in self._req_id_to_slot.items()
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
        for slot in compressed_slots:
            self._phases[slot] = SwapAttentionPhase.COMPRESSED.value

        compressed_req_ids = [
            slot_to_req[slot] for slot in sorted(compressed_slots)
        ]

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

        dispatched_ids = self._dispatch_staged_cpu_l3_tasks()

        self._batch_ctx = None
        return compressed_req_ids

    def end_step(self) -> None:
        self._step_layer_ready.clear()
        self._step_layer_compressed.clear()
        self._batch_ctx = None

    def abort_step(self) -> None:
        for key, (decode_step, ring_head, ring_size, last_candidate, next_epoch) in (
            self._step_ingress_checkpoints.items()
        ):
            epoch = self._cpu_l3_epochs.get(key)
            if epoch is not None:
                epoch.decode_step = decode_step
                epoch.ring_head = ring_head
                epoch.ring_size = ring_size
                epoch.last_candidate_sequence = last_candidate
                epoch.next_epoch = next_epoch
        self._staged_cpu_l3_tasks.clear()
        self._step_ingress_checkpoints.clear()

        if self._batch_ctx is not None:
            for req_id in self._batch_ctx.req_ids:
                entry = self._req_id_to_slot.get(req_id)
                if entry is not None:
                    slot, _generation = entry
                    self._phases[slot] = SwapAttentionPhase.INVALID.value
        self._step_layer_ready.clear()
        self._step_layer_compressed.clear()
        self._batch_ctx = None

    # ------------------------------------------------------------------
    # CPU L3 epoch coordination
    # ------------------------------------------------------------------

    def _get_or_create_epoch(self, key: CpuL3Key) -> _CpuL3EpochState:
        epoch = self._cpu_l3_epochs.get(key)
        if epoch is None:
            epoch = _CpuL3EpochState()
            if (
                self._transfer_stream is not None
            ):
                epoch.candidate_ready_event = torch.cuda.Event()
                epoch.ingress_ready_event = torch.cuda.Event()
                epoch.publication_h2d_event = torch.cuda.Event()
                epoch.bootstrap_ready_event = torch.cuda.Event()
            self._cpu_l3_epochs[key] = epoch
        return epoch

    def _resolve_capacity(self, key: CpuL3Key) -> int:
        return self._config.resolved_pending_capacity

    def begin_cpu_decode(
        self, req_id: str, layer_name: str, current_stream
    ) -> int:
        key = self.current_key(req_id, layer_name)
        epoch = self._get_or_create_epoch(key)
        epoch.decode_step += 1
        step = epoch.decode_step

        self.release_cpu_publication(req_id, layer_name, step, current_stream)

        self._step_ingress_checkpoints[key] = (
            epoch.decode_step,
            epoch.ring_head,
            epoch.ring_size,
            epoch.last_candidate_sequence,
            epoch.next_epoch,
        )
        return step

    def append_cpu_candidate(
        self, req_id: str, layer_name: str, sequence: int,
        key: torch.Tensor, value: torch.Tensor,
    ) -> None:
        if sequence < 0:
            raise RuntimeError(
                "SwapAttention CPU L3: negative candidate sequence {sequence}"
            )
        ckey = self.current_key(req_id, layer_name)
        epoch = self._cpu_l3_epochs.get(ckey)
        if epoch is None:
            raise RuntimeError(
                "SwapAttention CPU L3: no epoch state for {ckey}"
            )

        if ckey not in self._step_ingress_checkpoints:
            self._step_ingress_checkpoints[ckey] = (
                epoch.decode_step,
                epoch.ring_head,
                epoch.ring_size,
                epoch.last_candidate_sequence,
                epoch.next_epoch,
            )

        capacity = self._resolve_capacity(ckey)
        if epoch.ring_size >= capacity:
            raise RuntimeError(
                "SwapAttention CPU L3: pending ring overflow, "
                f"ring_size={epoch.ring_size} >= capacity={capacity}"
            )

        li = self._layer_idx[layer_name]
        slot = ckey.slot
        pos = (epoch.ring_head + epoch.ring_size) % capacity

        self._pools["pending_gpu_k"][li, slot, pos] = key
        self._pools["pending_gpu_v"][li, slot, pos] = value

        if "pending_cpu_k" in self._pools:
            stream = self._transfer_stream
            if stream is not None and key.device.type == "cuda":
                prod_event = torch.cuda.Event()
                prod_event.record()
                stream.wait_event(prod_event)
                with torch.cuda.stream(stream):
                    self._pools["pending_cpu_k"][li, slot, pos].copy_(
                        self._pools["pending_gpu_k"][li, slot, pos],
                        non_blocking=True,
                    )
                    self._pools["pending_cpu_v"][li, slot, pos].copy_(
                        self._pools["pending_gpu_v"][li, slot, pos],
                        non_blocking=True,
                    )
                if epoch.candidate_ready_event is not None:
                    epoch.candidate_ready_event.record(stream)
                elem = key.element_size()
                nbytes = key.numel() * elem + value.numel() * elem
                self.increment_counter("cpu_l3_candidate_d2h_bytes", nbytes)
            else:
                self._pools["pending_cpu_k"][li, slot, pos] = key
                self._pools["pending_cpu_v"][li, slot, pos] = value

        self._pools["pending_seq"][li, slot, pos] = sequence

        epoch.last_candidate_sequence = sequence
        epoch.ring_size += 1
        if epoch.ring_size > self._pending_high_watermark:
            self._pending_high_watermark = epoch.ring_size

    def pending_gpu_parts(
        self, req_id: str, layer_name: str
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        ckey = self.current_key(req_id, layer_name)
        epoch = self._cpu_l3_epochs.get(ckey)
        if epoch is None or epoch.ring_size == 0:
            return [], []

        li = self._layer_idx[layer_name]
        slot = ckey.slot
        capacity = self._resolve_capacity(ckey)

        k_tensor = self._pools["pending_gpu_k"][li, slot]
        v_tensor = self._pools["pending_gpu_v"][li, slot]

        head = epoch.ring_head
        tail = (head + epoch.ring_size) % capacity
        if tail > head or epoch.ring_size == 0:
            return (
                [k_tensor[head : head + epoch.ring_size]],
                [v_tensor[head : head + epoch.ring_size]],
            )
        elif tail == 0:
            return (
                [k_tensor[head:capacity]],
                [v_tensor[head:capacity]],
            )
        else:
            return (
                [k_tensor[head:capacity], k_tensor[0:tail]],
                [v_tensor[head:capacity], v_tensor[0:tail]],
            )

    def stage_cpu_epoch(
        self, req_id: str, layer_name: str, step: int, query: torch.Tensor,
    ) -> None:
        if step % self._config.l3_max_lag_steps != 0:
            return

        key = self.current_key(req_id, layer_name)
        epoch = self._cpu_l3_epochs.get(key)
        if epoch is None:
            return

        if epoch.outstanding_epoch is not None:
            raise RuntimeError(
                "SwapAttention CPU L3: second outstanding epoch, "
                f"current outstanding={epoch.outstanding_epoch}"
            )

        li = self._layer_idx[layer_name]
        slot = key.slot
        capacity = self._resolve_capacity(key)

        state = CpuL3State(
            l2_k=self._pools["cpu_l2_k"][li, slot].clone(),
            l2_v=self._pools["cpu_l2_v"][li, slot].clone(),
            l2_seq=self._pools["cpu_l2_seq"][li, slot].clone(),
            l2_sink=self._pools["cpu_l2_sink"][li, slot].clone(),
            l3_k=self._pools["l3_k"][li, slot].clone(),
            l3_v=self._pools["l3_v"][li, slot].clone(),
            l3_seq=self._pools["l3_seq"][li, slot].clone(),
            l2_fill=int(self._pools["l2_fill"][li, slot].item()),
            l3_fill=int(self._pools["l3_fill"][li, slot].item()),
        )

        stream = self._transfer_stream

        if stream is not None and query.device.type == "cuda":
            self._pools["query_staging"][li, slot] = query
            prod_event = torch.cuda.Event()
            prod_event.record()
            stream.wait_event(prod_event)
            with torch.cuda.stream(stream):
                self._pools["query_cpu"][li, slot].copy_(
                    self._pools["query_staging"][li, slot],
                    non_blocking=True,
                )
            if epoch.ingress_ready_event is not None:
                epoch.ingress_ready_event.record(stream)
            elem = query.element_size()
            self.increment_counter(
                "cpu_l3_query_d2h_bytes", query.numel() * elem
            )
            batch_query = self._pools["query_cpu"][li, slot]
        elif "pending_cpu_k" in self._pools:
            batch_query = query
        else:
            batch_query = query

        batch = CpuL3Batch(
            query=batch_query,
            candidate_k=self._pools["pending_cpu_k"][li, slot]
            if "pending_cpu_k" in self._pools
            else self._pools["pending_gpu_k"][li, slot],
            candidate_v=self._pools["pending_cpu_v"][li, slot]
            if "pending_cpu_v" in self._pools
            else self._pools["pending_gpu_v"][li, slot],
            candidate_seq=self._pools["pending_seq"][li, slot],
            candidate_head=epoch.ring_head,
            candidate_fill=epoch.ring_size,
        )

        epoch_num = epoch.next_epoch
        release_step = step + self._config.l3_max_lag_steps

        def _make_commit_guard(key: CpuL3Key):
            def _guard():
                return self.generation_commit_guard(key)
            return _guard

        task = CpuL3Task(
            key=key,
            epoch=epoch_num,
            release_step=release_step,
            state=state,
            batch=batch,
            ready_event=epoch.ingress_ready_event,
            commit_guard=_make_commit_guard(key),
            submitted_ns=0,
        )

        epoch.staged_task = task
        self._staged_cpu_l3_tasks.append(task)
        epoch.next_epoch += 1
        epoch.submitted_through_sequence = epoch.last_candidate_sequence

    def release_cpu_publication(
        self, req_id: str, layer_name: str, step: int, current_stream
    ) -> None:
        key = self.current_key(req_id, layer_name)
        epoch = self._cpu_l3_epochs.get(key)
        if epoch is None:
            return
        if epoch.release_step is None or step != epoch.release_step:
            return

        if self._config.l3_backend == "cpu_async":
            worker = self._worker
            if worker is None:
                raise RuntimeError("SwapAttention CPU L3: no worker for cpu_async")
            pub = worker.poll(key, epoch.outstanding_epoch)
            if pub is None:
                pub = worker.wait(key, epoch.outstanding_epoch)
                self.increment_counter("cpu_l3_sync_drains")
            if pub.result.triggered:
                self.increment_counter("l3_triggered_rebalances")
        else:
            pub = self._cpu_sync_publications.get(key)
            if pub is None:
                raise RuntimeError(
                    f"SwapAttention CPU L3: no publication for {key}"
                )
            self.require_current_key(key)

        if not self.is_generation_current(key):
            return
        if pub.epoch != epoch.outstanding_epoch:
            raise RuntimeError(
                f"SwapAttention CPU L3: publication epoch mismatch "
                f"expected={epoch.outstanding_epoch} got={pub.epoch}"
            )

        if pub.result.committed:
            apply_start_ns = time.perf_counter_ns()
            self.increment_counter("cpu_l3_publications_applied")

            li = self._layer_idx[layer_name]
            slot = key.slot
            task = epoch.staged_task
            if task is not None:
                state = task.state

                self._pools["cpu_l2_k"][li, slot, :state.l2_fill] = (
                    state.l2_k[:state.l2_fill]
                )
                self._pools["cpu_l2_v"][li, slot, :state.l2_fill] = (
                    state.l2_v[:state.l2_fill]
                )
                self._pools["cpu_l2_seq"][li, slot, :state.l2_fill] = (
                    state.l2_seq[:state.l2_fill]
                )
                self._pools["cpu_l2_sink"][li, slot, :state.l2_fill] = (
                    state.l2_sink[:state.l2_fill]
                )

                stream = self._transfer_stream
                l2_fill = state.l2_fill

                if stream is not None:
                    with torch.cuda.stream(stream):
                        self._pools["l2_k"][li, slot, :l2_fill].copy_(
                            self._pools["cpu_l2_k"][li, slot, :l2_fill],
                            non_blocking=True,
                        )
                        self._pools["l2_v"][li, slot, :l2_fill].copy_(
                            self._pools["cpu_l2_v"][li, slot, :l2_fill],
                            non_blocking=True,
                        )
                    if epoch.publication_h2d_event is not None:
                        epoch.publication_h2d_event.record(stream)
                    elem = state.l2_k.element_size()
                    nbytes = (
                        l2_fill * state.l2_k[0].numel() * elem
                        + l2_fill * state.l2_v[0].numel() * elem
                    )
                    self.increment_counter(
                        "cpu_l3_publication_h2d_bytes", nbytes
                    )

                    wait_stream = (
                        current_stream
                        if current_stream is not None
                        else torch.cuda.current_stream()
                    )
                    if epoch.publication_h2d_event is not None:
                        wait_stream.wait_event(epoch.publication_h2d_event)
                else:
                    self._pools["l2_k"][li, slot, :l2_fill] = (
                        state.l2_k[:l2_fill]
                    )
                    self._pools["l2_v"][li, slot, :l2_fill] = (
                        state.l2_v[:l2_fill]
                    )

                self._pools["l2_fill"][li, slot] = l2_fill

                self._pools["l3_k"][li, slot, :state.l3_fill] = (
                    state.l3_k[:state.l3_fill]
                )
                self._pools["l3_v"][li, slot, :state.l3_fill] = (
                    state.l3_v[:state.l3_fill]
                )
                self._pools["l3_seq"][li, slot, :state.l3_fill] = (
                    state.l3_seq[:state.l3_fill]
                )
                self._pools["l3_fill"][li, slot] = state.l3_fill

            consumed = pub.result.consumed_through_sequence
            if consumed >= 0 and epoch.ring_size > 0:
                capacity = self._resolve_capacity(key)
                advance = 0
                for i in range(epoch.ring_size):
                    pos = (epoch.ring_head + i) % capacity
                    seq = int(self._pools["pending_seq"][li, slot, pos].item())
                    if seq <= consumed:
                        advance += 1
                    else:
                        break
                epoch.ring_head = (epoch.ring_head + advance) % capacity
                epoch.ring_size -= advance

        if self._config.l3_backend == "cpu_sync":
            self._cpu_sync_publications.pop(key, None)
        else:
            worker = self._worker
            if worker is not None:
                worker.acknowledge(key, epoch.outstanding_epoch)

        epoch.outstanding_epoch = None
        epoch.release_step = None
        epoch.staged_task = None
        self._outstanding_epoch_count = max(0, self._outstanding_epoch_count - 1)
        apply_elapsed_ns = int(time.perf_counter_ns() - apply_start_ns)
        self.increment_counter("cpu_l3_publication_apply_ns", apply_elapsed_ns)

    def _dispatch_staged_cpu_l3_tasks(self) -> list[str]:
        if not self._staged_cpu_l3_tasks:
            return []

        dispatched_req_ids: list[str] = []
        backend = self._config.l3_backend

        if backend == "cpu_sync":
            scratch = self._l3_scratch
            actual_kv = self._pools["cpu_l2_k"].shape[3]
            actual_q = self._pools["query_staging"].shape[2]
            actual_d = self._pools["query_staging"].shape[3]
            num_kv_groups = actual_q // actual_kv
            scale = actual_d ** -0.5

            for task in self._staged_cpu_l3_tasks:
                result = apply_cpu_l3_policy(
                    task.state,
                    task.batch,
                    scratch,
                    num_kv_groups,
                    scale,
                    self._config.num_sink_tokens,
                    commit_guard=task.commit_guard,
                )
                self.increment_counter("l3_score_checks")
                if result.triggered:
                    self.increment_counter("l3_triggered_rebalances")
                pub = CpuL3Publication(
                    key=task.key,
                    epoch=task.epoch,
                    release_step=task.release_step,
                    result=result,
                    queue_ns=0,
                    score_ns=0,
                )
                self._cpu_sync_publications[task.key] = pub
        elif backend == "cpu_async":
            worker = self._worker
            if worker is None:
                raise RuntimeError("SwapAttention CPU L3: no worker for cpu_async")
            submitted = worker.submit_many(list(self._staged_cpu_l3_tasks))
            self.increment_counter(
                "cpu_l3_tasks_submitted", sum(1 for v in submitted if v)
            )
            for i, ok in enumerate(submitted):
                if ok:
                    self.increment_counter("l3_score_checks")

        for task in self._staged_cpu_l3_tasks:
            key = task.key
            epoch = self._cpu_l3_epochs.get(key)
            if epoch is not None:
                epoch.outstanding_epoch = task.epoch
                epoch.release_step = task.release_step
                self._outstanding_epoch_count += 1
                if self._outstanding_epoch_count > self._max_observed_lag_steps:
                    self._max_observed_lag_steps = self._outstanding_epoch_count

            slot_to_req = {
                slot: req_id
                for req_id, (slot, _gen) in self._req_id_to_slot.items()
            }
            req_id = slot_to_req.get(key.slot)
            if req_id is not None:
                dispatched_req_ids.append(req_id)

        self._staged_cpu_l3_tasks.clear()
        self._step_ingress_checkpoints.clear()
        return dispatched_req_ids

    def set_worker(self, worker: CpuL3Worker) -> None:
        self._worker = worker

    def snapshot(self) -> dict[str, object]:
        active_layer_indices = sorted(self._layer_idx.values())
        gpu_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in self._pools.values()
            if tensor.device.type == "cuda"
        )
        cpu_pinned_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in self._pools.values()
            if tensor.device.type == "cpu" and tensor.is_pinned()
        )
        pool_bytes: dict[str, int] = {}
        for name, tensor in self._pools.items():
            pool_bytes[name] = tensor.numel() * tensor.element_size()
        phase_counts: dict[str, int] = {}
        for slot in range(self._max_num_reqs):
            val = int(self._phases[slot].item())
            name = SwapAttentionPhase(val).name.lower()
            phase_counts[name] = phase_counts.get(name, 0) + 1
        pending_capacity = (
            self._config.resolved_pending_capacity
            if self._config.uses_cpu_l3
            else 0
        )
        return {
            "pool_initialized": self.is_allocated,
            "active_layer_indices": active_layer_indices,
            "active_layer_count": len(active_layer_indices),
            "slot_capacity": self._max_num_reqs,
            "active_slots": len(self._req_id_to_slot),
            "peak_active_slots": self._peak_active_slots,
            "prefilling_slots": phase_counts.get("prefilling", 0),
            "ready_slots": phase_counts.get("ready", 0),
            "compressed_slots": phase_counts.get("compressed", 0),
            "gpu_compact_pool_bytes": gpu_bytes,
            "cpu_pinned_pool_bytes": cpu_pinned_bytes,
            "l3_backend": self._config.l3_backend,
            "pending_capacity": pending_capacity,
            "max_lag_steps": self._config.l3_max_lag_steps,
            "gpu_pool_bytes": sum(
                bytes_ for name, bytes_ in pool_bytes.items()
                if self._pools[name].device.type == "cuda"
            ),
            "cpu_pinned_pool_bytes_detail": sum(
                bytes_ for name, bytes_ in pool_bytes.items()
                if self._pools[name].device.type == "cpu"
                and self._pools[name].is_pinned()
            ),
            "pending_high_watermark": self._pending_high_watermark,
            "outstanding_epoch_count": self._outstanding_epoch_count,
            "pool_bytes": pool_bytes,
            "counters": (
                {
                    "requests_added": self._counters.requests_added,
                    "requests_removed": self._counters.requests_removed,
                    "compressions_completed": self._counters.compressions_completed,
                    "request_restarts": self._counters.request_restarts,
                    "mixed_prefill_decode_steps": (
                        self._counters.mixed_prefill_decode_steps
                    ),
                    "bootstrap_layer_calls": (
                        self._counters.bootstrap_layer_calls
                    ),
                    "compact_decode_layer_calls": (
                        self._counters.compact_decode_layer_calls
                    ),
                    "native_full_attn_layer_calls": (
                        self._counters.native_full_attn_layer_calls
                    ),
                    "l3_score_checks": self._counters.l3_score_checks,
                    "l3_triggered_rebalances": (
                        self._counters.l3_triggered_rebalances
                    ),
                    "l3_h2d_bytes": self._counters.l3_h2d_bytes,
                    "l3_d2h_bytes": self._counters.l3_d2h_bytes,
                    "cpu_l3_bootstrap_d2h_bytes": (
                        self._counters.cpu_l3_bootstrap_d2h_bytes
                    ),
                    "cpu_l3_query_d2h_bytes": (
                        self._counters.cpu_l3_query_d2h_bytes
                    ),
                    "cpu_l3_candidate_d2h_bytes": (
                        self._counters.cpu_l3_candidate_d2h_bytes
                    ),
                    "cpu_l3_publication_h2d_bytes": (
                        self._counters.cpu_l3_publication_h2d_bytes
                    ),
                    "cpu_l3_tasks_submitted": (
                        self._counters.cpu_l3_tasks_submitted
                    ),
                    "cpu_l3_tasks_completed": (
                        self._counters.cpu_l3_tasks_completed
                    ),
                    "cpu_l3_publications_applied": (
                        self._counters.cpu_l3_publications_applied
                    ),
                    "cpu_l3_mailbox_coalesced": (
                        self._counters.cpu_l3_mailbox_coalesced
                    ),
                    "cpu_l3_sync_drains": self._counters.cpu_l3_sync_drains,
                    "cpu_l3_shutdown_timeouts": (
                        self._counters.cpu_l3_shutdown_timeouts
                    ),
                    "cpu_l3_tasks_stale": self._counters.cpu_l3_tasks_stale
                    + (self._worker.stats.tasks_stale if self._worker is not None else 0),
                    "cpu_l3_tasks_cancelled": self._counters.cpu_l3_tasks_cancelled
                    + (self._worker.stats.tasks_cancelled if self._worker is not None else 0),
                    "cpu_l3_worker_score_ns": (
                        self._counters.cpu_l3_worker_score_ns
                    ),
                    "cpu_l3_worker_queue_ns": (
                        self._counters.cpu_l3_worker_queue_ns
                    ),
                    "cpu_l3_publication_apply_ns": (
                        self._counters.cpu_l3_publication_apply_ns
                    ),
                    "cpu_l3_worker_errors": (
                        self._counters.cpu_l3_worker_errors
                    ),
                    "cpu_l3_pending_high_watermark": (
                        self._pending_high_watermark
                    ),
                    "cpu_l3_max_observed_lag_steps": (
                        self._max_observed_lag_steps
                    ),
                }
                if self._metrics_enabled
                else None
            ),
        }

    def request_snapshot(
        self, req_id: str
    ) -> dict[str, object]:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        phase = SwapAttentionPhase(int(self._phases[slot].item())).name
        snapshot: dict[str, object] = {
            "phase": phase,
            "last_processed_tokens": self._last_processed_tokens[slot],
        }

        first_epoch = None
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
            snapshot[f"fills.{name}"] = {
                "l1": l1_fill,
                "l2": l2_fill,
                "l3": l3_fill,
            }

            ckey = CpuL3Key(slot, _gen, li)
            epoch = self._cpu_l3_epochs.get(ckey)
            if epoch is not None and first_epoch is None:
                first_epoch = epoch

        if first_epoch is not None:
            snapshot["decode_step"] = first_epoch.decode_step
            snapshot["outstanding_epoch"] = first_epoch.outstanding_epoch
            snapshot["last_applied_epoch"] = (
                first_epoch.outstanding_epoch - 1
                if first_epoch.outstanding_epoch is not None
                and first_epoch.outstanding_epoch > 0
                else first_epoch.outstanding_epoch
            )
            snapshot["cpu_bootstrap_ready"] = first_epoch.cpu_bootstrap_ready
            pending_seqs = []
            if first_epoch.ring_size > 0:
                for name, li in self._layer_idx.items():
                    capacity = self._config.resolved_pending_capacity
                    for i in range(first_epoch.ring_size):
                        pos = (first_epoch.ring_head + i) % capacity
                        pending_seqs.append(
                            int(self._pools["pending_seq"][li, slot, pos].item())
                        )
                    break
            snapshot["pending_sequences"] = pending_seqs
        else:
            snapshot["decode_step"] = 0
            snapshot["outstanding_epoch"] = None
            snapshot["last_applied_epoch"] = None
            snapshot["cpu_bootstrap_ready"] = False
            snapshot["pending_sequences"] = []
        return snapshot

    # ------------------------------------------------------------------
    # L3 accessors
    # ------------------------------------------------------------------

    def get_l3_k(self, req_id: str, layer_name: str) -> torch.Tensor:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        li = self._layer_idx[layer_name]
        return self._pools["l3_k"][li, slot]

    def get_l3_v(self, req_id: str, layer_name: str) -> torch.Tensor:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        li = self._layer_idx[layer_name]
        return self._pools["l3_v"][li, slot]

    # ------------------------------------------------------------------
    # CPU bootstrap staging
    # ------------------------------------------------------------------

    def stage_cpu_bootstrap(
        self,
        req_id: str,
        layer_name: str,
        l2_k: torch.Tensor,
        l2_v: torch.Tensor,
        l2_seq: torch.Tensor,
        l2_sink: torch.Tensor,
        l3_k: torch.Tensor,
        l3_v: torch.Tensor,
        l3_seq: torch.Tensor,
    ) -> None:
        key = self.current_key(req_id, layer_name)
        epoch = self._get_or_create_epoch(key)
        if epoch.decode_step > 0 or epoch.ring_size > 0:
            raise RuntimeError(
                f"SwapAttention CPU L3: duplicate bootstrap for {key}"
            )

        slot, layer_idx = self._resolve(req_id, layer_name)

        l2_n = min(l2_k.shape[0], self._config.l2_budget)
        l3_n = min(l3_seq.shape[0], self._config.l3_budget)

        stream = self._transfer_stream
        use_nonblocking = stream is not None and l2_k.device.type == "cuda"
        if use_nonblocking:
            with torch.cuda.stream(stream):
                self._pools["cpu_l2_k"][layer_idx, slot, :l2_n].copy_(
                    l2_k[:l2_n], non_blocking=True
                )
                self._pools["cpu_l2_v"][layer_idx, slot, :l2_n].copy_(
                    l2_v[:l2_n], non_blocking=True
                )
                self._pools["cpu_l2_seq"][layer_idx, slot, :l2_n].copy_(
                    l2_seq[:l2_n], non_blocking=True
                )
                self._pools["cpu_l2_sink"][layer_idx, slot, :l2_n].copy_(
                    l2_sink[:l2_n], non_blocking=True
                )
                self._pools["l3_seq"][layer_idx, slot, :l3_n].copy_(
                    l3_seq[:l3_n], non_blocking=True
                )
                if epoch.bootstrap_ready_event is not None:
                    epoch.bootstrap_ready_event.record(stream)
        else:
            self._pools["cpu_l2_k"][layer_idx, slot, :l2_n].copy_(l2_k[:l2_n])
            self._pools["cpu_l2_v"][layer_idx, slot, :l2_n].copy_(l2_v[:l2_n])
            self._pools["cpu_l2_seq"][layer_idx, slot, :l2_n].copy_(l2_seq[:l2_n])
            self._pools["cpu_l2_sink"][layer_idx, slot, :l2_n].copy_(l2_sink[:l2_n])
            self._pools["l3_seq"][layer_idx, slot, :l3_n].copy_(l3_seq[:l3_n])

        elem = l2_k.element_size()
        k_elems = l2_k[0].numel() if l2_n > 0 else 0
        v_elems = l2_v[0].numel() if l2_n > 0 else 0
        l3_k_elems = l3_k[0].numel() if l3_n > 0 else 0
        l3_v_elems = l3_v[0].numel() if l3_n > 0 else 0
        nbytes = (
            l2_n * k_elems * elem
            + l2_n * v_elems * elem
            + l3_n * l3_k_elems * elem
            + l3_n * l3_v_elems * elem
        )
        self.increment_counter("cpu_l3_bootstrap_d2h_bytes", nbytes)

        epoch.cpu_bootstrap_ready = True

    def get_cpu_l2_sequences(
        self, req_id: str, layer_name: str
    ) -> torch.Tensor:
        slot, layer_idx = self._resolve(req_id, layer_name)
        l2_fill = int(self._pools["l2_fill"][layer_idx, slot].item())
        return self._pools["cpu_l2_seq"][layer_idx, slot, :l2_fill]

    def get_cpu_l3_sequences(
        self, req_id: str, layer_name: str
    ) -> torch.Tensor:
        slot, layer_idx = self._resolve(req_id, layer_name)
        l3_fill = int(self._pools["l3_fill"][layer_idx, slot].item())
        return self._pools["l3_seq"][layer_idx, slot, :l3_fill]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> SwapAttentionConfig:
        return self._config

    @property
    def active_layer_names(self) -> list[str]:
        return list(self._layer_names)

    @property
    def is_allocated(self) -> bool:
        return len(self._pools) > 0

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
