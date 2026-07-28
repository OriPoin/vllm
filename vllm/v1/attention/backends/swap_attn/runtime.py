# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention per-request runtime state management."""

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import Iterator

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
    CpuL3Key,
    allocate_cpu_l3_scratch,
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
        self._l3_scratch = None
        self._transfer_events: dict = {}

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

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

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
        self._step_layer_ready.clear()
        self._step_layer_compressed.clear()
        self._batch_ctx = None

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
            "pending_high_watermark": 0,
            "outstanding_epoch_count": 0,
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
