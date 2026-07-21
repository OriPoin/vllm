# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention per-request runtime state management."""

from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig

logger = init_logger(__name__)


class SwapAttentionPhase(Enum):
    PREFILLING = auto()
    READY = auto()
    COMPRESSED = auto()
    INVALID = auto()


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
    def __init__(self, max_num_reqs: int, config: SwapAttentionConfig):
        self._max_num_reqs = max_num_reqs
        self._config = config
        self._req_id_to_slot: dict[str, tuple[int, int]] = {}
        self._free_slots: list[int] = list(range(max_num_reqs))
        self._pools: dict[str, torch.Tensor] = {}
        self._layer_names: list[str] = []
        self._layer_idx: dict[str, int] = {}
        self._batch_ctx: SwapAttentionBatchContext | None = None
        self._layer_compressed: dict[str, set[int]] = {}
        self._phases: torch.Tensor = torch.full(
            (max_num_reqs,), SwapAttentionPhase.PREFILLING.value, dtype=torch.int32
        )

    def initialize_pool(
        self,
        active_layers: list[str],
        kv_heads: int,
        head_dim: int,
        q_heads: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        cap = self._max_num_reqs
        nlayers = len(active_layers)
        l1 = self._config.l1_budget
        l2 = self._config.l2_budget

        self._pools = {}
        self._pools["tail_q"] = torch.zeros(
            nlayers, cap, l1, q_heads, head_dim, dtype=dtype, device=device
        )
        self._pools["tail_q_fill"] = torch.zeros(
            nlayers, cap, dtype=torch.int32, device="cpu"
        )
        self._pools["l1_k"] = torch.zeros(
            nlayers, cap, l1, kv_heads, head_dim, dtype=dtype, device=device
        )
        self._pools["l1_v"] = torch.zeros(
            nlayers, cap, l1, kv_heads, head_dim, dtype=dtype, device=device
        )
        if self._config.uses_l2:
            self._pools["l2_k"] = torch.zeros(
                nlayers, cap, l2, kv_heads, head_dim, dtype=dtype, device=device
            )
            self._pools["l2_v"] = torch.zeros(
                nlayers, cap, l2, kv_heads, head_dim, dtype=dtype, device=device
            )

        if self._config.uses_l2:
            self._pools["l2_fill"] = torch.zeros(
                nlayers, cap, dtype=torch.int32, device="cpu"
            )

        if self._config.uses_l3:
            l3 = self._config.l3_budget
            self._pools["l3_k"] = torch.zeros(
                nlayers, cap, l3, kv_heads, head_dim, dtype=dtype, pin_memory=True
            )
            self._pools["l3_v"] = torch.zeros(
                nlayers, cap, l3, kv_heads, head_dim, dtype=dtype, pin_memory=True
            )
            self._pools["l3_fill"] = torch.zeros(
                nlayers, cap, dtype=torch.int32, device="cpu"
            )
            self._pools["l3_staging"] = torch.zeros(
                cap, 2, l3, kv_heads, head_dim, dtype=dtype, device=device
            )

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
        if req_id in self._req_id_to_slot:
            raise RuntimeError(
                f"SwapAttention: req_id={req_id} already added"
            )
        if not self._free_slots:
            raise RuntimeError(
                f"SwapAttention runtime: no free slots (max {self._max_num_reqs})"
            )
        slot = self._free_slots.pop()
        self._req_id_to_slot[req_id] = (slot, 0)

    def remove_request(self, req_id: str) -> None:
        entry = self._req_id_to_slot.pop(req_id, None)
        if entry is None:
            return
        slot, _gen = entry
        self._free_slots.append(slot)

        for layer_set in self._layer_compressed.values():
            layer_set.discard(slot)

        self._phases[slot] = SwapAttentionPhase.PREFILLING.value

        if "tail_q" in self._pools:
            self._pools["tail_q"][:, slot].zero_()
        if "tail_q_fill" in self._pools:
            self._pools["tail_q_fill"][:, slot] = 0
        for key in ["l1_k", "l1_v", "l2_k", "l2_v", "l3_k", "l3_v"]:
            if key in self._pools:
                self._pools[key][:, slot].zero_()
        for key in ["l2_fill", "l3_fill"]:
            if key in self._pools:
                self._pools[key][:, slot] = 0
        if "l3_staging" in self._pools:
            self._pools["l3_staging"][slot].zero_()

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

    def begin_step(self, batch: SwapAttentionBatchContext) -> None:
        self._batch_ctx = batch

    def finish_step(self) -> list[str]:
        result = []
        for req_id, (slot, gen) in list(self._req_id_to_slot.items()):
            if all(
                slot in self._layer_compressed.get(name, set())
                for name in self._layer_names
            ):
                result.append(req_id)
        for name in self._layer_names:
            if name in self._layer_compressed:
                self._layer_compressed[name].clear()
        self._batch_ctx = None
        return result

    def mark_layer_compressed(self, req_id: str, layer_name: str) -> None:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            return
        slot, _gen = entry
        if layer_name not in self._layer_names:
            return
        if layer_name not in self._layer_compressed:
            self._layer_compressed[layer_name] = set()
        self._layer_compressed[layer_name].add(slot)
        if self._layer_names and all(
            slot in self._layer_compressed.get(name, set())
            for name in self._layer_names
        ):
            self._phases[slot] = SwapAttentionPhase.COMPRESSED.value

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

    def get_tail_q_fill(self, req_id: str, layer_name: str) -> int:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        li = self._layer_idx[layer_name]
        return int(self._pools["tail_q_fill"][li, slot].item())

    def set_tail_q_fill(self, req_id: str, layer_name: str, fill: int) -> None:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        li = self._layer_idx[layer_name]
        self._pools["tail_q_fill"][li, slot] = fill

    @property
    def is_allocated(self) -> bool:
        return len(self._pools) > 0

    def get_l2_fill(self, req_id: str, layer_name: str) -> int:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        li = self._layer_idx[layer_name]
        return int(self._pools["l2_fill"][li, slot].item())

    def set_l2_fill(self, req_id: str, layer_name: str, fill: int) -> None:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        li = self._layer_idx[layer_name]
        self._pools["l2_fill"][li, slot] = fill

    def get_l3_fill(self, req_id: str, layer_name: str) -> int:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        li = self._layer_idx[layer_name]
        return int(self._pools["l3_fill"][li, slot].item())

    def set_l3_fill(self, req_id: str, layer_name: str, fill: int) -> None:
        entry = self._req_id_to_slot.get(req_id)
        if entry is None:
            raise RuntimeError(
                f"SwapAttention: no state for req_id={req_id}"
            )
        slot, _gen = entry
        li = self._layer_idx[layer_name]
        self._pools["l3_fill"][li, slot] = fill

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
