# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-weight same-model greedy speculator (swapatt_self).

Implements the 2026-08-03 async draft-interruption design, Subproject C.
This file is expanded across Tasks 4 and 7 of the C plan.
"""

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.triton_utils import tl, triton
_dbg_now_ns = __import__('time').perf_counter_ns

from vllm.v1.attention.backends.swap_attn._perf_debug import (
    ENABLED as _PHASE_ON,
)
from vllm.v1.attention.backends.swap_attn._perf_debug import (
    accumulate as _phase,
)
from vllm.v1.attention.backends.swap_attn._perf_debug import bump as _count
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionBatchContext,
    SwapAttentionRuntime,
)
from vllm.v1.attention.backends.swap_attn.transaction import (
    OverlayState,
    SlotOverlay,
    SpecRound,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
    build_slot_mappings_by_layer,
    init_attn_backend,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import _load_ptr
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
from vllm.v1.worker.gpu.spec_decode.swapatt_self.trigger import (
    resolve_token_boundary,
)


@dataclass(frozen=True)
class _PackedDraft:
    """Packed active-set arrays for one draft step (spec Section 10.2)."""

    indices: np.ndarray
    req_ids: list[str]
    input_ids: torch.Tensor
    positions: torch.Tensor
    attn_metadata: dict[str, Any]
    slot_mapping_by_layer: dict[str, torch.Tensor]
    request_state_index: torch.Tensor
    query_start_loc_np: np.ndarray
    num_scheduled: np.ndarray
    num_computed: np.ndarray
    prefill_lens: np.ndarray
    is_prefilling: np.ndarray
    num_tokens: int
    step: int


@triton.jit
def _fill_lookahead_slots_kernel(
    idx_mapping,  # [num_reqs] int32: batch -> request-state index
    block_table_ptrs,  # [num_groups] uint64
    block_table_strides,  # [num_groups] int64
    block_sizes,  # [num_groups] int32
    num_blocks_ptr,  # [num_groups, max_num_reqs] int32
    num_blocks_stride,
    positions,  # [num_reqs] int64: draft start p per batch
    out,  # [num_groups, max_num_reqs, K+1] int64
    out_group_stride,
    out_req_stride,
    K1: tl.constexpr,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)
    req_state = tl.load(idx_mapping + batch_idx)
    p = tl.load(positions + batch_idx)
    stride = tl.load(block_table_strides + group_id)
    block_size = tl.load(block_sizes + group_id)
    num_blocks = tl.load(num_blocks_ptr + group_id * num_blocks_stride + req_state)
    src_ptr = _load_ptr(block_table_ptrs + group_id, tl.int32)
    row_ptr = src_ptr + req_state * stride
    out_ptr = out + group_id * out_group_stride + batch_idx * out_req_stride
    for i in range(0, K1, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        mask = offset < K1
        pos = p + offset
        block_indices = pos // block_size
        block_offsets = pos % block_size
        valid = mask & (block_indices >= 0) & (block_indices < num_blocks)
        block_numbers = tl.load(row_ptr + block_indices, mask=valid, other=0)
        slots = block_numbers * block_size + block_offsets
        slots = tl.where(valid, slots, PAD_ID)
        tl.store(out_ptr + offset, slots, mask=mask)


@triton.jit
def _fill_trigger_boundary_kernel(
    packed_req_state,  # [num_packed] int64
    trigger_ptrs,  # [NUM_LAYERS, MAX_REQS] uint64
    score_status_ptrs,  # [NUM_LAYERS, MAX_REQS] uint64
    selection_status_ptrs,  # [NUM_LAYERS, MAX_REQS] uint64
    results,  # [MAX_REQS, 2] int64
    results_stride,
    NUM_LAYERS: tl.constexpr,
    MAX_REQS: tl.constexpr,
):
    j = tl.program_id(0)
    req_state = tl.load(packed_req_state + j)
    trigger = tl.full((), 0, tl.int64)
    status = tl.full((), 0, tl.int64)
    for li in range(NUM_LAYERS):
        base = li * MAX_REQS + req_state
        trigger |= tl.load(_load_ptr(trigger_ptrs + base, tl.int64))
        score = tl.load(_load_ptr(score_status_ptrs + base, tl.int32))
        selection = tl.load(_load_ptr(selection_status_ptrs + base, tl.int32))
        status |= score.to(tl.int64) | selection.to(tl.int64)
    row = j.to(tl.int64) * results_stride
    tl.store(results + row, trigger)
    tl.store(results + row + 1, status)


def _bypass_enter_threshold() -> int:
    """Consecutive trigger-free full rounds before bypass arms."""
    try:
        return max(1, int(os.environ.get("SWAPATT_BYPASS_ENTER", "8")))
    except ValueError:
        return 8


def _bypass_burst_limit() -> int:
    """Max bypassed rounds per arming; exhaustion forces a full round."""
    try:
        return max(1, int(os.environ.get("SWAPATT_BYPASS_BURST", "16")))
    except ValueError:
        return 16


def _bypass_disabled() -> bool:
    return os.environ.get("SWAPATT_BYPASS_DISABLE") == "1"


def _spec_off() -> bool:
    """SWAPATT_SPEC_OFF=1: skip all proposal (single-token target path)."""
    return os.environ.get("SWAPATT_SPEC_OFF") == "1"


def _trigger_maxlen() -> bool:
    """SWAPATT_TRIGGER_MAXLEN=1: ignore promotion triggers inside the K loop.

    The promotion trigger only decides how many draft tokens are proposed;
    target verification independently accepts or rejects them, so token
    identity is unchanged. Used to measure the marginal value of extra
    draft tokens.
    """
    return os.environ.get("SWAPATT_TRIGGER_MAXLEN") == "1"


class SwapAttentionSelfSpeculator(BaseSpeculator):
    """Draft with the shared target model over canonical L1+L2.

    Binds (does not own) the target model and its execution state. K is
    ``SpeculativeConfig.num_speculative_tokens``; no source constant assumes
    a fixed draft count.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.device = device
        assert vllm_config.speculative_config is not None
        self.speculative_config = vllm_config.speculative_config
        assert self.speculative_config.use_swapatt_self()
        self.num_speculative_steps = self.speculative_config.num_speculative_tokens
        # Buffers below are sized for this; a per-step schedule may only
        # choose a smaller K, never a larger one.
        self._max_speculative_steps = self.num_speculative_steps
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len = vllm_config.model_config.max_model_len
        self._model: torch.nn.Module | None = None
        # Set on the first draft forward to the compiled draft module (or the
        # eager module, if compilation is disabled or fails). See
        # _draft_model_forward.
        self._draft_compiled_model: torch.nn.Module | None = None
        self._bound_execution = False
        k = self.num_speculative_steps
        # Non-KV proposer buffers (2026-08-03 spec Section 10.2).
        self.draft_tokens = torch.zeros(
            self.max_num_reqs, k, dtype=torch.int64, device=device
        )
        self.draft_token_lengths = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._active_mask = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._compact_idx = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._proposal_lengths = np.zeros(self.max_num_reqs, dtype=np.int32)
        # request generation and round identity per request slot (B2 P6).
        self._round_ids = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._request_generations = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._first_trigger_step = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._next_input_position: dict[str, int] = {}
        self._rounds: dict[str, object] = {}
        self._round_draft_start: dict[str, int] = {}
        self._round_batch_index: dict[str, int] = {}
        self._round_request_state_index: dict[str, int] = {}
        self._round_proposal_length: dict[str, int] = {}
        self._round_first_trigger_step: dict[str, int] = {}
        self._draft_slot_by_layer_position: dict[
            str, dict[tuple[str, int], tuple[int, int]]
        ] = {}
        self._next_input_position: dict[str, int] = {}
        # Trigger-cold bypass hysteresis: consecutive clean rounds per
        # request plus remaining bypass budget (direct-tail path).
        self._cold_streak: dict[str, int] = {}
        self._bypass_left: dict[str, int] = {}
        self._last_sampled: torch.Tensor | None = None
        # Preallocated CUDA timing pairs for the shared-model draft forward
        # (Subproject D, Task 9): one pair per draft step, no decode-time
        # allocation. Metrics-disabled runs never record into them.
        self._draft_forward_event_pairs = [
            (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for _ in range(self.num_speculative_steps)
        ]
        # Built lazily at the first token boundary (workspaces exist only
        # after the runtime pool is initialized, which follows binding).
        self._trigger_ptr_tables: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        # No parameter or KV storage is ever owned by the speculator.
        self._owned_parameters: list[torch.Tensor] = []
        self._kv_allocator_calls = 0
        # Scripted trigger bits for the model-free propose-loop test hook.
        self._trigger_bits_per_step: dict[int, list[int]] = {}

    def bind_target_model(self, model: torch.nn.Module) -> None:
        """Phase 2: share the loaded target model without owning a second copy.

        After this call the speculator's ``model`` property exposes the exact
        object held by the model runner. No parameter storage is allocated.
        """
        assert self._model is None, "bind_target_model must be called once"
        self._model = model
        self._owned_parameters = []

    def bind_execution_state(
        self,
        model_state: object,
        block_tables: BlockTables,
        kv_cache_config: KVCacheConfig,
        swapatt_runtime: SwapAttentionRuntime,
    ) -> None:
        """Phase 3: bind the shared execution state (model state, block tables,
        KV cache config, and the B2 SwapAttentionRuntime). No KV is allocated."""
        assert self._model is not None, "bind_target_model must be called first"
        assert not self._bound_execution, "bind_execution_state must be called once"
        self.model_state = model_state
        self.block_tables = block_tables
        self.kv_cache_config = kv_cache_config
        self.swapatt_runtime = swapatt_runtime
        self._bound_execution = True
        self._bind_layer_cache_groups(kv_cache_config, swapatt_runtime)
        self.attn_groups, _, _ = init_attn_backend(
            kv_cache_config, self.vllm_config, self.device
        )
        k = self.num_speculative_steps
        num_groups = len(kv_cache_config.kv_cache_groups)
        # Non-KV scheduler-owned lookahead slot grid for positions p..p+K.
        self._lookahead_slots_gpu = torch.zeros(
            (num_groups, self.max_num_reqs, k + 1),
            dtype=torch.int64,
            device=self.device,
        )
        self._lookahead_slots_host = torch.zeros(
            (num_groups, self.max_num_reqs, k + 1),
            dtype=torch.int64,
            pin_memory=True,
        )
        self._lookahead_positions = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=self.device
        )
        self._lookahead_sync_event = torch.cuda.Event()

    @property
    def _swapatt_runtime(self) -> SwapAttentionRuntime:
        """Legacy test-only alias of the bound ``swapatt_runtime``.

        The D Task 9 follow-up renamed every production cpu_async path to the
        name bound by ``bind_execution_state``; the underscored alias is kept
        so the pre-existing ``__new__``-based model-free tests keep assigning
        it. Remove together with those test sites.
        """
        return self.swapatt_runtime

    @_swapatt_runtime.setter
    def _swapatt_runtime(self, value: SwapAttentionRuntime) -> None:
        self.swapatt_runtime = value

    def _bind_layer_cache_groups(
        self, kv_cache_config: KVCacheConfig, swapatt_runtime: SwapAttentionRuntime
    ) -> None:
        """Map every active layer to its unique kv cache group (one group)."""
        active = set(swapatt_runtime.active_layer_names)
        mapping: dict[str, int] = {}
        for group_index, group in enumerate(kv_cache_config.kv_cache_groups):
            for layer_name in group.layer_names:
                if layer_name in active:
                    if layer_name in mapping:
                        raise RuntimeError(
                            f"swapatt_self active layer {layer_name} appears in "
                            "multiple kv cache groups"
                        )
                    mapping[layer_name] = group_index
        missing = active - set(mapping)
        if missing:
            raise RuntimeError(
                "swapatt_self active layers missing from kv cache groups: "
                f"{sorted(missing)}"
            )
        shared_groups = {mapping[name] for name in mapping}
        if len(shared_groups) != 1:
            raise RuntimeError(
                "swapatt_self active layers must share one kv cache group"
            )
        self.swapatt_layer_to_cache_group = mapping

    def _assert_no_kv_allocation(self) -> None:
        assert self._kv_allocator_calls == 0, (
            "swapatt_self must never allocate custom draft/target KV blocks"
        )

    @property
    def model(self) -> torch.nn.Module:
        assert self._model is not None, "bind_target_model must be called first"
        return self._model

    @property
    def draft_logits(self) -> None:
        # Greedy-only: no draft logits for rejection sampling.
        return None

    @property
    def supports_mm_inputs(self) -> bool:
        return False

    def init_cudagraph_manager(self, cudagraph_mode: Any) -> None:
        # Accepts NONE (what enforce_eager resolves to; initialize_kv_cache
        # calls this unconditionally) and PIECEWISE. PIECEWISE is safe for
        # this backend: set_splitting_ops_for_v1 puts both the attention op and
        # vllm::unified_kv_cache_update in splitting_ops, so those execute
        # eagerly between graph pieces and every per-step host construct
        # (begin_step/finish_step, tier mirrors, device reads) still runs.
        # FULL graphs replay a region containing the attention op, which would
        # skip that bookkeeping (finish_step without begin_step), so they stay
        # fail-closed. SPEC_OFF runs no proposal at all.
        from vllm.config.compilation import CUDAGraphMode

        self._cudagraph_mode = cudagraph_mode
        if cudagraph_mode == CUDAGraphMode.PIECEWISE:
            return
        if cudagraph_mode != CUDAGraphMode.NONE and not _spec_off():
            raise RuntimeError(
                "swapatt_self requires eager execution; CUDA graphs are unsupported"
            )

    def capture(self, attn_states: Any) -> None:
        from vllm.config.compilation import CUDAGraphMode

        if _spec_off():
            return
        # The proposal path is graph-free by design: PIECEWISE capture graphs
        # only the target decoder pieces, and nothing in attn_states feeds
        # proposal, so there is no speculator-side state to capture.
        if getattr(self, "_cudagraph_mode", None) == CUDAGraphMode.PIECEWISE:
            return
        raise RuntimeError("swapatt_self does not support CUDA graph capture")

    def prepare_target_rounds(self, input_batch: InputBatch) -> dict[str, SpecRound]:
        """Reuse proposal rounds; open d=0 rounds only for direct targets."""
        target_rounds: dict[str, SpecRound] = {}
        for i, req_id in enumerate(input_batch.req_ids):
            if bool(input_batch.is_prefilling_np[i]):
                continue
            round_identity = self._rounds.get(req_id)
            if round_identity is None:
                snapshot = self.swapatt_runtime.request_snapshot(req_id)
                round_identity = self.swapatt_runtime.freeze_round(
                    int(snapshot["request_slot"]),
                    int(snapshot["request_generation"]),
                    req_id,
                )
                self._rounds[req_id] = round_identity
                self.swapatt_runtime.set_proposal_length(req_id, 0)
            target_rounds[req_id] = round_identity
        return target_rounds

    def _start_proposal_round(
        self, req_id: str, batch_index: int, request_state_index: int, p: int
    ) -> SpecRound:
        """Freeze generation g after the preceding target commit, before draft."""
        if req_id in self._rounds:
            raise RuntimeError(f"live round already exists for {req_id}")
        snapshot = self.swapatt_runtime.request_snapshot(req_id)
        round_identity = self.swapatt_runtime.freeze_round(
            int(snapshot["request_slot"]),
            int(snapshot["request_generation"]),
            req_id,
        )
        self._rounds[req_id] = round_identity
        self._round_draft_start[req_id] = p
        self._round_batch_index[req_id] = batch_index
        self._round_request_state_index[req_id] = request_state_index
        self._draft_slot_by_layer_position[req_id] = {}
        if self.swapatt_runtime.config.l3_backend == "cpu_async":
            self.swapatt_runtime.prepare_cpu_draft_round(round_identity, req_id)
        else:
            self.swapatt_runtime.prepare_draft_trigger_round(round_identity, req_id)
        return round_identity

    def complete_round(
        self,
        req_id: str,
        round_identity: SpecRound,
        next_input_position: int | None = None,
    ) -> None:
        """Drop only the committed/aborted identity and save the next draft p."""
        if self._rounds.get(req_id) != round_identity:
            raise RuntimeError(f"round identity mismatch for {req_id}")
        del self._rounds[req_id]
        self._round_draft_start.pop(req_id, None)
        self._round_batch_index.pop(req_id, None)
        self._round_request_state_index.pop(req_id, None)
        self._round_proposal_length.pop(req_id, None)
        self._round_first_trigger().pop(req_id, None)
        self._draft_slot_by_layer_position.pop(req_id, None)
        if next_input_position is None:
            self._drop_bypass_state(req_id)
        if next_input_position is not None:
            self._next_input_position[req_id] = next_input_position

    def seed_next_input_position(self, req_id: str, position: int) -> None:
        """Seed p after a final-prefill postprocess that had no B2 target round."""
        if req_id in self._rounds or position < 0:
            raise RuntimeError(f"cannot seed next input position for {req_id}")
        self._next_input_position[req_id] = position

    def frozen_round(self, req_id: str) -> SpecRound:
        """C-owned accessor: the frozen SpecRound of the current round."""
        return self._rounds[req_id]

    def discarded_proposal_overlays(
        self, req_id: str, d: int
    ) -> list[tuple[str, int, int, int]]:
        """Return (layer, group, position, slot) for all d DRAFT inputs."""
        if d <= 0 or self._round_proposal_length.get(req_id) != d:
            raise RuntimeError("discard length does not match frozen proposal")
        p = self._round_draft_start[req_id]
        result = []
        slots = self._draft_slot_by_layer_position[req_id]
        for position in range(p, p + d):
            for layer_name, cache_group in self.swapatt_layer_to_cache_group.items():
                recorded_group, slot = slots[(layer_name, position)]
                if recorded_group != cache_group:
                    raise RuntimeError("discard cache-group identity mismatch")
                result.append((layer_name, cache_group, position, slot))
        return result

    def drop_request(self, req_id: str) -> None:
        """Clear all C-owned round/start/slot/next-position metadata.

        B2 ``remove_request`` must have aborted any live runtime round first.
        """
        self._rounds.pop(req_id, None)
        self._round_draft_start.pop(req_id, None)
        self._round_batch_index.pop(req_id, None)
        self._round_request_state_index.pop(req_id, None)
        self._round_proposal_length.pop(req_id, None)
        self._round_first_trigger().pop(req_id, None)
        self._draft_slot_by_layer_position.pop(req_id, None)
        self._next_input_position.pop(req_id, None)
        self._drop_bypass_state(req_id)

    def _round_first_trigger(self) -> dict[str, int]:
        """The request-keyed first-trigger evidence dict, if initialized.

        Model-free tests construct the speculator with ``__new__`` and never
        run ``__init__``; every production path initializes the dict.
        """
        return getattr(self, "_round_first_trigger_step", None) or {}

    def trace_round_metadata(self, req_id: str) -> tuple[int, int]:
        """Return (proposal_length, first_trigger_step) for a live round.

        ``first_trigger_step`` is the request-keyed C boundary evidence (zero
        for max-K and direct rounds) captured before the reusable batch-index
        arrays are overwritten; it must be read before ``complete_round``.
        """
        return (
            self._round_proposal_length.get(req_id, 0),
            self._round_first_trigger().get(req_id, 0),
        )

    def _prepare_lookahead_slots(
        self, input_batch: InputBatch, p_by_batch: np.ndarray
    ) -> None:
        """Resolve every position p..p+K to a scheduler-owned slot on GPU.

        Writes ``PAD_SLOT_ID`` for unallocated block indices, copies the fixed
        prefix to pinned host memory, and synchronizes once.
        """
        num_reqs = len(p_by_batch)
        self._lookahead_positions[:num_reqs].copy_(
            torch.from_numpy(p_by_batch.astype(np.int64))
        )
        num_groups = self._lookahead_slots_gpu.shape[0]
        _tk = _dbg_now_ns() if _PHASE_ON else 0
        _fill_lookahead_slots_kernel[(num_groups, num_reqs)](
            input_batch.idx_mapping,
            self.block_tables.block_table_ptrs,
            self.block_tables.block_table_strides,
            self.block_tables.block_sizes_tensor,
            self.block_tables.num_blocks.gpu,
            self.block_tables.num_blocks.gpu.stride(0),
            self._lookahead_positions,
            self._lookahead_slots_gpu,
            self._lookahead_slots_gpu.stride(0),
            self._lookahead_slots_gpu.stride(1),
            K1=self.num_speculative_steps + 1,
            PAD_ID=PAD_SLOT_ID,
            TRITON_BLOCK_SIZE=1024,  # type: ignore
        )
        if _PHASE_ON:
            _phase("la_kernel", _dbg_now_ns() - _tk)
        _td2h = _dbg_now_ns() if _PHASE_ON else 0
        self._lookahead_slots_host[:, :num_reqs, :].copy_(
            self._lookahead_slots_gpu[:, :num_reqs, :]
        )
        self._lookahead_sync_event.record()
        if _PHASE_ON:
            _phase("la_copy", _dbg_now_ns() - _td2h)
        _tsync = _dbg_now_ns() if _PHASE_ON else 0
        self._lookahead_sync_event.synchronize()
        if _PHASE_ON:
            _phase("la_sync", _dbg_now_ns() - _tsync)

    def _slot_for_position(
        self, req_id: str, cache_group: int, position: int
    ) -> int | None:
        """Read one slot from the precomputed pinned p..p+K grid."""
        offset = position - self._round_draft_start[req_id]
        if not 0 <= offset <= self.num_speculative_steps:
            return None
        slot = int(
            self._lookahead_slots_host[
                cache_group, self._round_batch_index[req_id], offset
            ]
        )
        return None if slot == PAD_SLOT_ID else slot

    def _request_can_draft(
        self, req_id: str, batch_index: int, p: int, request_max_seq_len: int
    ) -> bool:
        """Require every active-layer mapping for p..p+K-1 and output headroom.

        The scheduler lookahead guarantees blocks only for the K draft input
        positions p..p+K-1; the target-only slot at p+K is allocated by the
        next scheduler step and covered by the target forward's slot mapping,
        so it must not gate eligibility here (2026-08-03 spec Section 7).
        """
        k = self.num_speculative_steps
        # Which bound actually closes drafting: the per-request hard limit
        # (prompt_len + max_tokens) or the engine-wide max_model_len. They mean
        # very different things for batching -- the first is a true end-of-
        # request, the second is a configuration ceiling.
        _thresh = min(self.max_model_len, request_max_seq_len)
        if p + k >= _thresh:
            _count("gate_position")
            _count("g_reqmax_%d" % (request_max_seq_len // 2048))
            _count("g_modelmax_%d" % (self.max_model_len // 2048))
            _count("g_p_%d" % (p // 2048))
            _count("g_k_%d" % k)
            if request_max_seq_len <= self.max_model_len:
                _count("gate_by_reqmax")
            else:
                _count("gate_by_modelmax")
            _count("gate_margin_sum", (_thresh - p) * 1_000_000)
            return False
        for layer_name, group in self.swapatt_layer_to_cache_group.items():
            for offset in range(k):
                if (
                    self._lookahead_slots_host[group, batch_index, offset]
                    == PAD_SLOT_ID
                ):
                    _count("gate_slot")
                    _count("gate_slot_layer%d" % group)
                    return False
        if self._consume_bypass(req_id):
            _count("gate_bypass")
            return False
        return True

    def _record_round_trigger(self, req_id: str, triggered: bool) -> None:
        """Fold one full round's trigger outcome into bypass hysteresis."""
        cold = getattr(self, "_cold_streak", None)
        bypass = getattr(self, "_bypass_left", None)
        if cold is None or bypass is None:
            return
        if triggered:
            cold[req_id] = 0
            bypass[req_id] = 0
            return
        streak = cold.get(req_id, 0) + 1
        cold[req_id] = streak
        if bypass.get(req_id, 0) == 0 and streak >= _bypass_enter_threshold():
            bypass[req_id] = _bypass_burst_limit()

    def _consume_bypass(self, req_id: str) -> bool:
        """True when this round must skip proposal (direct-tail path)."""
        bypass = getattr(self, "_bypass_left", None)
        if not bypass:
            return False
        left = bypass.get(req_id, 0)
        if left <= 0 or _bypass_disabled():
            return False
        bypass[req_id] = left - 1
        self.swapatt_runtime.increment_counter("draft_bypass_rounds", 1)
        return True

    def _drop_bypass_state(self, req_id: str) -> None:
        """Clear bypass hysteresis (tolerant of model-free test instances)."""
        cold = getattr(self, "_cold_streak", None)
        if cold is not None:
            cold.pop(req_id, None)
        bypass = getattr(self, "_bypass_left", None)
        if bypass is not None:
            bypass.pop(req_id, None)

    def _pack_active(self, input_batch: InputBatch, active: np.ndarray, step: int):
        """Pack the active requests for one shared-model draft forward."""
        indices = np.flatnonzero(active)
        num_packed = len(indices)
        if num_packed == 0:
            return None
        req_ids = [input_batch.req_ids[i] for i in indices]
        device = self.device
        batch_gpu = torch.from_numpy(indices).to(device)
        assert self._last_sampled is not None
        request_state_index = torch.tensor(
            [self._round_request_state_index[req_id] for req_id in req_ids],
            dtype=torch.int64,
            device=device,
        )
        # Last-sampled tokens are [max_num_reqs, 1]; reduce to the packed
        # [num_packed, 1] row for the input assembly below.
        sampled_row = self._last_sampled[request_state_index].reshape(-1, 1)
        last_positions = torch.tensor(
            [self._round_draft_start[req_id] + step - 1 for req_id in req_ids],
            dtype=torch.int64,
            device=device,
        )
        if step == 1:
            input_ids = sampled_row
        else:
            prior = self.draft_tokens[batch_gpu, : step - 1]
            input_ids = torch.cat([sampled_row, prior], dim=1)
        row_offsets = torch.arange(step, dtype=torch.int64, device=device).unsqueeze(0)
        positions = last_positions.unsqueeze(1) - (step - 1) + row_offsets
        input_ids = input_ids.reshape(-1)
        positions = positions.reshape(-1)
        num_tokens = num_packed * step
        lookahead = self._lookahead_slots_gpu  # [groups, max_num_reqs, K+1]
        slot_rows = [
            lookahead[g][batch_gpu, :step].reshape(-1)
            for g in range(lookahead.shape[0])
        ]
        slot_mappings = torch.stack(slot_rows)
        slot_mapping_by_layer = build_slot_mappings_by_layer(
            slot_mappings, self.kv_cache_config
        )
        block_tables = self.block_tables.gather_block_tables(
            request_state_index.to(torch.int32), num_packed
        )
        seq_lens = (last_positions + 1).to(torch.int32)
        query_start_loc_gpu = (
            torch.arange(num_packed + 1, dtype=torch.int32, device=device) * step
        )
        query_start_loc_cpu = np.arange(num_packed + 1, dtype=np.int32) * step
        import time as _time3
        _tmeta = _time3.perf_counter_ns()
        attn_metadata = build_attn_metadata(
            attn_groups=self.attn_groups,
            num_reqs=num_packed,
            num_tokens=num_tokens,
            query_start_loc_gpu=query_start_loc_gpu,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=step,
            seq_lens=seq_lens,
            max_seq_len=self.max_model_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=self.kv_cache_config,
            causal=True,
        )
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "propose_meta_us",
                (_time3.perf_counter_ns() - _tmeta) // 1_000)
        return _PackedDraft(
            indices=indices,
            req_ids=req_ids,
            input_ids=input_ids,
            positions=positions,
            attn_metadata=attn_metadata,
            slot_mapping_by_layer=slot_mapping_by_layer,
            request_state_index=request_state_index,
            query_start_loc_np=query_start_loc_cpu,
            num_scheduled=np.full(num_packed, step, dtype=np.int32),
            num_computed=np.zeros(num_packed, dtype=np.int32),
            prefill_lens=np.zeros(num_packed, dtype=np.int32),
            is_prefilling=np.zeros(num_packed, dtype=bool),
            num_tokens=num_tokens,
            step=step,
        )

    def _draft_model_forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Run the draft's model forward, compiled once on first use.

        The draft executes one full model forward per drafted token (~0.9
        forwards per committed token) and each costs ~36 ms of wall time against
        ~6 ms of GPU time -- essentially all host launch/dispatch overhead, and
        flat in the row count (measured: 35.4 ms at 1 row, 36.4 ms at 12 rows).
        Compiling the draft forward only (the target path stays eager) removes
        that overhead for the non-attention pieces: measured **16.08 -> 18.21
        tok/s at N=256** with byte-identical draft tokens (head ids identical to
        the golden roots). The swapatt attention is a graph break, so it keeps
        running eagerly with the same state lookups and the same kernels, and
        the target's exactness is untouched.

        ``dynamic=True`` is required: the draft's input length is ``step``, which
        grows within every round, so a static graph would recompile per step
        (measured: 8 recompiles then the dynamo recompile limit). The ``mode`` is
        where the win comes from -- ``reduce-overhead`` lets the compiled pieces
        use CUDA graphs; ``default`` measured neutral.

        ``SWAPATT_DRAFT_COMPILE=0`` restores the eager draft,
        ``SWAPATT_DRAFT_COMPILE_MODE`` selects the mode.
        """
        if os.environ.get("SWAPATT_DRAFT_COMPILE", "1") != "1":
            return self.model(input_ids=input_ids, positions=positions)
        fn = getattr(self, "_draft_compiled_model", None)
        if fn is None:
            mode = os.environ.get(
                "SWAPATT_DRAFT_COMPILE_MODE", "reduce-overhead")
            try:
                fn = torch.compile(self.model, dynamic=True, mode=mode)
            except Exception:
                fn = self.model
            self._draft_compiled_model = fn
        try:
            return fn(input_ids=input_ids, positions=positions)
        except Exception:
            # A first-call dynamo/cudagraph failure must not kill the run. The
            # draft forward is a pure function of its inputs plus read-only tier
            # state, so retrying this step eagerly is safe; the fallback is
            # permanent so a broken compile is not retried every step.
            self._draft_compiled_model = self.model
            return self.model(input_ids=input_ids, positions=positions)

    def _run_one_draft_step(self, packed: _PackedDraft, step: int) -> torch.Tensor:
        """Run one shared-model draft forward and sample greedily."""
        import time as _time4
        _tf0 = _time4.perf_counter_ns()
        batch_ctx = SwapAttentionBatchContext(
            req_ids=tuple(packed.req_ids),
            query_start_loc_np=packed.query_start_loc_np,
            num_scheduled_tokens=packed.num_scheduled,
            num_computed_tokens=packed.num_computed,
            prefill_lens=packed.prefill_lens,
            is_prefilling=packed.is_prefilling,
            runtime=self.swapatt_runtime,
        )
        pair = None
        if self.swapatt_runtime.metrics_enabled:
            pair = self._draft_forward_event_pairs[step - 1]
            pair[0].record(torch.cuda.current_stream())
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "propose_ctxbuild_us",
                (_time4.perf_counter_ns() - _tf0) // 1_000)
        _tf1 = _time4.perf_counter_ns()
        with set_forward_context(
            packed.attn_metadata,
            self.vllm_config,
            num_tokens=packed.num_tokens,
            slot_mapping=packed.slot_mapping_by_layer,
            additional_kwargs={"swapatt": batch_ctx, "swapatt_mode": "draft"},
        ):
            _tfwd0 = _time4.perf_counter_ns()
            hidden_states = self._draft_model_forward(
                packed.input_ids, packed.positions
            )
            if _PHASE_ON:
                _phase("pr_fwd_model", _time4.perf_counter_ns() - _tfwd0)
        if pair is not None:
            pair[1].record(torch.cuda.current_stream())
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "propose_fctx_us",
                (_time4.perf_counter_ns() - _tf1) // 1_000)
        _tf2 = _time4.perf_counter_ns()
        last_rows = hidden_states.reshape(
            len(packed.req_ids), step, hidden_states.shape[-1]
        )[:, -1]
        import time as _time2
        _ts = _time2.perf_counter_ns()
        logits = self.model.compute_logits(last_rows)
        out = logits.argmax(dim=-1)
        if _PHASE_ON:
            _phase("pr_sample", _time2.perf_counter_ns() - _ts)
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "propose_sample_us",
                (_time2.perf_counter_ns() - _ts) // 1_000)
            self.swapatt_runtime.increment_counter(
                "propose_tail_us",
                (_time4.perf_counter_ns() - _tf2) // 1_000)
        return out

    def _build_trigger_ptr_tables(self) -> None:
        """Cache per-(layer, request) data pointers for the boundary kernel."""
        workspaces = self.swapatt_runtime._draft_trigger_workspaces
        if not workspaces:
            raise RuntimeError(
                "swapatt_self draft trigger workspaces require l3_backend=gpu_async"
            )
        device = self.device

        def make_pointer_table(getter):
            rows = [
                torch.tensor(
                    [getter(workspace) for workspace in layer_workspaces],
                    dtype=torch.uint64,
                    device=device,
                )
                for layer_workspaces in workspaces
            ]
            return torch.stack(rows)

        self._trigger_ptr_tables = (
            make_pointer_table(lambda w: w.trigger.data_ptr()),
            make_pointer_table(lambda w: w.score_status.data_ptr()),
            make_pointer_table(lambda w: w.selection_status.data_ptr()),
        )

    def _token_boundary_bits(self, packed: _PackedDraft) -> np.ndarray:
        """OR-reduce layer trigger/status bits and copy the packed prefix D2H."""
        results_gpu = self.swapatt_runtime._trigger_request_results_gpu
        results_pinned = self.swapatt_runtime._trigger_request_results_pinned
        boundary_event = self.swapatt_runtime._trigger_boundary_event
        if results_gpu is None or results_pinned is None or boundary_event is None:
            raise RuntimeError("swapatt_self trigger boundary requires gpu_async")
        if self._trigger_ptr_tables is None:
            self._build_trigger_ptr_tables()
        assert self._trigger_ptr_tables is not None
        trigger_ptrs, score_status_ptrs, selection_status_ptrs = (
            self._trigger_ptr_tables
        )
        num_packed = len(packed.req_ids)
        _fill_trigger_boundary_kernel[(num_packed,)](
            packed.request_state_index,
            trigger_ptrs,
            score_status_ptrs,
            selection_status_ptrs,
            results_gpu,
            results_gpu.stride(0),
            NUM_LAYERS=len(self.swapatt_layer_to_cache_group),
            MAX_REQS=self.max_num_reqs,
        )
        copied_view = results_pinned[:num_packed]
        copied_view.copy_(results_gpu[:num_packed])
        self._record_trigger_status_copy(copied_view)
        runtime = self.swapatt_runtime
        if runtime.metrics_enabled:
            trace_scores = runtime._gpu_trace_scores_host
            trace_triggers = runtime._gpu_trace_triggers_host
            if trace_scores is not None and trace_triggers is not None:
                # Stage every packed request/layer fixed-arena score and
                # trigger bit on the same stream before the boundary event,
                # so the one existing synchronize resolves them too.
                for j, req_id in enumerate(packed.req_ids):
                    slot = self._rounds[req_id].request_slot
                    for li in range(len(self.swapatt_layer_to_cache_group)):
                        workspace = runtime._draft_trigger_workspaces[li][slot]
                        trace_scores[li, slot].copy_(workspace.physical_scores)
                        trace_triggers[li, slot].unsqueeze(0).copy_(workspace.trigger)
                runtime.increment_counter(
                    "strict_score_trace_d2h_bytes",
                    num_packed
                    * len(self.swapatt_layer_to_cache_group)
                    * (
                        trace_scores.shape[-1] * trace_scores.element_size()
                        + trace_triggers.element_size()
                    ),
                )
        boundary_event.record()
        boundary_event.synchronize()
        status = copied_view[:, 1].numpy()
        bad = np.flatnonzero(status)
        if bad.size:
            for j in bad:
                req_id = packed.req_ids[int(j)]
                round_identity = self._rounds.pop(req_id)
                self.swapatt_runtime.abort_round(round_identity, "trigger_status")
            raise RuntimeError(
                f"swapatt_self draft trigger status nonzero for {bad.tolist()}"
            )
        if runtime.metrics_enabled and runtime._promotion_score_event_pairs:
            promotion_pairs = runtime._promotion_score_event_pairs
            step_index = packed.step - 1
            for j, req_id in enumerate(packed.req_ids):
                slot = self._rounds[req_id].request_slot
                for li in range(len(promotion_pairs)):
                    start_event, end_event = promotion_pairs[li][slot][step_index]
                    runtime.increment_counter(
                        "promotion_score_us",
                        int(start_event.elapsed_time(end_event) * 1_000),
                    )
                    runtime.increment_counter("promotion_score_calls", 1)
        if runtime.metrics_enabled and runtime._gpu_trace_scores_host is not None:
            for j, req_id in enumerate(packed.req_ids):
                round_identity = self._rounds[req_id]
                slot = round_identity.request_slot
                layer_scores = [
                    runtime._gpu_trace_scores_host[li, slot]
                    for li in range(len(self.swapatt_layer_to_cache_group))
                ]
                layer_triggers = [
                    int(runtime._gpu_trace_triggers_host[li, slot].item())
                    for li in range(len(self.swapatt_layer_to_cache_group))
                ]
                runtime.record_round_trace_step(
                    round_identity,
                    step=packed.step,
                    layer_scores=layer_scores,
                    layer_triggers=layer_triggers,
                )
        return copied_view[:, 0].numpy()

    def _cpu_async_token_boundary_bits(
        self, active_req_ids: tuple[str, ...]
    ) -> np.ndarray:
        """CPU twin of ``_token_boundary_bits`` (Subproject D).

        Waits the strict complete-token barrier and maps the per-request
        trigger map onto the packed active space in request order.
        """
        rounds = {req_id: self.frozen_round(req_id) for req_id in active_req_ids}
        try:
            triggers = self.swapatt_runtime.wait_draft_token_barrier()
        except Exception:
            try:
                self.swapatt_runtime.abort_draft_step(
                    "cpu_async_token_boundary_failure"
                )
            finally:
                for req_id, round_identity in rounds.items():
                    if self._rounds.get(req_id) == round_identity:
                        self.complete_round(req_id, round_identity)
            raise
        bits = np.zeros(len(active_req_ids), dtype=np.int64)
        if set(triggers) != set(active_req_ids):
            self.swapatt_runtime.abort_rounds_if_live(
                tuple(rounds.values()), "cpu_async_missing_boundary_result"
            )
            for req_id, round_identity in rounds.items():
                if self._rounds.get(req_id) == round_identity:
                    self.complete_round(req_id, round_identity)
            raise RuntimeError("cpu_async boundary result set mismatch")
        for i, req_id in enumerate(active_req_ids):
            bits[i] = 1 if triggers[req_id] else 0
        return bits

    def _begin_cpu_async_step(self, active_req_ids: tuple[str, ...], step: int) -> None:
        """Bind this CPU step to C's already-frozen live round identities."""
        self.swapatt_runtime.begin_draft_step(
            step=step,
            rounds={req_id: self.frozen_round(req_id) for req_id in active_req_ids},
        )

    def _record_trigger_status_copy(self, copied_view: torch.Tensor) -> None:
        if copied_view.dtype != torch.int64 or copied_view.ndim != 2:
            raise RuntimeError("invalid trigger/status D2H view")
        if copied_view.shape[1] != 2 or not copied_view.is_contiguous():
            raise RuntimeError("invalid trigger/status D2H layout")
        self.swapatt_runtime.increment_counter(
            "draft_trigger_status_d2h_bytes",
            copied_view.numel() * copied_view.element_size(),
        )

    def _compact_active(self, active: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """Remove requests whose trigger bit is set; keep all others.

        ``bits`` covers either the packed active set (propose loop) or the
        full request space (model-free tests); both are in active-set order.
        """
        out = active.copy()
        packed = np.flatnonzero(active)
        if bits.shape[0] == active.shape[0]:
            out[packed[bits[packed] != 0]] = False
        else:
            out[packed[bits != 0]] = False
        return out

    def _record_interruption_evidence(self) -> None:
        self.swapatt_runtime.increment_counter(
            "promotion_interruptions",
            int(np.count_nonzero(self._first_trigger_step)),
        )
        self.swapatt_runtime.increment_counter(
            "max_k_completions",
            int(np.count_nonzero(self._proposal_lengths == self.num_speculative_steps)),
        )

    def _abort_active_rounds(self, active: np.ndarray, reason: str) -> None:
        for req_id in list(self._rounds):
            round_identity = self._rounds.pop(req_id)
            self.swapatt_runtime.abort_round(round_identity, reason)
            self._round_draft_start.pop(req_id, None)
            self._round_batch_index.pop(req_id, None)
            self._round_request_state_index.pop(req_id, None)
            self._round_proposal_length.pop(req_id, None)
            self._round_first_trigger().pop(req_id, None)
            self._draft_slot_by_layer_position.pop(req_id, None)
            self._drop_bypass_state(req_id)

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        num_tokens_across_dp: torch.Tensor | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_spec_tokens_scheduled: int = 0,
    ) -> torch.Tensor:
        """Run the ragged same-model greedy proposal for one round.

        The preceding target rounds were committed and removed before this call.
        Eligible requests freeze a new generation-g round here, then run up to K
        draft-mode forwards on the shrinking active set. Request-local
        interruption: VERIFY_PROMOTION stops the request after its complete
        current token forward and retains the triggering proposal token;
        VERIFY_LIMIT stops at step K. Returns the preallocated
        [max_num_reqs, K] token buffer and fills the draft_token_lengths
        sidecar. Only the first d entries publish DRAFT overlays; suffix
        positions stay RESERVED (spec Section 10.3).
        """
        self._assert_no_kv_allocation()
        req_ids = input_batch.req_ids
        num_reqs = len(req_ids)
        if num_reqs == 0 or dummy_run:
            # Profile dummy runs precede bind_execution_state (memory
            # profiling happens before KV-cache allocation), so a dummy
            # run must not require bound execution state.
            return self.draft_tokens[:num_reqs]
        assert self._bound_execution, "bind_execution_state must be called first"
        self.draft_token_lengths.fill(0)
        self._proposal_lengths.fill(0)
        if _spec_off():
            # Single-forward target path: every round is a direct tail.
            # Freeze no proposal rounds; the runner's prepare_target_rounds
            # opens d=0 rounds and the sync commit runs target attention.
            for req_id in req_ids:
                self.swapatt_runtime.increment_counter("direct_target_tails", 1)
                _count("direct_tails")
            return self.draft_tokens[:num_reqs]
        self._first_trigger_step.fill(0)
        self._last_sampled = last_sampled
        # The scheduler picks K per step from the batch-size schedule
        # (SchedulerOutput.num_spec_tokens_to_schedule). Honoring it is what
        # lets the draft length follow concurrency -- measured: K=31 beats the
        # static K=14 by 15% at conc=16 and 33% at conc=24, while K=14 wins at
        # conc=4 and 32, so no single constant is right everywhere. The
        # clamping is required for a real reason: the non-KV proposal buffers
        # are allocated for `num_speculative_steps`, and the proposal length is
        # published to the scheduler.
        if num_spec_tokens_scheduled > 0 and num_spec_tokens_scheduled != self.num_speculative_steps:
            self.num_speculative_steps = min(
                num_spec_tokens_scheduled, self._max_speculative_steps
            )

        active = np.zeros(num_reqs, dtype=np.bool_)
        p_by_batch = np.full(num_reqs, -1, dtype=np.int64)
        for i, req_id in enumerate(req_ids):
            if req_id in self._next_input_position:
                p_by_batch[i] = self._next_input_position[req_id]
        import time as _time0
        _tsetup = _time0.perf_counter_ns()
        self._prepare_lookahead_slots(input_batch, p_by_batch)
        for i, req_id in enumerate(req_ids):
            p = self._next_input_position.pop(req_id, None)
            if p is None:
                _count("skip_no_position")
                continue  # non-final prefill or a request removed during postprocess
            idx_mapping = input_batch.idx_mapping_np
            assert idx_mapping is not None
            request_state_index = int(idx_mapping[i])
            max_seq_len_np = input_batch.max_seq_len_np
            assert max_seq_len_np is not None
            if not self._request_can_draft(req_id, i, p, int(max_seq_len_np[i])):
                self.swapatt_runtime.increment_counter("direct_target_tails", 1)
                _count("direct_tails")
                continue
            self._start_proposal_round(req_id, i, request_state_index, p)
            active[i] = True
        self._active_mask[:num_reqs] = active
        if not np.any(active):
            return self.draft_tokens[:num_reqs]
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "propose_setup_us",
                (_time0.perf_counter_ns() - _tsetup) // 1_000)
        if _PHASE_ON:
            _phase("pr_setup", _time0.perf_counter_ns() - _tsetup)
        resolved_reqs: set[str] = set()

        import time as _time
        for step in range(1, self.num_speculative_steps + 1):
            if not np.any(active):
                break
            _tstep0 = _time.perf_counter_ns()
            _tpack = _time.perf_counter_ns()
            packed = self._pack_active(input_batch, active, step)
            if self.swapatt_runtime.metrics_enabled:
                self.swapatt_runtime.increment_counter(
                    "propose_pack_us",
                    (_time.perf_counter_ns() - _tpack) // 1_000)
            if _PHASE_ON:
                _phase("pr_pack", _time.perf_counter_ns() - _tpack)
            if packed is None:
                # Eligibility validated every p..p+K slot before freezing. A
                # missing mapping now is an identity/owner violation, not a tail.
                self._abort_active_rounds(active, "draft_slot_mapping_changed")
                raise RuntimeError("swapatt_self draft slot mapping changed")
            # Publish the DRAFT overlay for this step's draft input position
            # p+step-1 (B2 P7 set_overlay; RESERVED -> DRAFT).
            _tov = _time.perf_counter_ns()
            for j, idx in enumerate(packed.indices):
                req_id = packed.req_ids[j]
                round_identity = self._rounds[req_id]
                position = self._round_draft_start[req_id] + step - 1
                for (
                    layer_name,
                    cache_group,
                ) in self.swapatt_layer_to_cache_group.items():
                    physical_slot = self._slot_for_position(
                        req_id, cache_group, position
                    )
                    if physical_slot is None:
                        self._abort_active_rounds(active, "draft_slot_mapping_changed")
                        raise RuntimeError("swapatt_self draft slot missing")
                    self.swapatt_runtime.set_overlay(
                        SlotOverlay(
                            request_slot=round_identity.request_slot,
                            request_generation=round_identity.request_generation,
                            round_id=round_identity.round_id,
                            cache_group=cache_group,
                            layer_name=layer_name,
                            absolute_position=position,
                            physical_slot=physical_slot,
                            state=OverlayState.DRAFT,
                        )
                    )
                    self._draft_slot_by_layer_position[req_id][
                        (layer_name, position)
                    ] = (cache_group, physical_slot)
            if self.swapatt_runtime.metrics_enabled:
                self.swapatt_runtime.increment_counter(
                    "propose_overlay_us",
                    (_time.perf_counter_ns() - _tov) // 1_000)
            if _PHASE_ON:
                _phase("pr_overlay", _time.perf_counter_ns() - _tov)
            _tbegin = _time.perf_counter_ns()
            if self.swapatt_runtime.config.l3_backend == "cpu_async":
                self._begin_cpu_async_step(packed.req_ids, step)
            if self.swapatt_runtime.metrics_enabled:
                self.swapatt_runtime.increment_counter(
                    "propose_begin_us",
                    (_time.perf_counter_ns() - _tbegin) // 1_000)
            if _PHASE_ON:
                _phase("pr_begin", _time.perf_counter_ns() - _tbegin)
            try:
                tokens = self._run_one_draft_step(packed, step)
            except Exception:
                if self.swapatt_runtime.config.l3_backend == "cpu_async":
                    rounds = {
                        req_id: self._rounds.get(req_id) for req_id in packed.req_ids
                    }
                    try:
                        self.swapatt_runtime.abort_draft_step("draft_forward_failed")
                    finally:
                        for req_id, round_identity in rounds.items():
                            if (
                                round_identity is not None
                                and self._rounds.get(req_id) == round_identity
                            ):
                                self.complete_round(req_id, round_identity)
                raise
            self.draft_tokens[packed.indices, step - 1] = tokens

            # Token boundary: OR-reduce layer trigger bits per request, copy the
            # bounded bitset D2H, synchronize, then resolve the state machine.
            _tbound = _time.perf_counter_ns()
            if self.swapatt_runtime.config.l3_backend == "cpu_async":
                bits = self._cpu_async_token_boundary_bits(packed.req_ids)
            else:
                bits = self._token_boundary_bits(packed)
            # EXPERIMENT (SWAPATT_TRIGGER_MAXLEN): propose the full K window
            # instead of stopping at the first promotion trigger. The trigger
            # only bounds how many draft tokens are proposed; target
            # verification still decides acceptance, so token identity is
            # unaffected. Used to measure the marginal value of each extra
            # draft token.
            if _trigger_maxlen() and step < self.num_speculative_steps:
                bits = np.zeros_like(bits)
            if self.swapatt_runtime.metrics_enabled:
                self.swapatt_runtime.increment_counter(
                    "propose_boundary_us",
                    (_time.perf_counter_ns() - _tbound) // 1_000)
            if _PHASE_ON:
                _phase("pr_boundary", _time.perf_counter_ns() - _tbound)
            if self.swapatt_runtime.metrics_enabled:
                # Resolve this step's draft-forward pair only now, strictly
                # after the boundary synchronization above; a pair whose step
                # was aborted is never resolved here (its records are simply
                # overwritten by the next round's forward).
                start_event, end_event = self._draft_forward_event_pairs[step - 1]
                self.swapatt_runtime.increment_counter(
                    "draft_forward_us",
                    int(start_event.elapsed_time(end_event) * 1_000),
                )
                self.swapatt_runtime.increment_counter("draft_forward_calls", 1)
            _tres = _time.perf_counter_ns()
            lengths, first_triggers = resolve_token_boundary(
                packed.req_ids, bits, self.num_speculative_steps, step
            )
            if self.swapatt_runtime.metrics_enabled:
                self.swapatt_runtime.increment_counter(
                    "propose_resolve_us",
                    (_time.perf_counter_ns() - _tres) // 1_000)
            if _PHASE_ON:
                _phase("pr_resolve", _time.perf_counter_ns() - _tres)
            if _PHASE_ON:
                _phase("pr_step_total", _time.perf_counter_ns() - _tstep0)
            for j, idx in enumerate(packed.indices):
                if lengths[j]:
                    self._proposal_lengths[idx] = lengths[j]
                    self._first_trigger_step[idx] = first_triggers[j]
                    self._round_proposal_length[packed.req_ids[j]] = int(lengths[j])
                    self._round_first_trigger_step[packed.req_ids[j]] = int(
                        first_triggers[j]
                    )
                    # Ragged length before target scheduling (B2 P7).
                    self.swapatt_runtime.set_proposal_length(
                        packed.req_ids[j], int(lengths[j])
                    )
                    resolved_reqs.add(packed.req_ids[j])
            _tcom = _time.perf_counter_ns()
            active = self._compact_active(active, bits)
            if self.swapatt_runtime.metrics_enabled:
                self.swapatt_runtime.increment_counter(
                    "propose_compact_us",
                    (_time.perf_counter_ns() - _tcom) // 1_000)
        for req_id in resolved_reqs:
            self._record_round_trigger(
                req_id, bool(self._round_first_trigger_step.get(req_id, 0))
            )

        # Publish per-request lengths; inactive suffix slots stay RESERVED.
        self.draft_token_lengths[:num_reqs] = self._proposal_lengths[:num_reqs]
        self._record_interruption_evidence()
        # The batch occupies the first num_reqs rows of the preallocated
        # [max_num_reqs, K] buffer; return the batch-sized view for the
        # runner's per-request assignment.
        return self.draft_tokens[:num_reqs]

    def _stub_proposal_token(self, req_index: int, step: int) -> int:
        return step * 1000 + req_index

    def _run_propose_steps(self, num_reqs: int, k: int):
        """Test hook: drives the per-step loop with scripted trigger bits."""
        lengths = np.zeros(num_reqs, dtype=np.int32)
        active = np.ones(num_reqs, dtype=np.bool_)
        for step in range(1, k + 1):
            bits = np.asarray(
                self._trigger_bits_per_step[step][:num_reqs], dtype=np.int64
            )
            packed_indices = np.flatnonzero(active)
            packed_bits = bits[packed_indices]
            for idx in packed_indices:
                self.draft_tokens[idx, step - 1] = self._stub_proposal_token(
                    int(idx), step
                )
            step_lengths, _ = resolve_token_boundary(
                [f"req_{i}" for i in packed_indices], packed_bits, k, step
            )
            for packed_i, idx in enumerate(packed_indices):
                if step_lengths[packed_i]:
                    lengths[idx] = step_lengths[packed_i]
                    active[idx] = False
        return lengths, self.draft_tokens
