# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention exact synchronous target attention implementation.

Task 6 replaces the legacy dense-attention compact decode with an exact
split-target path: canonical L1/L2/L3 tiers plus the current paged block are
turned into disjoint partial states, merged through the target workspace, and
cast once into the FP16 output. Sync backends bootstrap exact coverage from
paged history with an age partition (Subproject A scaffolding; Subproject B
owns score-driven bounded retention).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionImpl,
    TritonAttentionMetadata,
)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.swap_attn.partial_attention import KvSpan
    from vllm.v1.attention.backends.swap_attn.runtime import (
        SwapAttentionLayerState,
        SwapAttentionRuntime,
    )


def _span_with_fill(span: KvSpan, fill: int) -> KvSpan:
    """Bind the current logical fill to a precreated span without mutating it.

    Indexed arena spans take their live descriptor as ``indices[:fill]`` so
    the CUDA producer sees ``indices.numel() == fill``; dense spans (the CPU
    L2 replica) only need the fill. The precreated state spans keep fill 0.
    """
    from vllm.v1.attention.backends.swap_attn.partial_attention import KvSpan

    if span.indices is not None:
        return KvSpan(
            span.keys,
            span.values,
            fill,
            span.start,
            indices=span.indices[:fill],
        )
    return KvSpan(span.keys, span.values, fill, span.start)


class SwapAttentionImpl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from vllm.config import get_current_vllm_config
        from vllm.v1.attention.backends.swap_attn.config import (
            SwapAttentionConfig,
        )

        vllm_config = get_current_vllm_config()
        self._swapatt_config = SwapAttentionConfig.from_vllm_config(vllm_config)
        self._num_hidden_layers = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )

    def _is_configured_active_layer(self, layer_name: str) -> bool:
        config = getattr(self, "_swapatt_config", None)
        if config is None:
            return layer_name is not None
        if config.policy == "passthrough":
            return False
        from vllm.v1.attention.backends.swap_attn.config import (
            parse_qwen_layer_index,
        )

        num_layers = getattr(self, "_num_hidden_layers", None)
        if num_layers is None:
            return layer_name is not None

        layer_idx = parse_qwen_layer_index(layer_name)
        return layer_idx is not None and config.is_active_layer(layer_idx, num_layers)

    # ------------------------------------------------------------------
    # Exact split target attention
    # ------------------------------------------------------------------

    def _target_partial_attention(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query_block: torch.Tensor,
        key_block: torch.Tensor,
        value_block: torch.Tensor,
        output_block: torch.Tensor,
    ) -> None:
        from vllm.v1.attention.backends.swap_attn.partial_attention import (
            cuda_partial_attention_into,
            empty_partial_state_,
            merge_target_states_into,
        )

        num_kv_groups = self.num_heads // self.num_kv_heads
        states = runtime.acquire_target_states(query_block.shape[0])
        try:
            l2_fill = (
                runtime.get_l2_fill(req_id, layer_name) if runtime.config.uses_l2 else 0
            )
            state.l1_span.fill = runtime.get_l1_fill(req_id, layer_name)
            state.l1_span.start = runtime.get_l1_start(req_id, layer_name)
            l2_span = _span_with_fill(state.l2_span, l2_fill)
            if l2_span.fill + state.l1_span.fill == 0:
                empty_partial_state_(states.hot)
            else:
                cuda_partial_attention_into(
                    query_block,
                    l2_span,
                    state.l1_span,
                    states.hot,
                    num_kv_groups,
                    self.scale,
                    runtime.target_workspace.max_kv_rows,
                    causal=False,
                )

            state.block_span.keys = key_block
            state.block_span.values = value_block
            state.block_span.fill = key_block.shape[0]
            state.block_span.start = 0
            cuda_partial_attention_into(
                query_block,
                state.block_span,
                None,
                states.block,
                num_kv_groups,
                self.scale,
                runtime.target_workspace.max_kv_rows,
                causal=True,
            )

            l3_fill = (
                runtime.get_l3_fill(req_id, layer_name) if runtime.config.uses_l3 else 0
            )
            if l3_fill == 0:
                empty_partial_state_(states.cold)
            elif runtime.config.l3_backend == "gpu_sync":
                cuda_partial_attention_into(
                    query_block,
                    _span_with_fill(state.l3_span, l3_fill),
                    None,
                    states.cold,
                    num_kv_groups,
                    self.scale,
                    runtime.target_workspace.max_kv_rows,
                    causal=False,
                )
            else:
                runtime.compute_cpu_l3_partial_into(
                    req_id, layer_name, query_block, states.cold
                )

            merge_target_states_into(output_block, states)
        finally:
            runtime.release_target_states()

    def _bootstrap_sync_exact_coverage(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        num_history: int,
        block_size: int,
    ) -> None:
        """Bootstrap exact tier coverage from paged prompt history.

        Age partition (Subproject A scaffolding): the earliest
        ``l2_count`` rows go to L2, the following ``l3_count`` rows to L3,
        and the final ``l1_count`` rows to L1. Every retained row appears
        exactly once; sequence metadata is assigned in ascending absolute
        order with ``l1_start = 0``. L2/L3 share the fixed cold arena: L2
        rows occupy arena rows ``[0, l2_count)`` and L3 rows arena rows
        ``[l2_budget, l2_budget + l3_count)``, with the ``l2_scan``/``l3_scan``
        descriptors carrying the physical arena rows.
        """
        from vllm.v1.attention.backends.swap_attn.ops import (
            copy_paged_range_to_gpu,
        )

        config = runtime._config
        total_capacity = (
            config.l1_budget
            + (config.l2_budget if config.uses_l2 else 0)
            + (config.l3_budget if config.uses_l3 else 0)
        )
        if num_history > total_capacity:
            raise RuntimeError(
                "bounded retention is not implemented until Subproject B"
            )
        l1_count = min(config.l1_budget, num_history)
        prefix_count = num_history - l1_count
        l2_count = min(config.l2_budget, prefix_count) if config.uses_l2 else 0
        l3_count = prefix_count - l2_count

        slot, layer_idx = runtime._resolve(req_id, layer_name)
        cpu_l3 = config.uses_cpu_l3
        kv_heads = runtime._kv_heads
        head_dim = runtime._head_dim
        row_bytes = kv_heads * head_dim * 2 * 2
        l2_budget = config.l2_budget
        cold_k = runtime._pools["cold_k"][layer_idx, slot]
        cold_v = runtime._pools["cold_v"][layer_idx, slot]
        cold_seq = runtime._pools["cold_seq"][layer_idx, slot]
        cold_pos = runtime._pools["cold_pos"][layer_idx, slot]
        cold_tier = runtime._pools["cold_tier"][layer_idx, slot]
        cold_valid = runtime._pools["cold_valid"][layer_idx, slot]
        cold_sink = runtime._pools["cold_sink"][layer_idx, slot]
        l2_scan = runtime._pools["l2_scan"][layer_idx, slot]
        l3_scan = runtime._pools["l3_scan"][layer_idx, slot]

        def _gpu_range(start: int, count: int, k_dest, v_dest) -> None:
            if count <= 0:
                return
            copy_paged_range_to_gpu(kv_cache, block_table, start, count, k_dest, v_dest)

        if cpu_l3:
            scratch = runtime._retention_scratch
            alias = runtime._retention_scratch_alias
            for i in range(l2_count):
                copy_paged_range_to_gpu(
                    kv_cache,
                    block_table,
                    i,
                    1,
                    alias[0:1],
                    alias[1:2],
                )
                torch.cuda.synchronize()
                cold_k[i].copy_(scratch[0, :kv_heads, :head_dim])
                cold_v[i].copy_(scratch[1, :kv_heads, :head_dim])
            for i in range(l3_count):
                copy_paged_range_to_gpu(
                    kv_cache,
                    block_table,
                    l2_count + i,
                    1,
                    alias[0:1],
                    alias[1:2],
                )
                torch.cuda.synchronize()
                cold_k[l2_budget + i].copy_(scratch[0, :kv_heads, :head_dim])
                cold_v[l2_budget + i].copy_(scratch[1, :kv_heads, :head_dim])
                runtime.increment_counter("l3_ingest_d2h_bytes", row_bytes)
        else:
            _gpu_range(0, l2_count, cold_k[:l2_count], cold_v[:l2_count])
            if l3_count > 0:
                _gpu_range(
                    l2_count,
                    l3_count,
                    cold_k[l2_budget : l2_budget + l3_count],
                    cold_v[l2_budget : l2_budget + l3_count],
                )
        _gpu_range(
            num_history - l1_count,
            l1_count,
            state.l1_span.keys,
            state.l1_span.values,
        )

        l1_seq = runtime._pools["l1_seq"][layer_idx, slot]
        if l1_count > 0:
            l1_seq[:l1_count].copy_(
                torch.arange(num_history - l1_count, num_history, dtype=torch.int64)
            )
        if l1_count < l1_seq.shape[0]:
            l1_seq[l1_count:] = 0
        if config.uses_l2:
            if l2_count > 0:
                cold_seq[:l2_count].copy_(torch.arange(l2_count, dtype=torch.int64))
                cold_pos[:l2_count].copy_(torch.arange(l2_count, dtype=torch.int64))
                cold_tier[:l2_count] = 0
                cold_valid[:l2_count] = True
                l2_scan[:l2_count].copy_(
                    torch.arange(l2_count, dtype=torch.int64, device=l2_scan.device)
                )
            if l2_count < l2_budget:
                cold_seq[l2_count:l2_budget] = 0
                cold_pos[l2_count:l2_budget] = 0
                cold_tier[l2_count:l2_budget] = 0
                cold_valid[l2_count:l2_budget] = False
        if config.uses_l3:
            l3_start = l2_budget + l3_count
            if l3_count > 0:
                cold_seq[l2_budget:l3_start].copy_(
                    torch.arange(l2_count, l2_count + l3_count, dtype=torch.int64)
                )
                cold_pos[l2_budget:l3_start].copy_(
                    torch.arange(l2_count, l2_count + l3_count, dtype=torch.int64)
                )
                cold_tier[l2_budget:l3_start] = 1
                cold_valid[l2_budget:l3_start] = True
                l3_scan[:l3_count].copy_(
                    torch.arange(
                        l2_budget,
                        l2_budget + l3_count,
                        dtype=torch.int64,
                        device=l3_scan.device,
                    )
                )
            cold_seq[l3_start:] = 0
            cold_pos[l3_start:] = 0
            cold_tier[l3_start:] = 0
            cold_valid[l3_start:] = False
        # Sinks are the earliest num_sink_tokens absolute positions; in the
        # exact-coverage regime arena row r holds absolute position r.
        cold_sink[:] = False
        if prefix_count > 0:
            cold_sink[: min(config.num_sink_tokens, prefix_count)] = True

        if cpu_l3 and l2_count > 0:
            replica_k = runtime._pools["l2_replica_k"][layer_idx, slot]
            replica_v = runtime._pools["l2_replica_v"][layer_idx, slot]
            replica_k[:l2_count].copy_(cold_k[:l2_count])
            replica_v[:l2_count].copy_(cold_v[:l2_count])
            runtime.increment_counter("l2_replica_h2d_bytes", l2_count * row_bytes)

        runtime.set_l1_fill(req_id, layer_name, l1_count)
        runtime.set_l1_start(req_id, layer_name, 0)
        if config.uses_l2:
            runtime.set_l2_fill(req_id, layer_name, l2_count)
        if config.uses_l3:
            runtime.set_l3_fill(req_id, layer_name, l3_count)

    def _commit_sync_input_to_tiers(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        key_row: torch.Tensor,
        value_row: torch.Tensor,
        token_sequence: int,
    ) -> None:
        """Append the current token into circular L1, displacing its oldest row.

        When L1 is full, the chronological oldest L1 row is appended to L2
        while L2 has free capacity, otherwise to L3. Existing L2/L3 rows are
        append-only; both ``l2_span.start`` and ``l3_span.start`` remain
        zero. Displaced rows land in the cold arena (tier-0 rows in
        ``[0, l2_budget)``, tier-1 rows in ``[l2_budget, l2_budget +
        l3_budget)``) and the ``l2_scan``/``l3_scan`` descriptors append the
        new physical row. CPU destinations use the one-row scratch and publish
        a changed L2 replica row only when the destination is L2. If no
        configured tier has a free row, the call fails before any copy or
        metadata change.
        """
        from vllm.v1.attention.backends.swap_attn.ops import (
            copy_ring_row_to_transfer_scratch,
        )

        config = runtime._config
        l1_budget = config.l1_budget
        l1_fill = runtime.get_l1_fill(req_id, layer_name)
        l1_start = runtime.get_l1_start(req_id, layer_name)
        l2_fill = runtime.get_l2_fill(req_id, layer_name) if config.uses_l2 else 0
        l3_fill = runtime.get_l3_fill(req_id, layer_name) if config.uses_l3 else 0
        slot, layer_idx = runtime._resolve(req_id, layer_name)
        kv_heads = runtime._kv_heads
        head_dim = runtime._head_dim
        row_bytes = kv_heads * head_dim * 2 * 2
        l2_budget = config.l2_budget
        cold_k = runtime._pools["cold_k"][layer_idx, slot]
        cold_v = runtime._pools["cold_v"][layer_idx, slot]
        cold_seq = runtime._pools["cold_seq"][layer_idx, slot]
        cold_pos = runtime._pools["cold_pos"][layer_idx, slot]
        cold_tier = runtime._pools["cold_tier"][layer_idx, slot]
        cold_valid = runtime._pools["cold_valid"][layer_idx, slot]
        l2_scan = runtime._pools["l2_scan"][layer_idx, slot]
        l3_scan = runtime._pools["l3_scan"][layer_idx, slot]

        if l1_fill < l1_budget:
            physical = (l1_start + l1_fill) % l1_budget
            state.l1_span.keys[physical].copy_(key_row)
            state.l1_span.values[physical].copy_(value_row)
            l1_seq = runtime._pools["l1_seq"][layer_idx, slot]
            l1_seq[physical] = token_sequence
            runtime.set_l1_fill(req_id, layer_name, l1_fill + 1)
            return

        dest: str | None = None
        if config.uses_l2 and l2_fill < config.l2_budget:
            dest = "l2"
        elif config.uses_l3 and l3_fill < config.l3_budget:
            dest = "l3"
        if dest is None:
            raise RuntimeError(
                "bounded retention is not implemented until Subproject B"
            )

        oldest_physical = l1_start
        l1_seq = runtime._pools["l1_seq"][layer_idx, slot]
        displaced_seq = int(l1_seq[oldest_physical].item())

        def _gpu_row_dest(arena_row: int):
            cold_k[arena_row].copy_(state.l1_span.keys[oldest_physical])
            cold_v[arena_row].copy_(state.l1_span.values[oldest_physical])

        if config.uses_cpu_l3:
            alias = runtime._retention_scratch_alias
            scratch = runtime._retention_scratch
            copy_ring_row_to_transfer_scratch(
                state.l1_span.keys,
                state.l1_span.values,
                alias[0],
                alias[1],
                oldest_physical,
            )
            torch.cuda.synchronize()
            runtime.increment_counter("l1_eviction_d2h_bytes", row_bytes)
            if dest == "l2":
                cold_k[l2_fill].copy_(scratch[0, :kv_heads, :head_dim])
                cold_v[l2_fill].copy_(scratch[1, :kv_heads, :head_dim])
                replica_k = runtime._pools["l2_replica_k"][layer_idx, slot]
                replica_v = runtime._pools["l2_replica_v"][layer_idx, slot]
                replica_k[l2_fill].copy_(cold_k[l2_fill])
                replica_v[l2_fill].copy_(cold_v[l2_fill])
                runtime.increment_counter("l2_replica_h2d_bytes", row_bytes)
            else:
                cold_k[l2_budget + l3_fill].copy_(scratch[0, :kv_heads, :head_dim])
                cold_v[l2_budget + l3_fill].copy_(scratch[1, :kv_heads, :head_dim])
                runtime.increment_counter("l3_ingest_d2h_bytes", row_bytes)
        else:
            if dest == "l2":
                _gpu_row_dest(l2_fill)
            else:
                _gpu_row_dest(l2_budget + l3_fill)

        if dest == "l2":
            cold_seq[l2_fill] = displaced_seq
            cold_pos[l2_fill] = displaced_seq
            cold_tier[l2_fill] = 0
            cold_valid[l2_fill] = True
            l2_scan[l2_fill] = l2_fill
            runtime.set_l2_fill(req_id, layer_name, l2_fill + 1)
        else:
            cold_seq[l2_budget + l3_fill] = displaced_seq
            cold_pos[l2_budget + l3_fill] = displaced_seq
            cold_tier[l2_budget + l3_fill] = 1
            cold_valid[l2_budget + l3_fill] = True
            l3_scan[l3_fill] = l2_budget + l3_fill
            runtime.set_l3_fill(req_id, layer_name, l3_fill + 1)

        state.l1_span.keys[oldest_physical].copy_(key_row)
        state.l1_span.values[oldest_physical].copy_(value_row)
        l1_seq[oldest_physical] = token_sequence
        runtime.set_l1_start(req_id, layer_name, (l1_start + 1) % l1_budget)

    def _compact_decode(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query_block: torch.Tensor,
        key_block: torch.Tensor,
        value_block: torch.Tensor,
        output_block: torch.Tensor,
        token_sequence: int = -1,
    ) -> None:
        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionPhase,
        )

        layer_config = runtime._config
        phase = state.phase
        if phase != SwapAttentionPhase.READY and phase != SwapAttentionPhase.COMPRESSED:
            raise RuntimeError(
                f"SwapAttention: _compact_decode requires READY or COMPRESSED, "
                f"got {phase} for req_id={req_id} layer={layer_name} "
                f"policy={layer_config.policy}"
            )

        self._target_partial_attention(
            runtime,
            state,
            req_id,
            layer_name,
            query_block,
            key_block,
            value_block,
            output_block,
        )
        self._commit_sync_input_to_tiers(
            runtime,
            state,
            req_id,
            layer_name,
            key_block[0],
            value_block[0],
            token_sequence,
        )

    def _direct_decode_span(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        q_start_np: np.ndarray,
        i: int,
        num_computed: np.ndarray,
    ) -> None:
        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionPhase,
        )

        phase = state.phase
        decode_start = int(q_start_np[i])
        decode_q = query[decode_start]
        decode_k = key[decode_start]
        decode_v = value[decode_start]

        if phase == SwapAttentionPhase.READY:
            num_history = int(num_computed[i])
            if num_history > 0:
                runtime.increment_counter("bootstrap_layer_calls")
                block_table = attn_metadata.block_table[i]
                block_size = kv_cache.shape[2]
                self._bootstrap_sync_exact_coverage(
                    runtime,
                    state,
                    req_id,
                    layer_name,
                    kv_cache,
                    block_table,
                    num_history,
                    block_size,
                )

        runtime.increment_counter("compact_decode_layer_calls")
        self._compact_decode(
            runtime,
            state,
            req_id,
            layer_name,
            decode_q.unsqueeze(0),
            decode_k.unsqueeze(0),
            decode_v.unsqueeze(0),
            output[decode_start : decode_start + 1],
            token_sequence=int(num_computed[i]),
        )

        if phase == SwapAttentionPhase.READY:
            runtime.mark_layer_compressed(req_id, layer_name)

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if not is_forward_context_available():
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        ctx = get_forward_context()
        swapatt_ctx = ctx.additional_kwargs.get("swapatt")
        if swapatt_ctx is None:
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionPhase,
        )

        runtime = swapatt_ctx.runtime
        req_ids = swapatt_ctx.req_ids
        num_scheduled = swapatt_ctx.num_scheduled_tokens
        num_computed = swapatt_ctx.num_computed_tokens
        q_start_np = swapatt_ctx.query_start_loc_np

        layer_name = layer.layer_name
        if not self._is_configured_active_layer(layer_name):
            runtime.increment_counter("native_full_attn_layer_calls", len(req_ids))
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        direct_spans: list[int] = []
        all_direct = True
        for i, req_id in enumerate(req_ids):
            if swapatt_ctx.is_prefilling[i]:
                all_direct = False
                continue
            if int(num_scheduled[i]) != 1:
                all_direct = False
                continue
            state = runtime.require_layer_state(req_id, layer_name)
            phase = state.phase
            if (
                phase != SwapAttentionPhase.READY
                and phase != SwapAttentionPhase.COMPRESSED
            ):
                all_direct = False
                continue
            direct_spans.append(i)

        if all_direct:
            result = output
            runtime.increment_counter("target_split_attn_layer_calls", len(req_ids))
        else:
            result = super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
            runtime.increment_counter("native_full_attn_layer_calls", len(req_ids))
            if direct_spans:
                runtime.increment_counter(
                    "target_split_attn_layer_calls", len(direct_spans)
                )

        for i, req_id in enumerate(req_ids):
            if not swapatt_ctx.is_prefilling[i]:
                continue
            state = runtime.require_layer_state(req_id, layer_name)
            if (
                int(num_computed[i]) + int(num_scheduled[i])
                >= int(swapatt_ctx.prefill_lens[i])
                and state.phase == SwapAttentionPhase.PREFILLING
            ):
                runtime.mark_layer_ready(req_id, layer_name)

        for i in direct_spans:
            req_id = req_ids[i]
            state = runtime.require_layer_state(req_id, layer_name)
            self._direct_decode_span(
                runtime,
                state,
                req_id,
                layer_name,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                q_start_np,
                i,
                num_computed,
            )

        return result

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
