# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention passthrough implementation skeleton."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionImpl,
    TritonAttentionMetadata,
)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.swap_attn.runtime import (
        SwapAttentionLayerState,
        SwapAttentionRuntime,
    )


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
        return layer_idx is not None and config.is_active_layer(
            layer_idx, num_layers
        )

    def _append_l1(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        fill = runtime.get_l1_fill(req_id, layer_name)
        capacity = runtime._config.l1_budget
        merged_k = torch.cat((state.l1_k[:fill], new_k.unsqueeze(0)), dim=0)
        merged_v = torch.cat((state.l1_v[:fill], new_v.unsqueeze(0)), dim=0)
        overflow = max(0, merged_k.shape[0] - capacity)
        evicted_k = merged_k[:overflow] if overflow else None
        evicted_v = merged_v[:overflow] if overflow else None
        kept_k = merged_k[overflow:]
        kept_v = merged_v[overflow:]
        state.l1_k[: kept_k.shape[0]].copy_(kept_k)
        state.l1_v[: kept_v.shape[0]].copy_(kept_v)
        runtime.set_l1_fill(req_id, layer_name, kept_k.shape[0])
        return evicted_k, evicted_v

    def _update_l2_from_eviction(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query: torch.Tensor,
        evicted_k: torch.Tensor,
        evicted_v: torch.Tensor,
    ) -> None:
        from vllm.v1.attention.backends.swap_attn.ops import (
            complement_indices,
            score_keys,
            select_with_sink,
        )

        num_kv_groups = self.num_heads // self.num_kv_heads
        l2_fill = runtime.get_l2_fill(req_id, layer_name)
        l2_budget = runtime._config.l2_budget

        if l2_fill == 0:
            n = min(evicted_k.shape[0], l2_budget)
            state.l2_k[:n] = evicted_k[:n]
            state.l2_v[:n] = evicted_v[:n]
            runtime.set_l2_fill(req_id, layer_name, n)
            return

        l2_k_valid = state.l2_k[:l2_fill]
        l2_v_valid = state.l2_v[:l2_fill]
        pool_k = torch.cat([l2_k_valid, evicted_k], dim=0)
        pool_v = torch.cat([l2_v_valid, evicted_v], dim=0)

        if pool_k.shape[0] <= l2_budget:
            state.l2_k[: pool_k.shape[0]] = pool_k
            state.l2_v[: pool_v.shape[0]] = pool_v
            runtime.set_l2_fill(req_id, layer_name, pool_k.shape[0])
            return

        scores = score_keys(
            query.unsqueeze(0), pool_k, num_kv_groups, self.scale
        )
        sink_count = min(
            runtime._config.num_sink_tokens if runtime._config.uses_sink else 0,
            l2_k_valid.shape[0],
        )
        keep = select_with_sink(scores, l2_budget, sink_count)
        displaced = complement_indices(pool_k.shape[0], keep, pool_k.device)

        state.l2_k[: keep.shape[0]] = pool_k[keep]
        state.l2_v[: keep.shape[0]] = pool_v[keep]
        runtime.set_l2_fill(req_id, layer_name, keep.shape[0])

        if runtime._config.uses_l3 and displaced.numel() > 0:
            self._append_l3(
                runtime, state, req_id, layer_name,
                query, pool_k[displaced], pool_v[displaced],
            )

    def _append_l3(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        from vllm.v1.attention.backends.swap_attn.ops import score_keys

        l3_pinned_k = runtime.get_l3_k(req_id, layer_name)
        l3_pinned_v = runtime.get_l3_v(req_id, layer_name)
        l3_fill = runtime.get_l3_fill(req_id, layer_name)
        l3_budget = runtime._config.l3_budget
        num_kv_groups = self.num_heads // self.num_kv_heads

        if l3_fill == 0:
            n = min(keys.shape[0], l3_budget)
            l3_pinned_k[:n].copy_(keys[:n], non_blocking=False)
            l3_pinned_v[:n].copy_(values[:n], non_blocking=False)
            runtime.set_l3_fill(req_id, layer_name, n)
            return

        staging = runtime._pools["l3_staging"]
        slot = runtime._req_id_to_slot[req_id][0]
        staging[slot, 0, :l3_fill].copy_(l3_pinned_k[:l3_fill], non_blocking=False)
        staging[slot, 1, :l3_fill].copy_(l3_pinned_v[:l3_fill], non_blocking=False)
        existing_k = staging[slot, 0, :l3_fill]
        existing_v = staging[slot, 1, :l3_fill]

        pool_k = torch.cat([existing_k, keys], dim=0)
        pool_v = torch.cat([existing_v, values], dim=0)

        if pool_k.shape[0] <= l3_budget:
            l3_pinned_k[: pool_k.shape[0]].copy_(pool_k, non_blocking=False)
            l3_pinned_v[: pool_v.shape[0]].copy_(pool_v, non_blocking=False)
            runtime.set_l3_fill(req_id, layer_name, pool_k.shape[0])
            return

        keep_n = min(l3_budget, pool_k.shape[0])
        scores = score_keys(
            query.unsqueeze(0), pool_k, num_kv_groups, self.scale
        )
        _, top = torch.topk(scores, k=keep_n)

        l3_pinned_k[:keep_n].copy_(pool_k[top], non_blocking=False)
        l3_pinned_v[:keep_n].copy_(pool_v[top], non_blocking=False)
        runtime.set_l3_fill(req_id, layer_name, keep_n)

    def _compact_decode(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        from vllm.v1.attention.backends.swap_attn.ops import (
            complement_indices,
            dense_decode_attention,
            score_keys,
            select_with_sink,
        )
        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionPhase,
        )

        layer_config = runtime._config
        num_kv_groups = self.num_heads // self.num_kv_heads

        # Step 1: Validate phase and tier state
        phase = state.phase
        if phase != SwapAttentionPhase.READY and phase != SwapAttentionPhase.COMPRESSED:
            raise RuntimeError(
                f"SwapAttention: _compact_decode requires READY or COMPRESSED, "
                f"got {phase} for req_id={req_id} layer={layer_name} "
                f"policy={layer_config.policy}"
            )

        l1_fill = runtime.get_l1_fill(req_id, layer_name)
        l2_fill = runtime.get_l2_fill(req_id, layer_name) if layer_config.uses_l2 else 0

        # Step 2: For full policy, score L3 and optionally rebalance L2/L3
        if layer_config.uses_l3:
            runtime.increment_counter("l3_score_checks")
            l3_fill = runtime.get_l3_fill(req_id, layer_name)

            l2_k_valid = state.l2_k[:l2_fill] if l2_fill > 0 else state.l2_k[:0]
            l2_v_valid = state.l2_v[:l2_fill] if l2_fill > 0 else state.l2_v[:0]

            if l3_fill > 0:
                slot = runtime._req_id_to_slot[req_id][0]
                l3_pinned_k = runtime.get_l3_k(req_id, layer_name)
                l3_pinned_v = runtime.get_l3_v(req_id, layer_name)
                staging = runtime._pools["l3_staging"]
                l3_elem_bytes = l3_pinned_k.element_size()
                l3_token_bytes = (
                    l3_pinned_k.shape[-2]
                    * l3_pinned_k.shape[-1]
                    * l3_elem_bytes
                )
                staging[slot, 0, :l3_fill].copy_(
                    l3_pinned_k[:l3_fill], non_blocking=False
                )
                staging[slot, 1, :l3_fill].copy_(
                    l3_pinned_v[:l3_fill], non_blocking=False
                )
                runtime.increment_counter("l3_h2d_bytes", l3_fill * l3_token_bytes * 2)
                l3_staging_k = staging[slot, 0]
                l3_staging_v = staging[slot, 1]

                l2_sc = (
                    score_keys(
                        query.unsqueeze(0), l2_k_valid, num_kv_groups, self.scale
                    )
                    if l2_fill > 0
                    else torch.empty(0, device=query.device)
                )
                l3_sc = score_keys(
                    query.unsqueeze(0),
                    l3_staging_k[:l3_fill],
                    num_kv_groups,
                    self.scale,
                )

                sink_n = layer_config.num_sink_tokens
                competitive_l2 = (
                    l2_sc[sink_n:] if l2_sc.numel() > sink_n else l2_sc
                )
                if (
                    competitive_l2.numel() > 0
                    and l3_sc.numel() > 0
                    and l3_sc.max() > competitive_l2.min()
                ):
                    runtime.increment_counter("l3_triggered_rebalances")
                    pool_k = torch.cat(
                        [l2_k_valid, l3_staging_k[:l3_fill]], dim=0
                    )
                    pool_v = torch.cat(
                        [l2_v_valid, l3_staging_v[:l3_fill]], dim=0
                    )
                    pool_s = torch.cat([l2_sc, l3_sc], dim=0)

                    keep = select_with_sink(
                        pool_s, layer_config.l2_budget, sink_n
                    )
                    displaced = complement_indices(
                        pool_k.shape[0], keep, pool_k.device
                    )

                    new_l2_n = keep.shape[0]
                    state.l2_k[:new_l2_n] = pool_k[keep]
                    state.l2_v[:new_l2_n] = pool_v[keep]
                    runtime.set_l2_fill(req_id, layer_name, new_l2_n)
                    l2_fill = new_l2_n

                    l3_rem_k = pool_k[displaced]
                    l3_rem_v = pool_v[displaced]
                    l3_rem_s = pool_s[displaced]
                    if l3_rem_k.shape[0] > layer_config.l3_budget:
                        _, top = torch.topk(
                            l3_rem_s, k=layer_config.l3_budget
                        )
                        l3_rem_k = l3_rem_k[top]
                        l3_rem_v = l3_rem_v[top]

                    l3_new_n = l3_rem_k.shape[0]
                    l3_pinned_k[:l3_new_n].copy_(
                        l3_rem_k, non_blocking=False
                    )
                    l3_pinned_v[:l3_new_n].copy_(
                        l3_rem_v, non_blocking=False
                    )
                    runtime.increment_counter(
                        "l3_d2h_bytes", l3_new_n * l3_token_bytes * 2
                    )
                    runtime.set_l3_fill(req_id, layer_name, l3_new_n)

        # Step 3: Append current K/V to L1 before attention
        evicted_k, evicted_v = self._append_l1(
            runtime, state, req_id, layer_name, key, value
        )

        # Step 4: If L1 overflows and policy uses L2, merge evicted into L2
        if evicted_k is not None and layer_config.uses_l2:
            self._update_l2_from_eviction(
                runtime, state, req_id, layer_name,
                query, evicted_k, evicted_v,
            )

        # Step 5: Form effective K/V
        l1_fill = runtime.get_l1_fill(req_id, layer_name)
        l2_fill = runtime.get_l2_fill(req_id, layer_name) if layer_config.uses_l2 else 0

        parts_k = []
        parts_v = []
        if l2_fill > 0:
            parts_k.append(state.l2_k[:l2_fill])
            parts_v.append(state.l2_v[:l2_fill])
        parts_k.append(state.l1_k[:l1_fill])
        parts_v.append(state.l1_v[:l1_fill])
        effective_k = torch.cat(parts_k, dim=0)
        effective_v = torch.cat(parts_v, dim=0)

        if effective_k.shape[0] == 0:
            raise RuntimeError(
                f"SwapAttention: req_id={req_id} layer={layer_name} "
                f"policy={layer_config.policy} phase=COMPRESSED; "
                "cannot produce compact result: empty effective K/V"
            )

        # Step 6: Dense compact attention
        return dense_decode_attention(
            query.unsqueeze(0),
            effective_k,
            effective_v,
            num_kv_groups,
            self.scale,
        )[0]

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

        if attn_metadata is None:
            return result

        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if not is_forward_context_available():
            return result

        ctx = get_forward_context()
        swapatt_ctx = ctx.additional_kwargs.get("swapatt")
        if swapatt_ctx is None:
            return result

        runtime = swapatt_ctx.runtime
        req_ids = swapatt_ctx.req_ids
        num_scheduled = swapatt_ctx.num_scheduled_tokens
        num_computed = swapatt_ctx.num_computed_tokens
        prefill_lens = swapatt_ctx.prefill_lens
        q_start = swapatt_ctx.query_start_loc.cpu().numpy()
        l1_budget = runtime._config.l1_budget

        layer_name = layer.layer_name
        if not self._is_configured_active_layer(layer_name):
            runtime.increment_counter("native_full_attn_layer_calls", len(req_ids))
            return result

        # --- PREFILL PATH: capture tail-Q ---
        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionPhase,
        )

        for i, req_id in enumerate(req_ids):
            if not swapatt_ctx.is_prefilling[i]:
                continue

            state = runtime.require_layer_state(req_id, layer_name)

            tail_q = state.tail_q
            if tail_q is None:
                continue

            start = int(q_start[i])
            end = start + int(num_scheduled[i])
            req_q = query[start:end]
            q_len = req_q.shape[0]

            fill = runtime.get_tail_q_fill(req_id, layer_name)
            new_fill = min(fill + q_len, l1_budget)

            if fill + q_len > l1_budget:
                discard = fill + q_len - l1_budget
                if fill > discard:
                    keep = fill - discard
                    tail_q[:keep] = tail_q[discard:fill].clone()
                fill = max(0, fill - discard)

            if q_len >= l1_budget:
                tail_q[:] = req_q[-l1_budget:]
            else:
                tail_q[fill : fill + q_len] = req_q

            runtime.set_tail_q_fill(req_id, layer_name, new_fill)

            if (
                int(num_computed[i]) + int(num_scheduled[i])
                >= int(prefill_lens[i])
                and state.phase == SwapAttentionPhase.PREFILLING
            ):
                runtime.mark_layer_ready(req_id, layer_name)

        # --- DECODE PATH: single-token decode ---
        from vllm.v1.attention.backends.swap_attn.ops import (
            complement_indices,
            gather_paged_kv,
            score_keys,
            select_with_sink,
        )

        for i, req_id in enumerate(req_ids):
            if swapatt_ctx.is_prefilling[i]:
                continue

            if int(num_scheduled[i]) != 1:
                continue

            state = runtime.require_layer_state(req_id, layer_name)

            phase = state.phase
            layer_config = runtime._config
            if layer_config.policy == "passthrough":
                continue

            if (
                phase != SwapAttentionPhase.READY
                and phase != SwapAttentionPhase.COMPRESSED
            ):
                raise RuntimeError(
                    f"SwapAttention: unexpected phase {phase} for "
                    f"req_id={req_id}. Expected READY or COMPRESSED for decode."
                )

            decode_start = int(q_start[i])
            decode_q = query[decode_start]
            decode_k = key[decode_start]
            decode_v = value[decode_start]

            # --- Read RoPE-encoded current K/V from KV cache ---
            # After super().forward(), the KV cache holds RoPE-encoded K/V.
            # The raw key/value tensors may be pre-RoPE, but _compact_decode
            # mixes them with post-RoPE history keys from gather_paged_kv,
            # causing attention corruption. Use cache version instead.
            kv_pos = int(num_computed[i])
            kv_block_size = kv_cache.shape[2]
            kv_block_idx = kv_pos // kv_block_size
            kv_block_offset = kv_pos % kv_block_size
            kv_block_table = attn_metadata.block_table[i].long()
            kv_cache_bid = int(kv_block_table[kv_block_idx])
            decode_k = kv_cache[kv_cache_bid, 0, kv_block_offset]
            decode_v = kv_cache[kv_cache_bid, 1, kv_block_offset]
            num_kv_groups = self.num_heads // self.num_kv_heads

            # --- BOOTSTRAP: initialize compact state from KV cache ---
            if phase == SwapAttentionPhase.READY:
                runtime.increment_counter("bootstrap_layer_calls")
                block_table = attn_metadata.block_table[i].long()
                num_history = int(num_computed[i])
                if num_history == 0:
                    continue
                block_size = kv_cache.shape[2]

                history_k, history_v = gather_paged_kv(
                    kv_cache, block_table, num_history, block_size
                )

                l1_count = min(l1_budget, num_history)
                l1_k_prompt = history_k[-l1_count:].contiguous()
                l1_v_prompt = history_v[-l1_count:].contiguous()
                history_prefix_k = (
                    history_k[:-l1_count] if l1_count < num_history else history_k[:0]
                )
                history_prefix_v = (
                    history_v[:-l1_count] if l1_count < num_history else history_v[:0]
                )

                state.l1_k[:l1_count] = l1_k_prompt
                state.l1_v[:l1_count] = l1_v_prompt
                runtime.set_l1_fill(req_id, layer_name, l1_count)

                if layer_config.uses_l2 and history_prefix_k.shape[0] > 0:
                    tail_q = state.tail_q
                    fill = runtime.get_tail_q_fill(req_id, layer_name)
                    valid_tail_q = tail_q[:fill] if fill > 0 else tail_q[:0]

                    if valid_tail_q.shape[0] > 0:
                        scores = score_keys(
                            valid_tail_q,
                            history_prefix_k,
                            num_kv_groups,
                            self.scale,
                        )
                        l2_budget = layer_config.l2_budget
                        sink_count = 0
                        if layer_config.uses_sink:
                            sink_count = min(
                                layer_config.num_sink_tokens,
                                min(l2_budget, history_prefix_k.shape[0]),
                            )

                        l2_indices = select_with_sink(scores, l2_budget, sink_count)
                        n_selected = min(l2_indices.shape[0], state.l2_k.shape[0])
                        state.l2_k[:n_selected] = history_prefix_k[
                            l2_indices[:n_selected]
                        ]
                        state.l2_v[:n_selected] = history_prefix_v[
                            l2_indices[:n_selected]
                        ]
                        runtime.set_l2_fill(req_id, layer_name, n_selected)

                        if layer_config.uses_l3:
                            displaced_l3 = complement_indices(
                                history_prefix_k.shape[0],
                                l2_indices,
                                history_prefix_k.device,
                            )
                            if displaced_l3.numel() > 0:
                                l3_pinned_k = runtime.get_l3_k(req_id, layer_name)
                                l3_pinned_v = runtime.get_l3_v(req_id, layer_name)
                                l3_cand = min(
                                    layer_config.l3_budget, displaced_l3.numel()
                                )
                                l3_pinned_k[:l3_cand].copy_(
                                    history_prefix_k[displaced_l3[:l3_cand]],
                                    non_blocking=False,
                                )
                                l3_pinned_v[:l3_cand].copy_(
                                    history_prefix_v[displaced_l3[:l3_cand]],
                                    non_blocking=False,
                                )
                                runtime.set_l3_fill(req_id, layer_name, l3_cand)

            # --- COMPACT DECODE for all non-passthrough policies ---
            runtime.increment_counter("compact_decode_layer_calls")
            compact_out = self._compact_decode(
                runtime, state, req_id, layer_name,
                decode_q, decode_k, decode_v,
            )
            output[decode_start] = compact_out

            if phase == SwapAttentionPhase.READY:
                runtime.mark_layer_compressed(req_id, layer_name)

        return result

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        return super().do_kv_cache_update(
            layer, key, value, kv_cache, slot_mapping
        )
