# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention passthrough implementation skeleton."""

import torch

from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionImpl,
    TritonAttentionMetadata,
)


class SwapAttentionImpl(TritonAttentionImpl):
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

        from vllm.forward_context import get_forward_context, is_forward_context_available

        if not is_forward_context_available():
            return result

        ctx = get_forward_context()
        swapatt_ctx = ctx.additional_kwargs.get("swapatt")
        if swapatt_ctx is None:
            return result

        runtime = swapatt_ctx.runtime
        layer_name = layer.layer_name
        req_ids = swapatt_ctx.req_ids
        num_scheduled = swapatt_ctx.num_scheduled_tokens
        num_computed = swapatt_ctx.num_computed_tokens
        prefill_lens = swapatt_ctx.prefill_lens
        q_start = swapatt_ctx.query_start_loc.cpu().numpy()
        l1_budget = runtime._config.l1_budget

        # --- PREFILL PATH: capture tail-Q ---
        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionPhase,
        )

        has_prefills = False
        for i, req_id in enumerate(req_ids):
            if not swapatt_ctx.is_prefilling[i]:
                continue
            has_prefills = True

            try:
                state = runtime.get_layer_state(req_id, layer_name)
            except RuntimeError:
                continue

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
                    tail_q[:-discard] = tail_q[discard:fill].clone()
                fill = max(0, fill - discard)

            if q_len >= l1_budget:
                tail_q[:] = req_q[-l1_budget:]
            else:
                tail_q[fill : fill + q_len] = req_q

            runtime.set_tail_q_fill(req_id, layer_name, new_fill)

            if int(num_computed[i]) + int(num_scheduled[i]) >= int(prefill_lens[i]):
                runtime.set_phase(req_id, SwapAttentionPhase.READY)

        # --- DECODE PATH: first single-token decode bootstrap ---
        from vllm.v1.attention.backends.swap_attn.ops import (
            dense_decode_attention,
            gather_paged_kv,
            score_keys,
            select_with_sink,
        )

        for i, req_id in enumerate(req_ids):
            if swapatt_ctx.is_prefilling[i]:
                continue

            if int(num_scheduled[i]) != 1:
                continue

            try:
                state = runtime.get_layer_state(req_id, layer_name)
            except RuntimeError:
                continue

            phase = state.phase
            if phase == SwapAttentionPhase.COMPRESSED:
                continue
            if phase != SwapAttentionPhase.READY:
                raise RuntimeError(
                    f"SwapAttention: unexpected phase {phase} for "
                    f"req_id={req_id}. Expected READY for decode bootstrap."
                )

            layer_config = runtime._config
            if layer_config.policy == "passthrough":
                continue

            block_table = attn_metadata.block_table[i].long()
            num_history = int(num_computed[i])
            if num_history == 0:
                continue
            block_size = kv_cache.shape[2]

            history_k, history_v = gather_paged_kv(
                kv_cache, block_table, num_history, block_size
            )

            l1_count = min(l1_budget, num_history)
            l1_k = history_k[-l1_count:].contiguous()
            l1_v = history_v[-l1_count:].contiguous()
            history_prefix_k = (
                history_k[:-l1_count] if l1_count < num_history else history_k[:0]
            )
            history_prefix_v = (
                history_v[:-l1_count] if l1_count < num_history else history_v[:0]
            )

            decode_start = int(q_start[i])
            decode_q = query[decode_start]
            decode_k = key[decode_start]
            decode_v = value[decode_start]

            num_kv_groups = self.num_heads // self.num_kv_heads

            l2_indices = None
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
                    pool_l2_k = state.l2_k
                    pool_l2_v = state.l2_v
                    n_selected = min(l2_indices.shape[0], pool_l2_k.shape[0])
                    pool_l2_k[:n_selected] = history_prefix_k[l2_indices[:n_selected]]
                    pool_l2_v[:n_selected] = history_prefix_v[l2_indices[:n_selected]]

            parts_k = []
            parts_v = []
            if l2_indices is not None and l2_indices.shape[0] > 0:
                n_selected = min(l2_indices.shape[0], state.l2_k.shape[0])
                parts_k.append(history_prefix_k[l2_indices[:n_selected]])
                parts_v.append(history_prefix_v[l2_indices[:n_selected]])
            parts_k.append(l1_k)
            parts_v.append(l1_v)
            effective_k = torch.cat(parts_k, dim=0)
            effective_v = torch.cat(parts_v, dim=0)

            out_slice = dense_decode_attention(
                decode_q.unsqueeze(0),
                effective_k,
                effective_v,
                num_kv_groups,
                self.scale,
            )
            output[decode_start] = out_slice[0]

            new_l1_entries = torch.cat([l1_k, decode_k.unsqueeze(0)], dim=0)[
                -l1_budget:
            ]
            l1_fill = new_l1_entries.shape[0]
            state.l1_k[:l1_fill] = new_l1_entries
            state.l1_v[:l1_fill] = torch.cat([l1_v, decode_v.unsqueeze(0)], dim=0)[
                -l1_budget:
            ]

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
