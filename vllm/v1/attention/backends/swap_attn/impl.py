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

        if not swapatt_ctx.is_prefilling.any():
            return result

        runtime = swapatt_ctx.runtime
        layer_name = layer.layer_name
        req_ids = swapatt_ctx.req_ids
        num_scheduled = swapatt_ctx.num_scheduled_tokens
        num_computed = swapatt_ctx.num_computed_tokens
        prefill_lens = swapatt_ctx.prefill_lens
        q_start = swapatt_ctx.query_start_loc.cpu().numpy()
        l1 = runtime._config.l1_budget

        for i, req_id in enumerate(req_ids):
            if not swapatt_ctx.is_prefilling[i]:
                continue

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
            new_fill = min(fill + q_len, l1)

            if fill + q_len > l1:
                discard = fill + q_len - l1
                if fill > discard:
                    tail_q[:-discard] = tail_q[discard:fill].clone()
                fill = max(0, fill - discard)

            if q_len >= l1:
                tail_q[:] = req_q[-l1:]
            else:
                tail_q[fill : fill + q_len] = req_q

            runtime.set_tail_q_fill(req_id, layer_name, new_fill)

            if int(num_computed[i]) + int(num_scheduled[i]) >= int(prefill_lens[i]):
                from vllm.v1.attention.backends.swap_attn.runtime import (
                    SwapAttentionPhase,
                )

                runtime.set_phase(req_id, SwapAttentionPhase.READY)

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
