# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention backend registration and metadata builder."""

from typing import TYPE_CHECKING, ClassVar

from vllm.v1.attention.backend import (
    AttentionCGSupport,
)
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionMetadataBuilder,
)

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backends.swap_attn.impl import SwapAttentionImpl
    from vllm.v1.kv_cache_interface import KVCacheSpec


class SwapAttentionMetadataBuilder(TritonAttentionMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE)


class SwapAttentionBackend(TritonAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "SWAP_ATT"

    @staticmethod
    def get_impl_cls() -> type["SwapAttentionImpl"]:
        from vllm.v1.attention.backends.swap_attn.impl import SwapAttentionImpl

        return SwapAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["SwapAttentionMetadataBuilder"]:
        return SwapAttentionMetadataBuilder

    @classmethod
    def get_kv_cache_spec_override(
        cls,
        layer: "Attention",
        vllm_config: "VllmConfig",
    ) -> "KVCacheSpec | None":
        from vllm.v1.attention.backends.swap_attn.config import (
            SwapAttentionConfig,
            parse_qwen_layer_index,
        )
        from vllm.v1.attention.backends.swap_attn.spec import SwapAttentionSpec
        from vllm.v1.kv_cache_interface import get_kv_quant_mode

        config = SwapAttentionConfig.from_vllm_config(vllm_config)
        if config.policy == "passthrough":
            return None

        layer_name = layer.layer_name
        layer_idx = parse_qwen_layer_index(layer_name)
        if layer_idx is None:
            return None

        num_hidden_layers = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )
        if not config.is_active_layer(layer_idx, num_hidden_layers):
            return None

        block_size = vllm_config.cache_config.block_size
        kv_quant_mode = get_kv_quant_mode(layer.kv_cache_dtype)

        return SwapAttentionSpec(
            block_size=block_size,
            num_kv_heads=layer.num_kv_heads,
            head_size=layer.head_size,
            head_size_v=layer.head_size_v,
            dtype=layer.kv_cache_torch_dtype,
            kv_quant_mode=kv_quant_mode,
            l1_budget=config.l1_budget,
            l2_budget=config.l2_budget,
        )
