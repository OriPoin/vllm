# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention backend registration and passthrough skeleton."""

import re
from unittest.mock import MagicMock

import torch

from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.swap_attn.backend import (
    SwapAttentionBackend,
    SwapAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.swap_attn.impl import SwapAttentionImpl
from vllm.v1.attention.backends.swap_attn.spec import SwapAttentionSpec


def _make_vllm_config(**overrides):
    model_config = MagicMock()
    model_config.get_num_layers.return_value = 30
    model_config.get_num_kv_heads.return_value = 2
    model_config.get_head_size.return_value = 64
    model_config.hf_config = MagicMock()
    model_config.hf_config.architectures = ["Qwen3ForCausalLM"]
    model_config.dtype = torch.float16
    model_config.enforce_eager = True

    parallel_config = MagicMock()
    parallel_config.tensor_parallel_size = 1
    parallel_config.pipeline_parallel_size = 1
    parallel_config.data_parallel_size = 1
    parallel_config.decode_context_parallel_size = 1
    parallel_config.prefill_context_parallel_size = 1

    cache_config = MagicMock()
    cache_config.block_size = 16
    cache_config.cache_dtype = "auto"
    cache_config.enable_prefix_caching = False

    attention_config = MagicMock()
    attention_config.swap_policy = "full"
    attention_config.swap_l1_budget = 128
    attention_config.swap_l2_budget = 256
    attention_config.swap_l3_budget = 512
    attention_config.swap_num_sink_tokens = 4
    attention_config.swap_start_layer = 3
    attention_config.swap_end_layer = -1
    attention_config.swap_l3_backend = "gpu_sync"
    attention_config.swap_l3_cpu_threads = 0

    config = MagicMock()
    config.model_config = model_config
    config.parallel_config = parallel_config
    config.cache_config = cache_config
    config.attention_config = attention_config
    config.speculative_config = None
    config.kv_transfer_config = None

    for key, value in overrides.items():
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)

    return config


def _make_attention_layer(layer_name="model.layers.5.self_attn.attn"):
    layer = MagicMock()
    layer.layer_name = layer_name
    layer.num_kv_heads = 2
    layer.head_size = 64
    layer.head_size_v = 64
    layer.kv_cache_torch_dtype = torch.float16
    layer.kv_cache_dtype = "auto"
    layer.attn_type = "decoder"
    return layer


class TestSwapAttentionBackend:
    def test_backend_name_is_swap_att(self):
        assert SwapAttentionBackend.get_name() == "SWAP_ATT"

    def test_backend_enum_entry_matches(self):
        assert AttentionBackendEnum.SWAP_ATT.value == (
            "vllm.v1.attention.backends.swap_attn.backend.SwapAttentionBackend"
        )

    def test_get_impl_cls_returns_swap_attention_impl(self):
        cls = SwapAttentionBackend.get_impl_cls()
        assert cls is SwapAttentionImpl

    def test_get_builder_cls_returns_swap_attention_metadata_builder(self):
        cls = SwapAttentionBackend.get_builder_cls()
        assert cls is SwapAttentionMetadataBuilder

    def test_extends_triton_attention_backend(self):
        from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

        assert issubclass(SwapAttentionBackend, TritonAttentionBackend)

    def test_inherits_triton_kv_cache_shape(self):
        shape = SwapAttentionBackend.get_kv_cache_shape(
            num_blocks=128, block_size=16, num_kv_heads=2, head_size=64
        )
        assert shape == (128, 2, 16, 2, 64)

    def test_inherits_triton_kv_cache_stride_order(self, default_vllm_config):
        order = SwapAttentionBackend.get_kv_cache_stride_order()
        from vllm.v1.attention.backends.triton_attn import (
            TritonAttentionBackend,
        )

        expected = TritonAttentionBackend.get_kv_cache_stride_order()
        assert order == expected


class TestSpecOverride:
    def test_inactive_layer_returns_none(self):
        config = _make_vllm_config()
        layer = _make_attention_layer(layer_name="model.layers.1.self_attn.attn")
        result = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)
        assert result is None

    def test_active_layer_returns_swap_attention_spec(self):
        config = _make_vllm_config()
        layer = _make_attention_layer(layer_name="model.layers.5.self_attn.attn")
        result = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)
        assert result is not None
        assert isinstance(result, SwapAttentionSpec)
        assert result.l1_budget == 128
        assert result.block_size == 16
        assert result.num_kv_heads == 2
        assert result.head_size == 64

    def test_passthrough_policy_returns_none_for_active_layer(self):
        config = _make_vllm_config()
        config.attention_config.swap_policy = "passthrough"
        layer = _make_attention_layer(layer_name="model.layers.5.self_attn.attn")
        result = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)
        assert result is None

    def test_passthrough_policy_returns_none_for_inactive_layer(self):
        config = _make_vllm_config()
        config.attention_config.swap_policy = "passthrough"
        layer = _make_attention_layer(layer_name="model.layers.1.self_attn.attn")
        result = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)
        assert result is None

    def test_non_decoder_layer_name_returns_none(self):
        config = _make_vllm_config()
        layer = _make_attention_layer(layer_name="model.embed_tokens")
        result = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)
        assert result is None

    def test_boundary_layer_at_start_layer_returns_none(self):
        config = _make_vllm_config()
        layer = _make_attention_layer(layer_name="model.layers.3.self_attn.attn")
        result = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)
        assert result is None

    def test_layer_just_after_start_is_active(self):
        config = _make_vllm_config()
        layer = _make_attention_layer(layer_name="model.layers.4.self_attn.attn")
        result = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)
        assert result is not None

    def test_different_l1_budget_reflected_in_spec(self):
        config = _make_vllm_config()
        config.attention_config.swap_l1_budget = 64
        layer = _make_attention_layer(layer_name="model.layers.5.self_attn.attn")
        result = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)
        assert result.l1_budget == 64

    def test_l2_budget_reflected_in_spec(self):
        config = _make_vllm_config()
        config.attention_config.swap_l2_budget = 384
        layer = _make_attention_layer(layer_name="model.layers.5.self_attn.attn")
        result = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)
        assert result.l2_budget == 384

    def test_reservation_follows_compression_not_max_model_len(self):
        """The per-request reservation must reflect the compressed footprint.

        Regression guard: reserving the dense ``max_model_len`` makes the
        admission gate ignore the compression, so the same GPU memory admits
        no extra requests.
        """
        from vllm.utils.math_utils import cdiv

        config = _make_vllm_config()
        config.model_config.max_model_len = 131072
        config.scheduler_config.max_num_batched_tokens = 2048
        config.attention_config.swap_l1_budget = 128
        config.attention_config.swap_l2_budget = 32
        layer = _make_attention_layer(layer_name="model.layers.5.self_attn.attn")
        spec = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)

        bound = 128 + 32 + 2048
        assert spec.max_memory_usage_bytes(config) == (
            cdiv(bound, spec.block_size) * spec.page_size_bytes
        )

    def test_reservation_saturates_at_max_model_len(self):
        """A budget larger than the context cannot reserve more than dense."""
        from vllm.utils.math_utils import cdiv

        config = _make_vllm_config()
        config.model_config.max_model_len = 1024
        config.scheduler_config.max_num_batched_tokens = 8192
        config.attention_config.swap_l1_budget = 4096
        config.attention_config.swap_l2_budget = 4096
        layer = _make_attention_layer(layer_name="model.layers.5.self_attn.attn")
        spec = SwapAttentionBackend.get_kv_cache_spec_override(layer, config)

        assert spec.max_memory_usage_bytes(config) == (
            cdiv(1024, spec.block_size) * spec.page_size_bytes
        )


class TestMetadataBuilder:
    def test_cudagraph_support_is_never(self):
        assert SwapAttentionMetadataBuilder._cudagraph_support == (
            AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        )

    def test_extends_triton_metadata_builder(self):
        from vllm.v1.attention.backends.triton_attn import (
            TritonAttentionMetadataBuilder,
        )

        assert issubclass(SwapAttentionMetadataBuilder, TritonAttentionMetadataBuilder)


class TestSwapAttentionImpl:
    def test_extends_triton_attention_impl(self):
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        assert issubclass(SwapAttentionImpl, TritonAttentionImpl)

    def test_forward_delegates_to_super(self, monkeypatch):
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        called_with = {}

        def mock_forward(
            self_,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=None,
            output_block_scale=None,
        ):
            called_with["called"] = True
            return output

        monkeypatch.setattr(TritonAttentionImpl, "forward", mock_forward)

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        layer = MagicMock()
        output = MagicMock()

        result = impl.forward(
            layer=layer,
            query=MagicMock(),
            key=MagicMock(),
            value=MagicMock(),
            kv_cache=MagicMock(),
            attn_metadata=MagicMock(),
            output=output,
        )
        assert called_with["called"]
        assert result is output

    def test_do_kv_cache_update_delegates_to_super(self, monkeypatch):
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        called_with = {}

        def mock_do_kv_cache_update(
            self_,
            layer,
            key,
            value,
            kv_cache,
            slot_mapping,
        ):
            called_with["called"] = True

        monkeypatch.setattr(
            TritonAttentionImpl, "do_kv_cache_update", mock_do_kv_cache_update
        )

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)

        impl.do_kv_cache_update(
            layer=MagicMock(),
            key=MagicMock(),
            value=MagicMock(),
            kv_cache=MagicMock(),
            slot_mapping=MagicMock(),
        )
        assert called_with["called"]


class TestLayerIndexExtraction:
    def test_extracts_layer_index_from_standard_name(self):
        m = re.search(r"layers\.(\d+)", "model.layers.5.self_attn.attn")
        assert m is not None
        assert int(m.group(1)) == 5

    def test_extracts_layer_index_with_prefix(self):
        m = re.search(r"layers\.(\d+)", "language_model.model.layers.23.self_attn.attn")
        assert m is not None
        assert int(m.group(1)) == 23

    def test_extracts_double_digit_layer_index(self):
        m = re.search(r"layers\.(\d+)", "model.layers.42.self_attn.attn")
        assert m is not None
        assert int(m.group(1)) == 42

    def test_no_match_on_non_decoder_name(self):
        m = re.search(r"layers\.(\d+)", "model.embed_tokens")
        assert m is None

    def test_no_match_on_embed_name(self):
        m = re.search(r"layers\.(\d+)", "model.lm_head")
        assert m is None


class TestParseQwenLayerIndex:
    def test_parse_qwen_layer_index(self):
        from vllm.v1.attention.backends.swap_attn.config import (
            parse_qwen_layer_index,
        )

        assert parse_qwen_layer_index("model.layers.4.self_attn.attn") == 4
        assert parse_qwen_layer_index("model.layers.27.self_attn.attn") == 27
        assert parse_qwen_layer_index("model.embed_tokens") is None

    def test_parse_with_prefix(self):
        from vllm.v1.attention.backends.swap_attn.config import (
            parse_qwen_layer_index,
        )

        assert (
            parse_qwen_layer_index("language_model.model.layers.23.self_attn.attn")
            == 23
        )

    def test_parse_double_digit(self):
        from vllm.v1.attention.backends.swap_attn.config import (
            parse_qwen_layer_index,
        )

        assert parse_qwen_layer_index("model.layers.42.self_attn.attn") == 42

    def test_parse_non_decoder_name(self):
        from vllm.v1.attention.backends.swap_attn.config import (
            parse_qwen_layer_index,
        )

        assert parse_qwen_layer_index("model.lm_head") is None


class TestSelectActiveLayerNames:
    def test_default_active_layers_are_ordered_and_counted(self):
        from vllm.v1.attention.backends.swap_attn.config import (
            SwapAttentionConfig,
            select_active_layer_names,
        )

        names = [f"model.layers.{idx}.self_attn.attn" for idx in reversed(range(28))]
        selected = select_active_layer_names(names, SwapAttentionConfig(), 28)
        assert selected == [
            f"model.layers.{idx}.self_attn.attn" for idx in range(4, 28)
        ]

    def test_duplicate_active_layer_index_fails(self):
        import pytest

        from vllm.v1.attention.backends.swap_attn.config import (
            SwapAttentionConfig,
            select_active_layer_names,
        )

        names = [
            "model.layers.4.self_attn.attn",
            "decoder.layers.4.self_attn.attn",
        ]
        with pytest.raises(ValueError, match="duplicate Qwen layer index 4"):
            select_active_layer_names(names, SwapAttentionConfig(), 28)

    def test_inactive_layers_filtered(self):
        from vllm.v1.attention.backends.swap_attn.config import (
            SwapAttentionConfig,
            select_active_layer_names,
        )

        names = [
            "model.layers.1.self_attn.attn",
            "model.layers.5.self_attn.attn",
            "model.embed_tokens",
            "model.layers.10.self_attn.attn",
        ]
        selected = select_active_layer_names(names, SwapAttentionConfig(), 28)
        assert selected == [
            "model.layers.5.self_attn.attn",
            "model.layers.10.self_attn.attn",
        ]

    def test_zero_active_layers(self):
        from vllm.v1.attention.backends.swap_attn.config import (
            SwapAttentionConfig,
            select_active_layer_names,
        )

        config = SwapAttentionConfig(start_layer=100, end_layer=-1)
        names = [f"model.layers.{idx}.self_attn.attn" for idx in range(28)]
        selected = select_active_layer_names(names, config, 28)
        assert selected == []


class TestSpecOverrideOrdering:
    def test_override_called_before_sliding_window_checks(self):
        import vllm.model_executor.layers.attention.attention as attn_mod

        source_path = attn_mod.__file__
        with open(source_path) as f:
            source = f.read()

        override_idx = source.find("spec_override")
        assert override_idx != -1, "spec_override not found in attention.py"

        sliding_window_idx = source.find(
            "if self.sliding_window is not None:", override_idx
        )
        assert sliding_window_idx != -1, (
            "sliding_window check not found after spec_override"
        )

        assert override_idx < sliding_window_idx, (
            "spec_override must appear before sliding_window check for proper ordering"
        )
