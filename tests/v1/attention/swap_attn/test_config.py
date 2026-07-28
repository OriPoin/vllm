# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention configuration."""

from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.config import (
    VALID_L3_BACKENDS,
    VALID_POLICIES,
    CachePolicy,
    SwapAttentionConfig,
)


def _get_validate_gates():
    from vllm.config.vllm import _validate_swapatt_gates

    return _validate_swapatt_gates


def _make_passable_config(monkeypatch, **overrides):
    """Build a mock VllmConfig that passes all SwapAttention gates."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")

    import vllm.platforms

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        MagicMock(get_device_capability=lambda: (8, 0)),
    )

    model_config = MagicMock()
    hf_config = MagicMock()
    hf_config.architectures = ["Qwen3ForCausalLM"]
    model_config.hf_config = hf_config
    model_config.dtype = torch.float16
    model_config.enforce_eager = True

    parallel_config = MagicMock()
    parallel_config.tensor_parallel_size = 1
    parallel_config.pipeline_parallel_size = 1
    parallel_config.data_parallel_size = 1
    parallel_config.decode_context_parallel_size = 1
    parallel_config.prefill_context_parallel_size = 1

    cache_config = MagicMock()
    cache_config.enable_prefix_caching = False
    cache_config.cache_dtype = "auto"

    config = MagicMock()
    config.model_config = model_config
    config.parallel_config = parallel_config
    config.cache_config = cache_config
    config.speculative_config = None
    config.kv_transfer_config = None

    for key, value in overrides.items():
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)

    return config


class TestCachePolicy:
    def test_all_five_policies_are_valid(self):
        assert VALID_POLICIES == {
            "passthrough", "l1_only", "l1_l2", "l1_l2_sink", "full",
        }

    def test_policy_default_is_full(self):
        cfg = SwapAttentionConfig()
        assert cfg.policy == "full"

    def test_each_policy_in_type_hint(self):
        for policy in ["passthrough", "l1_only", "l1_l2", "l1_l2_sink", "full"]:
            cfg = SwapAttentionConfig(policy=policy)
            assert cfg.policy == policy


class TestSwapAttentionConfigValidate:
    def test_valid_default_config(self):
        cfg = SwapAttentionConfig()
        cfg.validate()

    def test_rejects_invalid_policy(self):
        cfg = SwapAttentionConfig(policy="invalid")
        with pytest.raises(ValueError, match="unsupported cache policy"):
            cfg.validate()

    def test_rejects_negative_l1_budget(self):
        cfg = SwapAttentionConfig(l1_budget=-1)
        with pytest.raises(ValueError, match="l1_budget must be > 0"):
            cfg.validate()

    def test_rejects_zero_l1_budget(self):
        cfg = SwapAttentionConfig(l1_budget=0)
        with pytest.raises(ValueError, match="l1_budget must be > 0"):
            cfg.validate()

    def test_rejects_negative_l2_budget_for_uses_l2(self):
        cfg = SwapAttentionConfig(policy="l1_l2", l2_budget=0)
        with pytest.raises(ValueError, match="l2_budget must be > 0"):
            cfg.validate()

    def test_l2_budget_not_validated_for_passthrough(self):
        cfg = SwapAttentionConfig(policy="passthrough", l2_budget=0)
        cfg.validate()

    def test_rejects_negative_l3_budget_for_full(self):
        cfg = SwapAttentionConfig(policy="full", l3_budget=0)
        with pytest.raises(ValueError, match="l3_budget must be > 0"):
            cfg.validate()

    def test_l3_budget_not_validated_for_l1_only(self):
        cfg = SwapAttentionConfig(policy="l1_only", l3_budget=0)
        cfg.validate()

    def test_rejects_negative_sink_tokens(self):
        cfg = SwapAttentionConfig(policy="l1_l2_sink", num_sink_tokens=-1)
        with pytest.raises(ValueError, match="num_sink_tokens must be >= 0"):
            cfg.validate()

    def test_rejects_sink_exceeds_l2_budget(self):
        cfg = SwapAttentionConfig(
            policy="full", l2_budget=32, num_sink_tokens=33
        )
        with pytest.raises(ValueError, match="cannot exceed l2_budget"):
            cfg.validate()

    def test_sink_check_skipped_for_passthrough(self):
        cfg = SwapAttentionConfig(
            policy="passthrough", l2_budget=4, num_sink_tokens=10
        )
        cfg.validate()

    def test_rejects_negative_start_layer(self):
        cfg = SwapAttentionConfig(start_layer=-2)
        with pytest.raises(ValueError, match="start_layer must be >= -1"):
            cfg.validate()

    @pytest.mark.parametrize("backend", ["cpu_sync", "cpu_async"])
    def test_cpu_backend_requires_full_policy(self, backend):
        cfg = SwapAttentionConfig(policy="l1_l2", l3_backend=backend)
        with pytest.raises(ValueError, match="requires policy=full"):
            cfg.validate()

    def test_invalid_l3_backend_rejected(self):
        cfg = SwapAttentionConfig(l3_backend="cpu_magic")
        with pytest.raises(ValueError, match="unsupported L3 backend"):
            cfg.validate()

    @pytest.mark.parametrize("threads", [0, 2])
    def test_cpu_backend_requires_one_cpu_thread(self, threads):
        cfg = SwapAttentionConfig(l3_backend="cpu_async", l3_cpu_threads=threads)
        with pytest.raises(ValueError, match="l3_cpu_threads must equal 1"):
            cfg.validate()

    def test_pending_capacity_covers_two_epochs(self):
        cfg = SwapAttentionConfig(
            l3_backend="cpu_async",
            l3_max_lag_steps=4,
            l3_pending_capacity=9,
        )
        with pytest.raises(
            ValueError, match="pending capacity must be at least 10"
        ):
            cfg.validate()


class TestVllmConfigGates:
    """Test each SwapAttention VllmConfig gate raises the correct error."""

    def test_gate_tensor_parallel(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.parallel_config.tensor_parallel_size = 2
        with pytest.raises(ValueError, match="tensor_parallel_size"):
            _get_validate_gates()(config)

    def test_gate_pipeline_parallel(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.parallel_config.pipeline_parallel_size = 2
        with pytest.raises(ValueError, match="pipeline_parallel_size"):
            _get_validate_gates()(config)

    def test_gate_data_parallel(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.parallel_config.data_parallel_size = 2
        with pytest.raises(ValueError, match="data_parallel_size"):
            _get_validate_gates()(config)

    def test_gate_decode_context_parallel(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.parallel_config.decode_context_parallel_size = 2
        with pytest.raises(ValueError, match="decode_context_parallel_size"):
            _get_validate_gates()(config)

    def test_gate_prefill_context_parallel(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.parallel_config.prefill_context_parallel_size = 2
        with pytest.raises(ValueError, match="prefill_context_parallel_size"):
            _get_validate_gates()(config)

    def test_gate_prefix_caching(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.cache_config.enable_prefix_caching = True
        with pytest.raises(ValueError, match="prefix caching"):
            _get_validate_gates()(config)

    def test_gate_speculative_decoding(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.speculative_config = MagicMock()
        with pytest.raises(ValueError, match="speculative decoding"):
            _get_validate_gates()(config)

    def test_gate_kv_connector(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.kv_transfer_config = MagicMock()
        with pytest.raises(ValueError, match="KV connector"):
            _get_validate_gates()(config)

    def test_gate_enforce_eager(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.model_config.enforce_eager = False
        with pytest.raises(ValueError, match="enforce.eager"):
            _get_validate_gates()(config)

    def test_gate_kv_cache_dtype(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.cache_config.cache_dtype = "fp8"
        with pytest.raises(ValueError, match="KV cache dtype"):
            _get_validate_gates()(config)

    def test_gate_architecture(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.model_config.hf_config.architectures = ["LlamaForCausalLM"]
        with pytest.raises(ValueError, match="Qwen3ForCausalLM"):
            _get_validate_gates()(config)

    def test_gate_dtype(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.model_config.dtype = torch.bfloat16
        with pytest.raises(ValueError, match="dtype=float16"):
            _get_validate_gates()(config)

    def test_gate_model_config_none_skips_model_gates(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.model_config = None
        _get_validate_gates()(config)

    def test_gate_v2_runner_disabled(self, monkeypatch):
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
        import vllm.platforms

        monkeypatch.setattr(
            vllm.platforms,
            "current_platform",
            MagicMock(get_device_capability=lambda: (8, 0)),
        )
        config = _build_config_attrs()
        with pytest.raises(ValueError, match="V2 model runner"):
            _get_validate_gates()(config)

    def test_gate_compute_capability(self, monkeypatch):
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
        import vllm.platforms

        monkeypatch.setattr(
            vllm.platforms,
            "current_platform",
            MagicMock(get_device_capability=lambda: (7, 0)),
        )
        config = _build_config_attrs()
        with pytest.raises(ValueError, match="compute capability"):
            _get_validate_gates()(config)


def _build_config_attrs():
    """Build config attrs without monkeypatch -- for tests that manage their own."""
    model_config = MagicMock()
    hf_config = MagicMock()
    hf_config.architectures = ["Qwen3ForCausalLM"]
    model_config.hf_config = hf_config
    model_config.dtype = torch.float16
    model_config.enforce_eager = True

    parallel_config = MagicMock()
    parallel_config.tensor_parallel_size = 1
    parallel_config.pipeline_parallel_size = 1
    parallel_config.data_parallel_size = 1
    parallel_config.decode_context_parallel_size = 1
    parallel_config.prefill_context_parallel_size = 1

    cache_config = MagicMock()
    cache_config.enable_prefix_caching = False
    cache_config.cache_dtype = "auto"

    config = MagicMock()
    config.model_config = model_config
    config.parallel_config = parallel_config
    config.cache_config = cache_config
    config.speculative_config = None
    config.kv_transfer_config = None
    return config


class TestSwapAttentionConfigIsActiveLayer:
    def test_start_layer_minus_one_boundary(self):
        cfg = SwapAttentionConfig(start_layer=-1)
        assert cfg.is_active_layer(0, 30)
        assert cfg.is_active_layer(29, 30)
        assert not cfg.is_active_layer(-1, 30)

    def test_default_layer_range(self):
        cfg = SwapAttentionConfig()
        assert cfg.is_active_layer(4, 30)
        assert not cfg.is_active_layer(0, 30)
        assert not cfg.is_active_layer(3, 30)
        assert not cfg.is_active_layer(30, 30)

    def test_explicit_end_layer(self):
        cfg = SwapAttentionConfig(start_layer=2, end_layer=10)
        assert cfg.is_active_layer(3, 30)
        assert cfg.is_active_layer(9, 30)
        assert not cfg.is_active_layer(2, 30)
        assert not cfg.is_active_layer(10, 30)

    def test_end_layer_minus_one_uses_num_hidden(self):
        cfg = SwapAttentionConfig(start_layer=3, end_layer=-1)
        assert cfg.is_active_layer(4, 28)
        assert not cfg.is_active_layer(28, 28)
        assert cfg.is_active_layer(27, 28)


class TestSwapAttentionConfigProperties:
    def test_passthrough_properties(self):
        cfg = SwapAttentionConfig(policy="passthrough")
        assert not cfg.uses_l2
        assert not cfg.uses_sink
        assert not cfg.uses_l3

    def test_l1_only_properties(self):
        cfg = SwapAttentionConfig(policy="l1_only")
        assert not cfg.uses_l2
        assert not cfg.uses_sink
        assert not cfg.uses_l3

    def test_l1_l2_properties(self):
        cfg = SwapAttentionConfig(policy="l1_l2")
        assert cfg.uses_l2
        assert not cfg.uses_sink
        assert not cfg.uses_l3

    def test_l1_l2_sink_properties(self):
        cfg = SwapAttentionConfig(policy="l1_l2_sink")
        assert cfg.uses_l2
        assert cfg.uses_sink
        assert not cfg.uses_l3

    def test_full_properties(self):
        cfg = SwapAttentionConfig(policy="full")
        assert cfg.uses_l2
        assert cfg.uses_sink
        assert cfg.uses_l3


class TestSwapAttentionConfigFromVllmConfig:
    def test_attention_config_defaults(self):
        from vllm.config.attention import AttentionConfig

        cfg = AttentionConfig()
        assert cfg.swap_policy == "full"
        assert cfg.swap_l1_budget == 128
        assert cfg.swap_l2_budget == 256
        assert cfg.swap_l3_budget == 512
        assert cfg.swap_num_sink_tokens == 4
        assert cfg.swap_start_layer == 3
        assert cfg.swap_end_layer == -1

    def test_l3_backend_defaults_are_stable(self):
        from vllm.config.attention import AttentionConfig

        attn = AttentionConfig()
        assert attn.swap_l3_backend == "gpu_sync"
        assert attn.swap_l3_cpu_threads == 1
        assert attn.swap_l3_pending_capacity == 0
        assert attn.swap_l3_max_lag_steps == 4
        assert VALID_L3_BACKENDS == {"gpu_sync", "cpu_sync", "cpu_async"}

    def test_cpu_async_fields_propagate_from_vllm_config(self):
        vllm_config = MagicMock()
        attn = vllm_config.attention_config
        attn.swap_policy = "full"
        attn.swap_l1_budget = 32
        attn.swap_l2_budget = 64
        attn.swap_l3_budget = 128
        attn.swap_num_sink_tokens = 4
        attn.swap_start_layer = 3
        attn.swap_end_layer = -1
        attn.swap_l3_backend = "cpu_async"
        attn.swap_l3_cpu_threads = 1
        attn.swap_l3_pending_capacity = 0
        attn.swap_l3_max_lag_steps = 4

        config = SwapAttentionConfig.from_vllm_config(vllm_config)
        assert config.l3_backend == "cpu_async"
        assert config.resolved_pending_capacity == 10

    def test_from_vllm_config_roundtrip(self):
        from vllm.config.attention import AttentionConfig
        from vllm.config.vllm import VllmConfig

        vllm_config = VllmConfig(
            attention_config=AttentionConfig(
                swap_policy="l1_l2_sink",
                swap_l1_budget=64,
                swap_l2_budget=128,
                swap_l3_budget=256,
                swap_num_sink_tokens=8,
                swap_start_layer=2,
                swap_end_layer=10,
            )
        )
        cfg = SwapAttentionConfig.from_vllm_config(vllm_config)
        assert cfg.policy == "l1_l2_sink"
        assert cfg.l1_budget == 64
        assert cfg.l2_budget == 128
        assert cfg.l3_budget == 256
        assert cfg.num_sink_tokens == 8
        assert cfg.start_layer == 2
        assert cfg.end_layer == 10

    def test_from_vllm_config_invalid_policy_raises(self):
        from pydantic import ValidationError

        from vllm.config.attention import AttentionConfig

        with pytest.raises(ValidationError, match="unsupported cache policy"):
            AttentionConfig(swap_policy="bogus")
