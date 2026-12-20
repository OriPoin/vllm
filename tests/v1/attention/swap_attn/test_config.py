# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention configuration."""

from unittest.mock import MagicMock

import pytest
import torch

from vllm.config import SpeculativeConfig
from vllm.v1.attention.backends.swap_attn.config import (
    VALID_L3_BACKENDS,
    VALID_POLICIES,
    SwapAttentionConfig,
)


def _get_validate_gates():
    from vllm.config.vllm import _validate_swapatt_gates

    return _validate_swapatt_gates


def _make_passable_config(monkeypatch, **overrides):
    """Build a mock VllmConfig that passes all SwapAttention gates."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_FLOAT32_MATMUL_PRECISION", "highest")

    import vllm.platforms

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        MagicMock(get_device_capability=lambda: (8, 0)),
    )

    model_config = MagicMock()
    hf_config = MagicMock()
    hf_config.architectures = ["Qwen3ForCausalLM"]
    hf_config.num_hidden_layers = 28
    hf_config.hidden_size = 1024
    hf_config.num_attention_heads = 16
    hf_config.num_key_value_heads = 8
    hf_config.head_dim = 128
    hf_config.rope_theta = 1_000_000.0
    hf_config.rope_scaling = None
    hf_config.attention_bias = False
    hf_config.sliding_window = None
    model_config.hf_config = hf_config
    model_config.dtype = torch.float16
    model_config.enforce_eager = True
    model_config.is_multimodal_model = False
    model_config.model = "Model/Qwen3-0.6B"

    parallel_config = MagicMock()
    parallel_config.tensor_parallel_size = 1
    parallel_config.pipeline_parallel_size = 1
    parallel_config.data_parallel_size = 1
    parallel_config.decode_context_parallel_size = 1
    parallel_config.prefill_context_parallel_size = 1

    cache_config = MagicMock()
    cache_config.enable_prefix_caching = False
    cache_config.cache_dtype = "auto"

    scheduler_config = MagicMock()
    scheduler_config.async_scheduling = False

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
    config.scheduler_config = scheduler_config
    config.attention_config = attention_config
    config.speculative_config = None
    config.kv_transfer_config = None
    config.lora_config = None
    config.max_concurrent_batches = 1

    import vllm.config.vllm as vllm_config_module

    contract = MagicMock()
    contract_validator = MagicMock(return_value=contract)
    monkeypatch.setattr(
        vllm_config_module,
        "validate_qwen3_06b_contract",
        contract_validator,
    )

    for key, value in overrides.items():
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)

    return config


class TestCachePolicy:
    def test_all_five_policies_are_valid(self):
        assert {
            "passthrough",
            "l1_only",
            "l1_l2",
            "l1_l2_sink",
            "full",
        } == VALID_POLICIES

    def test_policy_default_is_full(self):
        cfg = SwapAttentionConfig()
        assert cfg.policy == "full"

    def test_each_policy_in_type_hint(self):
        for policy in ["passthrough", "l1_only", "l1_l2", "l1_l2_sink", "full"]:
            cfg = SwapAttentionConfig(policy=policy)
            assert cfg.policy == policy


def test_l3_backend_defaults_are_final():
    from vllm.config.attention import AttentionConfig

    attn = AttentionConfig()
    assert attn.swap_l3_backend == "gpu_sync"
    assert attn.swap_l3_cpu_threads == 0
    assert not hasattr(attn, "swap_l3_pending_capacity")
    assert not hasattr(attn, "swap_l3_max_lag_steps")
    assert {
        "gpu_sync",
        "cpu_sync",
        "gpu_async",
        "cpu_async",
    } == VALID_L3_BACKENDS


@pytest.mark.parametrize("backend", ["cpu_sync", "cpu_async"])
def test_cpu_backend_requires_l3(backend):
    config = SwapAttentionConfig(policy="l1_l2", l3_backend=backend)
    with pytest.raises(ValueError, match="requires policy=full"):
        config.validate()


@pytest.mark.parametrize("threads", [-2, -1])
def test_cpu_thread_count_rejects_negative_values(threads):
    config = SwapAttentionConfig(
        policy="full", l3_backend="cpu_sync", l3_cpu_threads=threads
    )
    with pytest.raises(ValueError, match="l3_cpu_threads must be >= 0"):
        config.validate()


def test_sink_count_cannot_exceed_l2_budget():
    config = SwapAttentionConfig(policy="full", l2_budget=4, num_sink_tokens=5)
    with pytest.raises(ValueError, match="cannot exceed l2_budget"):
        config.validate()


def test_cpu_async_eligible_under_policy_full_with_swapatt_self():
    config = SwapAttentionConfig(policy="full", l3_backend="cpu_async")
    config.validate(speculative_config=_spec_config())
    assert config.uses_cpu_l3
    # gpu_async is eligible under policy=full as of Subproject C Task 1.
    SwapAttentionConfig(policy="full", l3_backend="gpu_async").validate()


def _spec_config(**kwargs) -> SpeculativeConfig:
    defaults = dict(
        method="swapatt_self",
        num_speculative_tokens=4,
        draft_sample_method="greedy",
    )
    defaults.update(kwargs)
    return SpeculativeConfig(**defaults)


def test_cpu_async_accepted_with_swapatt_self():
    config = SwapAttentionConfig(policy="full", l3_backend="cpu_async")
    config.validate(speculative_config=_spec_config())
    assert config.uses_cpu_l3


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_cpu_async_k_ge_one(k):
    config = SwapAttentionConfig(policy="full", l3_backend="cpu_async")
    config.validate(speculative_config=_spec_config(num_speculative_tokens=k))


def test_cpu_async_rejects_non_swapatt_self():
    config = SwapAttentionConfig(policy="full", l3_backend="cpu_async")
    with pytest.raises(ValueError, match="swapatt_self"):
        config.validate(speculative_config=_spec_config(method="ngram"))


def test_cpu_async_rejects_policy_without_l3():
    config = SwapAttentionConfig(policy="l1_l2", l3_backend="cpu_async")
    with pytest.raises(ValueError, match="policy=full"):
        config.validate(speculative_config=_spec_config())


def test_cpu_async_rejects_non_greedy():
    config = SwapAttentionConfig(policy="full", l3_backend="cpu_async")
    with pytest.raises(ValueError, match="greedy"):
        config.validate(
            speculative_config=_spec_config(draft_sample_method="probabilistic")
        )


def test_removed_cadence_fields_are_rejected():
    from pydantic import ValidationError

    from vllm.config.attention import AttentionConfig

    with pytest.raises(ValidationError, match="swap_l3_max_lag_steps"):
        AttentionConfig(swap_l3_max_lag_steps=4)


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
        cfg = SwapAttentionConfig(policy="full", l2_budget=32, num_sink_tokens=33)
        with pytest.raises(ValueError, match="cannot exceed l2_budget"):
            cfg.validate()

    def test_sink_check_skipped_for_passthrough(self):
        cfg = SwapAttentionConfig(policy="passthrough", l2_budget=4, num_sink_tokens=10)
        cfg.validate()

    def test_rejects_negative_start_layer(self):
        cfg = SwapAttentionConfig(start_layer=-2)
        with pytest.raises(ValueError, match="start_layer must be >= -1"):
            cfg.validate()

    def test_invalid_l3_backend_rejected(self):
        cfg = SwapAttentionConfig(l3_backend="cpu_magic")
        with pytest.raises(ValueError, match="unsupported L3 backend"):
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
        config.speculative_config = MagicMock(use_swapatt_self=lambda: False)
        with pytest.raises(ValueError, match="speculative decoding"):
            _get_validate_gates()(config)

    def test_gate_allows_swapatt_self_speculative(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.speculative_config = MagicMock(use_swapatt_self=lambda: True)
        _get_validate_gates()(config)

    def test_gate_kv_connector(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.kv_transfer_config = MagicMock()
        with pytest.raises(ValueError, match="KV connector"):
            _get_validate_gates()(config)

    def test_gate_forces_piecewise_cudagraphs(self, monkeypatch):
        from vllm.config.compilation import CUDAGraphMode

        config = _make_passable_config(monkeypatch)
        config.model_config.enforce_eager = False
        config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        _get_validate_gates()(config)
        assert config.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE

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

    @pytest.mark.parametrize(
        "field,value",
        [
            ("num_hidden_layers", 27),
            ("hidden_size", 512),
            ("num_attention_heads", 8),
            ("num_key_value_heads", 4),
            ("head_dim", 64),
        ],
    )
    def test_gate_exact_model_dimensions(self, monkeypatch, field, value):
        config = _make_passable_config(monkeypatch)
        setattr(config.model_config.hf_config, field, value)
        with pytest.raises(ValueError, match=f"Qwen3-0.6B {field}="):
            _get_validate_gates()(config)

    def test_gate_rope_scaling(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.model_config.hf_config.rope_scaling = {"type": "linear"}
        with pytest.raises(ValueError, match="rope_scaling"):
            _get_validate_gates()(config)

    def test_gate_rope_scaling_admits_yarn(self, monkeypatch):
        """YaRN is admitted here so a position-extension preset can be served.

        The precise checks (native-window anchor, factor, and "nothing but the
        extension changed") live in the model contract, which also refuses a
        YaRN scaling on the pinned checkpoint itself.
        """
        config = _make_passable_config(monkeypatch)
        config.model_config.hf_config.rope_scaling = {
            "rope_type": "yarn",
            "factor": 3.2,
            "original_max_position_embeddings": 40960,
        }
        _get_validate_gates()(config)

    def test_gate_rope_theta(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.model_config.hf_config.rope_theta = 500_000.0
        with pytest.raises(ValueError, match="rope_theta"):
            _get_validate_gates()(config)

    def test_gate_attention_bias(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.model_config.hf_config.attention_bias = True
        with pytest.raises(ValueError, match="attention_bias"):
            _get_validate_gates()(config)

    def test_gate_sliding_window(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.model_config.hf_config.sliding_window = 4096
        with pytest.raises(ValueError, match="sliding-window"):
            _get_validate_gates()(config)

    def test_gate_multimodal_model(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.model_config.is_multimodal_model = True
        with pytest.raises(ValueError, match="multimodal"):
            _get_validate_gates()(config)

    def test_gate_lora_config(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.lora_config = MagicMock()
        with pytest.raises(ValueError, match="LoRA"):
            _get_validate_gates()(config)

    def test_gate_async_scheduling(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.scheduler_config.async_scheduling = True
        with pytest.raises(ValueError, match="async_scheduling"):
            _get_validate_gates()(config)

    def test_gate_max_concurrent_batches(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        config.max_concurrent_batches = 2
        with pytest.raises(ValueError, match="max_concurrent_batches"):
            _get_validate_gates()(config)

    def test_gate_float32_matmul_precision(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        monkeypatch.setenv("VLLM_FLOAT32_MATMUL_PRECISION", "high")
        with pytest.raises(ValueError, match="VLLM_FLOAT32_MATMUL_PRECISION"):
            _get_validate_gates()(config)

    def test_gate_contract_validator_invoked(self, monkeypatch):
        config = _make_passable_config(monkeypatch)
        _get_validate_gates()(config)

        import vllm.config.vllm as vllm_config_module

        vllm_config_module.validate_qwen3_06b_contract.assert_called_once_with(
            "Model/Qwen3-0.6B"
        )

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

    def test_cpu_sync_fields_propagate_from_vllm_config(self):
        vllm_config = MagicMock()
        attn = vllm_config.attention_config
        attn.swap_policy = "full"
        attn.swap_l1_budget = 32
        attn.swap_l2_budget = 64
        attn.swap_l3_budget = 128
        attn.swap_num_sink_tokens = 4
        attn.swap_start_layer = 3
        attn.swap_end_layer = -1
        attn.swap_l3_backend = "cpu_sync"
        attn.swap_l3_cpu_threads = 2

        config = SwapAttentionConfig.from_vllm_config(vllm_config)
        assert config.l3_backend == "cpu_sync"
        assert config.l3_cpu_threads == 2
        assert config.uses_cpu_l3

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
