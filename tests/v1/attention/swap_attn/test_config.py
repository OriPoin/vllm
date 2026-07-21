# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention configuration."""

import pytest

from vllm.v1.attention.backends.swap_attn.config import (
    VALID_POLICIES,
    CachePolicy,
    SwapAttentionConfig,
)


class TestCachePolicy:
    def test_all_five_policies_are_valid(self):
        assert VALID_POLICIES == {"passthrough", "l1_only", "l1_l2", "l1_l2_sink", "full"}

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


class TestSwapAttentionConfigIsActiveLayer:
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
        from vllm.config.attention import AttentionConfig
        from vllm.config.vllm import VllmConfig

        vllm_config = VllmConfig(
            attention_config=AttentionConfig(swap_policy="bogus")
        )
        with pytest.raises(ValueError, match="unsupported cache policy"):
            SwapAttentionConfig.from_vllm_config(vllm_config)
