# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the SwapAttention Qwen3-0.6B model contract."""

import hashlib
import os
from pathlib import Path

import pytest
from safetensors import safe_open

from vllm.v1.attention.backends.swap_attn.model_contract import (
    EXPECTED_CONFIG_SHA256,
    EXPECTED_MODEL_PATH,
    EXPECTED_PROJECTION_SHAPES,
    EXPECTED_RESOLVED_CONFIG,
    _validate_projection_shapes,
    _validate_raw_config,
    expected_projection_keys,
    validate_qwen3_06b_contract,
)


def _expected_projection_shapes() -> dict[str, tuple[int, ...]]:
    return {
        f"model.layers.{layer_idx}.self_attn.{proj}.weight": shape
        for layer_idx in range(28)
        for proj, shape in EXPECTED_PROJECTION_SHAPES.items()
    }


def test_expected_config_sha256_is_pinned():
    assert EXPECTED_CONFIG_SHA256 == (
        "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"
    )


def test_expected_model_path_is_repo_local():
    root = Path(__file__).resolve().parents[5]
    assert (root / "Model" / "Qwen3-0.6B").resolve() == EXPECTED_MODEL_PATH


def test_expected_projection_keys_count():
    keys = expected_projection_keys()
    assert len(keys) == 28 * 4
    assert "model.layers.0.self_attn.q_proj.weight" in keys
    assert "model.layers.27.self_attn.o_proj.weight" in keys


class TestValidateRawConfig:
    def test_passes_expected_values(self):
        raw = {
            "architectures": ["Qwen3ForCausalLM"],
            "num_hidden_layers": 28,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rope_theta": 1_000_000.0,
            "rope_scaling": None,
            "attention_bias": False,
            "sliding_window": None,
        }
        resolved = _validate_raw_config(raw)
        assert resolved["architectures"] == ("Qwen3ForCausalLM",)
        for key, expected in EXPECTED_RESOLVED_CONFIG.items():
            assert resolved[key] == expected

    def test_rejects_hidden_size_mismatch(self):
        raw = dict(EXPECTED_RESOLVED_CONFIG)
        raw["architectures"] = ["Qwen3ForCausalLM"]
        raw["hidden_size"] = 512
        with pytest.raises(ValueError, match="hidden_size"):
            _validate_raw_config(raw)

    def test_rejects_architecture_mismatch(self):
        raw = dict(EXPECTED_RESOLVED_CONFIG)
        raw["architectures"] = ["LlamaForCausalLM"]
        with pytest.raises(ValueError, match="architectures"):
            _validate_raw_config(raw)


class TestValidateProjectionShapes:
    def test_passes_all_28_layers(self):
        _validate_projection_shapes(_expected_projection_shapes())

    def test_reports_key_and_both_shapes_for_mismatch(self):
        shapes = _expected_projection_shapes()
        shapes["model.layers.17.self_attn.k_proj.weight"] = (1024, 1023)
        with pytest.raises(ValueError) as exc_info:
            _validate_projection_shapes(shapes)
        message = str(exc_info.value)
        assert "model.layers.17.self_attn.k_proj.weight" in message
        assert "1024" in message
        assert "1023" in message

    def test_reports_missing_key(self):
        shapes = _expected_projection_shapes()
        del shapes["model.layers.5.self_attn.v_proj.weight"]
        with pytest.raises(ValueError) as exc_info:
            _validate_projection_shapes(shapes)
        assert "model.layers.5.self_attn.v_proj.weight" in str(exc_info.value)


class TestValidator:
    def test_rejects_wrong_path(self):
        with pytest.raises(ValueError, match="repository-local"):
            validate_qwen3_06b_contract("/tmp/definitely/not/the/model")

    def test_local_checkpoint_contract(self):
        model_path = Path(__file__).resolve().parents[5] / "Model" / "Qwen3-0.6B"
        weights_path = model_path / "model.safetensors"
        config_path = model_path / "config.json"
        if (not weights_path.is_file() or not config_path.is_file()) and os.environ.get(
            "SWAPATT_REQUIRED_TARGET"
        ) != "1":
            pytest.skip("SwapAttention model unavailable")

        assert config_path.is_file(), "config.json missing"
        assert weights_path.is_file(), "model.safetensors missing"

        actual_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
        assert actual_hash == EXPECTED_CONFIG_SHA256

        with safe_open(str(weights_path), framework="pt", device="cpu") as weights:
            shapes = {
                key: tuple(weights.get_slice(key).get_shape())
                for key in expected_projection_keys()
            }
        assert len(shapes) == 112
        for key, shape in shapes.items():
            proj = key.split(".self_attn.")[1].split(".")[0]
            assert shape == EXPECTED_PROJECTION_SHAPES[proj], key

        contract = validate_qwen3_06b_contract(model_path)
        assert contract.model_path == str(EXPECTED_MODEL_PATH)
        assert contract.config_sha256 == EXPECTED_CONFIG_SHA256
        assert len(contract.projection_shapes) == 112
