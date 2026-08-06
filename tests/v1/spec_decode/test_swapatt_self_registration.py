# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""swapatt_self registration and eligibility tests (Subproject C, Task 1)."""

import pytest

from vllm.config import SpeculativeConfig
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig


def _spec_config(**kwargs) -> SpeculativeConfig:
    defaults = dict(
        method="swapatt_self",
        num_speculative_tokens=4,
        draft_sample_method="greedy",
    )
    defaults.update(kwargs)
    return SpeculativeConfig(**defaults)


def test_method_literal_and_helper():
    config = _spec_config()
    assert config.use_swapatt_self()
    assert not config.use_eagle()
    assert not config.uses_draft_model()
    assert config.model is None
    assert config.draft_model_config is None
    assert config.draft_parallel_config is None


def test_repr_and_hash_include_method_and_k():
    config = _spec_config(num_speculative_tokens=8)
    assert "swapatt_self" in repr(config)
    assert (
        config.compute_hash() != _spec_config(num_speculative_tokens=4).compute_hash()
    )


def test_requires_greedy_draft_sampling():
    with pytest.raises(ValueError, match="greedy"):
        _spec_config(draft_sample_method="probabilistic")


def test_rejects_explicit_draft_model():
    with pytest.raises(ValueError, match="model"):
        _spec_config(model="SomeDraftModel")


def test_gpu_async_eligibility_ok():
    SwapAttentionConfig(policy="full", l3_backend="gpu_async").validate()


def test_async_requires_full_policy():
    with pytest.raises(ValueError, match="policy=full"):
        SwapAttentionConfig(policy="l1_l2", l3_backend="gpu_async").validate()


def test_cpu_async_remains_fail_closed():
    config = SwapAttentionConfig(policy="full", l3_backend="cpu_async")
    with pytest.raises(ValueError, match="Subproject D"):
        config.validate()


@pytest.mark.parametrize("backend", ["gpu_sync", "cpu_sync"])
def test_sync_backends_reject_swapatt_self(backend):
    config = SwapAttentionConfig(policy="full", l3_backend=backend)
    with pytest.raises(ValueError, match="swapatt_self"):
        config.validate(_spec_config())


def test_swapatt_self_requires_gpu_async_backend():
    config = SwapAttentionConfig(policy="full", l3_backend="gpu_sync")
    with pytest.raises(ValueError, match="gpu_async"):
        config.validate(_spec_config())


def test_init_speculator_returns_swapatt_self():
    import torch

    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.worker.gpu.spec_decode import init_speculator
    from vllm.v1.worker.gpu.spec_decode.swapatt_self.speculator import (
        SwapAttentionSelfSpeculator,
    )

    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model="facebook/opt-125m",
            runner="generate",
            tokenizer="facebook/opt-125m",
            trust_remote_code=True,
            dtype="float16",
            seed=42,
            max_model_len=2048,
        ),
        speculative_config=_spec_config(num_speculative_tokens=8),
    )
    speculator = init_speculator(vllm_config, torch.device("cpu"))
    assert isinstance(speculator, SwapAttentionSelfSpeculator)
    assert speculator.num_speculative_steps == 8
