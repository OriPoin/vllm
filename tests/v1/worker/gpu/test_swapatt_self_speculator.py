# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttentionSelfSpeculator binding and buffer tests."""

import numpy as np
import pytest
import torch

from vllm.config import ModelConfig, SpeculativeConfig, VllmConfig
from vllm.v1.worker.gpu.spec_decode.swapatt_self.speculator import (
    SwapAttentionSelfSpeculator,
)


def _speculator(k: int) -> SwapAttentionSelfSpeculator:
    speculative_config = SpeculativeConfig(
        method="swapatt_self",
        num_speculative_tokens=k,
        draft_sample_method="greedy",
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
        speculative_config=speculative_config,
    )
    return SwapAttentionSelfSpeculator(vllm_config, torch.device("cpu"))


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_buffer_shapes_derive_from_runtime_k(k):
    speculator = _speculator(k)
    assert speculator.num_speculative_steps == k
    assert speculator.draft_tokens.shape == (speculator.max_num_reqs, k)
    assert speculator.draft_token_lengths.shape == (speculator.max_num_reqs,)
    assert speculator.draft_token_lengths.dtype == np.int32


def test_binding_is_identity_no_second_weights():
    model = torch.nn.Linear(4, 4)
    before = model._parameters["weight"].data_ptr()
    speculator = _speculator(4)
    speculator.bind_target_model(model)
    assert speculator.model is model
    assert speculator._model is model
    assert model._parameters["weight"].data_ptr() == before
    assert len(speculator._owned_parameters) == 0


def test_model_before_binding_raises():
    speculator = _speculator(4)
    with pytest.raises(AssertionError, match="bind_target_model"):
        speculator.model  # noqa: B018


def test_bind_execution_state_requires_target_first():
    speculator = _speculator(4)
    with pytest.raises(AssertionError, match="bind_target_model"):
        speculator.bind_execution_state(None, None, None, None)


def test_contract_properties():
    speculator = _speculator(4)
    assert speculator.draft_logits is None
    assert speculator.supports_mm_inputs is False
    with pytest.raises(RuntimeError, match="eager"):
        speculator.init_cudagraph_manager(None)
    with pytest.raises(RuntimeError, match="capture"):
        speculator.capture(None)


def test_draft_token_lengths_default_zero():
    speculator = _speculator(4)
    assert np.all(speculator.draft_token_lengths == 0)
