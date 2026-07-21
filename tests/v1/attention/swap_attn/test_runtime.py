# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention runtime."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.forward_context import (
    ForwardContext,
    create_forward_context,
    set_forward_context,
)
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionBatchContext,
    SwapAttentionLayerState,
    SwapAttentionPhase,
    SwapAttentionRuntime,
)


def _make_config(policy: str = "full", **overrides) -> SwapAttentionConfig:
    kwargs = {
        "policy": policy,
        "l1_budget": 32,
        "l2_budget": 64,
        "l3_budget": 128,
        "num_sink_tokens": 4,
    }
    kwargs.update(overrides)
    config = SwapAttentionConfig(**kwargs)
    config.validate()
    return config


def _make_runtime(max_num_reqs: int = 16, policy: str = "full") -> SwapAttentionRuntime:
    config = _make_config(policy=policy)
    return SwapAttentionRuntime(max_num_reqs, config)


# ---------------------------------------------------------------------------
# Slot allocation tests
# ---------------------------------------------------------------------------


def test_add_request_allocates_slot():
    runtime = _make_runtime(max_num_reqs=8)
    runtime.initialize_pool([], 1, 1, 1, torch.float32, torch.device("cpu"))
    runtime.add_request("req_0")
    entry = runtime._req_id_to_slot.get("req_0")
    assert entry is not None
    slot, gen = entry
    assert 0 <= slot < 8
    assert gen == 0


def test_slot_exhaustion_raises():
    runtime = _make_runtime(max_num_reqs=2)
    runtime.add_request("req_0")
    runtime.add_request("req_1")
    with pytest.raises(RuntimeError, match="no free slots"):
        runtime.add_request("req_2")


def test_remove_request_frees_slot():
    runtime = _make_runtime(max_num_reqs=4)
    runtime.add_request("req_0")
    runtime.add_request("req_1")
    runtime.add_request("req_2")
    runtime.remove_request("req_1")
    assert len(runtime._free_slots) == 2
    runtime.add_request("req_3")
    assert len(runtime._free_slots) == 1


def test_remove_request_clears_state():
    runtime = _make_runtime(max_num_reqs=2)
    runtime.add_request("req_0")
    runtime.remove_request("req_0")
    assert "req_0" not in runtime._req_id_to_slot


def test_add_remove_reuse_same_slot():
    runtime = _make_runtime(max_num_reqs=3)
    runtime.add_request("req_0")
    runtime.add_request("req_1")
    runtime.add_request("req_2")
    slot_a = runtime._req_id_to_slot["req_1"][0]
    runtime.remove_request("req_1")
    runtime.add_request("req_3")
    slot_b = runtime._req_id_to_slot["req_3"][0]
    assert slot_a == slot_b


def test_remove_nonexistent_does_not_crash():
    runtime = _make_runtime(max_num_reqs=4)
    runtime.remove_request("nonexistent")


# ---------------------------------------------------------------------------
# Layer state tests
# ---------------------------------------------------------------------------


def test_get_layer_state_returns_tensors():
    runtime = _make_runtime(max_num_reqs=4, policy="l1_l2")
    runtime.initialize_pool(
        ["layer_0", "layer_1"],
        kv_heads=8,
        head_dim=64,
        q_heads=16,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    runtime.add_request("req_0")
    state = runtime.get_layer_state("req_0", "layer_0")
    assert isinstance(state, SwapAttentionLayerState)
    assert state.l1_k is not None
    assert state.l1_k.shape == (32, 8, 64)
    assert state.l2_k is not None
    assert state.tail_q is not None
    assert state.phase == SwapAttentionPhase.PREFILLING


def test_get_layer_state_missing_raises():
    runtime = _make_runtime(max_num_reqs=4)
    runtime.initialize_pool(
        ["layer_0"],
        kv_heads=4,
        head_dim=32,
        q_heads=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    runtime.add_request("req_0")
    with pytest.raises(RuntimeError, match="no state for req_id=nonexistent"):
        runtime.get_layer_state("nonexistent", "layer_0")


def test_get_layer_state_bad_layer_raises():
    runtime = _make_runtime(max_num_reqs=4)
    runtime.initialize_pool(
        ["layer_0"],
        kv_heads=4,
        head_dim=32,
        q_heads=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    runtime.add_request("req_0")
    with pytest.raises(RuntimeError, match="not in active layers"):
        runtime.get_layer_state("req_0", "layer_99")


# ---------------------------------------------------------------------------
# Batch context and finish_step tests
# ---------------------------------------------------------------------------


def test_begin_step_stores_batch_context():
    runtime = _make_runtime(max_num_reqs=4)
    batch = SwapAttentionBatchContext(
        req_ids=("a", "b"),
        query_start_loc=torch.tensor([0, 2, 5]),
        num_scheduled_tokens=np.array([2, 3]),
        num_computed_tokens=np.array([0, 0]),
        prefill_lens=np.array([10, 10]),
        is_prefilling=np.array([True, True]),
        runtime=runtime,
    )
    runtime.begin_step(batch)
    assert runtime._batch_ctx is batch


def test_finish_step_returns_compressed_ids():
    runtime = _make_runtime(max_num_reqs=4)
    runtime._layer_names = ["layer_0", "layer_1"]
    runtime._layer_idx = {"layer_0": 0, "layer_1": 1}
    runtime.add_request("req_a")
    runtime.add_request("req_b")
    runtime.add_request("req_c")
    runtime.mark_layer_compressed("req_a", "layer_0")
    runtime.mark_layer_compressed("req_a", "layer_1")
    runtime.mark_layer_compressed("req_b", "layer_0")
    runtime.mark_layer_compressed("req_b", "layer_1")
    runtime.mark_layer_compressed("req_c", "layer_0")
    runtime.mark_layer_compressed("req_c", "layer_1")
    result = runtime.finish_step()
    assert sorted(result) == ["req_a", "req_b", "req_c"]
    assert runtime._batch_ctx is None


def test_finish_step_returns_empty_when_no_compression():
    runtime = _make_runtime(max_num_reqs=4)
    result = runtime.finish_step()
    assert result == []


# ---------------------------------------------------------------------------
# Pool initialization tests
# ---------------------------------------------------------------------------


def test_pool_initialization_allocates_correct_shapes():
    runtime = _make_runtime(max_num_reqs=4, policy="full")
    runtime.initialize_pool(
        ["layer_0", "layer_1", "layer_2"],
        kv_heads=8,
        head_dim=128,
        q_heads=16,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert runtime._pools["tail_q"].shape == (3, 4, 32, 16, 128)
    assert runtime._pools["l1_k"].shape == (3, 4, 32, 8, 128)
    assert runtime._pools["l1_v"].shape == (3, 4, 32, 8, 128)
    assert runtime._pools["l2_k"].shape == (3, 4, 64, 8, 128)
    assert runtime._pools["l2_v"].shape == (3, 4, 64, 8, 128)


def test_passthrough_policy_skips_pool():
    config = _make_config(policy="passthrough")
    runtime = SwapAttentionRuntime(4, config)
    assert not runtime.is_allocated


def test_l1_only_policy_no_l2_pool():
    runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
    runtime.initialize_pool(
        ["layer_0"],
        kv_heads=4,
        head_dim=32,
        q_heads=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert "tail_q" in runtime._pools
    assert "l1_k" in runtime._pools
    assert "l1_v" in runtime._pools
    assert "l2_k" not in runtime._pools
    assert "l2_v" not in runtime._pools


def test_is_allocated():
    runtime = _make_runtime(max_num_reqs=4)
    assert not runtime.is_allocated
    runtime.initialize_pool(
        ["layer_0"],
        kv_heads=4,
        head_dim=32,
        q_heads=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert runtime.is_allocated


# ---------------------------------------------------------------------------
# ForwardContext kwargs tests
# ---------------------------------------------------------------------------


def test_forward_context_kwargs_merge():
    vllm_config = MagicMock()
    vllm_config.compilation_config.static_forward_context = {}
    vllm_config.compilation_config.fast_moe_cold_start = False
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.parallel_config.is_moe_model = False

    fwd = create_forward_context(
        attn_metadata={"layer_0": MagicMock()},
        vllm_config=vllm_config,
        additional_kwargs={"swapatt": MagicMock()},
    )
    assert "swapatt" in fwd.additional_kwargs


def test_forward_context_kwargs_no_conflict_with_none():
    vllm_config = MagicMock()
    vllm_config.compilation_config.static_forward_context = {}
    vllm_config.compilation_config.fast_moe_cold_start = False
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.parallel_config.is_moe_model = False

    fwd = create_forward_context(
        attn_metadata={"layer_0": MagicMock()},
        vllm_config=vllm_config,
        additional_kwargs=None,
    )
    assert fwd.additional_kwargs == {}


def test_swapatt_runtime_mark_layer_compressed():
    runtime = _make_runtime(max_num_reqs=4)
    runtime._layer_names = ["layer_0", "layer_1"]
    runtime._layer_idx = {"layer_0": 0, "layer_1": 1}
    runtime.add_request("req_1")
    runtime.add_request("req_2")
    runtime.mark_layer_compressed("req_1", "layer_0")
    runtime.mark_layer_compressed("req_2", "layer_0")
    slot_1 = runtime._req_id_to_slot["req_1"][0]
    slot_2 = runtime._req_id_to_slot["req_2"][0]
    assert runtime._layer_compressed == {"layer_0": {slot_1, slot_2}}


def test_swapatt_phase_enum_values():
    assert SwapAttentionPhase.PREFILLING.value >= 0
    assert SwapAttentionPhase.READY.value >= 0
    assert SwapAttentionPhase.COMPRESSED.value >= 0
    assert SwapAttentionPhase.INVALID.value >= 0
