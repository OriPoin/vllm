# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention runtime."""

import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vllm.forward_context import (
    ForwardContext,
    create_forward_context,
    set_forward_context,
)
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.cpu_l3 import CpuL3Key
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
        "l3_backend": "gpu_sync",
    }
    kwargs.update(overrides)
    config = SwapAttentionConfig(**kwargs)
    config.validate()
    return config


def _make_runtime(
    max_num_reqs: int = 16, policy: str = "full", metrics_enabled: bool = False,
    l3_backend: str = "gpu_sync",
) -> SwapAttentionRuntime:
    config = _make_config(policy=policy, l3_backend=l3_backend)
    return SwapAttentionRuntime(max_num_reqs, config, metrics_enabled=metrics_enabled)


def _allocated_runtime(
    l3_backend: str = "gpu_sync",
    max_num_reqs: int = 4,
    policy: str = "full",
    l1_budget: int = 4,
    l2_budget: int = 8,
    l3_budget: int = 12,
    l3_max_lag_steps: int = 4,
    kv_heads: int = 2,
    q_heads: int = 4,
    head_dim: int = 16,
    dtype: torch.dtype = torch.float16,
    device: torch.device | None = None,
) -> SwapAttentionRuntime:
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = _make_config(
        policy=policy,
        l1_budget=l1_budget,
        l2_budget=l2_budget,
        l3_budget=l3_budget,
        l3_backend=l3_backend,
        l3_max_lag_steps=l3_max_lag_steps,
    )
    runtime = SwapAttentionRuntime(max_num_reqs, config)
    runtime.initialize_pool(
        ["layer_0"],
        kv_heads=kv_heads,
        head_dim=head_dim,
        q_heads=q_heads,
        dtype=dtype,
        device=device,
    )
    return runtime


# ---------------------------------------------------------------------------
# Batch context helpers
# ---------------------------------------------------------------------------


def _final_prefill_batch(
    runtime: SwapAttentionRuntime, *req_ids: str
) -> SwapAttentionBatchContext:
    n = len(req_ids)
    return SwapAttentionBatchContext(
        req_ids=tuple(req_ids),
        query_start_loc=torch.tensor(
            [0] + [2] * n, dtype=torch.int32
        ),
        num_scheduled_tokens=np.full(n, 2, dtype=np.int32),
        num_computed_tokens=np.full(n, 8, dtype=np.int32),
        prefill_lens=np.full(n, 10, dtype=np.int32),
        is_prefilling=np.full(n, True),
        runtime=runtime,
    )


def _decode_batch(
    runtime: SwapAttentionRuntime, *req_ids: str
) -> SwapAttentionBatchContext:
    n = len(req_ids)
    return SwapAttentionBatchContext(
        req_ids=tuple(req_ids),
        query_start_loc=torch.tensor(
            [0] + [1] * n, dtype=torch.int32
        ),
        num_scheduled_tokens=np.full(n, 1, dtype=np.int32),
        num_computed_tokens=np.full(n, 10, dtype=np.int32),
        prefill_lens=np.full(n, 10, dtype=np.int32),
        is_prefilling=np.full(n, False),
        runtime=runtime,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_no_worker_leak():
    alive = [t for t in threading.enumerate() if t.name == "cpu-l3-worker"]
    assert len(alive) == 0, f"cpu-l3-worker thread leaked: {alive}"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def runtime():
    rt = _make_runtime(max_num_reqs=4, policy="l1_only")
    rt._layer_names = ["layer.0", "layer.1"]
    rt._layer_idx = {"layer.0": 0, "layer.1": 1}
    l1 = rt._config.l1_budget
    rt._pools["tail_q_fill"] = torch.zeros(
        2, 4, dtype=torch.int32, device="cpu"
    )
    rt._pools["l1_fill"] = torch.zeros(
        2, 4, dtype=torch.int32, device="cpu"
    )
    rt._pools["tail_q"] = torch.zeros(
        2, 4, l1, 8, 64, dtype=torch.float32, device="cpu"
    )
    rt._pools["l1_k"] = torch.zeros(
        2, 4, l1, 4, 64, dtype=torch.float32, device="cpu"
    )
    rt._pools["l1_v"] = torch.zeros(
        2, 4, l1, 4, 64, dtype=torch.float32, device="cpu"
    )
    return rt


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
    assert gen > 0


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
# Batch context and finish_step tests (old, updated for new API)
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


def test_begin_step_end_step_clears_context():
    runtime = _make_runtime(max_num_reqs=4)
    batch = SwapAttentionBatchContext(
        req_ids=("a",),
        query_start_loc=torch.tensor([0, 2]),
        num_scheduled_tokens=np.array([2]),
        num_computed_tokens=np.array([0]),
        prefill_lens=np.array([10]),
        is_prefilling=np.array([True]),
        runtime=runtime,
    )
    runtime.begin_step(batch)
    runtime.end_step()
    assert runtime._batch_ctx is None


def test_begin_step_replaces_unfinished_step():
    runtime = _make_runtime(max_num_reqs=4)
    batch1 = SwapAttentionBatchContext(
        req_ids=("a",),
        query_start_loc=torch.tensor([0, 2]),
        num_scheduled_tokens=np.array([2]),
        num_computed_tokens=np.array([0]),
        prefill_lens=np.array([10]),
        is_prefilling=np.array([True]),
        runtime=runtime,
    )
    batch2 = SwapAttentionBatchContext(
        req_ids=("b",),
        query_start_loc=torch.tensor([0, 1]),
        num_scheduled_tokens=np.array([1]),
        num_computed_tokens=np.array([0]),
        prefill_lens=np.array([5]),
        is_prefilling=np.array([True]),
        runtime=runtime,
    )
    runtime.begin_step(batch1)
    runtime.begin_step(batch2)
    assert runtime._batch_ctx is batch2


def test_finish_step_without_begin_step_raises():
    runtime = _make_runtime(max_num_reqs=4)
    with pytest.raises(RuntimeError, match="finish_step without begin_step"):
        runtime.finish_step()


def test_finish_step_returns_compressed_ids():
    runtime = _make_runtime(max_num_reqs=4)
    runtime._layer_names = ["layer_0", "layer_1"]
    runtime._layer_idx = {"layer_0": 0, "layer_1": 1}
    runtime.add_request("req_a")
    runtime.add_request("req_b")
    runtime.add_request("req_c")
    for req_id in ("req_a", "req_b", "req_c"):
        runtime.set_phase(req_id, SwapAttentionPhase.READY)

    batch = _decode_batch(runtime, "req_a", "req_b", "req_c")
    runtime.begin_step(batch)
    runtime.mark_layer_compressed("req_a", "layer_0")
    runtime.mark_layer_compressed("req_a", "layer_1")
    runtime.mark_layer_compressed("req_b", "layer_0")
    runtime.mark_layer_compressed("req_b", "layer_1")
    runtime.mark_layer_compressed("req_c", "layer_0")
    runtime.mark_layer_compressed("req_c", "layer_1")
    result = runtime.finish_step()
    assert sorted(result) == ["req_a", "req_b", "req_c"]
    assert runtime._batch_ctx is None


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


def test_l1_fill_allocated_in_pool():
    runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
    runtime.initialize_pool(
        ["layer_0", "layer_1"],
        kv_heads=4,
        head_dim=32,
        q_heads=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert "l1_fill" in runtime._pools
    assert runtime._pools["l1_fill"].shape == (2, 4)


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
# Properties tests
# ---------------------------------------------------------------------------


def test_config_property():
    runtime = _make_runtime(max_num_reqs=4)
    assert runtime.config is runtime._config


def test_active_layer_names():
    runtime = _make_runtime(max_num_reqs=4)
    runtime._layer_names = ["a", "b"]
    runtime._layer_idx = {"a": 0, "b": 1}
    assert runtime.active_layer_names == ["a", "b"]


def test_has_request():
    runtime = _make_runtime(max_num_reqs=4)
    runtime.add_request("req_0")
    assert runtime.has_request("req_0")
    assert not runtime.has_request("req_nonexistent")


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


def test_swapatt_phase_enum_values():
    assert SwapAttentionPhase.PREFILLING.value >= 0
    assert SwapAttentionPhase.READY.value >= 0
    assert SwapAttentionPhase.COMPRESSED.value >= 0
    assert SwapAttentionPhase.INVALID.value >= 0


# ---------------------------------------------------------------------------
# Request-level barrier tests
# ---------------------------------------------------------------------------


class TestReadyBarrier:
    def test_ready_is_request_level_barrier(self, runtime):
        runtime.add_request("r")
        runtime.begin_step(_final_prefill_batch(runtime, "r"))
        runtime.mark_layer_ready("r", "layer.0")
        assert runtime.get_phase("r") is SwapAttentionPhase.PREFILLING
        runtime.mark_layer_ready("r", "layer.1")
        assert runtime.get_phase("r") is SwapAttentionPhase.PREFILLING
        assert runtime.finish_step() == []
        assert runtime.get_phase("r") is SwapAttentionPhase.READY

    def test_duplicate_ready_mark_fails(self, runtime):
        runtime.add_request("r")
        runtime.begin_step(_final_prefill_batch(runtime, "r"))
        runtime.mark_layer_ready("r", "layer.0")
        with pytest.raises(RuntimeError, match="duplicate layer completion mark"):
            runtime.mark_layer_ready("r", "layer.0")

    def test_ready_mark_without_begin_step_fails(self, runtime):
        runtime.add_request("r")
        with pytest.raises(RuntimeError, match="layer mark without begin_step"):
            runtime.mark_layer_ready("r", "layer.0")

    def test_ready_mark_unknown_request_fails(self, runtime):
        runtime.begin_step(_final_prefill_batch(runtime, "known"))
        with pytest.raises(RuntimeError, match="request is not in the current model step"):
            runtime.mark_layer_ready("unknown", "layer.0")

    def test_ready_mark_unknown_layer_fails(self, runtime):
        runtime.add_request("r")
        runtime.begin_step(_final_prefill_batch(runtime, "r"))
        with pytest.raises(RuntimeError, match="layer is not active"):
            runtime.mark_layer_ready("r", "layer.99")

    def test_ready_mark_wrong_phase_fails(self, runtime):
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.READY)
        runtime.begin_step(_decode_batch(runtime, "r"))
        with pytest.raises(RuntimeError, match="final prefill requires PREFILLING"):
            runtime.mark_layer_ready("r", "layer.0")

    def test_missing_expected_ready_marks_fail_closed(self, runtime):
        runtime.add_request("r")
        runtime.begin_step(_final_prefill_batch(runtime, "r"))
        with pytest.raises(RuntimeError, match="missing or unexpected READY"):
            runtime.finish_step()
        runtime.abort_step()
        assert runtime.get_phase("r") is SwapAttentionPhase.INVALID

    def test_partial_layer_marks_fail_closed(self, runtime):
        runtime.add_request("r")
        runtime.begin_step(_final_prefill_batch(runtime, "r"))
        runtime.mark_layer_ready("r", "layer.0")
        with pytest.raises(
            RuntimeError,
            match="partial active-layer completion|missing or unexpected READY barrier",
        ):
            runtime.finish_step()
        runtime.abort_step()
        assert runtime.get_phase("r") is SwapAttentionPhase.INVALID


class TestCompressedBarrier:
    def test_compressed_is_request_level_barrier(self, runtime):
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.READY)
        runtime.begin_step(_decode_batch(runtime, "r"))
        runtime.mark_layer_compressed("r", "layer.0")
        assert runtime.get_phase("r") is SwapAttentionPhase.READY
        runtime.mark_layer_compressed("r", "layer.1")
        assert runtime.get_phase("r") is SwapAttentionPhase.READY
        result = runtime.finish_step()
        assert result == ["r"]
        assert runtime.get_phase("r") is SwapAttentionPhase.COMPRESSED

    def test_compressed_ack_requires_same_successful_step(self, runtime):
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.READY)
        runtime.begin_step(_decode_batch(runtime, "r"))
        runtime.mark_layer_compressed("r", "layer.0")
        runtime.abort_step()
        assert runtime.get_phase("r") is SwapAttentionPhase.INVALID
        with pytest.raises(RuntimeError, match="phase=INVALID"):
            runtime.mark_layer_compressed("r", "layer.1")

    def test_duplicate_compressed_mark_fails(self, runtime):
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.READY)
        runtime.begin_step(_decode_batch(runtime, "r"))
        runtime.mark_layer_compressed("r", "layer.0")
        with pytest.raises(RuntimeError, match="duplicate layer completion mark"):
            runtime.mark_layer_compressed("r", "layer.0")

    def test_compressed_mark_without_begin_step_fails(self, runtime):
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.READY)
        with pytest.raises(RuntimeError, match="layer mark without begin_step"):
            runtime.mark_layer_compressed("r", "layer.0")

    def test_compressed_mark_unknown_request_fails(self, runtime):
        runtime.begin_step(_decode_batch(runtime, "known"))
        with pytest.raises(RuntimeError, match="request is not in the current model step"):
            runtime.mark_layer_compressed("unknown", "layer.0")

    def test_compressed_mark_unknown_layer_fails(self, runtime):
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.READY)
        runtime.begin_step(_decode_batch(runtime, "r"))
        with pytest.raises(RuntimeError, match="layer is not active"):
            runtime.mark_layer_compressed("r", "layer.99")

    def test_compressed_mark_wrong_phase_fails(self, runtime):
        runtime.add_request("r")
        runtime.begin_step(_final_prefill_batch(runtime, "r"))
        with pytest.raises(RuntimeError, match="bootstrap requires READY"):
            runtime.mark_layer_compressed("r", "layer.0")


# ---------------------------------------------------------------------------
# L1 fill tests
# ---------------------------------------------------------------------------


class TestL1Fill:
    @pytest.fixture
    def small_runtime(self):
        config = _make_config(policy="l1_only", l1_budget=4)
        rt = SwapAttentionRuntime(8, config)
        rt._layer_names = ["layer.0", "layer.1"]
        rt._layer_idx = {"layer.0": 0, "layer.1": 1}
        rt._pools["tail_q_fill"] = torch.zeros(
            2, 8, dtype=torch.int32, device="cpu"
        )
        rt._pools["l1_fill"] = torch.zeros(
            2, 8, dtype=torch.int32, device="cpu"
        )
        l1 = rt._config.l1_budget
        rt._pools["tail_q"] = torch.zeros(
            2, 8, l1, 8, 64, dtype=torch.float32, device="cpu"
        )
        rt._pools["l1_k"] = torch.zeros(
            2, 8, l1, 4, 64, dtype=torch.float32, device="cpu"
        )
        rt._pools["l1_v"] = torch.zeros(
            2, 8, l1, 4, 64, dtype=torch.float32, device="cpu"
        )
        return rt

    def test_l1_fill_is_bounded_and_cleared(self, small_runtime):
        rt = small_runtime
        rt.add_request("r")
        rt.set_l1_fill("r", "layer.0", 3)
        assert rt.get_l1_fill("r", "layer.0") == 3
        with pytest.raises(RuntimeError, match="l1_fill=5 exceeds capacity=4"):
            rt.set_l1_fill("r", "layer.0", 5)
        rt.remove_request("r")
        rt.add_request("r")
        assert rt.get_l1_fill("r", "layer.0") == 0

    def test_l1_fill_defaults_to_zero(self, runtime):
        runtime.add_request("r")
        assert runtime.get_l1_fill("r", "layer.0") == 0
        assert runtime.get_l1_fill("r", "layer.1") == 0

    def test_l1_fill_per_layer_independent(self, runtime):
        runtime.add_request("r")
        runtime.set_l1_fill("r", "layer.0", 10)
        runtime.set_l1_fill("r", "layer.1", 20)
        assert runtime.get_l1_fill("r", "layer.0") == 10
        assert runtime.get_l1_fill("r", "layer.1") == 20

    def test_l1_fill_missing_req_raises(self, runtime):
        with pytest.raises(RuntimeError, match="missing request state"):
            runtime.get_l1_fill("missing", "layer.0")

    def test_l1_fill_set_missing_req_raises(self, runtime):
        with pytest.raises(RuntimeError, match="missing request state"):
            runtime.set_l1_fill("missing", "layer.0", 5)

    def test_l1_fill_set_negative_raises(self, runtime):
        runtime.add_request("r")
        with pytest.raises(RuntimeError, match="l1_fill=-1 exceeds capacity"):
            runtime.set_l1_fill("r", "layer.0", -1)


# ---------------------------------------------------------------------------
# State error tests
# ---------------------------------------------------------------------------


class TestStateError:
    def test_state_error_includes_policy_and_phase(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_l2")
        runtime.add_request("r")
        err = runtime.state_error("r", "L0", "test detail")
        assert "req_id=r" in str(err)
        assert "layer=L0" in str(err)
        assert "policy=l1_l2" in str(err)
        assert "phase=PREFILLING" in str(err)
        assert "test detail" in str(err)

    def test_state_error_unknown_request(self):
        runtime = _make_runtime(max_num_reqs=4)
        err = runtime.state_error("no_such", "L0", "gone")
        assert "req_id=no_such" in str(err)
        assert "phase=UNKNOWN" in str(err)


# ---------------------------------------------------------------------------
# Abort step tests
# ---------------------------------------------------------------------------


class TestAbortStep:
    def test_abort_step_sets_all_invalid(self, runtime):
        runtime.add_request("r1")
        runtime.add_request("r2")
        runtime.set_phase("r1", SwapAttentionPhase.READY)
        runtime.set_phase("r2", SwapAttentionPhase.READY)
        runtime.begin_step(_decode_batch(runtime, "r1", "r2"))
        runtime.mark_layer_compressed("r1", "layer.0")
        runtime.abort_step()
        assert runtime.get_phase("r1") is SwapAttentionPhase.INVALID
        assert runtime.get_phase("r2") is SwapAttentionPhase.INVALID
        assert runtime._batch_ctx is None
        assert runtime._step_layer_ready == {}
        assert runtime._step_layer_compressed == {}

    def test_abort_step_clears_partial_marks(self, runtime):
        runtime.add_request("r")
        runtime.begin_step(_final_prefill_batch(runtime, "r"))
        runtime.mark_layer_ready("r", "layer.0")
        runtime.abort_step()
        assert runtime._step_layer_ready == {}
        assert runtime._batch_ctx is None

    def test_abort_step_noop_without_begin_step(self):
        runtime = _make_runtime(max_num_reqs=4)
        runtime.abort_step()


# ---------------------------------------------------------------------------
# Fill validator consistency tests
# ---------------------------------------------------------------------------


class TestFillValidation:
    def test_tail_q_fill_bounds_enforced(self, runtime):
        runtime.add_request("r")
        runtime.set_tail_q_fill("r", "layer.0", 10)
        assert runtime.get_tail_q_fill("r", "layer.0") == 10
        with pytest.raises(RuntimeError, match="tail_q_fill=999 exceeds capacity"):
            runtime.set_tail_q_fill("r", "layer.0", 999)

    def test_l2_fill_bounds_enforced(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_l2")
        runtime.initialize_pool(
            ["layer.0", "layer.1"],
            kv_heads=4,
            head_dim=32,
            q_heads=8,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        runtime.add_request("r")
        runtime.set_l2_fill("r", "layer.0", 10)
        assert runtime.get_l2_fill("r", "layer.0") == 10
        with pytest.raises(RuntimeError, match="l2_fill=999 exceeds capacity"):
            runtime.set_l2_fill("r", "layer.0", 999)

    def test_l3_fill_bounds_enforced(self):
        runtime = _make_runtime(max_num_reqs=4, policy="full")
        runtime.initialize_pool(
            ["layer.0", "layer.1"],
            kv_heads=4,
            head_dim=32,
            q_heads=8,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        runtime.add_request("r")
        runtime.set_l3_fill("r", "layer.0", 10)
        assert runtime.get_l3_fill("r", "layer.0") == 10
        with pytest.raises(RuntimeError, match="l3_fill=999 exceeds capacity"):
            runtime.set_l3_fill("r", "layer.0", 999)


# ---------------------------------------------------------------------------
# Snapshot tests
# ---------------------------------------------------------------------------


class TestSnapshot:
    def test_snapshot_structural_fields_are_always_available(self):
        runtime = _make_runtime(max_num_reqs=8, policy="l1_l2")
        runtime.initialize_pool(
            ["layer_0", "layer_1"],
            kv_heads=4,
            head_dim=64,
            q_heads=8,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        runtime._layer_names = ["layer_0", "layer_1"]
        runtime._layer_idx = {"layer_0": 0, "layer_1": 1}
        runtime.add_request("req_0")
        runtime.add_request("req_1")

        snapshot = runtime.snapshot()
        assert snapshot["pool_initialized"] is True
        assert snapshot["active_layer_indices"] == [0, 1]
        assert snapshot["gpu_compact_pool_bytes"] >= 0
        assert snapshot["cpu_pinned_pool_bytes"] >= 0
        assert snapshot["counters"] is None

    def test_snapshot_counters_are_monotonic(self):
        runtime = _make_runtime(max_num_reqs=8, policy="l1_only", metrics_enabled=True)
        before = runtime.snapshot()["counters"]
        assert before is not None
        runtime.add_request("r")
        runtime.remove_request("r")
        after = runtime.snapshot()["counters"]
        assert after["requests_added"] - before["requests_added"] == 1
        assert after["requests_removed"] - before["requests_removed"] == 1

    def test_snapshot_without_pool(self):
        runtime = _make_runtime(max_num_reqs=4)
        snapshot = runtime.snapshot()
        assert snapshot["pool_initialized"] is False
        assert snapshot["active_layer_indices"] == []
        assert snapshot["gpu_compact_pool_bytes"] == 0

    def test_request_snapshot_includes_fills(self):
        runtime = _make_runtime(max_num_reqs=8, policy="full")
        runtime.initialize_pool(
            ["layer_0", "layer_1"],
            kv_heads=4,
            head_dim=64,
            q_heads=8,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        runtime._layer_names = ["layer_0", "layer_1"]
        runtime._layer_idx = {"layer_0": 0, "layer_1": 1}
        runtime.add_request("req_0")
        runtime.set_l1_fill("req_0", "layer_0", 10)
        runtime.set_l2_fill("req_0", "layer_0", 20)
        runtime.set_phase("req_0", SwapAttentionPhase.COMPRESSED)

        snap = runtime.request_snapshot("req_0")
        assert snap["phase"] == "COMPRESSED"
        assert snap["last_processed_tokens"] == 0
        assert snap["fills.layer_0"]["l1"] == 10
        assert snap["fills.layer_0"]["l2"] == 20

    def test_last_processed_tokens_tracked_in_finish_step(self):
        runtime = _make_runtime(max_num_reqs=4, metrics_enabled=True)
        runtime._layer_names = ["L0", "L1"]
        runtime._layer_idx = {"L0": 0, "L1": 1}
        runtime.add_request("req_a")
        runtime.add_request("req_b")
        runtime.set_phase("req_a", SwapAttentionPhase.READY)
        runtime.set_phase("req_b", SwapAttentionPhase.READY)

        batch = SwapAttentionBatchContext(
            req_ids=("req_a", "req_b"),
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            num_scheduled_tokens=np.full(2, 1, dtype=np.int32),
            num_computed_tokens=np.array([50, 80], dtype=np.int32),
            prefill_lens=np.full(2, 100, dtype=np.int32),
            is_prefilling=np.full(2, False),
            runtime=runtime,
        )
        runtime.begin_step(batch)
        runtime.mark_layer_compressed("req_a", "L0")
        runtime.mark_layer_compressed("req_a", "L1")
        runtime.mark_layer_compressed("req_b", "L0")
        runtime.mark_layer_compressed("req_b", "L1")
        runtime.finish_step()

        snap_a = runtime.request_snapshot("req_a")
        assert snap_a["last_processed_tokens"] == 51
        snap_b = runtime.request_snapshot("req_b")
        assert snap_b["last_processed_tokens"] == 81

    def test_pending_restart_detected_on_readd(self):
        runtime = _make_runtime(max_num_reqs=4, metrics_enabled=True)
        runtime.add_request("req_p")
        runtime.remove_request("req_p", preempted=True)
        before = runtime.snapshot()["counters"]["request_restarts"]
        runtime.add_request("req_p")
        after = runtime.snapshot()["counters"]["request_restarts"]
        assert after - before == 1

    def test_last_processed_tokens_cleared_on_remove(self):
        runtime = _make_runtime(max_num_reqs=4, metrics_enabled=True)
        runtime._layer_names = ["L0"]
        runtime._layer_idx = {"L0": 0}
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.READY)

        batch = SwapAttentionBatchContext(
            req_ids=("r",),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            num_scheduled_tokens=np.array([1], dtype=np.int32),
            num_computed_tokens=np.array([10], dtype=np.int32),
            prefill_lens=np.array([20], dtype=np.int32),
            is_prefilling=np.array([False]),
            runtime=runtime,
        )
        runtime.begin_step(batch)
        runtime.mark_layer_compressed("r", "L0")
        runtime.finish_step()

        snap = runtime.request_snapshot("r")
        assert snap["last_processed_tokens"] == 11

        runtime.remove_request("r")
        runtime.add_request("r")
        snap2 = runtime.request_snapshot("r")
        assert snap2["last_processed_tokens"] == 0


# ---------------------------------------------------------------------------
# Generation isolation tests
# ---------------------------------------------------------------------------


class TestGenerationIsolation:
    def test_remove_invalidates_generation_before_slot_reuse(self):
        runtime = _make_runtime(max_num_reqs=1, l3_backend="gpu_sync")
        runtime._layer_names = ["L0"]
        runtime._layer_idx = {"L0": 0}
        runtime.add_request("old")
        old = runtime.current_key("old", "L0")
        runtime.remove_request("old")
        assert not runtime.is_generation_current(old)

        runtime.add_request("new")
        new = runtime.current_key("new", "L0")
        assert new.slot == old.slot
        assert new.generation > old.generation
        assert runtime.is_generation_current(new)

    def test_stale_key_cannot_resolve_reused_request(self):
        runtime = _make_runtime(max_num_reqs=1, l3_backend="gpu_sync")
        runtime._layer_names = ["L0"]
        runtime._layer_idx = {"L0": 0}
        runtime.add_request("old")
        old = runtime.current_key("old", "L0")
        runtime.remove_request("old")
        runtime.add_request("new")
        with pytest.raises(RuntimeError, match="stale slot generation"):
            runtime.require_current_key(old)


# ---------------------------------------------------------------------------
# Pool layout tests for all backends
# ---------------------------------------------------------------------------


class TestPoolLayout:
    def test_gpu_sync_keeps_existing_l3_staging_pool(self):
        runtime = _allocated_runtime(l3_backend="gpu_sync")
        assert "l3_staging" in runtime._pools
        assert "pending_gpu_k" not in runtime._pools

    @pytest.mark.parametrize("backend", ["cpu_sync", "cpu_async"])
    def test_cpu_backend_allocates_canonical_and_pending_pools(self, backend):
        runtime = _allocated_runtime(l3_backend=backend)
        expected = {
            "cpu_l2_k", "cpu_l2_v", "cpu_l2_seq", "cpu_l2_sink",
            "l3_k", "l3_v", "l3_seq", "pending_gpu_k", "pending_gpu_v",
            "pending_cpu_k", "pending_cpu_v", "pending_seq", "query_staging",
            "query_cpu", "l1_seq",
        }
        assert expected.issubset(runtime._pools)
        assert "l3_staging" not in runtime._pools
        assert runtime._pools["pending_gpu_k"].shape[2] == 10

    @pytest.mark.parametrize("backend", ["cpu_sync", "cpu_async"])
    def test_cpu_backend_scratches_stored_on_runtime(self, backend):
        runtime = _allocated_runtime(l3_backend=backend)
        assert runtime._l3_scratch is not None
        assert runtime._l3_scratch.pool_k is not None

    @pytest.mark.skipif(not torch.cuda.is_available(),
                        reason="CUDA pinned memory required")
    def test_cpu_pools_pinned_on_cuda(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_async",
            device=torch.device("cuda:0"),
        )
        assert runtime._pools["cpu_l2_k"].is_pinned()
        assert runtime._pools["pending_cpu_k"].is_pinned()

    def test_cpu_pools_on_cpu_device_not_pinned(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_async",
            device=torch.device("cpu"),
        )
        assert runtime._pools["cpu_l2_k"].device.type == "cpu"

    def test_pinned_allocation_failure_aborts_pool_init(self):
        runtime = _make_runtime(max_num_reqs=4, policy="full", l3_backend="cpu_async")
        with patch.object(
            torch, "zeros",
            side_effect=RuntimeError("simulated pinned alloc failure"),
        ):
            with pytest.raises(RuntimeError, match="simulated pinned alloc failure"):
                runtime.initialize_pool(
                    ["layer_0"],
                    kv_heads=2,
                    head_dim=16,
                    q_heads=4,
                    dtype=torch.float16,
                    device=torch.device("cpu"),
                )
            assert not runtime.is_allocated

    def test_closed_rejects_new_request(self):
        runtime = _make_runtime(max_num_reqs=4, l3_backend="gpu_sync")
        runtime.close()
        with pytest.raises(RuntimeError, match="closed"):
            runtime.add_request("req_0")

    def test_closed_rejects_pool_init(self):
        runtime = _make_runtime(max_num_reqs=4, policy="full", l3_backend="cpu_async")
        runtime.close()
        with pytest.raises(RuntimeError, match="closed"):
            runtime.initialize_pool(
                ["layer_0"],
                kv_heads=2,
                head_dim=16,
                q_heads=4,
                dtype=torch.float16,
                device=torch.device("cpu"),
            )

    def test_close_idempotent(self):
        runtime = _make_runtime(max_num_reqs=4, l3_backend="gpu_sync")
        runtime.close()
        runtime.close()


# ---------------------------------------------------------------------------
# Snapshot fields tests
# ---------------------------------------------------------------------------


class TestSnapshotFields:
    def test_gpu_sync_snapshot_includes_backend(self):
        runtime = _allocated_runtime(l3_backend="gpu_sync")
        snap = runtime.snapshot()
        assert snap["l3_backend"] == "gpu_sync"
        assert "pending_capacity" in snap
        assert "max_lag_steps" in snap
        assert "gpu_pool_bytes" in snap

    @pytest.mark.parametrize("backend", ["cpu_sync", "cpu_async"])
    def test_cpu_backend_snapshot_includes_backend(self, backend):
        runtime = _allocated_runtime(l3_backend=backend)
        snap = runtime.snapshot()
        assert snap["l3_backend"] == backend
        assert snap["pending_capacity"] > 0
        assert snap["gpu_pool_bytes"] >= 0
        assert snap["cpu_pinned_pool_bytes"] >= 0
        assert "pending_high_watermark" in snap
        assert "outstanding_epoch_count" in snap
        assert "pool_bytes" in snap


# ---------------------------------------------------------------------------
# CPU L3 epoch coordination test helpers
# ---------------------------------------------------------------------------

_LAYER = "layer_0"
_L1 = 2
_L2 = 4
_L3 = 6


def _allocated_cpu_runtime(
    backend: str,
    cadence: int,
    capacity: int | None = None,
    policy_gate: threading.Event | None = None,
    metrics: bool = True,
) -> SwapAttentionRuntime:
    from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
        CpuL3Worker,
        apply_cpu_l3_policy,
    )

    cfg = _make_config(
        policy="full",
        l1_budget=_L1,
        l2_budget=_L2,
        l3_budget=_L3,
        l3_backend=backend,
        l3_max_lag_steps=cadence,
        l3_pending_capacity=capacity or 0,
    )
    runtime = SwapAttentionRuntime(max_num_reqs=4, config=cfg, metrics_enabled=metrics)
    runtime.initialize_pool(
        [_LAYER],
        kv_heads=2,
        head_dim=16,
        q_heads=4,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    if backend == "cpu_async":
        def _wrapped_policy(state, batch, scratch, num_kv_groups, scale, num_sink_tokens, commit_guard=None):
            if policy_gate is not None:
                policy_gate.wait()
            return apply_cpu_l3_policy(
                state, batch, scratch, num_kv_groups, scale, num_sink_tokens, commit_guard
            )

        worker = CpuL3Worker(
            policy_fn=_wrapped_policy,
            scratch=runtime._l3_scratch,
            num_kv_groups=2,
            scale=16 ** -0.5,
            num_sink_tokens=cfg.num_sink_tokens,
            generation_is_current=lambda key: runtime.is_generation_current(key),
        )
        runtime._worker = worker
        worker.start()

    return runtime


def _bootstrap_cpu_state(runtime: SwapAttentionRuntime, req_id: str) -> None:
    runtime.add_request(req_id)
    runtime.set_phase(req_id, SwapAttentionPhase.COMPRESSED)
    li = runtime._layer_idx[_LAYER]
    slot, generation = runtime._req_id_to_slot[req_id]

    runtime._pools["l2_fill"][li, slot] = _L2
    runtime._pools["l3_fill"][li, slot] = 2

    cpu_l2_k = runtime._pools["cpu_l2_k"]
    cpu_l2_v = runtime._pools["cpu_l2_v"]
    cpu_l2_seq = runtime._pools["cpu_l2_seq"]
    cpu_l2_sink = runtime._pools["cpu_l2_sink"]
    l2_k = runtime._pools["l2_k"]
    l2_v = runtime._pools["l2_v"]
    l3_k = runtime._pools["l3_k"]
    l3_v = runtime._pools["l3_v"]
    l3_seq = runtime._pools["l3_seq"]

    for i in range(_L2):
        cpu_l2_k[li, slot, i] = torch.ones(2, 16) * (float(i) + 1.0)
        cpu_l2_v[li, slot, i] = torch.ones(2, 16) * (float(i) + 1.0)
        l2_k[li, slot, i] = torch.ones(2, 16) * (float(i) + 1.0)
        l2_v[li, slot, i] = torch.ones(2, 16) * (float(i) + 1.0)
    cpu_l2_seq[li, slot, :4] = torch.tensor([0, 1, 5, 6], dtype=torch.int64)
    cpu_l2_sink[li, slot, :4] = torch.tensor([True, True, False, False])

    for i in range(2):
        l3_k[li, slot, i] = torch.ones(2, 16) * 0.5
        l3_v[li, slot, i] = torch.ones(2, 16) * 0.5
    l3_seq[li, slot, 0] = 100
    l3_seq[li, slot, 1] = 101

    from vllm.v1.attention.backends.swap_attn.cpu_l3 import CpuL3Key
    key = CpuL3Key(slot, generation, li)
    runtime._get_or_create_epoch(key)


def _query() -> torch.Tensor:
    return torch.ones(4, 16)


def _batch_context(
    runtime: SwapAttentionRuntime, req_id: str
) -> SwapAttentionBatchContext:
    return SwapAttentionBatchContext(
        req_ids=(req_id,),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        num_computed_tokens=np.array([5], dtype=np.int32),
        prefill_lens=np.array([5], dtype=np.int32),
        is_prefilling=np.array([False]),
        runtime=runtime,
    )


def _append_candidate(
    runtime: SwapAttentionRuntime, req_id: str, sequence: int
) -> None:
    key = torch.ones(1, 2, 16) * 5.0
    value = torch.ones(1, 2, 16) * 5.0
    key = key.squeeze(0)
    value = value.squeeze(0)
    runtime.append_cpu_candidate(req_id, _LAYER, sequence, key, value)


def _run_cpu_step(
    runtime: SwapAttentionRuntime, req_id: str, sequence: int
) -> int:
    batch = _batch_context(runtime, req_id)
    runtime.begin_step(batch)
    step = runtime.begin_cpu_decode(req_id, _LAYER, None)
    _append_candidate(runtime, req_id, sequence)
    runtime.stage_cpu_epoch(req_id, _LAYER, step, _query())
    runtime.finish_step()
    return step


_Q_HEADS = 4
_KV_HEADS = 2
_HEAD_DIM = 16


def _allocated_cuda_runtime(
    backend: str,
    cadence: int,
    capacity: int | None = None,
    metrics: bool = False,
) -> SwapAttentionRuntime:
    from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
        CpuL3Worker,
        apply_cpu_l3_policy,
    )

    device = torch.device("cuda:0")
    cfg = _make_config(
        policy="full",
        l1_budget=_L1,
        l2_budget=_L2,
        l3_budget=_L3,
        l3_backend=backend,
        l3_max_lag_steps=cadence,
        l3_pending_capacity=capacity or 0,
    )
    runtime = SwapAttentionRuntime(
        max_num_reqs=4, config=cfg, metrics_enabled=metrics
    )
    runtime.initialize_pool(
        [_LAYER],
        kv_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        q_heads=_Q_HEADS,
        dtype=torch.float16,
        device=device,
    )

    if backend == "cpu_async":
        worker = CpuL3Worker(
            policy_fn=apply_cpu_l3_policy,
            scratch=runtime._l3_scratch,
            num_kv_groups=_Q_HEADS // _KV_HEADS,
            scale=_HEAD_DIM ** -0.5,
            num_sink_tokens=cfg.num_sink_tokens,
            generation_is_current=lambda key: runtime.is_generation_current(key),
        )
        runtime._worker = worker
        worker.start()

    return runtime


def _stage_cuda_epoch(
    runtime: SwapAttentionRuntime,
    req_id: str,
    sequence: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> None:
    batch = _batch_context(runtime, req_id)
    runtime.begin_step(batch)
    runtime.begin_cpu_decode(req_id, _LAYER, None)
    runtime.append_cpu_candidate(req_id, _LAYER, sequence, key, value)
    runtime.stage_cpu_epoch(req_id, _LAYER, 1, query)


def _prepare_ready_publication(
    runtime: SwapAttentionRuntime, l2_value: float = 7.0
) -> None:
    _bootstrap_cpu_state(runtime, "r")
    batch = _batch_context(runtime, "r")
    runtime.begin_step(batch)
    step = runtime.begin_cpu_decode("r", _LAYER, None)
    kt = torch.full(
        (_KV_HEADS, _HEAD_DIM), l2_value,
        device=runtime._pools["pending_gpu_k"].device,
        dtype=runtime._pools["pending_gpu_k"].dtype,
    )
    vt = torch.full_like(kt, l2_value + 1.0)
    runtime.append_cpu_candidate("r", _LAYER, 10, kt, vt)
    q = torch.ones(
        _Q_HEADS, _HEAD_DIM,
        device=runtime._pools["query_staging"].device,
        dtype=runtime._pools["query_staging"].dtype,
    )
    runtime.stage_cpu_epoch("r", _LAYER, step, q)
    runtime.finish_step()


def _run_two_cuda_epochs(runtime: SwapAttentionRuntime) -> None:
    _bootstrap_cpu_state(runtime, "r")
    for seq in range(10, 14):
        batch = _batch_context(runtime, "r")
        runtime.begin_step(batch)
        step = runtime.begin_cpu_decode("r", _LAYER, None)
        kt = torch.ones(
            _KV_HEADS, _HEAD_DIM,
            device=runtime._pools["pending_gpu_k"].device,
            dtype=runtime._pools["pending_gpu_k"].dtype,
        )
        vt = kt.clone()
        runtime.append_cpu_candidate("r", _LAYER, seq, kt, vt)
        q = torch.ones(
            _Q_HEADS, _HEAD_DIM,
            device=runtime._pools["query_staging"].device,
            dtype=runtime._pools["query_staging"].dtype,
        )
        runtime.stage_cpu_epoch("r", _LAYER, step, q)
        runtime.finish_step()


# ---------------------------------------------------------------------------
# CUDA transfer tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestCudaTransfers:
    def test_cpu_epoch_round_trips_pinned_query_and_candidates(self):
        runtime = _allocated_cuda_runtime("cpu_async", cadence=1)
        try:
            _bootstrap_cpu_state(runtime, "r")
            query = torch.arange(
                _Q_HEADS * _HEAD_DIM, device="cuda", dtype=torch.float16
            )
            query = query.reshape(_Q_HEADS, _HEAD_DIM)
            key = torch.full(
                (_KV_HEADS, _HEAD_DIM), 3.0, device="cuda", dtype=torch.float16
            )
            value = torch.full_like(key, 5.0)
            _stage_cuda_epoch(runtime, "r", 10, query, key, value)
            task = runtime._staged_cpu_l3_tasks[0]
            task.ready_event.synchronize()
            torch.testing.assert_close(task.batch.query, query.cpu())
            torch.testing.assert_close(task.batch.candidate_k[0], key.cpu())
            torch.testing.assert_close(task.batch.candidate_v[0], value.cpu())
        finally:
            runtime.close()
        _assert_no_worker_leak()

    def test_publication_h2d_is_visible_on_current_stream(self):
        runtime = _allocated_cuda_runtime("cpu_sync", cadence=1)
        _prepare_ready_publication(runtime, l2_value=7.0)
        current = torch.cuda.current_stream()
        runtime.release_cpu_publication("r", _LAYER, 2, current)
        observed = runtime.get_layer_state("r", _LAYER).l2_k.sum()
        assert observed.item() > 0

    def test_cpu_steady_state_transfer_counters_exclude_complete_l3(self):
        runtime = _allocated_cuda_runtime(
            "cpu_sync", cadence=1, metrics=True
        )
        _run_two_cuda_epochs(runtime)
        counters = runtime.snapshot()["counters"]
        assert counters["l3_h2d_bytes"] == 0
        assert counters["l3_d2h_bytes"] == 0
        assert counters["cpu_l3_query_d2h_bytes"] > 0
        assert counters["cpu_l3_candidate_d2h_bytes"] > 0
        assert counters["cpu_l3_publication_h2d_bytes"] > 0


# ---------------------------------------------------------------------------
# CPU L3 epoch coordination tests
# ---------------------------------------------------------------------------


class TestCpuL3FixedBoundary:
    def test_cpu_sync_completes_early_but_releases_only_at_fixed_boundary(self):
        runtime = _allocated_cpu_runtime("cpu_sync", cadence=2)
        _bootstrap_cpu_state(runtime, "r")

        assert _run_cpu_step(runtime, "r", sequence=10) == 1
        assert _run_cpu_step(runtime, "r", sequence=11) == 2
        assert runtime.request_snapshot("r")["outstanding_epoch"] == 0
        before_release = runtime.get_layer_state("r", _LAYER).l2_k.clone()

        assert _run_cpu_step(runtime, "r", sequence=12) == 3
        torch.testing.assert_close(
            runtime.get_layer_state("r", _LAYER).l2_k, before_release
        )
        assert _run_cpu_step(runtime, "r", sequence=13) == 4
        snapshot = runtime.request_snapshot("r")
        assert snapshot["last_applied_epoch"] == 0
        assert not torch.equal(
            runtime.get_layer_state("r", _LAYER).l2_k, before_release
        )

    def test_late_async_publication_drains_at_boundary(self):
        policy_gate = threading.Event()
        runtime = _allocated_cpu_runtime(
            "cpu_async", cadence=2, policy_gate=policy_gate
        )
        try:
            _bootstrap_cpu_state(runtime, "r")
            assert _run_cpu_step(runtime, "r", sequence=10) == 1
            assert _run_cpu_step(runtime, "r", sequence=11) == 2
            assert _run_cpu_step(runtime, "r", sequence=12) == 3

            def release_policy_gate():
                time.sleep(0.05)
                policy_gate.set()

            release = threading.Thread(target=release_policy_gate, daemon=True)
            release.start()
            assert _run_cpu_step(runtime, "r", sequence=13) == 4
            release.join(timeout=1.0)
            assert runtime.snapshot()["counters"]["cpu_l3_sync_drains"] == 1
            assert runtime.request_snapshot("r")["last_applied_epoch"] == 0
        finally:
            policy_gate.set()
            runtime.close()
        _assert_no_worker_leak()


class TestCpuL3RingAndAbort:
    def test_publication_consumes_only_acknowledged_sequences(self):
        runtime = _allocated_cpu_runtime("cpu_sync", cadence=2)
        _bootstrap_cpu_state(runtime, "r")
        for sequence in range(10, 14):
            _run_cpu_step(runtime, "r", sequence=sequence)
        snapshot = runtime.request_snapshot("r")
        assert snapshot["pending_sequences"] == [12, 13]

    def test_injected_mid_epoch_overflow_fails_closed(self):
        runtime = _allocated_cpu_runtime("cpu_sync", cadence=2, capacity=6)
        _bootstrap_cpu_state(runtime, "r")
        epoch = runtime._cpu_l3_epochs[runtime.current_key("r", _LAYER)]
        epoch.ring_size = 6
        with pytest.raises(RuntimeError, match="pending ring overflow"):
            _append_candidate(runtime, "r", sequence=10)

    def test_candidate_sequence_discontinuity_fails_closed(self):
        runtime = _allocated_cpu_runtime("cpu_sync", cadence=2)
        _bootstrap_cpu_state(runtime, "r")
        _append_candidate(runtime, "r", sequence=10)
        with pytest.raises(RuntimeError, match="negative candidate sequence"):
            _append_candidate(runtime, "r", sequence=-1)

    def test_abort_restores_ring_metadata_and_discards_staged_task(self):
        runtime = _allocated_cpu_runtime("cpu_async", cadence=1)
        try:
            _bootstrap_cpu_state(runtime, "r")
            runtime.begin_step(_batch_context(runtime, "r"))
            _append_candidate(runtime, "r", sequence=10)
            runtime.stage_cpu_epoch("r", _LAYER, 1, _query())
            runtime.abort_step()
            snapshot = runtime.request_snapshot("r")
            assert snapshot["pending_sequences"] == []
            assert snapshot["outstanding_epoch"] is None
            assert runtime.snapshot()["counters"]["cpu_l3_tasks_submitted"] == 0
        finally:
            runtime.close()
        _assert_no_worker_leak()

    def test_two_request_staging_preserves_fifo_order(self):
        runtime = _allocated_cpu_runtime("cpu_async", cadence=1)
        try:
            _bootstrap_cpu_state(runtime, "r1")
            _bootstrap_cpu_state(runtime, "r2")

            batch_ctx = SwapAttentionBatchContext(
                req_ids=("r1", "r2"),
                query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
                num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
                num_computed_tokens=np.array([5, 5], dtype=np.int32),
                prefill_lens=np.array([5, 5], dtype=np.int32),
                is_prefilling=np.array([False, False]),
                runtime=runtime,
            )
            runtime.begin_step(batch_ctx)
            assert runtime.begin_cpu_decode("r1", _LAYER, None) == 1
            _append_candidate(runtime, "r1", sequence=10)
            assert runtime.begin_cpu_decode("r2", _LAYER, None) == 1
            _append_candidate(runtime, "r2", sequence=10)
            runtime.stage_cpu_epoch("r1", _LAYER, 1, _query())
            runtime.stage_cpu_epoch("r2", _LAYER, 1, _query())
            runtime.finish_step()

            snap1 = runtime.request_snapshot("r1")
            snap2 = runtime.request_snapshot("r2")
            assert snap1["outstanding_epoch"] == 0
            assert snap2["outstanding_epoch"] == 0

            assert _run_cpu_step(runtime, "r1", sequence=11) == 2
            assert _run_cpu_step(runtime, "r2", sequence=11) == 2
            assert runtime.request_snapshot("r1")["last_applied_epoch"] == 0
            assert runtime.request_snapshot("r2")["last_applied_epoch"] == 0
        finally:
            runtime.close()
        _assert_no_worker_leak()


# ---------------------------------------------------------------------------
# CPU metrics drain tests
# ---------------------------------------------------------------------------


class TestCpuMetricsDrain:
    def test_cpu_metrics_are_none_when_disabled(self):
        runtime = _allocated_cpu_runtime("cpu_sync", cadence=2, metrics=False)
        runtime.increment_counter("cpu_l3_tasks_submitted")
        assert runtime.snapshot()["counters"] is None
        assert runtime.snapshot_and_drain_counter_deltas() is None

    def test_counter_deltas_drain_once_when_enabled(self):
        runtime = _allocated_cpu_runtime("cpu_sync", cadence=2, metrics=True)
        runtime.increment_counter("cpu_l3_tasks_submitted", 3)
        deltas = runtime.snapshot_and_drain_counter_deltas()
        assert deltas["cpu_l3_tasks_submitted"] == 3
        deltas2 = runtime.snapshot_and_drain_counter_deltas()
        assert deltas2.get("cpu_l3_tasks_submitted", 0) == 0
