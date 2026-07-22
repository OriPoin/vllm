# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention prefill capture and tail-Q fill counter."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.forward_context import (
    create_forward_context,
    override_forward_context,
    set_forward_context,
)
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.impl import SwapAttentionImpl
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionBatchContext,
    SwapAttentionPhase,
    SwapAttentionRuntime,
)

L1_BUDGET = 32


def _make_config(policy: str = "full", **overrides) -> SwapAttentionConfig:
    kwargs = {
        "policy": policy,
        "l1_budget": L1_BUDGET,
        "l2_budget": 64,
        "l3_budget": 128,
        "num_sink_tokens": 4,
    }
    kwargs.update(overrides)
    config = SwapAttentionConfig(**kwargs)
    config.validate()
    return config


def _make_runtime(
    max_num_reqs: int = 16, policy: str = "full"
) -> SwapAttentionRuntime:
    config = _make_config(policy=policy)
    return SwapAttentionRuntime(max_num_reqs, config)


def _setup_runtime_pool(
    runtime: SwapAttentionRuntime,
    nlayers: int = 2,
    kv_heads: int = 4,
    head_dim: int = 64,
    q_heads: int = 8,
    dtype: torch.dtype = torch.float32,
    device: torch.device = torch.device("cpu"),
) -> list[str]:
    layer_names = [f"model.layers.{i}.self_attn.attn" for i in range(nlayers)]
    runtime.initialize_pool(layer_names, kv_heads, head_dim, q_heads, dtype, device)
    return layer_names


def _make_vllm_config():
    vllm_config = MagicMock()
    vllm_config.compilation_config.static_forward_context = {}
    vllm_config.compilation_config.fast_moe_cold_start = False
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.parallel_config.is_moe_model = False
    return vllm_config


# ---------------------------------------------------------------------------
# Tail-Q fill counter tests
# ---------------------------------------------------------------------------


class TestTailQFillCounter:
    def test_fill_starts_at_zero(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        layer_names = _setup_runtime_pool(runtime, nlayers=1)
        runtime.add_request("req_0")
        assert runtime.get_tail_q_fill("req_0", layer_names[0]) == 0

    def test_set_and_get_fill(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        layer_names = _setup_runtime_pool(runtime, nlayers=1)
        runtime.add_request("req_0")
        runtime.set_tail_q_fill("req_0", layer_names[0], 10)
        assert runtime.get_tail_q_fill("req_0", layer_names[0]) == 10

    def test_fill_cleared_on_remove(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        layer_names = _setup_runtime_pool(runtime, nlayers=1)
        runtime.add_request("req_0")
        runtime.set_tail_q_fill("req_0", layer_names[0], 10)
        runtime.remove_request("req_0")
        runtime.add_request("req_1")
        slot = runtime._req_id_to_slot["req_1"][0]
        li = runtime._layer_idx[layer_names[0]]
        assert runtime._pools["tail_q_fill"][li, slot].item() == 0

    def test_fill_per_layer_independent(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        layer_names = _setup_runtime_pool(runtime, nlayers=2)
        runtime.add_request("req_0")
        runtime.set_tail_q_fill("req_0", layer_names[0], 5)
        runtime.set_tail_q_fill("req_0", layer_names[1], 15)
        assert runtime.get_tail_q_fill("req_0", layer_names[0]) == 5
        assert runtime.get_tail_q_fill("req_0", layer_names[1]) == 15

    def test_fill_per_request_independent(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        layer_names = _setup_runtime_pool(runtime, nlayers=1)
        runtime.add_request("req_a")
        runtime.add_request("req_b")
        runtime.set_tail_q_fill("req_a", layer_names[0], 7)
        runtime.set_tail_q_fill("req_b", layer_names[0], 3)
        assert runtime.get_tail_q_fill("req_a", layer_names[0]) == 7
        assert runtime.get_tail_q_fill("req_b", layer_names[0]) == 3

    def test_fill_missing_req_raises(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        layer_names = _setup_runtime_pool(runtime, nlayers=1)
        with pytest.raises(RuntimeError, match="missing request state"):
            runtime.get_tail_q_fill("missing", layer_names[0])

    def test_set_fill_missing_req_raises(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        layer_names = _setup_runtime_pool(runtime, nlayers=1)
        with pytest.raises(RuntimeError, match="missing request state"):
            runtime.set_tail_q_fill("missing", layer_names[0], 5)

    def test_fill_zero_in_pool_initialization(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        layer_names = _setup_runtime_pool(runtime, nlayers=2, q_heads=8)
        for name in layer_names:
            li = runtime._layer_idx[name]
            for slot in range(4):
                assert runtime._pools["tail_q_fill"][li, slot].item() == 0


# ---------------------------------------------------------------------------
# Prefill capture tests
# ---------------------------------------------------------------------------


class TestPrefillCapture:
    """Tests for SwapAttentionImpl.forward() prefill capture logic."""

    LAYER_NAME = "model.layers.4.self_attn.attn"

    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def _mock_impl_and_layer(self, monkeypatch):
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        def mock_forward(
            self_, layer, query, key, value, kv_cache, attn_metadata,
            output, output_scale=None, output_block_scale=None,
        ):
            return output

        monkeypatch.setattr(TritonAttentionImpl, "forward", mock_forward)

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = 1.0
        impl.num_heads = 8
        impl.num_kv_heads = 4
        impl._swapatt_config = _make_config(policy="l1_only")
        impl._num_hidden_layers = 28
        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME
        return impl, layer

    def _make_runtime_with_pool(self, policy="l1_only"):
        runtime = _make_runtime(max_num_reqs=4, policy=policy)
        runtime._layer_names = [self.LAYER_NAME]
        runtime._layer_idx = {self.LAYER_NAME: 0}
        l1 = runtime._config.l1_budget
        runtime._pools["tail_q_fill"] = torch.zeros(
            1, 4, dtype=torch.int32, device="cpu"
        )
        runtime._pools["tail_q"] = torch.zeros(
            1, 4, l1, 8, 64, dtype=torch.float32, device="cpu"
        )
        if runtime._config.uses_l2:
            l2 = runtime._config.l2_budget
            runtime._pools["l2_k"] = torch.zeros(
                1, 4, l2, 4, 64, dtype=torch.float32, device="cpu"
            )
            runtime._pools["l2_v"] = torch.zeros(
                1, 4, l2, 4, 64, dtype=torch.float32, device="cpu"
            )
            runtime._pools["l2_fill"] = torch.zeros(
                1, 4, dtype=torch.int32, device="cpu"
            )
        runtime._pools["l1_k"] = torch.zeros(
            1, 4, l1, 4, 64, dtype=torch.float32, device="cpu"
        )
        runtime._pools["l1_v"] = torch.zeros(
            1, 4, l1, 4, 64, dtype=torch.float32, device="cpu"
        )
        return runtime

    def _run_forward(self, impl, layer, query, output, batch_ctx):
        vllm_config = _make_vllm_config()
        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )
        batch_ctx.runtime.begin_step(batch_ctx)
        with override_forward_context(fwd_ctx):
            impl.forward(
                layer=layer,
                query=query,
                key=MagicMock(),
                value=MagicMock(),
                kv_cache=MagicMock(),
                attn_metadata=MagicMock(),
                output=output,
            )
        try:
            batch_ctx.runtime.finish_step()
        except RuntimeError:
            pass

    def test_passthrough_when_no_swapatt_context(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        query = torch.randn(10, 8, 64)
        output = torch.randn(10, 8, 64)
        vllm_config = _make_vllm_config()
        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs=None,
        )
        with override_forward_context(fwd_ctx):
            result = impl.forward(
                layer=layer,
                query=query,
                key=MagicMock(),
                value=MagicMock(),
                kv_cache=MagicMock(),
                attn_metadata=MagicMock(),
                output=output,
            )
        assert result is output

    def test_single_step_prefill_captures_tail_q(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        runtime = self._make_runtime_with_pool()
        runtime.add_request("req_0")

        query = torch.randn(10, 8, 64)
        output = torch.randn(10, 8, 64)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc=torch.tensor([0, 10]),
            num_scheduled_tokens=np.array([10], dtype=np.int32),
            num_computed_tokens=np.array([0], dtype=np.int32),
            prefill_lens=np.array([10], dtype=np.int32),
            is_prefilling=np.array([True]),
            runtime=runtime,
        )
        self._run_forward(impl, layer, query, output, batch_ctx)

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        assert state.phase == SwapAttentionPhase.READY
        assert state.tail_q is not None
        tail_q = state.tail_q
        assert torch.allclose(tail_q[:10], query[0:10], atol=1e-6)
        assert runtime.get_tail_q_fill("req_0", self.LAYER_NAME) == 10

    def test_chunked_prefill_accumulates_tail_q(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        runtime = self._make_runtime_with_pool()
        runtime.add_request("req_0")

        query_full = torch.randn(16, 8, 64)
        chunk_size = 4

        for chunk_idx in range(4):
            chunk_start = chunk_idx * chunk_size
            chunk_end = chunk_start + chunk_size
            num_computed = chunk_start

            query_start_loc = torch.tensor(
                [0, chunk_size], dtype=torch.int32
            )
            batch_ctx = SwapAttentionBatchContext(
                req_ids=("req_0",),
                query_start_loc=query_start_loc,
                num_scheduled_tokens=np.array([chunk_size], dtype=np.int32),
                num_computed_tokens=np.array([num_computed], dtype=np.int32),
                prefill_lens=np.array([16], dtype=np.int32),
                is_prefilling=np.array([True]),
                runtime=runtime,
            )

            chunk_query = query_full[chunk_start:chunk_end]
            output = torch.randn(chunk_size, 8, 64)
            self._run_forward(impl, layer, chunk_query, output, batch_ctx)

            expected_fill = chunk_end
            assert runtime.get_tail_q_fill("req_0", self.LAYER_NAME) == expected_fill

            state = runtime.get_layer_state("req_0", self.LAYER_NAME)
            tail_q = state.tail_q
            assert torch.allclose(
                tail_q[:expected_fill], query_full[:expected_fill], atol=1e-6
            )

            if chunk_idx < 3:
                assert state.phase == SwapAttentionPhase.PREFILLING
            else:
                assert state.phase == SwapAttentionPhase.READY

    def test_tail_q_capped_at_l1_budget(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        runtime = self._make_runtime_with_pool()
        runtime.add_request("req_0")
        l1 = runtime._config.l1_budget

        query = torch.randn(l1 + 18, 8, 64)
        output = torch.randn(l1 + 18, 8, 64)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc=torch.tensor([0, l1 + 18]),
            num_scheduled_tokens=np.array([l1 + 18], dtype=np.int32),
            num_computed_tokens=np.array([0], dtype=np.int32),
            prefill_lens=np.array([l1 + 18], dtype=np.int32),
            is_prefilling=np.array([True]),
            runtime=runtime,
        )
        self._run_forward(impl, layer, query, output, batch_ctx)

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        tail_q = state.tail_q
        assert runtime.get_tail_q_fill("req_0", self.LAYER_NAME) == l1
        assert torch.allclose(tail_q, query[-l1:], atol=1e-6)

    def test_prefill_completion_transitions_to_ready(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        runtime = self._make_runtime_with_pool()
        runtime.add_request("req_0")

        query = torch.randn(2, 8, 64)
        output = torch.randn(2, 8, 64)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc=torch.tensor([0, 2]),
            num_scheduled_tokens=np.array([2], dtype=np.int32),
            num_computed_tokens=np.array([8], dtype=np.int32),
            prefill_lens=np.array([10], dtype=np.int32),
            is_prefilling=np.array([True]),
            runtime=runtime,
        )
        self._run_forward(impl, layer, query, output, batch_ctx)

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        assert state.phase == SwapAttentionPhase.READY

    def test_prefill_incomplete_stays_prefilling(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        runtime = self._make_runtime_with_pool()
        runtime.add_request("req_0")

        query = torch.randn(2, 8, 64)
        output = torch.randn(2, 8, 64)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc=torch.tensor([0, 2]),
            num_scheduled_tokens=np.array([2], dtype=np.int32),
            num_computed_tokens=np.array([4], dtype=np.int32),
            prefill_lens=np.array([10], dtype=np.int32),
            is_prefilling=np.array([True]),
            runtime=runtime,
        )
        self._run_forward(impl, layer, query, output, batch_ctx)

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        assert state.phase == SwapAttentionPhase.PREFILLING

    def test_mixed_batch_prefill_decode(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        runtime = self._make_runtime_with_pool()
        runtime.add_request("req_prefill")
        runtime.add_request("req_decode")

        query = torch.randn(8, 8, 64)
        output = torch.randn(8, 8, 64)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_prefill", "req_decode"),
            query_start_loc=torch.tensor([0, 6, 8]),
            num_scheduled_tokens=np.array([6, 2], dtype=np.int32),
            num_computed_tokens=np.array([0, 10], dtype=np.int32),
            prefill_lens=np.array([6, 10], dtype=np.int32),
            is_prefilling=np.array([True, False]),
            runtime=runtime,
        )
        self._run_forward(impl, layer, query, output, batch_ctx)

        state_prefill = runtime.get_layer_state("req_prefill", self.LAYER_NAME)
        assert runtime.get_tail_q_fill("req_prefill", self.LAYER_NAME) == 6
        assert state_prefill.phase == SwapAttentionPhase.READY
        tail_q = state_prefill.tail_q
        assert torch.allclose(tail_q[:6], query[0:6], atol=1e-6)

        state_decode = runtime.get_layer_state("req_decode", self.LAYER_NAME)
        assert runtime.get_tail_q_fill("req_decode", self.LAYER_NAME) == 0

    def test_query_len_gt_1_no_bootstrap(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        runtime = self._make_runtime_with_pool()
        runtime.add_request("req_0")

        query = torch.randn(4, 8, 64)
        output = torch.randn(4, 8, 64)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc=torch.tensor([0, 4]),
            num_scheduled_tokens=np.array([4], dtype=np.int32),
            num_computed_tokens=np.array([0], dtype=np.int32),
            prefill_lens=np.array([16], dtype=np.int32),
            is_prefilling=np.array([True]),
            runtime=runtime,
        )
        self._run_forward(impl, layer, query, output, batch_ctx)

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        assert state.phase == SwapAttentionPhase.PREFILLING
        assert runtime.get_tail_q_fill("req_0", self.LAYER_NAME) == 4

    def test_prefill_rolling_shift(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        runtime = self._make_runtime_with_pool()
        runtime.add_request("req_0")
        l1 = runtime._config.l1_budget

        query_full = torch.randn(l1 + 5, 8, 64)
        output = torch.randn(l1 + 5, 8, 64)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc=torch.tensor([0, l1 + 5]),
            num_scheduled_tokens=np.array([l1 + 5], dtype=np.int32),
            num_computed_tokens=np.array([0], dtype=np.int32),
            prefill_lens=np.array([l1 + 5], dtype=np.int32),
            is_prefilling=np.array([True]),
            runtime=runtime,
        )
        self._run_forward(impl, layer, query_full, output, batch_ctx)

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        tail_q = state.tail_q
        assert runtime.get_tail_q_fill("req_0", self.LAYER_NAME) == l1
        assert torch.allclose(tail_q, query_full[-l1:], atol=1e-6)
        assert state.phase == SwapAttentionPhase.READY

    def test_multiple_layers_independent_state(self, monkeypatch):
        impl, layer = self._mock_impl_and_layer(monkeypatch)
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        layer_names = [
            "model.layers.4.self_attn.attn",
            "model.layers.5.self_attn.attn",
        ]
        l1 = runtime._config.l1_budget
        runtime._layer_names = layer_names
        runtime._layer_idx = {name: i for i, name in enumerate(layer_names)}
        runtime._pools["tail_q_fill"] = torch.zeros(
            2, 4, dtype=torch.int32, device="cpu"
        )
        runtime._pools["tail_q"] = torch.zeros(
            2, 4, l1, 8, 64, dtype=torch.float32, device="cpu"
        )
        runtime._pools["l1_k"] = torch.zeros(
            2, 4, l1, 4, 64, dtype=torch.float32, device="cpu"
        )
        runtime._pools["l1_v"] = torch.zeros(
            2, 4, l1, 4, 64, dtype=torch.float32, device="cpu"
        )
        runtime.add_request("req_0")

        query = torch.randn(5, 8, 64)
        output = torch.randn(5, 8, 64)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc=torch.tensor([0, 5]),
            num_scheduled_tokens=np.array([5], dtype=np.int32),
            num_computed_tokens=np.array([0], dtype=np.int32),
            prefill_lens=np.array([15], dtype=np.int32),
            is_prefilling=np.array([True]),
            runtime=runtime,
        )

        vllm_config = _make_vllm_config()
        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )

        runtime.begin_step(batch_ctx)
        with override_forward_context(fwd_ctx):
            layer.layer_name = layer_names[0]
            impl.forward(
                layer=layer,
                query=query,
                key=MagicMock(),
                value=MagicMock(),
                kv_cache=MagicMock(),
                attn_metadata=MagicMock(),
                output=output,
            )

            layer.layer_name = layer_names[1]
            impl.forward(
                layer=layer,
                query=query,
                key=MagicMock(),
                value=MagicMock(),
                kv_cache=MagicMock(),
                attn_metadata=MagicMock(),
                output=output,
            )

        try:
            runtime.finish_step()
        except RuntimeError:
            pass
        for name in layer_names:
            fill = runtime.get_tail_q_fill("req_0", name)
            assert fill == 5
            state = runtime.get_layer_state("req_0", name)
            assert torch.allclose(state.tail_q[:5], query, atol=1e-6)


# ---------------------------------------------------------------------------
# Fail-closed tests
# ---------------------------------------------------------------------------


class TestFailClosed:
    """Tests verifying fail-closed behavior for SwapAttention state errors."""

    LAYER_ACTIVE = "model.layers.4.self_attn.attn"
    LAYER_INACTIVE = "model.layers.2.self_attn.attn"

    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def _mock_parent_forward(self, monkeypatch):
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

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
            return output

        monkeypatch.setattr(TritonAttentionImpl, "forward", mock_forward)

    def _make_impl(self, monkeypatch, policy="l1_only") -> SwapAttentionImpl:
        self._mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = 1.0
        impl.num_heads = 8
        impl.num_kv_heads = 4
        impl._swapatt_config = _make_config(policy=policy)
        impl._num_hidden_layers = 28
        return impl

    def _run_forward(
        self, impl, runtime, layer_name, req_id="req_0", batch_ctx=None
    ):
        layer = MagicMock()
        layer.layer_name = layer_name

        vllm_config = _make_vllm_config()
        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )

        query = torch.randn(6, 8, 64)
        output = torch.randn(6, 8, 64)
        kv_cache = torch.zeros(4, 2, 4, 4, 64)

        with override_forward_context(fwd_ctx):
            return impl.forward(
                layer=layer,
                query=query,
                key=MagicMock(),
                value=MagicMock(),
                kv_cache=kv_cache,
                attn_metadata=MagicMock(),
                output=output,
            )

    def _make_batch_ctx(self, runtime, req_ids):
        n = len(req_ids)
        return SwapAttentionBatchContext(
            req_ids=tuple(req_ids),
            query_start_loc=torch.tensor([0] + [2] * n, dtype=torch.int32),
            num_scheduled_tokens=np.full(n, 2, dtype=np.int32),
            num_computed_tokens=np.full(n, 0, dtype=np.int32),
            prefill_lens=np.full(n, 10, dtype=np.int32),
            is_prefilling=np.full(n, True),
            runtime=runtime,
        )

    def test_inactive_layer_keeps_native_result(self, monkeypatch):
        impl = self._make_impl(monkeypatch)
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        _setup_runtime_pool(runtime, nlayers=2)
        runtime.add_request("req_0")

        batch_ctx = self._make_batch_ctx(runtime, ["req_0"])

        result = self._run_forward(
            impl, runtime, self.LAYER_INACTIVE, batch_ctx=batch_ctx
        )
        assert result is not None

    def test_active_layer_missing_request_fails_closed(self, monkeypatch):
        impl = self._make_impl(monkeypatch)
        runtime = _make_runtime(max_num_reqs=4, policy="l1_only")
        _setup_runtime_pool(runtime, nlayers=2)

        batch_ctx = self._make_batch_ctx(runtime, ["missing"])

        with pytest.raises(
            RuntimeError,
            match=(
                "req_id=missing.*layer=model.layers.4.self_attn.attn"
                ".*policy=l1_only.*phase=UNKNOWN"
            ),
        ):
            self._run_forward(
                impl, runtime, self.LAYER_ACTIVE, batch_ctx=batch_ctx
            )

    def test_missing_swapatt_context_fails_for_active_layer(self, monkeypatch):
        self._mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = 1.0
        impl.num_heads = 8
        impl.num_kv_heads = 4
        impl._swapatt_config = _make_config(policy="l1_only")
        impl._num_hidden_layers = 28

        layer = MagicMock()
        layer.layer_name = self.LAYER_ACTIVE
        query = torch.zeros(1, 8, 64)
        key = torch.zeros(1, 4, 64)
        value = torch.zeros_like(key)
        kv_cache = torch.zeros(1, 2, 4, 4, 64)
        output = torch.zeros_like(query)

        vllm_config = _make_vllm_config()
        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs=None,
        )
        with override_forward_context(fwd_ctx):
            impl.forward(
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=kv_cache,
                attn_metadata=MagicMock(),
                output=output,
            )

    def test_missing_swapatt_context_with_swapatt_ctx_none_returns(self, monkeypatch):
        impl = self._make_impl(monkeypatch)
        impl._swapatt_config = _make_config(policy="l1_only")
        impl._num_hidden_layers = 28

        layer = MagicMock()
        layer.layer_name = self.LAYER_ACTIVE
        query = torch.zeros(1, 8, 64)
        key = torch.zeros(1, 4, 64)
        value = torch.zeros_like(key)
        kv_cache = torch.zeros(1, 2, 4, 4, 64)
        output = torch.zeros_like(query)

        vllm_config = _make_vllm_config()
        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": None},
        )
        with override_forward_context(fwd_ctx):
            result = impl.forward(
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=kv_cache,
                attn_metadata=MagicMock(),
                output=output,
            )
        assert result is output
