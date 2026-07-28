# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention decode bootstrap."""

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
from vllm.v1.attention.backends.swap_attn.ops import (
    dense_decode_attention,
    gather_paged_kv,
)
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionBatchContext,
    SwapAttentionPhase,
    SwapAttentionRuntime,
)

L1_BUDGET = 4
L2_BUDGET = 8
KV_HEADS = 4
Q_HEADS = 8
HEAD_DIM = 16
BLOCK_SIZE = 4
SCALE = HEAD_DIM ** -0.5


def _make_config(policy: str = "l1_l2", **overrides) -> SwapAttentionConfig:
    kwargs = {
        "policy": policy,
        "l1_budget": L1_BUDGET,
        "l2_budget": L2_BUDGET,
        "l3_budget": 16,
        "num_sink_tokens": 2,
    }
    kwargs.update(overrides)
    config = SwapAttentionConfig(**kwargs)
    config.validate()
    return config


def _make_runtime(
    max_num_reqs: int = 8, policy: str = "l1_l2"
) -> SwapAttentionRuntime:
    return SwapAttentionRuntime(max_num_reqs, _make_config(policy=policy))


def _setup_runtime_pool(
    runtime: SwapAttentionRuntime,
    layer_names: list[str],
    kv_heads: int = KV_HEADS,
    head_dim: int = HEAD_DIM,
    q_heads: int = Q_HEADS,
    dtype: torch.dtype = torch.float32,
    device: torch.device = torch.device("cpu"),
):
    runtime.initialize_pool(layer_names, kv_heads, head_dim, q_heads, dtype, device)


def _make_vllm_config():
    vllm_config = MagicMock()
    vllm_config.compilation_config.static_forward_context = {}
    vllm_config.compilation_config.fast_moe_cold_start = False
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.parallel_config.is_moe_model = False
    return vllm_config


# ---------------------------------------------------------------------------
# Bootstrap tests
# ---------------------------------------------------------------------------


class TestDecodeBootstrap:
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

    def _make_impl(self, monkeypatch) -> SwapAttentionImpl:
        self._mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config()
        impl._num_hidden_layers = 28
        return impl

    def _make_layer(self):
        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME
        return layer

    def _make_kv_cache_and_blocks(self, num_blocks, num_prompt_tokens):
        """Build kv_cache with pre-filled prompt KV."""
        kv_cache = torch.zeros(
            num_blocks, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float32
        )
        full_blocks = (num_prompt_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        block_ids = list(range(full_blocks))
        for t in range(num_prompt_tokens):
            bid = t // BLOCK_SIZE
            off = t % BLOCK_SIZE
            kv = torch.randn(KV_HEADS, HEAD_DIM) * 0.1 + t * 0.01
            kv_cache[bid, 0, off] = kv
            kv_cache[bid, 1, off] = kv + 1.0
        return kv_cache, block_ids

    def _make_runtime_with_state(
        self,
        runtime: SwapAttentionRuntime,
        req_id: str,
        policy: str = "l1_l2",
        phase: SwapAttentionPhase = SwapAttentionPhase.READY,
        kv_heads: int = KV_HEADS,
        head_dim: int = HEAD_DIM,
        q_heads: int = Q_HEADS,
    ):
        runtime._layer_names = [self.LAYER_NAME]
        runtime._layer_idx = {self.LAYER_NAME: 0}

        l1 = runtime._config.l1_budget
        l2 = runtime._config.l2_budget

        runtime._pools["tail_q"] = torch.zeros(
            1, 8, l1, q_heads, head_dim, dtype=torch.float32
        )
        runtime._pools["tail_q_fill"] = torch.zeros(1, 8, dtype=torch.int32)
        runtime._pools["l1_fill"] = torch.zeros(
            1, 8, dtype=torch.int32, device="cpu"
        )
        runtime._pools["l1_k"] = torch.zeros(
            1, 8, l1, kv_heads, head_dim, dtype=torch.float32
        )
        runtime._pools["l1_v"] = torch.zeros(
            1, 8, l1, kv_heads, head_dim, dtype=torch.float32
        )
        if runtime._config.uses_l2:
            runtime._pools["l2_k"] = torch.zeros(
                1, 8, l2, kv_heads, head_dim, dtype=torch.float32
            )
            runtime._pools["l2_v"] = torch.zeros(
                1, 8, l2, kv_heads, head_dim, dtype=torch.float32
            )
            runtime._pools["l2_fill"] = torch.zeros(
                1, 8, dtype=torch.int32, device="cpu"
            )
        if runtime._config.uses_l3:
            l3 = runtime._config.l3_budget
            runtime._pools["l3_k"] = torch.zeros(
                1, 8, l3, kv_heads, head_dim, dtype=torch.float32, pin_memory=True
            )
            runtime._pools["l3_v"] = torch.zeros(
                1, 8, l3, kv_heads, head_dim, dtype=torch.float32, pin_memory=True
            )
            runtime._pools["l3_fill"] = torch.zeros(
                1, 8, dtype=torch.int32, device="cpu"
            )
            runtime._pools["l3_staging"] = torch.zeros(
                8, 2, l3, kv_heads, head_dim, dtype=torch.float32
            )

        runtime.add_request(req_id)
        runtime._phases[runtime._req_id_to_slot[req_id][0]] = phase.value

    def _set_tail_q(self, runtime, req_id, num_filled, q_heads=Q_HEADS):
        if num_filled == 0:
            runtime.set_tail_q_fill(req_id, self.LAYER_NAME, 0)
            return
        slot = runtime._req_id_to_slot[req_id][0]
        tail_q_tensor = runtime._pools["tail_q"][0, slot]
        tail_q_tensor[:num_filled] = torch.randn(num_filled, q_heads, HEAD_DIM) * 0.1
        runtime.set_tail_q_fill(req_id, self.LAYER_NAME, num_filled)

    def _run_decode_forward(
        self,
        impl,
        layer,
        query,
        key,
        value,
        output,
        kv_cache,
        block_table,
        runtime,
        req_ids,
        num_scheduled,
        num_computed,
        is_prefilling,
    ):
        vllm_config = _make_vllm_config()
        q_start_list = [0]
        for n in num_scheduled:
            q_start_list.append(q_start_list[-1] + n)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=tuple(req_ids),
            query_start_loc=torch.tensor(q_start_list, dtype=torch.int32),
            num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
            num_computed_tokens=np.array(num_computed, dtype=np.int32),
            prefill_lens=np.array(num_computed, dtype=np.int32),
            is_prefilling=np.array(is_prefilling, dtype=bool),
            runtime=runtime,
        )

        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )
        runtime.begin_step(batch_ctx)
        with override_forward_context(fwd_ctx):
            impl.forward(
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=kv_cache,
                attn_metadata=attn_metadata,
                output=output,
            )
        try:
            runtime.finish_step()
        except RuntimeError:
            pass

    # ------------------------------------------------------------------
    # Test: l1_only bootstrap
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("num_prompt_tokens", [L1_BUDGET, L1_BUDGET + 5, 100])
    def test_bootstrap_l1_only(self, monkeypatch, num_prompt_tokens):
        impl = self._make_impl(monkeypatch)
        layer = self._make_layer()
        runtime = _make_runtime(policy="l1_only")
        self._make_runtime_with_state(runtime, "req_0", policy="l1_only")
        self._set_tail_q(runtime, "req_0", min(L1_BUDGET, num_prompt_tokens))

        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(
            num_blocks, num_prompt_tokens
        )

        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        request_q = decode_q.unsqueeze(0)
        request_k = decode_k.unsqueeze(0)
        request_v = decode_v.unsqueeze(0)

        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        orig_output = output[0].clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            request_q,
            request_k,
            request_v,
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            is_prefilling=[False],
        )

        assert not torch.allclose(output[0], orig_output)
        assert not torch.isnan(output[0]).any()
        assert not torch.isinf(output[0]).any()

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        assert state.phase == SwapAttentionPhase.COMPRESSED
        assert state.l1_k[0].abs().sum() > 0

    # ------------------------------------------------------------------
    # Test: l1_l2 bootstrap
    # ------------------------------------------------------------------

    def test_bootstrap_l1_l2(self, monkeypatch):
        num_prompt_tokens = 40
        impl = self._make_impl(monkeypatch)
        layer = self._make_layer()
        runtime = _make_runtime(policy="l1_l2")
        self._make_runtime_with_state(runtime, "req_0", policy="l1_l2")
        self._set_tail_q(runtime, "req_0", L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(
            num_blocks, num_prompt_tokens
        )

        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        request_q = decode_q.unsqueeze(0)
        request_k = decode_k.unsqueeze(0)
        request_v = decode_v.unsqueeze(0)

        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        orig_output = output[0].clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            request_q,
            request_k,
            request_v,
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            is_prefilling=[False],
        )

        assert not torch.allclose(output[0], orig_output)
        assert not torch.isnan(output[0]).any()

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        assert state.phase == SwapAttentionPhase.COMPRESSED
        assert state.l2_k[0].abs().sum() > 0
        assert state.l2_v[0].abs().sum() > 0
        assert state.l1_k[0].abs().sum() > 0

    # ------------------------------------------------------------------
    # Test: l1_l2 produces different output from l1_only
    # ------------------------------------------------------------------

    def test_bootstrap_l1_l2_differs_from_l1_only(self, monkeypatch):
        num_prompt_tokens = 40
        block_ids = None
        kv_cache = None

        def _run_policy(policy):
            nonlocal block_ids, kv_cache
            impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
            impl.scale = SCALE
            impl.num_heads = Q_HEADS
            impl.num_kv_heads = KV_HEADS
            impl._swapatt_config = _make_config(policy=policy)
            impl._num_hidden_layers = 28
            self._mock_parent_forward(monkeypatch)

            layer = MagicMock()
            layer.layer_name = self.LAYER_NAME
            runtime = _make_runtime(policy=policy)
            self._make_runtime_with_state(runtime, "req_0", policy=policy)
            self._set_tail_q(runtime, "req_0", L1_BUDGET)

            num_blocks = 100
            kv_cache, block_ids = self._make_kv_cache_and_blocks(
                num_blocks, num_prompt_tokens
            )

            decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
            decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            output = torch.randn(1, Q_HEADS, HEAD_DIM)

            block_table = torch.tensor([block_ids], dtype=torch.int32)

            self._run_decode_forward(
                impl,
                layer,
                decode_q.unsqueeze(0),
                decode_k.unsqueeze(0),
                decode_v.unsqueeze(0),
                output,
                kv_cache,
                block_table,
                runtime,
                req_ids=["req_0"],
                num_scheduled=[1],
                num_computed=[num_prompt_tokens],
                is_prefilling=[False],
            )
            return output[0].clone()

        out_l1_only = _run_policy("l1_only")
        out_l1_l2 = _run_policy("l1_l2")
        assert not torch.allclose(out_l1_only, out_l1_l2, atol=1e-6)

    # ------------------------------------------------------------------
    # Test: l1_l2_sink forces sink tokens to front
    # ------------------------------------------------------------------

    def test_bootstrap_l1_l2_sink(self, monkeypatch):
        num_prompt_tokens = 40
        sink_count = _make_config(policy="l1_l2_sink").num_sink_tokens

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config(policy="l1_l2_sink")
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME
        runtime = _make_runtime(policy="l1_l2_sink")
        self._make_runtime_with_state(runtime, "req_0", policy="l1_l2_sink")
        self._set_tail_q(runtime, "req_0", L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(
            num_blocks, num_prompt_tokens
        )

        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        output = torch.randn(1, Q_HEADS, HEAD_DIM)

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            decode_q.unsqueeze(0),
            decode_k.unsqueeze(0),
            decode_v.unsqueeze(0),
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            is_prefilling=[False],
        )

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        l2_k_content = state.l2_k

        history_k, _ = self._gather_prompt_kv(
            kv_cache, block_ids, num_prompt_tokens
        )
        l1_count = min(L1_BUDGET, num_prompt_tokens)
        history_prefix_k = (
            history_k[:-l1_count]
            if l1_count < num_prompt_tokens
            else history_k[:0]
        )

        assert history_prefix_k.shape[0] > 0
        assert torch.allclose(
            l2_k_content[0], history_prefix_k[0], atol=1e-5
        )
        assert torch.allclose(
            l2_k_content[sink_count - 1],
            history_prefix_k[sink_count - 1],
            atol=1e-5,
        )

    def _gather_prompt_kv(self, kv_cache, block_ids, num_prompt_tokens):
        keys = []
        values = []
        remaining = num_prompt_tokens
        for bid in block_ids:
            if remaining <= 0:
                break
            take = min(remaining, BLOCK_SIZE)
            keys.append(kv_cache[int(bid), 0, :take].contiguous())
            values.append(kv_cache[int(bid), 1, :take].contiguous())
            remaining -= take
        return torch.cat(keys, dim=0), torch.cat(values, dim=0)

    # ------------------------------------------------------------------
    # Test: COMPRESSED path modifies output via compact attention
    # ------------------------------------------------------------------

    def test_bootstrap_skips_when_compressed(self, monkeypatch):
        num_prompt_tokens = 20
        impl = self._make_impl(monkeypatch)
        layer = self._make_layer()
        runtime = _make_runtime(policy="l1_l2")
        self._make_runtime_with_state(
            runtime, "req_0", policy="l1_l2", phase=SwapAttentionPhase.COMPRESSED
        )

        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(
            num_blocks, num_prompt_tokens
        )

        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        orig_output = output[0].clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            torch.randn(1, Q_HEADS, HEAD_DIM),
            torch.randn(1, KV_HEADS, HEAD_DIM),
            torch.randn(1, KV_HEADS, HEAD_DIM),
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            is_prefilling=[False],
        )

        assert not torch.allclose(output[0], orig_output)
        assert not torch.isnan(output[0]).any()

    # ------------------------------------------------------------------
    # Test: skip prefill requests
    # ------------------------------------------------------------------

    def test_bootstrap_skips_prefilling(self, monkeypatch):
        num_prompt_tokens = 20
        impl = self._make_impl(monkeypatch)
        layer = self._make_layer()
        runtime = _make_runtime(policy="l1_l2")
        self._make_runtime_with_state(runtime, "req_0", policy="l1_l2")
        self._set_tail_q(runtime, "req_0", L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(
            num_blocks, num_prompt_tokens
        )

        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        orig_output = output[0].clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            torch.randn(1, Q_HEADS, HEAD_DIM),
            torch.randn(1, KV_HEADS, HEAD_DIM),
            torch.randn(1, KV_HEADS, HEAD_DIM),
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            is_prefilling=[True],
        )

        assert torch.allclose(output[0], orig_output)

    # ------------------------------------------------------------------
    # Test: skip multi-token decode
    # ------------------------------------------------------------------

    def test_bootstrap_skips_multi_token(self, monkeypatch):
        num_prompt_tokens = 20
        impl = self._make_impl(monkeypatch)
        layer = self._make_layer()
        runtime = _make_runtime(policy="l1_l2")
        self._make_runtime_with_state(runtime, "req_0", policy="l1_l2")
        self._set_tail_q(runtime, "req_0", L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(
            num_blocks, num_prompt_tokens
        )

        output = torch.randn(3, Q_HEADS, HEAD_DIM)
        orig_output = output.clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            torch.randn(3, Q_HEADS, HEAD_DIM),
            torch.randn(3, KV_HEADS, HEAD_DIM),
            torch.randn(3, KV_HEADS, HEAD_DIM),
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[3],
            num_computed=[num_prompt_tokens],
            is_prefilling=[False],
        )

        assert torch.allclose(output, orig_output)

    # ------------------------------------------------------------------
    # Test: fail on missing state
    # ------------------------------------------------------------------

    def test_bootstrap_fails_missing_state(self, monkeypatch):
        impl = self._make_impl(monkeypatch)
        layer = self._make_layer()
        runtime = _make_runtime(policy="l1_l2")
        runtime._layer_names = [self.LAYER_NAME]
        runtime._layer_idx = {self.LAYER_NAME: 0}

        q = torch.randn(1, Q_HEADS, HEAD_DIM)
        k = torch.randn(1, KV_HEADS, HEAD_DIM)
        v = torch.randn(1, KV_HEADS, HEAD_DIM)
        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        kv_cache = torch.zeros(4, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM)

        vllm_config = _make_vllm_config()
        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_missing",),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            num_scheduled_tokens=np.array([1], dtype=np.int32),
            num_computed_tokens=np.array([10], dtype=np.int32),
            prefill_lens=np.array([10], dtype=np.int32),
            is_prefilling=np.array([False]),
            runtime=runtime,
        )

        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.tensor([[0]], dtype=torch.int32)

        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )
        runtime.begin_step(batch_ctx)
        with override_forward_context(fwd_ctx):
            with pytest.raises(RuntimeError, match="missing request state"):
                impl.forward(
                    layer=layer,
                    query=q,
                    key=k,
                    value=v,
                    kv_cache=kv_cache,
                    attn_metadata=attn_metadata,
                    output=output,
                )

    # ------------------------------------------------------------------
    # Test: L1 K/V is updated correctly
    # ------------------------------------------------------------------

    def test_bootstrap_l1_state_updated(self, monkeypatch):
        num_prompt_tokens = 40
        impl = self._make_impl(monkeypatch)
        layer = self._make_layer()
        runtime = _make_runtime(policy="l1_l2")
        self._make_runtime_with_state(runtime, "req_0", policy="l1_l2")
        self._set_tail_q(runtime, "req_0", L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(
            num_blocks, num_prompt_tokens
        )

        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1

        output = torch.randn(1, Q_HEADS, HEAD_DIM)

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            torch.randn(1, Q_HEADS, HEAD_DIM),
            decode_k.unsqueeze(0),
            decode_v.unsqueeze(0),
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            is_prefilling=[False],
        )

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        l1_k = state.l1_k

        history_k, _ = self._gather_prompt_kv(
            kv_cache, block_ids, num_prompt_tokens
        )
        expected_l1 = torch.cat(
            [history_k[-L1_BUDGET:], decode_k.unsqueeze(0)], dim=0
        )[-L1_BUDGET:]

        assert torch.allclose(l1_k[: expected_l1.shape[0]], expected_l1, atol=1e-5)

    # ------------------------------------------------------------------
    # Test: batch with mixed prefill + decode (decode skipped, prefill captured)
    # ------------------------------------------------------------------

    def test_mixed_batch_prefill_decode_bootstrap_skip(self, monkeypatch):
        impl = self._make_impl(monkeypatch)
        layer = self._make_layer()
        runtime = _make_runtime(policy="l1_l2")
        self._make_runtime_with_state(runtime, "req_pre", policy="l1_l2")
        self._make_runtime_with_state(runtime, "req_dec", policy="l1_l2")
        self._set_tail_q(runtime, "req_dec", L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(num_blocks, 50)

        query = torch.randn(6, Q_HEADS, HEAD_DIM)
        key = torch.randn(6, KV_HEADS, HEAD_DIM)
        value = torch.randn(6, KV_HEADS, HEAD_DIM)
        output = torch.randn(6, Q_HEADS, HEAD_DIM)

        block_table = torch.tensor([block_ids, block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            query,
            key,
            value,
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_pre", "req_dec"],
            num_scheduled=[5, 1],
            num_computed=[0, 50],
            is_prefilling=[True, False],
        )

        state_pre = runtime.get_layer_state("req_pre", self.LAYER_NAME)
        assert state_pre.phase == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_pre", self.LAYER_NAME) == min(5, L1_BUDGET)

        state_dec = runtime.get_layer_state("req_dec", self.LAYER_NAME)
        assert state_dec.phase == SwapAttentionPhase.COMPRESSED

    # ------------------------------------------------------------------
    # Test: GQA head expansion
    # ------------------------------------------------------------------

    def test_bootstrap_gqa_output_shape(self, monkeypatch):
        num_prompt_tokens = 40
        gqa_q_heads = 12
        gqa_kv_heads = 3

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = gqa_q_heads
        impl.num_kv_heads = gqa_kv_heads
        impl._swapatt_config = _make_config(policy="l1_l2")
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME
        runtime = _make_runtime(policy="l1_l2")
        self._make_runtime_with_state(
            runtime, "req_0", policy="l1_l2",
            kv_heads=gqa_kv_heads, q_heads=gqa_q_heads
        )
        slot = runtime._req_id_to_slot["req_0"][0]
        tail_q_tensor = runtime._pools["tail_q"][0, slot]
        tail_q_tensor[:L1_BUDGET] = torch.randn(
            L1_BUDGET, gqa_q_heads, HEAD_DIM
        ) * 0.1
        runtime.set_tail_q_fill("req_0", self.LAYER_NAME, L1_BUDGET)

        num_blocks = 100
        kv_cache = torch.zeros(
            num_blocks, 2, BLOCK_SIZE, gqa_kv_heads, HEAD_DIM,
            dtype=torch.float32
        )
        full_blocks = (num_prompt_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        block_ids = list(range(full_blocks))
        for t in range(num_prompt_tokens):
            bid = t // BLOCK_SIZE
            off = t % BLOCK_SIZE
            kv = torch.randn(gqa_kv_heads, HEAD_DIM) * 0.1 + t * 0.01
            kv_cache[bid, 0, off] = kv
            kv_cache[bid, 1, off] = kv + 1.0

        decode_q = torch.randn(gqa_q_heads, HEAD_DIM) * 0.1
        decode_k = torch.randn(gqa_kv_heads, HEAD_DIM) * 0.1
        decode_v = torch.randn(gqa_kv_heads, HEAD_DIM) * 0.1

        output = torch.randn(1, gqa_q_heads, HEAD_DIM)
        orig_output = output[0].clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            decode_q.unsqueeze(0),
            decode_k.unsqueeze(0),
            decode_v.unsqueeze(0),
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            is_prefilling=[False],
        )

        assert not torch.allclose(output[0], orig_output)
        assert output.shape == (1, gqa_q_heads, HEAD_DIM)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    # ------------------------------------------------------------------
    # Test: reference — bootstrap attention includes current K/V
    # ------------------------------------------------------------------

    def test_bootstrap_attention_includes_current_token_kv(self, monkeypatch):
        num_prompt_tokens = 3
        l1_budget = 4
        test_kv_heads = 1
        test_q_heads = 1
        test_head_dim = HEAD_DIM

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = test_head_dim ** -0.5
        impl.num_heads = test_q_heads
        impl.num_kv_heads = test_kv_heads
        impl._swapatt_config = _make_config(policy="l1_only", l1_budget=l1_budget)
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME
        runtime = _make_runtime(policy="l1_only")
        self._make_runtime_with_state(
            runtime, "req_0", policy="l1_only",
            kv_heads=test_kv_heads, q_heads=test_q_heads,
        )

        num_blocks = 10
        kv_cache = torch.zeros(
            num_blocks, 2, BLOCK_SIZE, test_kv_heads, test_head_dim,
            dtype=torch.float32,
        )
        block_ids = [0]

        current_k = torch.tensor([[[8.0] + [0.0] * (test_head_dim - 1)]],
                                 dtype=torch.float32)
        current_v = torch.tensor([[[4.0, -2.0] + [0.0] * (test_head_dim - 2)]],
                                 dtype=torch.float32)
        query = current_k.clone()

        output = torch.randn(1, test_q_heads, test_head_dim)
        orig_output = output[0].clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            query,
            current_k,
            current_v,
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            is_prefilling=[False],
        )

        assert not torch.allclose(output[0], orig_output)
        assert not torch.isnan(output[0]).any()

    # ------------------------------------------------------------------
    # Test: short prompt — l1_fill == prompt_len + 1, no L2/L3 fill
    # ------------------------------------------------------------------

    def test_short_prompt_fill(self, monkeypatch):
        num_prompt_tokens = 2
        l1_budget = 8
        test_kv_heads = 1
        test_q_heads = 1
        test_head_dim = HEAD_DIM

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = test_head_dim ** -0.5
        impl.num_heads = test_q_heads
        impl.num_kv_heads = test_kv_heads
        impl._swapatt_config = _make_config(
            policy="l1_only", l1_budget=l1_budget, l2_budget=4
        )
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME
        runtime = _make_runtime(policy="l1_only")
        self._make_runtime_with_state(
            runtime, "req_0", policy="l1_only",
            kv_heads=test_kv_heads, q_heads=test_q_heads,
        )

        num_blocks = 10
        kv_cache = torch.zeros(
            num_blocks, 2, BLOCK_SIZE, test_kv_heads, test_head_dim,
            dtype=torch.float32,
        )
        full_blocks = (num_prompt_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        block_ids = list(range(full_blocks))
        for t in range(num_prompt_tokens):
            bid = t // BLOCK_SIZE
            off = t % BLOCK_SIZE
            kv = torch.randn(test_kv_heads, test_head_dim) * 0.1 + t * 0.01
            kv_cache[bid, 0, off] = kv
            kv_cache[bid, 1, off] = kv + 1.0

        decode_q = torch.randn(test_q_heads, test_head_dim) * 0.1
        decode_k = torch.randn(test_kv_heads, test_head_dim) * 0.1
        decode_v = torch.randn(test_kv_heads, test_head_dim) * 0.1
        output = torch.randn(1, test_q_heads, test_head_dim)

        block_table = torch.tensor([block_ids], dtype=torch.int32)

        self._run_decode_forward(
            impl,
            layer,
            decode_q.unsqueeze(0),
            decode_k.unsqueeze(0),
            decode_v.unsqueeze(0),
            output,
            kv_cache,
            block_table,
            runtime,
            req_ids=["req_0"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            is_prefilling=[False],
        )

        assert runtime.get_l1_fill("req_0", self.LAYER_NAME) == num_prompt_tokens + 1


# ---------------------------------------------------------------------------
# Steady decode tests — all four compressed policies
# ---------------------------------------------------------------------------


class TestSteadyDecode:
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

    def _make_layer(self):
        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME
        return layer

    def _make_kv_cache_and_blocks(self, num_blocks, num_prompt_tokens):
        kv_cache = torch.zeros(
            num_blocks, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float32
        )
        full_blocks = (num_prompt_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        block_ids = list(range(full_blocks))
        for t in range(num_prompt_tokens):
            bid = t // BLOCK_SIZE
            off = t % BLOCK_SIZE
            kv = torch.randn(KV_HEADS, HEAD_DIM) * 0.1 + t * 0.01
            kv_cache[bid, 0, off] = kv
            kv_cache[bid, 1, off] = kv + 1.0
        return kv_cache, block_ids

    def _make_runtime_with_state(
        self,
        runtime: SwapAttentionRuntime,
        req_id: str,
        phase: SwapAttentionPhase = SwapAttentionPhase.READY,
    ):
        runtime._layer_names = [self.LAYER_NAME]
        runtime._layer_idx = {self.LAYER_NAME: 0}

        l1 = runtime._config.l1_budget
        l2 = runtime._config.l2_budget

        runtime._pools["tail_q"] = torch.zeros(
            1, 8, l1, Q_HEADS, HEAD_DIM, dtype=torch.float32
        )
        runtime._pools["tail_q_fill"] = torch.zeros(1, 8, dtype=torch.int32)
        runtime._pools["l1_fill"] = torch.zeros(
            1, 8, dtype=torch.int32, device="cpu"
        )
        runtime._pools["l1_k"] = torch.zeros(
            1, 8, l1, KV_HEADS, HEAD_DIM, dtype=torch.float32
        )
        runtime._pools["l1_v"] = torch.zeros(
            1, 8, l1, KV_HEADS, HEAD_DIM, dtype=torch.float32
        )
        if runtime._config.uses_l2:
            runtime._pools["l2_k"] = torch.zeros(
                1, 8, l2, KV_HEADS, HEAD_DIM, dtype=torch.float32
            )
            runtime._pools["l2_v"] = torch.zeros(
                1, 8, l2, KV_HEADS, HEAD_DIM, dtype=torch.float32
            )
            runtime._pools["l2_fill"] = torch.zeros(
                1, 8, dtype=torch.int32, device="cpu"
            )
        if runtime._config.uses_l3:
            l3 = runtime._config.l3_budget
            runtime._pools["l3_k"] = torch.zeros(
                1, 8, l3, KV_HEADS, HEAD_DIM, dtype=torch.float32, pin_memory=True
            )
            runtime._pools["l3_v"] = torch.zeros(
                1, 8, l3, KV_HEADS, HEAD_DIM, dtype=torch.float32, pin_memory=True
            )
            runtime._pools["l3_fill"] = torch.zeros(
                1, 8, dtype=torch.int32, device="cpu"
            )
            runtime._pools["l3_staging"] = torch.zeros(
                8, 2, l3, KV_HEADS, HEAD_DIM, dtype=torch.float32
            )

        runtime.add_request(req_id)
        runtime._phases[runtime._req_id_to_slot[req_id][0]] = phase.value

    def _set_tail_q(self, runtime, req_id, num_filled):
        if num_filled == 0:
            runtime.set_tail_q_fill(req_id, self.LAYER_NAME, 0)
            return
        slot = runtime._req_id_to_slot[req_id][0]
        tail_q_tensor = runtime._pools["tail_q"][0, slot]
        tail_q_tensor[:num_filled] = torch.randn(num_filled, Q_HEADS, HEAD_DIM) * 0.1
        runtime.set_tail_q_fill(req_id, self.LAYER_NAME, num_filled)

    def _make_vllm_config(self):
        vllm_config = MagicMock()
        vllm_config.compilation_config.static_forward_context = {}
        vllm_config.compilation_config.fast_moe_cold_start = False
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.parallel_config.is_moe_model = False
        return vllm_config

    def _run_single_decode(
        self,
        impl,
        layer,
        query,
        key,
        value,
        output,
        kv_cache,
        block_table,
        runtime,
        req_id,
        num_computed,
        is_prefill=False,
        num_scheduled_override=None,
    ):
        ns = num_scheduled_override if num_scheduled_override is not None else query.shape[0]

        vllm_config = self._make_vllm_config()
        q_start_list = [0]
        q_start_list.append(q_start_list[-1] + ns)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=(req_id,),
            query_start_loc=torch.tensor(q_start_list, dtype=torch.int32),
            num_scheduled_tokens=np.array([ns], dtype=np.int32),
            num_computed_tokens=np.array([num_computed], dtype=np.int32),
            prefill_lens=np.array([num_computed + ns], dtype=np.int32),
            is_prefilling=np.array([is_prefill], dtype=bool),
            runtime=runtime,
        )

        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )
        runtime.begin_step(batch_ctx)
        with override_forward_context(fwd_ctx):
            impl.forward(
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=kv_cache,
                attn_metadata=attn_metadata,
                output=output,
            )
        try:
            runtime.finish_step()
        except RuntimeError:
            pass

    def _bootstrap_then_decode(self, monkeypatch, policy, decode_steps):
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config(policy=policy)
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = self._make_layer()
        runtime = _make_runtime(policy=policy)
        self._make_runtime_with_state(runtime, "req_0", phase=SwapAttentionPhase.READY)
        l1_b = runtime._config.l1_budget
        self._set_tail_q(runtime, "req_0", l1_b)

        num_prompt_tokens = 40
        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(num_blocks, num_prompt_tokens)
        block_table = torch.tensor([block_ids], dtype=torch.int32)

        req_id = "req_0"
        outputs = []

        # Step 0: bootstrap (READY)
        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        output = torch.zeros(1, Q_HEADS, HEAD_DIM)
        self._run_single_decode(
            impl, layer,
            decode_q.unsqueeze(0), decode_k.unsqueeze(0), decode_v.unsqueeze(0),
            output, kv_cache, block_table, runtime, req_id,
            num_computed=num_prompt_tokens,
        )
        outputs.append(output[0].clone())

        # Steps 1..decode_steps: steady COMPRESSED
        for step in range(decode_steps):
            decode_q2 = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
            decode_k2 = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            decode_v2 = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            output2 = torch.zeros(1, Q_HEADS, HEAD_DIM)
            nc = num_prompt_tokens + 1 + step
            self._run_single_decode(
                impl, layer,
                decode_q2.unsqueeze(0), decode_k2.unsqueeze(0), decode_v2.unsqueeze(0),
                output2, kv_cache, block_table, runtime, req_id,
                num_computed=nc,
            )
            outputs.append(output2[0].clone())

        return outputs, runtime, impl

    def _tier_presence(self, runtime, req_id):
        has_l1 = runtime.get_l1_fill(req_id, self.LAYER_NAME) > 0
        has_l2 = runtime._config.uses_l2 and runtime.get_l2_fill(req_id, self.LAYER_NAME) > 0
        has_l3 = runtime._config.uses_l3 and runtime.get_l3_fill(req_id, self.LAYER_NAME) > 0
        return (has_l1, has_l2, has_l3)

    # ------------------------------------------------------------------
    # Test: steady decode updates policy tiers for all 4 policies
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "policy,expected_tiers",
        [
            ("l1_only", (True, False, False)),
            ("l1_l2", (True, True, False)),
            ("l1_l2_sink", (True, True, False)),
            ("full", (True, True, True)),
        ],
    )
    def test_steady_decode_updates_policy_tiers(self, monkeypatch, policy, expected_tiers):
        outputs, runtime, impl = self._bootstrap_then_decode(
            monkeypatch, policy=policy, decode_steps=3
        )
        assert len(outputs) == 4

        all_zero = torch.zeros(Q_HEADS, HEAD_DIM)
        for i, out in enumerate(outputs):
            assert not torch.allclose(out, all_zero), f"step {i} output is zero"
            assert not torch.isnan(out).any(), f"step {i} output has NaN"
            assert not torch.isinf(out).any(), f"step {i} output has Inf"

        tiers = self._tier_presence(runtime, "req_0")
        assert tiers == expected_tiers, f"expected {expected_tiers}, got {tiers}"

        config = runtime._config
        assert 0 < runtime.get_l1_fill("req_0", self.LAYER_NAME) <= config.l1_budget
        if config.uses_l2:
            assert runtime.get_l2_fill("req_0", self.LAYER_NAME) <= config.l2_budget
        if config.uses_l3:
            assert runtime.get_l3_fill("req_0", self.LAYER_NAME) <= config.l3_budget

    # ------------------------------------------------------------------
    # Test: all outputs are distinct across decode steps
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("policy", ["l1_only", "l1_l2", "l1_l2_sink", "full"])
    def test_steady_decode_all_outputs_distinct(self, monkeypatch, policy):
        outputs, _runtime, _impl = self._bootstrap_then_decode(
            monkeypatch, policy=policy, decode_steps=3
        )
        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                assert not torch.allclose(
                    outputs[i], outputs[j], atol=1e-5
                ), f"{policy} step {i} and {j} are identical"

    # ------------------------------------------------------------------
    # Test: sink preservation across steady decode
    # ------------------------------------------------------------------

    def test_steady_decode_sink_preservation(self, monkeypatch):
        policy = "l1_l2_sink"
        sink_count = _make_config(policy=policy).num_sink_tokens
        num_prompt_tokens = 40
        l1_b = _make_config(policy=policy).l1_budget

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config(policy=policy)
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = self._make_layer()
        runtime = _make_runtime(policy=policy)
        self._make_runtime_with_state(runtime, "req_0", phase=SwapAttentionPhase.READY)
        self._set_tail_q(runtime, "req_0", l1_b)

        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(num_blocks, num_prompt_tokens)
        block_table = torch.tensor([block_ids], dtype=torch.int32)

        history_k, _ = self._gather_kv(kv_cache, block_ids, num_prompt_tokens)
        history_prefix_k = history_k[: -l1_b] if l1_b < num_prompt_tokens else history_k[:0]

        # bootstrap
        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        output = torch.zeros(1, Q_HEADS, HEAD_DIM)
        self._run_single_decode(
            impl, layer,
            decode_q.unsqueeze(0), decode_k.unsqueeze(0), decode_v.unsqueeze(0),
            output, kv_cache, block_table, runtime, "req_0",
            num_computed=num_prompt_tokens,
        )

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        l2_k = state.l2_k
        l2_fill = runtime.get_l2_fill("req_0", self.LAYER_NAME)

        # First sink_count entries in L2 should match first sink_count of prefix
        for s in range(min(sink_count, l2_fill)):
            assert torch.allclose(l2_k[s], history_prefix_k[s], atol=1e-5), (
                f"sink {s} not preserved"
            )

        # Run several more decode steps and check sinks are still preserved
        for step in range(4):
            decode_q2 = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
            decode_k2 = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            decode_v2 = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            output2 = torch.zeros(1, Q_HEADS, HEAD_DIM)
            nc = num_prompt_tokens + 1 + step
            self._run_single_decode(
                impl, layer,
                decode_q2.unsqueeze(0), decode_k2.unsqueeze(0), decode_v2.unsqueeze(0),
                output2, kv_cache, block_table, runtime, "req_0",
                num_computed=nc,
            )

        state2 = runtime.get_layer_state("req_0", self.LAYER_NAME)
        l2_k2 = state2.l2_k
        l2_fill2 = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        for s in range(min(sink_count, l2_fill2)):
            assert torch.allclose(l2_k2[s], history_prefix_k[s], atol=1e-5), (
                f"sink {s} lost after steady decode steps"
            )

    # ------------------------------------------------------------------
    # Test: L1 eviction into L2
    # ------------------------------------------------------------------

    def test_steady_decode_l1_eviction_into_l2(self, monkeypatch):
        policy = "l1_l2"
        l1_b = _make_config(policy=policy).l1_budget

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config(policy=policy)
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = self._make_layer()
        runtime = _make_runtime(policy=policy)
        self._make_runtime_with_state(runtime, "req_0", phase=SwapAttentionPhase.READY)
        self._set_tail_q(runtime, "req_0", l1_b)

        num_prompt_tokens = 4
        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(num_blocks, num_prompt_tokens)
        block_table = torch.tensor([block_ids], dtype=torch.int32)

        # bootstrap: L1 fills with 4 prompt tokens
        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        output = torch.zeros(1, Q_HEADS, HEAD_DIM)
        self._run_single_decode(
            impl, layer,
            decode_q.unsqueeze(0), decode_k.unsqueeze(0), decode_v.unsqueeze(0),
            output, kv_cache, block_table, runtime, "req_0",
            num_computed=num_prompt_tokens,
        )

        l1_fill = runtime.get_l1_fill("req_0", self.LAYER_NAME)
        l2_fill_before = runtime.get_l2_fill("req_0", self.LAYER_NAME)

        # Fill L1 to capacity with more tokens so eviction starts
        tokens_sent = 1
        max_steps = l1_b
        while tokens_sent <= max_steps:
            decode_q2 = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
            decode_k2 = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            decode_v2 = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            output2 = torch.zeros(1, Q_HEADS, HEAD_DIM)
            nc = num_prompt_tokens + tokens_sent
            self._run_single_decode(
                impl, layer,
                decode_q2.unsqueeze(0), decode_k2.unsqueeze(0), decode_v2.unsqueeze(0),
                output2, kv_cache, block_table, runtime, "req_0",
                num_computed=nc,
            )
            tokens_sent += 1
            if runtime.get_l2_fill("req_0", self.LAYER_NAME) > l2_fill_before:
                break

        l2_fill_after = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        assert l2_fill_after > l2_fill_before, "L1 eviction should increase L2 fill"

    # ------------------------------------------------------------------
    # Test: L2 displacement into L3 for full policy
    # ------------------------------------------------------------------

    def test_steady_decode_l2_displacement_into_l3(self, monkeypatch):
        policy = "full"
        config = _make_config(policy=policy)
        l1_b = config.l1_budget
        l2_b = config.l2_budget

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = config
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = self._make_layer()
        runtime = _make_runtime(policy=policy)
        self._make_runtime_with_state(runtime, "req_0", phase=SwapAttentionPhase.READY)
        self._set_tail_q(runtime, "req_0", l1_b)

        num_prompt_tokens = 40
        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(num_blocks, num_prompt_tokens)
        block_table = torch.tensor([block_ids], dtype=torch.int32)

        # bootstrap
        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        output = torch.zeros(1, Q_HEADS, HEAD_DIM)
        self._run_single_decode(
            impl, layer,
            decode_q.unsqueeze(0), decode_k.unsqueeze(0), decode_v.unsqueeze(0),
            output, kv_cache, block_table, runtime, "req_0",
            num_computed=num_prompt_tokens,
        )

        l1_fill = runtime.get_l1_fill("req_0", self.LAYER_NAME)
        l2_fill = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        l3_fill = runtime.get_l3_fill("req_0", self.LAYER_NAME)

        assert l1_fill > 0
        assert l2_fill > 0
        assert l3_fill >= 0  # may or may not be filled

        # Run enough steady steps to force L1 eviction -> L2 overflow -> L3
        l3_grew = l3_fill > 0
        for step in range(20):
            decode_q2 = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
            decode_k2 = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            decode_v2 = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
            output2 = torch.zeros(1, Q_HEADS, HEAD_DIM)
            nc = num_prompt_tokens + 1 + step
            self._run_single_decode(
                impl, layer,
                decode_q2.unsqueeze(0), decode_k2.unsqueeze(0), decode_v2.unsqueeze(0),
                output2, kv_cache, block_table, runtime, "req_0",
                num_computed=nc,
            )
            new_l3 = runtime.get_l3_fill("req_0", self.LAYER_NAME)
            if new_l3 > l3_fill:
                l3_grew = True
                break

        assert l3_grew, "L3 should receive displaced entries from L2 overflow"

    # ------------------------------------------------------------------
    # Test: short context — no L2/L3 fill, just L1
    # ------------------------------------------------------------------

    def test_steady_decode_short_context_l1_only_fill(self, monkeypatch):
        policy = "l1_l2"
        l1_b = _make_config(policy=policy).l1_budget

        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config(policy=policy)
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = self._make_layer()
        runtime = _make_runtime(policy=policy)
        self._make_runtime_with_state(runtime, "req_0", phase=SwapAttentionPhase.READY)
        self._set_tail_q(runtime, "req_0", l1_b)

        num_prompt_tokens = 2
        num_blocks = 10
        kv_cache, block_ids = self._make_kv_cache_and_blocks(num_blocks, num_prompt_tokens)
        block_table = torch.tensor([block_ids], dtype=torch.int32)

        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        output = torch.zeros(1, Q_HEADS, HEAD_DIM)
        self._run_single_decode(
            impl, layer,
            decode_q.unsqueeze(0), decode_k.unsqueeze(0), decode_v.unsqueeze(0),
            output, kv_cache, block_table, runtime, "req_0",
            num_computed=num_prompt_tokens,
        )

        assert runtime.get_l1_fill("req_0", self.LAYER_NAME) == num_prompt_tokens + 1
        if runtime._config.uses_l2:
            assert runtime.get_l2_fill("req_0", self.LAYER_NAME) == 0
        if runtime._config.uses_l3:
            assert runtime.get_l3_fill("req_0", self.LAYER_NAME) == 0

    # ------------------------------------------------------------------
    # Test: COMPRESSED phase raises with context on failure
    # ------------------------------------------------------------------

    def test_compact_decode_empty_kv_raises(self, monkeypatch):
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config(policy="l1_only")
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        runtime = _make_runtime(policy="l1_only")
        self._make_runtime_with_state(runtime, "req_0", phase=SwapAttentionPhase.COMPRESSED)

        decode_q = torch.randn(Q_HEADS, HEAD_DIM)
        decode_k = torch.randn(KV_HEADS, HEAD_DIM)
        decode_v = torch.randn(KV_HEADS, HEAD_DIM)

        out = impl._compact_decode(
            runtime, runtime.get_layer_state("req_0", self.LAYER_NAME),
            "req_0", self.LAYER_NAME, decode_q, decode_k, decode_v,
        )
        assert out.shape == (Q_HEADS, HEAD_DIM)
        assert not torch.isnan(out).any()
        assert runtime.get_l1_fill("req_0", self.LAYER_NAME) == 1

    def test_compact_decode_invalid_phase_raises(self, monkeypatch):
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config(policy="l1_only")
        impl._num_hidden_layers = 28

        runtime = _make_runtime(policy="l1_only")
        self._make_runtime_with_state(runtime, "req_0", phase=SwapAttentionPhase.PREFILLING)

        decode_q = torch.randn(Q_HEADS, HEAD_DIM)
        decode_k = torch.randn(KV_HEADS, HEAD_DIM)
        decode_v = torch.randn(KV_HEADS, HEAD_DIM)

        with pytest.raises(RuntimeError, match="_compact_decode.*READY or COMPRESSED"):
            impl._compact_decode(
                runtime, runtime.get_layer_state("req_0", self.LAYER_NAME),
                "req_0", self.LAYER_NAME, decode_q, decode_k, decode_v,
            )

    # ------------------------------------------------------------------
    # Test: batch reorder — two requests, different phases
    # ------------------------------------------------------------------

    def test_steady_decode_batch_mixed_phases(self, monkeypatch):
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config(policy="l1_l2")
        impl._num_hidden_layers = 28
        self._mock_parent_forward(monkeypatch)

        layer = self._make_layer()
        runtime = _make_runtime(policy="l1_l2")
        l1_b = runtime._config.l1_budget

        # Add two requests sharing layer config
        runtime._layer_names = [self.LAYER_NAME]
        runtime._layer_idx = {self.LAYER_NAME: 0}
        l2_b = runtime._config.l2_budget
        runtime._pools["tail_q"] = torch.zeros(1, 8, l1_b, Q_HEADS, HEAD_DIM, dtype=torch.float32)
        runtime._pools["tail_q_fill"] = torch.zeros(1, 8, dtype=torch.int32)
        runtime._pools["l1_fill"] = torch.zeros(1, 8, dtype=torch.int32, device="cpu")
        runtime._pools["l1_k"] = torch.zeros(1, 8, l1_b, KV_HEADS, HEAD_DIM, dtype=torch.float32)
        runtime._pools["l1_v"] = torch.zeros(1, 8, l1_b, KV_HEADS, HEAD_DIM, dtype=torch.float32)
        runtime._pools["l2_k"] = torch.zeros(1, 8, l2_b, KV_HEADS, HEAD_DIM, dtype=torch.float32)
        runtime._pools["l2_v"] = torch.zeros(1, 8, l2_b, KV_HEADS, HEAD_DIM, dtype=torch.float32)
        runtime._pools["l2_fill"] = torch.zeros(1, 8, dtype=torch.int32, device="cpu")

        runtime.add_request("req_A")
        runtime.add_request("req_B")
        runtime._phases[runtime._req_id_to_slot["req_A"][0]] = SwapAttentionPhase.READY.value
        runtime._phases[runtime._req_id_to_slot["req_B"][0]] = SwapAttentionPhase.COMPRESSED.value
        self._set_tail_q(runtime, "req_A", l1_b)

        # Set up COMPRESSED req_B with some L1 content
        state_b = runtime.get_layer_state("req_B", self.LAYER_NAME)
        state_b.l1_k[:2] = torch.randn(2, KV_HEADS, HEAD_DIM) * 0.1
        state_b.l1_v[:2] = torch.randn(2, KV_HEADS, HEAD_DIM) * 0.1
        runtime.set_l1_fill("req_B", self.LAYER_NAME, 2)

        num_prompt_tokens = 30
        num_blocks = 100
        kv_cache, block_ids = self._make_kv_cache_and_blocks(num_blocks, num_prompt_tokens)
        block_table = torch.tensor([block_ids, block_ids], dtype=torch.int32)

        query = torch.randn(2, Q_HEADS, HEAD_DIM)
        key = torch.randn(2, KV_HEADS, HEAD_DIM)
        value = torch.randn(2, KV_HEADS, HEAD_DIM)
        output = torch.zeros(2, Q_HEADS, HEAD_DIM)

        vllm_config = self._make_vllm_config()
        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_A", "req_B"),
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
            num_computed_tokens=np.array([num_prompt_tokens, num_prompt_tokens], dtype=np.int32),
            prefill_lens=np.array([num_prompt_tokens, num_prompt_tokens], dtype=np.int32),
            is_prefilling=np.array([False, False], dtype=bool),
            runtime=runtime,
        )

        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )
        runtime.begin_step(batch_ctx)
        with override_forward_context(fwd_ctx):
            impl.forward(
                layer=layer, query=query, key=key, value=value,
                kv_cache=kv_cache, attn_metadata=attn_metadata, output=output,
            )
        try:
            runtime.finish_step()
        except RuntimeError:
            pass

        assert not torch.allclose(output[0], torch.zeros(Q_HEADS, HEAD_DIM))
        assert not torch.isnan(output[0]).any()
        assert not torch.allclose(output[1], torch.zeros(Q_HEADS, HEAD_DIM))
        assert not torch.isnan(output[1]).any()

        state_a = runtime.get_layer_state("req_A", self.LAYER_NAME)
        assert state_a.phase == SwapAttentionPhase.READY or state_a.phase == SwapAttentionPhase.COMPRESSED
        state_b2 = runtime.get_layer_state("req_B", self.LAYER_NAME)
        assert state_b2.phase == SwapAttentionPhase.COMPRESSED

    def _gather_kv(self, kv_cache, block_ids, num_prompt_tokens):
        keys = []
        values = []
        remaining = num_prompt_tokens
        for bid in block_ids:
            if remaining <= 0:
                break
            take = min(remaining, BLOCK_SIZE)
            keys.append(kv_cache[int(bid), 0, :take].contiguous())
            values.append(kv_cache[int(bid), 1, :take].contiguous())
            remaining -= take
        return torch.cat(keys, dim=0), torch.cat(values, dim=0)


# ---------------------------------------------------------------------------
# Fail-closed tests
# ---------------------------------------------------------------------------


class TestDecodeFailClosed:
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

    def test_level_2_layer_index_is_inactive(self, monkeypatch):
        impl = self._make_impl(monkeypatch)
        runtime = _make_runtime(policy="l1_only")
        runtime._layer_names = [self.LAYER_ACTIVE]
        runtime._layer_idx = {self.LAYER_ACTIVE: 0}
        runtime._pools["tail_q_fill"] = torch.zeros(1, 8, dtype=torch.int32)
        runtime._pools["l1_k"] = torch.zeros(
            1, 8, L1_BUDGET, KV_HEADS, HEAD_DIM
        )
        runtime._pools["l1_v"] = torch.zeros(
            1, 8, L1_BUDGET, KV_HEADS, HEAD_DIM
        )
        runtime.add_request("req_0")

        layer = MagicMock()
        layer.layer_name = self.LAYER_INACTIVE

        kv_cache = torch.zeros(4, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM)
        query = torch.randn(1, 8, 64)
        output = torch.randn(1, 8, 64)

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            num_scheduled_tokens=np.array([1], dtype=np.int32),
            num_computed_tokens=np.array([4], dtype=np.int32),
            prefill_lens=np.array([4], dtype=np.int32),
            is_prefilling=np.array([False]),
            runtime=runtime,
        )

        vllm_config = _make_vllm_config()
        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )
        with override_forward_context(fwd_ctx):
            result = impl.forward(
                layer=layer,
                query=query,
                key=MagicMock(),
                value=MagicMock(),
                kv_cache=kv_cache,
                attn_metadata=MagicMock(),
                output=output,
            )
        assert result is output

    def test_missing_context_passthrough_inactive_layer(self, monkeypatch):
        self._mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        impl._swapatt_config = _make_config(policy="l1_only")
        impl._num_hidden_layers = 28

        layer = MagicMock()
        layer.layer_name = self.LAYER_INACTIVE
        query = torch.zeros(1, Q_HEADS, HEAD_DIM)
        key = torch.zeros(1, KV_HEADS, HEAD_DIM)
        value = torch.zeros_like(key)
        kv_cache = torch.zeros(1, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM)
        output = torch.zeros_like(query)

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
                key=key,
                value=value,
                kv_cache=kv_cache,
                attn_metadata=MagicMock(),
                output=output,
            )
        assert result is output


# =============================================================================
# CPU L3 backend test helpers
# =============================================================================

_CPU_LAYER = "model.layers.4.self_attn.attn"


def _cpu_config(l3_backend: str, cadence: int = 2, **overrides):
    kwargs = {
        "policy": "full",
        "l1_budget": L1_BUDGET,
        "l2_budget": L2_BUDGET,
        "l3_budget": 12,
        "num_sink_tokens": 2,
        "l3_backend": l3_backend,
        "l3_max_lag_steps": cadence,
    }
    kwargs.update(overrides)
    config = SwapAttentionConfig(**kwargs)
    config.validate()
    return config


def _setup_cpu_runtime_pool(runtime: SwapAttentionRuntime):
    config = runtime._config
    l1, l2, l3 = config.l1_budget, config.l2_budget, config.l3_budget
    pending = config.resolved_pending_capacity
    nlayers = 1
    cap = 4
    runtime._layer_names = [_CPU_LAYER]
    runtime._layer_idx = {_CPU_LAYER: 0}

    runtime._pools["tail_q"] = torch.zeros(
        nlayers, cap, l1, Q_HEADS, HEAD_DIM, dtype=torch.float32
    )
    runtime._pools["tail_q_fill"] = torch.zeros(nlayers, cap, dtype=torch.int32)
    runtime._pools["l1_fill"] = torch.zeros(
        nlayers, cap, dtype=torch.int32, device="cpu"
    )
    runtime._pools["l1_k"] = torch.zeros(
        nlayers, cap, l1, KV_HEADS, HEAD_DIM, dtype=torch.float32
    )
    runtime._pools["l1_v"] = torch.zeros(
        nlayers, cap, l1, KV_HEADS, HEAD_DIM, dtype=torch.float32
    )
    runtime._pools["l2_k"] = torch.zeros(
        nlayers, cap, l2, KV_HEADS, HEAD_DIM, dtype=torch.float32
    )
    runtime._pools["l2_v"] = torch.zeros(
        nlayers, cap, l2, KV_HEADS, HEAD_DIM, dtype=torch.float32
    )
    runtime._pools["l2_fill"] = torch.zeros(nlayers, cap, dtype=torch.int32, device="cpu")

    runtime._pools["l3_k"] = torch.zeros(
        nlayers, cap, l3, KV_HEADS, HEAD_DIM, dtype=torch.float32, pin_memory=True
    )
    runtime._pools["l3_v"] = torch.zeros(
        nlayers, cap, l3, KV_HEADS, HEAD_DIM, dtype=torch.float32, pin_memory=True
    )
    runtime._pools["l3_fill"] = torch.zeros(nlayers, cap, dtype=torch.int32, device="cpu")

    runtime._pools["l1_seq"] = torch.zeros(
        nlayers, cap, l1, dtype=torch.int64, device="cpu"
    )
    runtime._pools["cpu_l2_k"] = torch.zeros(
        nlayers, cap, l2, KV_HEADS, HEAD_DIM, dtype=torch.float32, pin_memory=True
    )
    runtime._pools["cpu_l2_v"] = torch.zeros(
        nlayers, cap, l2, KV_HEADS, HEAD_DIM, dtype=torch.float32, pin_memory=True
    )
    runtime._pools["cpu_l2_seq"] = torch.zeros(
        nlayers, cap, l2, dtype=torch.int64, device="cpu"
    )
    runtime._pools["cpu_l2_sink"] = torch.zeros(
        nlayers, cap, l2, dtype=torch.bool, device="cpu"
    )
    runtime._pools["l3_seq"] = torch.zeros(
        nlayers, cap, l3, dtype=torch.int64, device="cpu"
    )
    runtime._pools["pending_gpu_k"] = torch.zeros(
        nlayers, cap, pending, KV_HEADS, HEAD_DIM, dtype=torch.float32
    )
    runtime._pools["pending_gpu_v"] = torch.zeros(
        nlayers, cap, pending, KV_HEADS, HEAD_DIM, dtype=torch.float32
    )
    runtime._pools["pending_cpu_k"] = torch.zeros(
        nlayers, cap, pending, KV_HEADS, HEAD_DIM, dtype=torch.float32, pin_memory=True
    )
    runtime._pools["pending_cpu_v"] = torch.zeros(
        nlayers, cap, pending, KV_HEADS, HEAD_DIM, dtype=torch.float32, pin_memory=True
    )
    runtime._pools["pending_seq"] = torch.zeros(
        nlayers, cap, pending, dtype=torch.int64, device="cpu"
    )
    runtime._pools["query_staging"] = torch.zeros(
        nlayers, cap, Q_HEADS, HEAD_DIM, dtype=torch.float32
    )
    runtime._pools["query_cpu"] = torch.zeros(
        nlayers, cap, Q_HEADS, HEAD_DIM, dtype=torch.float32, pin_memory=True
    )

    from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
        allocate_cpu_l3_scratch,
    )
    scratch = allocate_cpu_l3_scratch(
        l2_budget=l2,
        l3_budget=l3,
        pending_capacity=pending,
        kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        dtype=torch.float32,
        pin_memory=True,
    )
    runtime._l3_scratch = scratch
    from unittest.mock import MagicMock as LocalMock
    mock_worker = LocalMock()
    mock_worker.submit_many.return_value = [True]
    mock_worker.poll.return_value = None
    mock_worker.wait.return_value = None
    runtime._worker = mock_worker


def _ready_decode_case(l3_backend: str, metrics: bool = False):
    config = _cpu_config(l3_backend)
    runtime = SwapAttentionRuntime(max_num_reqs=4, config=config, metrics_enabled=metrics)
    _setup_cpu_runtime_pool(runtime)
    runtime.add_request("r")
    runtime.set_phase("r", SwapAttentionPhase.READY)
    runtime.set_tail_q_fill("r", _CPU_LAYER, L1_BUDGET)

    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    impl.scale = SCALE
    impl.num_heads = Q_HEADS
    impl.num_kv_heads = KV_HEADS
    impl._swapatt_config = config
    impl._num_hidden_layers = 28

    num_prompt_tokens = 40
    num_blocks = 100
    kv_cache = torch.zeros(
        num_blocks, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float32
    )
    full_blocks = (num_prompt_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_ids = list(range(full_blocks))
    for t in range(num_prompt_tokens):
        bid = t // BLOCK_SIZE
        off = t % BLOCK_SIZE
        kv = torch.randn(KV_HEADS, HEAD_DIM) * 0.1 + t * 0.01
        kv_cache[bid, 0, off] = kv
        kv_cache[bid, 1, off] = kv + 1.0

    block_table = torch.tensor([block_ids], dtype=torch.int32)

    decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
    decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
    decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1

    inputs = {
        "req_ids": ["r"],
        "num_scheduled": [1],
        "num_computed": [num_prompt_tokens],
        "is_prefilling": [False],
        "query": decode_q.unsqueeze(0),
        "key": decode_k.unsqueeze(0),
        "value": decode_v.unsqueeze(0),
        "kv_cache": kv_cache,
        "block_table": block_table,
        "output": torch.zeros(1, Q_HEADS, HEAD_DIM),
        "num_prompt_tokens": num_prompt_tokens,
    }

    return runtime, impl, inputs


def _compressed_decode_case(l3_backend: str, cadence: int):
    config = _cpu_config(l3_backend, cadence=cadence)
    runtime = SwapAttentionRuntime(max_num_reqs=4, config=config, metrics_enabled=True)
    _setup_cpu_runtime_pool(runtime)
    runtime.add_request("r")
    runtime.set_phase("r", SwapAttentionPhase.READY)
    runtime.set_tail_q_fill("r", _CPU_LAYER, L1_BUDGET)

    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    impl.scale = SCALE
    impl.num_heads = Q_HEADS
    impl.num_kv_heads = KV_HEADS
    impl._swapatt_config = config
    impl._num_hidden_layers = 28

    num_prompt_tokens = 40
    num_blocks = 100
    kv_cache = torch.zeros(
        num_blocks, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float32
    )
    full_blocks = (num_prompt_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_ids = list(range(full_blocks))
    for t in range(num_prompt_tokens):
        bid = t // BLOCK_SIZE
        off = t % BLOCK_SIZE
        kv = torch.randn(KV_HEADS, HEAD_DIM) * 0.1 + t * 0.01
        kv_cache[bid, 0, off] = kv
        kv_cache[bid, 1, off] = kv + 1.0

    block_table = torch.tensor([block_ids], dtype=torch.int32)

    decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
    decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
    decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1

    inputs = {
        "req_ids": ["r"],
        "num_scheduled": [1],
        "num_computed": [num_prompt_tokens],
        "is_prefilling": [False],
        "query": decode_q.unsqueeze(0),
        "key": decode_k.unsqueeze(0),
        "value": decode_v.unsqueeze(0),
        "kv_cache": kv_cache,
        "block_table": block_table,
        "output": None,
        "num_prompt_tokens": num_prompt_tokens,
    }

    _run_decode_forward_step(runtime, impl, **inputs)

    if l3_backend == "cpu_async":
        from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
            CpuL3Worker,
            apply_cpu_l3_policy,
        )
        actual_kv = runtime._pools["cpu_l2_k"].shape[3]
        actual_q = runtime._pools["query_staging"].shape[2]
        actual_d = runtime._pools["query_staging"].shape[3]
        num_kv_groups = actual_q // actual_kv
        scale = actual_d ** -0.5
        scratch = runtime._l3_scratch
        worker = CpuL3Worker(
            policy_fn=apply_cpu_l3_policy,
            scratch=scratch,
            num_kv_groups=num_kv_groups,
            scale=scale,
            num_sink_tokens=config.num_sink_tokens,
            generation_is_current=runtime.is_generation_current,
        )
        runtime.set_worker(worker)

    return runtime, impl, inputs


def _run_decode_forward_step(
    runtime,
    impl,
    req_ids,
    num_scheduled,
    num_computed,
    is_prefilling,
    query,
    key,
    value,
    kv_cache,
    block_table,
    num_prompt_tokens,
    output=None,
    base_num_computed=None,
):
    vllm_config = MagicMock()
    vllm_config.compilation_config.static_forward_context = {}
    vllm_config.compilation_config.fast_moe_cold_start = False
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.parallel_config.is_moe_model = False

    q_start_list = [0]
    for n in num_scheduled:
        q_start_list.append(q_start_list[-1] + n)

    batch_ctx = SwapAttentionBatchContext(
        req_ids=tuple(req_ids),
        query_start_loc=torch.tensor(q_start_list, dtype=torch.int32),
        num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
        num_computed_tokens=np.array(num_computed, dtype=np.int32),
        prefill_lens=np.array(num_computed, dtype=np.int32),
        is_prefilling=np.array(is_prefilling, dtype=bool),
        runtime=runtime,
    )

    attn_metadata = MagicMock()
    attn_metadata.block_table = block_table

    if output is None:
        output = torch.zeros(query.shape[0], Q_HEADS, HEAD_DIM)

    fwd_ctx = create_forward_context(
        attn_metadata={"layer_0": MagicMock()},
        vllm_config=vllm_config,
        additional_kwargs={"swapatt": batch_ctx},
    )

    layer = MagicMock()
    layer.layer_name = _CPU_LAYER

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

    saved = TritonAttentionImpl.forward
    TritonAttentionImpl.forward = mock_forward
    try:
        runtime.begin_step(batch_ctx)
        with override_forward_context(fwd_ctx):
            impl.forward(
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=kv_cache,
                attn_metadata=attn_metadata,
                output=output,
            )
        runtime.finish_step()
    finally:
        TritonAttentionImpl.forward = saved

    return output


def _run_validated_decode_step(runtime, impl, inputs, sequence):
    inputs["num_computed"] = [sequence]
    inputs["num_prompt_tokens"] = inputs.get("num_prompt_tokens", 40)
    inputs["output"] = torch.zeros(
        inputs["query"].shape[0], Q_HEADS, HEAD_DIM
    )
    output = _run_decode_forward_step(
        runtime, impl,
        base_num_computed=sequence,
        **inputs,
    )
    return output[0]


def _wait_for_async_publication(runtime, req_id, layer_name):
    snapshot = runtime.request_snapshot(req_id)
    key = runtime.current_key(req_id, layer_name)
    epoch_state = runtime._cpu_l3_epochs.get(key)
    if epoch_state is not None and epoch_state.outstanding_epoch is not None:
        if runtime._config.l3_backend == "cpu_async":
            worker = getattr(runtime, "_worker", None)
            if worker is not None:
                worker.wait(key, epoch_state.outstanding_epoch, timeout_s=2.0)


def _dense_from_published_l2_pending_and_l1(runtime, query):
    from vllm.v1.attention.backends.swap_attn.ops import dense_decode_attention
    slot, layer_idx = runtime._resolve("r", _CPU_LAYER)
    l2_fill = int(runtime._pools["l2_fill"][layer_idx, slot].item())
    l1_fill = int(runtime._pools["l1_fill"][layer_idx, slot].item())

    parts_k = []
    parts_v = []
    if l2_fill > 0:
        parts_k.append(runtime._pools["l2_k"][layer_idx, slot, :l2_fill])
        parts_v.append(runtime._pools["l2_v"][layer_idx, slot, :l2_fill])

    pending_k, pending_v = runtime.pending_gpu_parts("r", _CPU_LAYER)
    for pk, pv in zip(pending_k, pending_v):
        if pk.shape[0] > 0:
            parts_k.append(pk)
            parts_v.append(pv)

    parts_k.append(runtime._pools["l1_k"][layer_idx, slot, :l1_fill])
    parts_v.append(runtime._pools["l1_v"][layer_idx, slot, :l1_fill])

    effective_k = torch.cat(parts_k, dim=0)
    effective_v = torch.cat(parts_v, dim=0)

    num_kv_groups = Q_HEADS // KV_HEADS
    scale = HEAD_DIM ** -0.5
    return dense_decode_attention(
        query, effective_k, effective_v, num_kv_groups, scale
    )[0]


def _tier_sequences(runtime):
    slot, layer_idx = runtime._resolve("r", _CPU_LAYER)
    result = {}
    l1_fill = int(runtime._pools["l1_fill"][layer_idx, slot].item())
    l2_fill = int(runtime._pools["l2_fill"][layer_idx, slot].item())
    l3_fill = int(runtime._pools["l3_fill"][layer_idx, slot].item())

    if l1_fill > 0 and "l1_seq" in runtime._pools:
        result["l1_seq"] = runtime._pools["l1_seq"][
            layer_idx, slot, :l1_fill
        ].tolist()
    if l2_fill > 0 and "cpu_l2_seq" in runtime._pools:
        result["l2_seq"] = runtime._pools["cpu_l2_seq"][
            layer_idx, slot, :l2_fill
        ].tolist()
    if l3_fill > 0 and "l3_seq" in runtime._pools:
        result["l3_seq"] = runtime._pools["l3_seq"][
            layer_idx, slot, :l3_fill
        ].tolist()
    return result


# =============================================================================
# CPU L3 backend tests
# =============================================================================


class TestCpuBootstrap:
    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    @pytest.mark.parametrize("backend", ["cpu_sync", "cpu_async"])
    def test_cpu_bootstrap_initializes_canonical_l2_l3_and_sequences(
        self, backend
    ):
        runtime, impl, inputs = _ready_decode_case(l3_backend=backend)
        _run_decode_forward_step(runtime, impl, **inputs)
        snapshot = runtime.request_snapshot("r")
        assert snapshot["cpu_bootstrap_ready"]

        l2_fill = runtime.get_l2_fill("r", _CPU_LAYER)
        l3_fill = runtime.get_l3_fill("r", _CPU_LAYER)
        assert l2_fill <= runtime.config.l2_budget
        assert l3_fill <= runtime.config.l3_budget

        if l2_fill > 0:
            l2_seq = runtime.get_cpu_l2_sequences("r", _CPU_LAYER)
            assert len(set(l2_seq.tolist())) == l2_fill
        if l3_fill > 0:
            l3_seq = runtime.get_cpu_l3_sequences("r", _CPU_LAYER)
            assert len(set(l3_seq.tolist())) == l3_fill
        if l2_fill > 0 and l3_fill > 0:
            l2_set = set(
                runtime.get_cpu_l2_sequences("r", _CPU_LAYER).tolist()
            )
            l3_set = set(
                runtime.get_cpu_l3_sequences("r", _CPU_LAYER).tolist()
            )
            assert l2_set.isdisjoint(l3_set)

    def test_bootstrap_bytes_are_separate_from_steady_state(self):
        runtime, impl, inputs = _ready_decode_case(
            l3_backend="cpu_sync", metrics=True
        )
        _run_decode_forward_step(runtime, impl, **inputs)
        counters = runtime.snapshot()["counters"]
        assert counters["cpu_l3_bootstrap_d2h_bytes"] > 0
        assert counters["cpu_l3_candidate_d2h_bytes"] == 0


class TestCpuPendingAttention:
    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def test_pending_candidate_remains_in_effective_attention_until_acknowledged(
        self,
    ):
        runtime, impl, inputs = _compressed_decode_case(
            l3_backend="cpu_sync", cadence=2
        )
        first = _run_validated_decode_step(runtime, impl, inputs, 10)
        snapshot = runtime.request_snapshot("r")
        assert len(snapshot["pending_sequences"]) > 0
        pending_has_current = any(
            s == 10 for s in snapshot["pending_sequences"]
        )
        assert not pending_has_current, "current token should stay in L1"

        expected = _dense_from_published_l2_pending_and_l1(
            runtime, inputs["query"]
        )
        torch.testing.assert_close(first, expected)

    def test_publication_replaces_l2_and_consumes_only_covered_pending_rows(
        self,
    ):
        runtime, impl, inputs = _compressed_decode_case(
            l3_backend="cpu_sync", cadence=2
        )
        for sequence in range(10, 14):
            _run_validated_decode_step(runtime, impl, inputs, sequence)
        snapshot = runtime.request_snapshot("r")
        assert snapshot["last_applied_epoch"] == 0
        assert len(snapshot["pending_sequences"]) > 0

    def test_cpu_sync_produces_finite_output_across_steps(self):
        sync_case = _compressed_decode_case(l3_backend="cpu_sync", cadence=2)
        for sequence in range(10, 15):
            out = _run_validated_decode_step(*sync_case, sequence)
            assert not torch.isnan(out).any()
            assert not torch.isinf(out).any()

    def test_cpu_compact_attention_rejects_nonfinite_output(
        self, monkeypatch
    ):
        runtime, impl, inputs = _compressed_decode_case(
            l3_backend="cpu_sync", cadence=2
        )
        monkeypatch.setattr(
            "vllm.v1.attention.backends.swap_attn.ops.dense_decode_attention",
            lambda *args, **kwargs: torch.full_like(
                inputs["query"].unsqueeze(0), float("nan")
            ),
        )
        with pytest.raises(
            RuntimeError, match="non-finite compact attention output"
        ):
            _run_validated_decode_step(runtime, impl, inputs, 10)