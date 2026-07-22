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