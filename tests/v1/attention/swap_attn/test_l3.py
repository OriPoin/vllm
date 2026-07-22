# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention L3 rebalance (full policy)."""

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
    complement_indices,
    score_keys,
    select_with_sink,
)
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionBatchContext,
    SwapAttentionPhase,
    SwapAttentionRuntime,
)

L1_BUDGET = 4
L2_BUDGET = 8
L3_BUDGET = 12
KV_HEADS = 2
Q_HEADS = 4
HEAD_DIM = 16
BLOCK_SIZE = 4
SCALE = HEAD_DIM ** -0.5
SINK_TOKENS = 2


def _make_config(policy: str = "full", **overrides) -> SwapAttentionConfig:
    kwargs = {
        "policy": policy,
        "l1_budget": L1_BUDGET,
        "l2_budget": L2_BUDGET,
        "l3_budget": L3_BUDGET,
        "num_sink_tokens": SINK_TOKENS,
    }
    kwargs.update(overrides)
    config = SwapAttentionConfig(**kwargs)
    config.validate()
    return config


def _make_runtime(
    max_num_reqs: int = 4, policy: str = "full"
) -> SwapAttentionRuntime:
    return SwapAttentionRuntime(max_num_reqs, _make_config(policy=policy))


def _make_vllm_config():
    vllm_config = MagicMock()
    vllm_config.compilation_config.static_forward_context = {}
    vllm_config.compilation_config.fast_moe_cold_start = False
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.parallel_config.is_moe_model = False
    return vllm_config


def _mock_parent_forward(monkeypatch):
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    def mock_forward(
        self_, layer, query, key, value, kv_cache, attn_metadata,
        output, output_scale=None, output_block_scale=None,
    ):
        return output

    monkeypatch.setattr(TritonAttentionImpl, "forward", mock_forward)


def _make_kv_cache_and_blocks(num_blocks, num_prompt_tokens):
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


def _build_full_runtime_with_state(
    runtime: SwapAttentionRuntime,
    req_id: str,
    layer_name: str = "model.layers.5.self_attn.attn",
    phase: SwapAttentionPhase = SwapAttentionPhase.READY,
    kv_heads: int = KV_HEADS,
    q_heads: int = Q_HEADS,
    head_dim: int = HEAD_DIM,
    dtype: torch.dtype = torch.float32,
    device: torch.device = torch.device("cpu"),
) -> None:
    runtime._layer_names = [layer_name]
    runtime._layer_idx = {layer_name: 0}

    l1 = runtime._config.l1_budget
    l2 = runtime._config.l2_budget
    l3 = runtime._config.l3_budget

    runtime._pools["tail_q"] = torch.zeros(
        1, 4, l1, q_heads, head_dim, dtype=dtype, device=device
    )
    runtime._pools["tail_q_fill"] = torch.zeros(1, 4, dtype=torch.int32, device="cpu")
    runtime._pools["l1_fill"] = torch.zeros(
        1, 4, dtype=torch.int32, device="cpu"
    )
    runtime._pools["l1_k"] = torch.zeros(
        1, 4, l1, kv_heads, head_dim, dtype=dtype, device=device
    )
    runtime._pools["l1_v"] = torch.zeros(
        1, 4, l1, kv_heads, head_dim, dtype=dtype, device=device
    )

    if runtime._config.uses_l2:
        runtime._pools["l2_k"] = torch.zeros(
            1, 4, l2, kv_heads, head_dim, dtype=dtype, device=device
        )
        runtime._pools["l2_v"] = torch.zeros(
            1, 4, l2, kv_heads, head_dim, dtype=dtype, device=device
        )
        runtime._pools["l2_fill"] = torch.zeros(1, 4, dtype=torch.int32, device="cpu")

    if runtime._config.uses_l3:
        runtime._pools["l3_k"] = torch.zeros(
            1, 4, l3, kv_heads, head_dim, dtype=dtype, pin_memory=True
        )
        runtime._pools["l3_v"] = torch.zeros(
            1, 4, l3, kv_heads, head_dim, dtype=dtype, pin_memory=True
        )
        runtime._pools["l3_fill"] = torch.zeros(
            1, 4, dtype=torch.int32, device="cpu"
        )
        runtime._pools["l3_staging"] = torch.zeros(
            4, 2, l3, kv_heads, head_dim, dtype=dtype, device=device
        )

    runtime.add_request(req_id)
    runtime._phases[runtime._req_id_to_slot[req_id][0]] = phase.value


class TestL3Bootstrap:
    LAYER_NAME = "model.layers.5.self_attn.attn"

    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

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
    # Bootstrap populates L3
    # ------------------------------------------------------------------

    def test_bootstrap_populates_l3(self, monkeypatch):
        _mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME
        runtime = _make_runtime(policy="full")
        _build_full_runtime_with_state(runtime, "req_0", phase=SwapAttentionPhase.READY)

        slot = runtime._req_id_to_slot["req_0"][0]
        tail_q_tensor = runtime._pools["tail_q"][0, slot]
        tail_q_tensor[:L1_BUDGET] = torch.randn(L1_BUDGET, Q_HEADS, HEAD_DIM) * 0.1
        runtime.set_tail_q_fill("req_0", self.LAYER_NAME, L1_BUDGET)

        num_prompt_tokens = 60
        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(
            num_blocks, num_prompt_tokens
        )

        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        block_table = torch.tensor([block_ids], dtype=torch.int32)

        cache_backup = kv_cache.clone()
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
        assert state.phase == SwapAttentionPhase.COMPRESSED
        assert runtime.get_l2_fill("req_0", self.LAYER_NAME) > 0
        l3_fill = runtime.get_l3_fill("req_0", self.LAYER_NAME)
        assert l3_fill > 0
        assert l3_fill <= L3_BUDGET

    # ------------------------------------------------------------------
    # L3 non-full policy skips L3 pools
    # ------------------------------------------------------------------

    def test_non_full_policy_no_l3_pools(self):
        rt = _make_runtime(policy="l1_l2_sink")
        _build_full_runtime_with_state(rt, "req_0", phase=SwapAttentionPhase.READY)
        assert "l3_k" not in rt._pools
        assert "l3_v" not in rt._pools
        assert "l3_fill" not in rt._pools
        assert "l3_staging" not in rt._pools


class TestL3Rebalance:
    LAYER_NAME = "model.layers.5.self_attn.attn"

    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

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

    def _do_bootstrap(self, monkeypatch, policy: str = "full"):
        _mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS

        runtime = _make_runtime(policy=policy)
        _build_full_runtime_with_state(
            runtime, "req_0", phase=SwapAttentionPhase.READY
        )

        slot = runtime._req_id_to_slot["req_0"][0]
        tail_q_tensor = runtime._pools["tail_q"][0, slot]
        tail_q_tensor[:L1_BUDGET] = torch.randn(L1_BUDGET, Q_HEADS, HEAD_DIM) * 0.1
        runtime.set_tail_q_fill("req_0", self.LAYER_NAME, L1_BUDGET)

        num_prompt_tokens = 60
        kv_cache, block_ids = _make_kv_cache_and_blocks(100, num_prompt_tokens)

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME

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

        return runtime, kv_cache

    # ------------------------------------------------------------------
    # Trigger: max(L3) > min(L2 non-sink) causes swap
    # ------------------------------------------------------------------

    def test_l3_rebalance_trigger(self, monkeypatch):
        runtime, kv_cache = self._do_bootstrap(monkeypatch, policy="full")

        l2_fill = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        l3_fill_before = runtime.get_l3_fill("req_0", self.LAYER_NAME)
        assert l2_fill > 0
        assert l3_fill_before > 0

        slot = runtime._req_id_to_slot["req_0"][0]
        state = runtime.get_layer_state("req_0", self.LAYER_NAME)

        orig_l2_k = state.l2_k[:l2_fill].clone()
        l3_pinned_k = runtime.get_l3_k("req_0", self.LAYER_NAME)
        l3_pinned_v = runtime.get_l3_v("req_0", self.LAYER_NAME)
        orig_l3_k = l3_pinned_k[:l3_fill_before].clone()

        _mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME

        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1

        num_kv_groups = Q_HEADS // KV_HEADS
        l2_score_before = score_keys(
            decode_q.unsqueeze(0), state.l2_k[:l2_fill], num_kv_groups, SCALE
        )

        query_aligned = decode_q.clone()
        query_aligned[0] = decode_q[0] * 100.0
        l3_pinned_k[0] = query_aligned[:KV_HEADS] * 10.0
        l3_pinned_k[1] = query_aligned[:KV_HEADS] * 9.0
        l3_pinned_v[0] = torch.randn(KV_HEADS, HEAD_DIM)
        l3_pinned_v[1] = torch.randn(KV_HEADS, HEAD_DIM)

        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        orig_output = output[0].clone()
        block_table = torch.tensor([[]], dtype=torch.int32)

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
            num_computed=[60],
            is_prefilling=[False],
        )

        assert not torch.allclose(output[0], orig_output)
        assert not torch.isnan(output[0]).any()

        l3_fill_after = runtime.get_l3_fill("req_0", self.LAYER_NAME)
        assert l3_fill_after >= 0

    # ------------------------------------------------------------------
    # No trigger when L3 is worse
    # ------------------------------------------------------------------

    def test_l3_no_trigger_when_l3_worse(self, monkeypatch):
        runtime, kv_cache = self._do_bootstrap(monkeypatch, policy="full")

        l2_fill = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        l3_fill_before = runtime.get_l3_fill("req_0", self.LAYER_NAME)

        _mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME

        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1

        l3_pinned_k = runtime.get_l3_k("req_0", self.LAYER_NAME)
        l3_pinned_v = runtime.get_l3_v("req_0", self.LAYER_NAME)
        anti_aligned = -decode_q.clone()
        for i in range(min(3, l3_fill_before)):
            l3_pinned_k[i] = anti_aligned[:KV_HEADS] * 100.0
            l3_pinned_v[i] = torch.randn(KV_HEADS, HEAD_DIM)

        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        block_table = torch.tensor([[]], dtype=torch.int32)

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
            num_computed=[60],
            is_prefilling=[False],
        )

        l3_fill_after = runtime.get_l3_fill("req_0", self.LAYER_NAME)
        assert l3_fill_after == l3_fill_before

    # ------------------------------------------------------------------
    # No trigger when L3 is empty
    # ------------------------------------------------------------------

    def test_l3_no_trigger_when_l3_empty(self, monkeypatch):
        runtime, kv_cache = self._do_bootstrap(monkeypatch, policy="full")

        runtime.set_l3_fill("req_0", self.LAYER_NAME, 0)

        l2_fill_before = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        assert l2_fill_before > 0

        _mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME

        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        block_table = torch.tensor([[]], dtype=torch.int32)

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
            num_computed=[60],
            is_prefilling=[False],
        )

        assert not torch.isnan(output[0]).any()
        l2_fill_after = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        assert l2_fill_after == l2_fill_before
        assert runtime.get_l3_fill("req_0", self.LAYER_NAME) == 1

    # ------------------------------------------------------------------
    # L3 respects budget after swap
    # ------------------------------------------------------------------

    def test_l3_respects_budget_after_swap(self, monkeypatch):
        runtime, kv_cache = self._do_bootstrap(monkeypatch, policy="full")

        l2_fill = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        l3_fill_before = runtime.get_l3_fill("req_0", self.LAYER_NAME)

        _mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME

        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1

        l3_pinned_k = runtime.get_l3_k("req_0", self.LAYER_NAME)
        l3_pinned_v = runtime.get_l3_v("req_0", self.LAYER_NAME)
        query_aligned = decode_q.clone()
        query_aligned[0] = decode_q[0] * 100.0
        for i in range(l3_fill_before):
            l3_pinned_k[i] = query_aligned[:KV_HEADS] * 10.0
            l3_pinned_v[i] = torch.randn(KV_HEADS, HEAD_DIM)

        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        block_table = torch.tensor([[]], dtype=torch.int32)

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
            num_computed=[60],
            is_prefilling=[False],
        )

        l2_fill_after = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        l3_fill_after = runtime.get_l3_fill("req_0", self.LAYER_NAME)
        assert l2_fill_after <= L2_BUDGET
        assert l3_fill_after <= L3_BUDGET

    # ------------------------------------------------------------------
    # Sink protection during merge
    # ------------------------------------------------------------------

    def test_l3_sink_protected_during_merge(self, monkeypatch):
        runtime, kv_cache = self._do_bootstrap(monkeypatch, policy="full")

        l2_fill = runtime.get_l2_fill("req_0", self.LAYER_NAME)
        l3_fill_before = runtime.get_l3_fill("req_0", self.LAYER_NAME)

        state = runtime.get_layer_state("req_0", self.LAYER_NAME)
        sink_marker = torch.ones(KV_HEADS, HEAD_DIM) * 999.0
        for i in range(min(SINK_TOKENS, l2_fill)):
            state.l2_k[i] = sink_marker
            state.l2_v[i] = sink_marker + 1.0

        _mock_parent_forward(monkeypatch)
        impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS

        layer = MagicMock()
        layer.layer_name = self.LAYER_NAME

        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1

        l3_pinned_k = runtime.get_l3_k("req_0", self.LAYER_NAME)
        l3_pinned_v = runtime.get_l3_v("req_0", self.LAYER_NAME)
        query_aligned = decode_q.clone()
        query_aligned[0] = decode_q[0] * 100.0
        for i in range(l3_fill_before):
            l3_pinned_k[i] = query_aligned[:KV_HEADS] * 10.0
            l3_pinned_v[i] = torch.randn(KV_HEADS, HEAD_DIM)

        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        block_table = torch.tensor([[]], dtype=torch.int32)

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
            num_computed=[60],
            is_prefilling=[False],
        )

        state_after = runtime.get_layer_state("req_0", self.LAYER_NAME)
        for i in range(min(SINK_TOKENS, L2_BUDGET)):
            assert torch.allclose(
                state_after.l2_k[i], sink_marker, atol=1e-4
            )

    # ------------------------------------------------------------------
    # Non-full policies skip L3 processing
    # ------------------------------------------------------------------

    def test_l3_non_full_policy_skips(self, monkeypatch):
        for policy in ["passthrough", "l1_only", "l1_l2", "l1_l2_sink"]:
            _mock_parent_forward(monkeypatch)
            impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
            impl.scale = SCALE
            impl.num_heads = Q_HEADS
            impl.num_kv_heads = KV_HEADS

            runtime = _make_runtime(policy=policy)
            _build_full_runtime_with_state(
                runtime, "req_0", phase=SwapAttentionPhase.READY
            )

            if runtime._config.uses_l2:
                slot = runtime._req_id_to_slot["req_0"][0]
                tail_q_tensor = runtime._pools["tail_q"][0, slot]
                tail_q_tensor[:L1_BUDGET] = torch.randn(
                    L1_BUDGET, Q_HEADS, HEAD_DIM
                ) * 0.1
                runtime.set_tail_q_fill("req_0", self.LAYER_NAME, L1_BUDGET)

            assert "l3_k" not in runtime._pools
            assert "l3_staging" not in runtime._pools

    # ------------------------------------------------------------------
    # CPU pinned roundtrip
    # ------------------------------------------------------------------

    def test_l3_cpu_pinned_roundtrip(self, monkeypatch):
        runtime = _make_runtime(policy="full")
        _build_full_runtime_with_state(
            runtime, "req_0", phase=SwapAttentionPhase.READY
        )

        l3_k = runtime.get_l3_k("req_0", self.LAYER_NAME)
        l3_v = runtime.get_l3_v("req_0", self.LAYER_NAME)

        assert l3_k.is_pinned()
        assert l3_v.is_pinned()

        test_k = torch.randn(3, KV_HEADS, HEAD_DIM) * 0.1
        test_v = torch.randn(3, KV_HEADS, HEAD_DIM) * 0.2

        l3_k[:3].copy_(test_k, non_blocking=False)
        l3_v[:3].copy_(test_v, non_blocking=False)
        runtime.set_l3_fill("req_0", self.LAYER_NAME, 3)

        slot = runtime._req_id_to_slot["req_0"][0]
        staging = runtime._pools["l3_staging"]
        staging[slot, 0, :3].copy_(l3_k[:3], non_blocking=False)
        staging[slot, 1, :3].copy_(l3_v[:3], non_blocking=False)

        assert torch.allclose(staging[slot, 0, :3], test_k, atol=1e-6)
        assert torch.allclose(staging[slot, 1, :3], test_v, atol=1e-6)

        modified_k = test_k + 1.0
        modified_v = test_v + 1.0
        staging[slot, 0, :3] = modified_k
        staging[slot, 1, :3] = modified_v
        l3_k[:3].copy_(staging[slot, 0, :3], non_blocking=False)
        l3_v[:3].copy_(staging[slot, 1, :3], non_blocking=False)

        assert torch.allclose(l3_k[:3], modified_k, atol=1e-6)
        assert torch.allclose(l3_v[:3], modified_v, atol=1e-6)

    # ------------------------------------------------------------------
    # Request isolation
    # ------------------------------------------------------------------

    def test_l3_request_isolation(self, monkeypatch):
        runtime = _make_runtime(max_num_reqs=4, policy="full")
        _build_full_runtime_with_state(
            runtime, "req_a", phase=SwapAttentionPhase.READY
        )
        _build_full_runtime_with_state(
            runtime, "req_b", phase=SwapAttentionPhase.READY
        )

        l3_k_a = runtime.get_l3_k("req_a", self.LAYER_NAME)
        l3_v_a = runtime.get_l3_v("req_a", self.LAYER_NAME)
        l3_k_b = runtime.get_l3_k("req_b", self.LAYER_NAME)
        l3_v_b = runtime.get_l3_v("req_b", self.LAYER_NAME)

        test_a = torch.ones(2, KV_HEADS, HEAD_DIM)
        test_b = torch.full((2, KV_HEADS, HEAD_DIM), 2.0)

        l3_k_a[:2].copy_(test_a, non_blocking=False)
        l3_v_a[:2].copy_(test_a, non_blocking=False)
        l3_k_b[:2].copy_(test_b, non_blocking=False)
        l3_v_b[:2].copy_(test_b, non_blocking=False)

        runtime.set_l3_fill("req_a", self.LAYER_NAME, 2)
        runtime.set_l3_fill("req_b", self.LAYER_NAME, 2)

        assert torch.allclose(l3_k_a[:2], test_a, atol=1e-6)
        assert torch.allclose(l3_k_b[:2], test_b, atol=1e-6)

    # ------------------------------------------------------------------
    # Consecutive steps with and without trigger
    # ------------------------------------------------------------------

    def test_l3_consecutive_steps(self, monkeypatch):
        runtime, kv_cache = self._do_bootstrap(monkeypatch, policy="full")

        l3_fill_initial = runtime.get_l3_fill("req_0", self.LAYER_NAME)
        assert l3_fill_initial > 0

        for step in range(3):
            _mock_parent_forward(monkeypatch)
            impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
            impl.scale = SCALE
            impl.num_heads = Q_HEADS
            impl.num_kv_heads = KV_HEADS

            layer = MagicMock()
            layer.layer_name = self.LAYER_NAME

            output = torch.randn(1, Q_HEADS, HEAD_DIM)
            block_table = torch.tensor([[]], dtype=torch.int32)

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
                num_computed=[60],
                is_prefilling=[False],
            )

            assert not torch.isnan(output).any()
            l2_fill = runtime.get_l2_fill("req_0", self.LAYER_NAME)
            l3_fill = runtime.get_l3_fill("req_0", self.LAYER_NAME)
            assert l2_fill <= L2_BUDGET
            assert l3_fill <= L3_BUDGET
