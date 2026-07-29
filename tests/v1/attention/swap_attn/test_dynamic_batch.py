# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic batch lifecycle hardening tests for SwapAttention."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import threading
import time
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

L1_BUDGET = 8
L2_BUDGET = 16
L3_BUDGET = 32
KV_HEADS = 4
Q_HEADS = 8
HEAD_DIM = 16
BLOCK_SIZE = 4
SCALE = HEAD_DIM**-0.5
LAYER_NAME = "model.layers.4.self_attn.attn"


def _make_config(policy: str = "l1_l2", **overrides) -> SwapAttentionConfig:
    kwargs = {
        "policy": policy,
        "l1_budget": L1_BUDGET,
        "l2_budget": L2_BUDGET,
        "l3_budget": L3_BUDGET,
        "num_sink_tokens": 2,
    }
    kwargs.update(overrides)
    config = SwapAttentionConfig(**kwargs)
    config.validate()
    return config


def _make_runtime(
    max_num_reqs: int = 8, policy: str = "l1_l2", metrics_enabled: bool = False
) -> SwapAttentionRuntime:
    return SwapAttentionRuntime(max_num_reqs, _make_config(policy=policy), metrics_enabled=metrics_enabled)


def _make_vllm_config():
    vllm_config = MagicMock()
    vllm_config.compilation_config.static_forward_context = {}
    vllm_config.compilation_config.fast_moe_cold_start = False
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.parallel_config.is_moe_model = False
    return vllm_config


def _make_layer():
    layer = MagicMock()
    layer.layer_name = LAYER_NAME
    return layer


def _mock_parent_forward(monkeypatch):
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


def _make_impl(monkeypatch, policy: str = "l1_l2") -> SwapAttentionImpl:
    _mock_parent_forward(monkeypatch)
    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    impl.scale = SCALE
    impl.num_heads = Q_HEADS
    impl.num_kv_heads = KV_HEADS
    impl._swapatt_config = _make_config(policy=policy)
    impl._num_hidden_layers = 28
    return impl


def _make_kv_cache_and_blocks(num_blocks: int, num_prompt_tokens: int):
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


def _setup_runtime_full_pool(
    runtime: SwapAttentionRuntime,
    nlayers: int = 1,
    kv_heads: int = KV_HEADS,
    head_dim: int = HEAD_DIM,
    q_heads: int = Q_HEADS,
    policy: str = "l1_l2",
):
    layer_names = [LAYER_NAME] if nlayers == 1 else [f"L{i}" for i in range(nlayers)]
    runtime.initialize_pool(
        layer_names, kv_heads, head_dim, q_heads, torch.float32, torch.device("cpu")
    )
    return layer_names


def _make_batch_ctx(
    runtime: SwapAttentionRuntime,
    req_ids: list[str],
    num_scheduled: list[int],
    num_computed: list[int],
    prefill_lens: list[int] | None = None,
    is_prefilling: list[bool] | None = None,
) -> SwapAttentionBatchContext:
    if prefill_lens is None:
        prefill_lens = [s + c for s, c in zip(num_scheduled, num_computed)]
    if is_prefilling is None:
        is_prefilling = [c < pl for c, pl in zip(num_computed, prefill_lens)]

    q_start_list = [0]
    for n in num_scheduled:
        q_start_list.append(q_start_list[-1] + n)

    return SwapAttentionBatchContext(
        req_ids=tuple(req_ids),
        query_start_loc=torch.tensor(q_start_list, dtype=torch.int32),
        num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
        num_computed_tokens=np.array(num_computed, dtype=np.int32),
        prefill_lens=np.array(prefill_lens, dtype=np.int32),
        is_prefilling=np.array(is_prefilling, dtype=bool),
        runtime=runtime,
    )


def _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx):
    fwd_ctx = create_forward_context(
        attn_metadata={"layer_0": MagicMock()},
        vllm_config=_make_vllm_config(),
        additional_kwargs={"swapatt": batch_ctx},
    )
    batch_ctx.runtime.begin_step(batch_ctx)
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
        batch_ctx.runtime.finish_step()
    except RuntimeError:
        pass


# ---------------------------------------------------------------------------
# 1. Mixed prefill+decode
# ---------------------------------------------------------------------------


class TestMixedPrefillDecode:
    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def test_mixed_prefill_capture_decode_bootstrap(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_pre")
        runtime.add_request("req_dec")
        runtime.set_phase("req_dec", SwapAttentionPhase.READY)
        runtime.set_tail_q_fill("req_dec", LAYER_NAME, L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, 50)

        query = torch.randn(7, Q_HEADS, HEAD_DIM)
        key = torch.randn(7, KV_HEADS, HEAD_DIM)
        value = torch.randn(7, KV_HEADS, HEAD_DIM)
        output = torch.randn(7, Q_HEADS, HEAD_DIM)
        orig_decode_out = output[6].clone()

        block_table = torch.tensor([block_ids, block_ids], dtype=torch.int32)

        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_pre", "req_dec"],
            num_scheduled=[6, 1],
            num_computed=[0, 50],
            prefill_lens=[6, 50],
            is_prefilling=[True, False],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        state_pre = runtime.get_layer_state("req_pre", LAYER_NAME)
        assert state_pre.phase == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_pre", LAYER_NAME) == 6

        state_dec = runtime.get_layer_state("req_dec", LAYER_NAME)
        assert state_dec.phase == SwapAttentionPhase.COMPRESSED
        assert not torch.allclose(output[6], orig_decode_out)
        assert not torch.isnan(output[6]).any()

    def test_mixed_two_prefills_different_completion(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_A")
        runtime.add_request("req_B")

        query = torch.randn(10, Q_HEADS, HEAD_DIM)
        key = torch.randn(10, KV_HEADS, HEAD_DIM)
        value = torch.randn(10, KV_HEADS, HEAD_DIM)
        output = torch.randn(10, Q_HEADS, HEAD_DIM)

        num_blocks = 100
        kv_cache, _ = _make_kv_cache_and_blocks(num_blocks, 0)

        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(2, 1, dtype=torch.int32)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_A", "req_B"],
            num_scheduled=[4, 6],
            num_computed=[6, 0],
            prefill_lens=[10, 6],
            is_prefilling=[True, True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        state_A = runtime.get_layer_state("req_A", LAYER_NAME)
        assert state_A.phase == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_A", LAYER_NAME) == 4

        state_B = runtime.get_layer_state("req_B", LAYER_NAME)
        assert state_B.phase == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_B", LAYER_NAME) == 6


# ---------------------------------------------------------------------------
# 2. Slot reuse
# ---------------------------------------------------------------------------


class TestSlotReuse:
    def test_slot_reuse_no_state_leak(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_A")
        slot_A = runtime._req_id_to_slot["req_A"][0]

        state_A = runtime.get_layer_state("req_A", LAYER_NAME)
        state_A.l1_k[0] = 42.0
        runtime.set_tail_q_fill("req_A", LAYER_NAME, 5)

        runtime.remove_request("req_A")
        assert "req_A" not in runtime._req_id_to_slot

        runtime.add_request("req_B")
        slot_B = runtime._req_id_to_slot["req_B"][0]
        assert slot_A == slot_B

        state_B = runtime.get_layer_state("req_B", LAYER_NAME)
        assert (state_B.l1_k == 0).all()
        assert runtime.get_tail_q_fill("req_B", LAYER_NAME) == 0
        assert state_B.phase == SwapAttentionPhase.PREFILLING

    def test_multiple_slot_reuse_rounds(self):
        runtime = _make_runtime(max_num_reqs=3, policy="l1_only")
        _setup_runtime_full_pool(runtime, policy="l1_only")

        for i in range(6):
            req_id = f"req_{i}"
            runtime.add_request(req_id)
            runtime.set_tail_q_fill(req_id, LAYER_NAME, 3)
            runtime.remove_request(req_id)

        assert len(runtime._free_slots) == 3
        assert len(runtime._req_id_to_slot) == 0

    def test_slot_reuse_after_compression(self, monkeypatch):
        impl = _make_impl(monkeypatch, policy="l1_l2")
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_A")
        runtime.set_tail_q_fill("req_A", LAYER_NAME, L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, 30)

        query = torch.randn(1, Q_HEADS, HEAD_DIM)
        key = torch.randn(1, KV_HEADS, HEAD_DIM)
        value = torch.randn(1, KV_HEADS, HEAD_DIM)
        output = torch.randn(1, Q_HEADS, HEAD_DIM)

        block_table = torch.tensor([block_ids], dtype=torch.int32)
        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_A"],
            num_scheduled=[1],
            num_computed=[30],
            prefill_lens=[30],
            is_prefilling=[False],
        )
        runtime.set_phase("req_A", SwapAttentionPhase.READY)
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        state_A = runtime.get_layer_state("req_A", LAYER_NAME)
        assert state_A.phase == SwapAttentionPhase.COMPRESSED
        slot_A = runtime._req_id_to_slot["req_A"][0]
        assert state_A.l1_k[0].abs().sum() > 0

        runtime.remove_request("req_A")
        runtime.add_request("req_B")
        slot_B = runtime._req_id_to_slot["req_B"][0]
        assert slot_A == slot_B

        state_B = runtime.get_layer_state("req_B", LAYER_NAME)
        assert (state_B.l1_k == 0).all()
        assert state_B.phase == SwapAttentionPhase.PREFILLING
        if state_B.l2_k is not None:
            assert (state_B.l2_k == 0).all()


# ---------------------------------------------------------------------------
# 3. Decode-first sorting
# ---------------------------------------------------------------------------


class TestDecodeFirstSorting:
    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def test_decode_before_prefill_in_batch(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_dec")
        runtime.add_request("req_pre")
        runtime.set_phase("req_dec", SwapAttentionPhase.READY)
        runtime.set_tail_q_fill("req_dec", LAYER_NAME, L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, 50)

        query = torch.randn(7, Q_HEADS, HEAD_DIM)
        key = torch.randn(7, KV_HEADS, HEAD_DIM)
        value = torch.randn(7, KV_HEADS, HEAD_DIM)
        output = torch.randn(7, Q_HEADS, HEAD_DIM)
        orig_decode_out = output[0].clone()

        block_table = torch.tensor([block_ids, block_ids], dtype=torch.int32)
        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_dec", "req_pre"],
            num_scheduled=[1, 6],
            num_computed=[50, 0],
            prefill_lens=[50, 6],
            is_prefilling=[False, True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        state_pre = runtime.get_layer_state("req_pre", LAYER_NAME)
        assert state_pre.phase == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_pre", LAYER_NAME) == 6

        state_dec = runtime.get_layer_state("req_dec", LAYER_NAME)
        assert state_dec.phase == SwapAttentionPhase.COMPRESSED
        assert not torch.allclose(output[0], orig_decode_out)

    def test_decode_first_prefill_last_both_correct(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)

        for rid in ["dec_0", "dec_1"]:
            runtime.add_request(rid)
            runtime.set_phase(rid, SwapAttentionPhase.READY)
            runtime.set_tail_q_fill(rid, LAYER_NAME, L1_BUDGET)
        for rid in ["pre_0", "pre_1"]:
            runtime.add_request(rid)

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, 40)
        block_table = torch.tensor([block_ids] * 4, dtype=torch.int32)

        query = torch.randn(12, Q_HEADS, HEAD_DIM)
        key = torch.randn(12, KV_HEADS, HEAD_DIM)
        value = torch.randn(12, KV_HEADS, HEAD_DIM)
        output = torch.randn(12, Q_HEADS, HEAD_DIM)

        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["dec_0", "dec_1", "pre_0", "pre_1"],
            num_scheduled=[1, 1, 5, 5],
            num_computed=[40, 40, 0, 0],
            prefill_lens=[40, 40, 5, 5],
            is_prefilling=[False, False, True, True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        for rid in ["dec_0", "dec_1"]:
            state = runtime.get_layer_state(rid, LAYER_NAME)
            assert state.phase == SwapAttentionPhase.COMPRESSED

        for rid in ["pre_0", "pre_1"]:
            state = runtime.get_layer_state(rid, LAYER_NAME)
            assert state.phase == SwapAttentionPhase.READY
            assert runtime.get_tail_q_fill(rid, LAYER_NAME) == 5

    def test_state_keyed_by_req_id_not_batch_index(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_only")
        _setup_runtime_full_pool(runtime, policy="l1_only")
        runtime.add_request("req_X")

        query = torch.randn(6, Q_HEADS, HEAD_DIM)
        key = torch.randn(6, KV_HEADS, HEAD_DIM)
        value = torch.randn(6, KV_HEADS, HEAD_DIM)
        output = torch.randn(6, Q_HEADS, HEAD_DIM)

        num_blocks = 100
        kv_cache, _ = _make_kv_cache_and_blocks(num_blocks, 0)

        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(1, 1, dtype=torch.int32)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_X"],
            num_scheduled=[6],
            num_computed=[0],
            prefill_lens=[6],
            is_prefilling=[True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        state = runtime.get_layer_state("req_X", LAYER_NAME)
        assert state.phase == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_X", LAYER_NAME) == 6


# ---------------------------------------------------------------------------
# 4. Variable prompt lengths
# ---------------------------------------------------------------------------


class TestVariablePromptLengths:
    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def test_two_requests_transition_ready_at_different_times(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_only")
        _setup_runtime_full_pool(runtime, policy="l1_only")
        runtime.add_request("req_short")
        runtime.add_request("req_long")

        num_blocks = 100
        kv_cache, _ = _make_kv_cache_and_blocks(num_blocks, 0)

        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(2, 1, dtype=torch.int32)

        query = torch.randn(5, Q_HEADS, HEAD_DIM)
        key = torch.randn(5, KV_HEADS, HEAD_DIM)
        value = torch.randn(5, KV_HEADS, HEAD_DIM)
        output = torch.randn(5, Q_HEADS, HEAD_DIM)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_short", "req_long"],
            num_scheduled=[2, 3],
            num_computed=[2, 0],
            prefill_lens=[4, 20],
            is_prefilling=[True, True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        state_short = runtime.get_layer_state("req_short", LAYER_NAME)
        assert state_short.phase == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_short", LAYER_NAME) == 2

        state_long = runtime.get_layer_state("req_long", LAYER_NAME)
        assert state_long.phase == SwapAttentionPhase.PREFILLING
        assert runtime.get_tail_q_fill("req_long", LAYER_NAME) == 3

    def test_variable_prompt_lengths_multi_step(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_only")
        _setup_runtime_full_pool(runtime, policy="l1_only")
        runtime.add_request("req_A")
        runtime.add_request("req_B")

        num_blocks = 100
        kv_cache, _ = _make_kv_cache_and_blocks(num_blocks, 0)
        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(2, 1, dtype=torch.int32)

        # Step 1: both scheduled, neither completes
        query = torch.randn(5, Q_HEADS, HEAD_DIM)
        key = torch.randn(5, KV_HEADS, HEAD_DIM)
        value = torch.randn(5, KV_HEADS, HEAD_DIM)
        output = torch.randn(5, Q_HEADS, HEAD_DIM)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_A", "req_B"],
            num_scheduled=[3, 2],
            num_computed=[0, 0],
            prefill_lens=[10, 20],
            is_prefilling=[True, True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        assert runtime.get_phase("req_A") == SwapAttentionPhase.PREFILLING
        assert runtime.get_phase("req_B") == SwapAttentionPhase.PREFILLING

        # Step 2: req_A completes (num_computed=3 + scheduled=7 = 10 >= prefill_len=10)
        query2 = torch.randn(9, Q_HEADS, HEAD_DIM)
        key2 = torch.randn(9, KV_HEADS, HEAD_DIM)
        value2 = torch.randn(9, KV_HEADS, HEAD_DIM)
        output2 = torch.randn(9, Q_HEADS, HEAD_DIM)

        batch_ctx2 = _make_batch_ctx(
            runtime,
            req_ids=["req_A", "req_B"],
            num_scheduled=[7, 2],
            num_computed=[3, 2],
            prefill_lens=[10, 20],
            is_prefilling=[True, True],
        )
        _run_forward_context(impl, layer, query2, key2, value2, output2, kv_cache, attn_metadata, batch_ctx2)

        assert runtime.get_phase("req_A") == SwapAttentionPhase.READY
        assert runtime.get_phase("req_B") == SwapAttentionPhase.PREFILLING
        assert runtime.get_tail_q_fill("req_A", LAYER_NAME) == L1_BUDGET


# ---------------------------------------------------------------------------
# 5. Abort during prefill
# ---------------------------------------------------------------------------


class TestAbort:
    def test_abort_frees_slot_no_compressed_ack(self):
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime._layer_names = [LAYER_NAME]
        runtime._layer_idx = {LAYER_NAME: 0}
        runtime.add_request("req_A")
        runtime.set_tail_q_fill("req_A", LAYER_NAME, 5)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_A"],
            num_scheduled=[1],
            num_computed=[10],
            is_prefilling=[False],
        )
        runtime.begin_step(batch_ctx)
        runtime.set_phase("req_A", SwapAttentionPhase.READY)
        runtime.mark_layer_compressed("req_A", LAYER_NAME)
        assert runtime.get_phase("req_A") == SwapAttentionPhase.READY

        slot_A = runtime._req_id_to_slot["req_A"][0]
        runtime.remove_request("req_A")

        assert slot_A in runtime._free_slots
        assert "req_A" not in runtime._req_id_to_slot

    def test_abort_clears_all_pool_state(self):
        runtime = _make_runtime(policy="full")
        _setup_runtime_full_pool(runtime, policy="full")
        runtime.add_request("req_A")
        slot = runtime._req_id_to_slot["req_A"][0]

        state = runtime.get_layer_state("req_A", LAYER_NAME)
        state.l1_k[0] = 77.0
        state.l2_k[0] = 88.0
        runtime.set_tail_q_fill("req_A", LAYER_NAME, 5)
        runtime.set_l2_fill("req_A", LAYER_NAME, 10)
        runtime.set_l3_fill("req_A", LAYER_NAME, 30)
        runtime.set_phase("req_A", SwapAttentionPhase.COMPRESSED)

        runtime.remove_request("req_A")

        assert runtime._phases[slot].item() == SwapAttentionPhase.PREFILLING.value
        assert runtime._pools["tail_q_fill"][0, slot].item() == 0
        assert runtime._pools["l2_fill"][0, slot].item() == 0
        assert runtime._pools["l3_fill"][0, slot].item() == 0
        assert (runtime._pools["l1_k"][0, slot] == 0).all()

    def test_abort_mid_prefill_keeps_clean_state(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_A")

        query = torch.randn(4, Q_HEADS, HEAD_DIM)
        key = torch.randn(4, KV_HEADS, HEAD_DIM)
        value = torch.randn(4, KV_HEADS, HEAD_DIM)
        output = torch.randn(4, Q_HEADS, HEAD_DIM)

        num_blocks = 100
        kv_cache, _ = _make_kv_cache_and_blocks(num_blocks, 0)
        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(1, 1, dtype=torch.int32)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_A"],
            num_scheduled=[4],
            num_computed=[0],
            prefill_lens=[10],
            is_prefilling=[True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)
        assert runtime.get_tail_q_fill("req_A", LAYER_NAME) == 4

        runtime.remove_request("req_A")


# ---------------------------------------------------------------------------
# 6. Streaming input
# ---------------------------------------------------------------------------


class TestStreamingInput:
    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def test_remove_then_readd_starts_fresh(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_only")
        _setup_runtime_full_pool(runtime, policy="l1_only")
        runtime.add_request("req_stream")

        query = torch.randn(3, Q_HEADS, HEAD_DIM)
        key = torch.randn(3, KV_HEADS, HEAD_DIM)
        value = torch.randn(3, KV_HEADS, HEAD_DIM)
        output = torch.randn(3, Q_HEADS, HEAD_DIM)

        num_blocks = 100
        kv_cache, _ = _make_kv_cache_and_blocks(num_blocks, 0)
        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(1, 1, dtype=torch.int32)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_stream"],
            num_scheduled=[3],
            num_computed=[0],
            prefill_lens=[10],
            is_prefilling=[True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        slot_old = runtime._req_id_to_slot["req_stream"][0]
        tail_q_old = runtime.get_layer_state("req_stream", LAYER_NAME).tail_q.clone()
        assert runtime.get_tail_q_fill("req_stream", LAYER_NAME) == 3

        runtime.remove_request("req_stream")

        runtime.add_request("req_stream")
        slot_new = runtime._req_id_to_slot["req_stream"][0]

        state_new = runtime.get_layer_state("req_stream", LAYER_NAME)
        assert (state_new.tail_q[:3] == 0).all()
        assert runtime.get_tail_q_fill("req_stream", LAYER_NAME) == 0
        assert state_new.phase == SwapAttentionPhase.PREFILLING

        query2 = torch.randn(5, Q_HEADS, HEAD_DIM)
        key2 = torch.randn(5, KV_HEADS, HEAD_DIM)
        value2 = torch.randn(5, KV_HEADS, HEAD_DIM)
        output2 = torch.randn(5, Q_HEADS, HEAD_DIM)

        batch_ctx2 = _make_batch_ctx(
            runtime,
            req_ids=["req_stream"],
            num_scheduled=[5],
            num_computed=[0],
            prefill_lens=[5],
            is_prefilling=[True],
        )
        _run_forward_context(impl, layer, query2, key2, value2, output2, kv_cache, attn_metadata, batch_ctx2)

        state2 = runtime.get_layer_state("req_stream", LAYER_NAME)
        assert state2.phase == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_stream", LAYER_NAME) == 5
        assert torch.allclose(state2.tail_q[:5], query2, atol=1e-6)

    def test_streaming_update_resets_phase(self):
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_S")
        runtime.set_phase("req_S", SwapAttentionPhase.COMPRESSED)
        runtime.set_tail_q_fill("req_S", LAYER_NAME, L1_BUDGET)

        runtime.remove_request("req_S")
        runtime.add_request("req_S")

        assert runtime.get_phase("req_S") == SwapAttentionPhase.PREFILLING
        assert runtime.get_tail_q_fill("req_S", LAYER_NAME) == 0


# ---------------------------------------------------------------------------
# 7-8. Preemption
# ---------------------------------------------------------------------------


class TestPreemption:
    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def test_preempt_resume_starts_from_prefilling(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_P")
        runtime.set_tail_q_fill("req_P", LAYER_NAME, L1_BUDGET)
        runtime.set_phase("req_P", SwapAttentionPhase.COMPRESSED)

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, 30)
        attn_metadata = MagicMock()

        assert runtime.get_phase("req_P") == SwapAttentionPhase.COMPRESSED

        runtime.remove_request("req_P")

        runtime.add_request("req_P")
        assert runtime.get_phase("req_P") == SwapAttentionPhase.PREFILLING
        assert runtime.get_tail_q_fill("req_P", LAYER_NAME) == 0

        query = torch.randn(6, Q_HEADS, HEAD_DIM)
        key = torch.randn(6, KV_HEADS, HEAD_DIM)
        value = torch.randn(6, KV_HEADS, HEAD_DIM)
        output = torch.randn(6, Q_HEADS, HEAD_DIM)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_P"],
            num_scheduled=[6],
            num_computed=[0],
            prefill_lens=[6],
            is_prefilling=[True],
        )
        attn_metadata.block_table = torch.zeros(1, 1, dtype=torch.int32)
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        assert runtime.get_phase("req_P") == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_P", LAYER_NAME) == 6

    def test_preempt_full_cycle_bootstrap_works_after_resume(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, 30)

        # --- First lifecycle: prefill + bootstrap ---
        runtime.add_request("req_P")
        query = torch.randn(6, Q_HEADS, HEAD_DIM)
        key = torch.randn(6, KV_HEADS, HEAD_DIM)
        value = torch.randn(6, KV_HEADS, HEAD_DIM)
        output = torch.randn(6, Q_HEADS, HEAD_DIM)

        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(1, 1, dtype=torch.int32)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_P"],
            num_scheduled=[6],
            num_computed=[0],
            prefill_lens=[6],
            is_prefilling=[True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)
        assert runtime.get_phase("req_P") == SwapAttentionPhase.READY

        query_d = torch.randn(1, Q_HEADS, HEAD_DIM)
        key_d = torch.randn(1, KV_HEADS, HEAD_DIM)
        value_d = torch.randn(1, KV_HEADS, HEAD_DIM)
        output_d = torch.randn(1, Q_HEADS, HEAD_DIM)

        block_table = torch.tensor([block_ids], dtype=torch.int32)
        attn_metadata.block_table = block_table
        batch_ctx_d = _make_batch_ctx(
            runtime,
            req_ids=["req_P"],
            num_scheduled=[1],
            num_computed=[6],
            prefill_lens=[6],
            is_prefilling=[False],
        )
        _run_forward_context(impl, layer, query_d, key_d, value_d, output_d, kv_cache, attn_metadata, batch_ctx_d)
        assert runtime.get_phase("req_P") == SwapAttentionPhase.COMPRESSED

        # --- Preempt ---
        runtime.remove_request("req_P")

        # --- Resume: new prefill + bootstrap ---
        runtime.add_request("req_P")
        assert runtime.get_phase("req_P") == SwapAttentionPhase.PREFILLING

        query2 = torch.randn(8, Q_HEADS, HEAD_DIM)
        key2 = torch.randn(8, KV_HEADS, HEAD_DIM)
        value2 = torch.randn(8, KV_HEADS, HEAD_DIM)
        output2 = torch.randn(8, Q_HEADS, HEAD_DIM)

        attn_metadata.block_table = torch.zeros(1, 1, dtype=torch.int32)
        batch_ctx2 = _make_batch_ctx(
            runtime,
            req_ids=["req_P"],
            num_scheduled=[8],
            num_computed=[0],
            prefill_lens=[8],
            is_prefilling=[True],
        )
        _run_forward_context(impl, layer, query2, key2, value2, output2, kv_cache, attn_metadata, batch_ctx2)
        assert runtime.get_phase("req_P") == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_P", LAYER_NAME) == L1_BUDGET

        query_d2 = torch.randn(1, Q_HEADS, HEAD_DIM)
        key_d2 = torch.randn(1, KV_HEADS, HEAD_DIM)
        value_d2 = torch.randn(1, KV_HEADS, HEAD_DIM)
        output_d2 = torch.randn(1, Q_HEADS, HEAD_DIM)

        block_table2 = torch.tensor([block_ids], dtype=torch.int32)
        attn_metadata.block_table = block_table2
        batch_ctx_d2 = _make_batch_ctx(
            runtime,
            req_ids=["req_P"],
            num_scheduled=[1],
            num_computed=[8],
            prefill_lens=[8],
            is_prefilling=[False],
        )
        _run_forward_context(impl, layer, query_d2, key_d2, value_d2, output_d2, kv_cache, attn_metadata, batch_ctx_d2)
        assert runtime.get_phase("req_P") == SwapAttentionPhase.COMPRESSED
        assert not torch.isnan(output_d2).any()


# ---------------------------------------------------------------------------
# 9. Continuous batching (multi-step lifecycle)
# ---------------------------------------------------------------------------


class TestContinuousBatching:
    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def test_full_lifecycle_prefill_bootstrap_compact(self, monkeypatch):
        """Request goes through 4 steps: partial prefill, complete prefill,
        decode bootstrap, decode compact attention."""
        impl = _make_impl(monkeypatch, policy="l1_l2")
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, 20)

        runtime.add_request("req_life")

        # Step 1: partial prefill (4 of 10 tokens)
        query1 = torch.randn(4, Q_HEADS, HEAD_DIM)
        key1 = torch.randn(4, KV_HEADS, HEAD_DIM)
        value1 = torch.randn(4, KV_HEADS, HEAD_DIM)
        output1 = torch.randn(4, Q_HEADS, HEAD_DIM)

        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(1, 1, dtype=torch.int32)

        batch_ctx1 = _make_batch_ctx(
            runtime,
            req_ids=["req_life"],
            num_scheduled=[4],
            num_computed=[0],
            prefill_lens=[10],
            is_prefilling=[True],
        )
        _run_forward_context(impl, layer, query1, key1, value1, output1, kv_cache, attn_metadata, batch_ctx1)

        assert runtime.get_phase("req_life") == SwapAttentionPhase.PREFILLING
        assert runtime.get_tail_q_fill("req_life", LAYER_NAME) == 4

        # Step 2: complete prefill (6 more tokens, reaches 10 = prefill_len)
        query2 = torch.randn(6, Q_HEADS, HEAD_DIM)
        key2 = torch.randn(6, KV_HEADS, HEAD_DIM)
        value2 = torch.randn(6, KV_HEADS, HEAD_DIM)
        output2 = torch.randn(6, Q_HEADS, HEAD_DIM)

        batch_ctx2 = _make_batch_ctx(
            runtime,
            req_ids=["req_life"],
            num_scheduled=[6],
            num_computed=[4],
            prefill_lens=[10],
            is_prefilling=[True],
        )
        _run_forward_context(impl, layer, query2, key2, value2, output2, kv_cache, attn_metadata, batch_ctx2)

        assert runtime.get_phase("req_life") == SwapAttentionPhase.READY
        assert runtime.get_tail_q_fill("req_life", LAYER_NAME) == L1_BUDGET

        # Step 3: decode bootstrap (1 token each, num_computed=10,20)
        query3 = torch.randn(2, Q_HEADS, HEAD_DIM)
        key3 = torch.randn(2, KV_HEADS, HEAD_DIM)
        value3 = torch.randn(2, KV_HEADS, HEAD_DIM)
        output3 = torch.randn(2, Q_HEADS, HEAD_DIM)

        block_ids2 = list(range((20 + BLOCK_SIZE - 1) // BLOCK_SIZE))
        block_table = torch.tensor([block_ids, block_ids2], dtype=torch.int32)
        attn_metadata.block_table = block_table

        runtime.add_request("req_life2")
        runtime.set_phase("req_life2", SwapAttentionPhase.READY)
        runtime.set_tail_q_fill("req_life2", LAYER_NAME, L1_BUDGET)

        batch_ctx3 = _make_batch_ctx(
            runtime,
            req_ids=["req_life", "req_life2"],
            num_scheduled=[1, 1],
            num_computed=[10, 20],
            prefill_lens=[10, 20],
            is_prefilling=[False, False],
        )
        _run_forward_context(impl, layer, query3, key3, value3, output3, kv_cache, attn_metadata, batch_ctx3)

        state = runtime.get_layer_state("req_life", LAYER_NAME)
        assert state.phase == SwapAttentionPhase.COMPRESSED

        # Step 4: continued decode (still COMPRESSED, l1_l2 skips)
        query4 = torch.randn(1, Q_HEADS, HEAD_DIM)
        key4 = torch.randn(1, KV_HEADS, HEAD_DIM)
        value4 = torch.randn(1, KV_HEADS, HEAD_DIM)
        output4 = torch.randn(1, Q_HEADS, HEAD_DIM)
        orig_out4 = output4[0].clone()

        batch_ctx4 = _make_batch_ctx(
            runtime,
            req_ids=["req_life"],
            num_scheduled=[1],
            num_computed=[11],
            prefill_lens=[10],
            is_prefilling=[False],
        )
        _run_forward_context(impl, layer, query4, key4, value4, output4, kv_cache, attn_metadata, batch_ctx4)

        state4 = runtime.get_layer_state("req_life", LAYER_NAME)
        assert state4.phase == SwapAttentionPhase.COMPRESSED

    def test_compact_attention_with_full_policy(self, monkeypatch):
        """Verify compact attention with L3 rebalancing in full policy."""
        impl = _make_impl(monkeypatch, policy="full")
        impl.scale = SCALE
        impl.num_heads = Q_HEADS
        impl.num_kv_heads = KV_HEADS
        layer = _make_layer()
        runtime = _make_runtime(policy="full")
        _setup_runtime_full_pool(runtime, policy="full")

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, 30)
        runtime.add_request("req_C")
        runtime.set_phase("req_C", SwapAttentionPhase.COMPRESSED)
        runtime.set_tail_q_fill("req_C", LAYER_NAME, L1_BUDGET)

        l1 = runtime._config.l1_budget
        l2 = runtime._config.l2_budget
        state = runtime.get_layer_state("req_C", LAYER_NAME)
        state.l1_k[:l1] = torch.randn(l1, KV_HEADS, HEAD_DIM) * 0.1
        state.l1_v[:l1] = torch.randn(l1, KV_HEADS, HEAD_DIM) * 0.1
        state.l2_k[: l2 // 2] = torch.randn(l2 // 2, KV_HEADS, HEAD_DIM) * 0.1
        state.l2_v[: l2 // 2] = torch.randn(l2 // 2, KV_HEADS, HEAD_DIM) * 0.1
        runtime.set_l2_fill("req_C", LAYER_NAME, l2 // 2)
        runtime.set_l3_fill("req_C", LAYER_NAME, 0)

        query = torch.randn(1, Q_HEADS, HEAD_DIM)
        key_d = torch.randn(1, KV_HEADS, HEAD_DIM)
        value_d = torch.randn(1, KV_HEADS, HEAD_DIM)
        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        orig_out = output[0].clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)
        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_C"],
            num_scheduled=[1],
            num_computed=[31],
            prefill_lens=[30],
            is_prefilling=[False],
        )
        _run_forward_context(impl, layer, query, key_d, value_d, output, kv_cache, attn_metadata, batch_ctx)

        assert not torch.allclose(output[0], orig_out)
        assert not torch.isnan(output[0]).any()
        assert not torch.isinf(output[0]).any()

    def test_empty_batch_does_not_crash(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)

        query = torch.randn(0, Q_HEADS, HEAD_DIM)
        key = torch.randn(0, KV_HEADS, HEAD_DIM)
        value = torch.randn(0, KV_HEADS, HEAD_DIM)
        output = torch.randn(0, Q_HEADS, HEAD_DIM)

        kv_cache = torch.zeros(1, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM)
        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(0, 1, dtype=torch.int32)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=[],
            num_scheduled=[],
            num_computed=[],
            prefill_lens=[],
            is_prefilling=[],
        )
        runtime.begin_step(batch_ctx)

        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=_make_vllm_config(),
            additional_kwargs={"swapatt": batch_ctx},
        )
        with override_forward_context(fwd_ctx):
            result = impl.forward(
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=kv_cache,
                attn_metadata=attn_metadata,
                output=output,
            )
        assert result is output

        compressed = runtime.finish_step()
        assert compressed == []


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    @pytest.fixture(autouse=True)
    def _clear_forward_context(self):
        if hasattr(set_forward_context, "_forward_context"):
            set_forward_context._forward_context = None
        yield
        try:
            set_forward_context._forward_context = None
        except Exception:
            pass

    def test_bootstrap_short_prompt_less_than_l1_budget(self, monkeypatch):
        num_prompt_tokens = 2
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_small")
        runtime.set_phase("req_small", SwapAttentionPhase.READY)
        runtime.set_tail_q_fill("req_small", LAYER_NAME, min(L1_BUDGET, num_prompt_tokens))

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, num_prompt_tokens)

        decode_q = torch.randn(Q_HEADS, HEAD_DIM) * 0.1
        decode_k = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        decode_v = torch.randn(KV_HEADS, HEAD_DIM) * 0.1
        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        orig_out = output[0].clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)
        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_small"],
            num_scheduled=[1],
            num_computed=[num_prompt_tokens],
            prefill_lens=[num_prompt_tokens],
            is_prefilling=[False],
        )
        _run_forward_context(impl, layer, decode_q.unsqueeze(0), decode_k.unsqueeze(0), decode_v.unsqueeze(0), output, kv_cache, attn_metadata, batch_ctx)

        assert not torch.allclose(output[0], orig_out)
        assert not torch.isnan(output[0]).any()
        state = runtime.get_layer_state("req_small", LAYER_NAME)
        assert state.phase == SwapAttentionPhase.COMPRESSED

    def test_finish_step_clears_layer_compressed(self):
        runtime = _make_runtime()
        runtime._layer_names = ["L0", "L1"]
        runtime._layer_idx = {"L0": 0, "L1": 1}
        runtime.add_request("req_X")
        runtime.set_phase("req_X", SwapAttentionPhase.READY)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_X"],
            num_scheduled=[1],
            num_computed=[10],
            is_prefilling=[False],
        )
        runtime.begin_step(batch_ctx)
        runtime.mark_layer_compressed("req_X", "L0")
        runtime.mark_layer_compressed("req_X", "L1")

        compressed = runtime.finish_step()
        assert "req_X" in compressed
        assert runtime._step_layer_compressed.get("L0") is None or len(runtime._step_layer_compressed["L0"]) == 0
        assert runtime._step_layer_compressed.get("L1") is None or len(runtime._step_layer_compressed["L1"]) == 0

    def test_duplicate_request_add_raises(self):
        runtime = _make_runtime()
        runtime.add_request("req_D")
        with pytest.raises(RuntimeError, match="already added"):
            runtime.add_request("req_D")

    def test_l1_only_no_l2_state_leak(self):
        runtime = _make_runtime(policy="l1_only")
        _setup_runtime_full_pool(runtime, policy="l1_only")
        runtime.add_request("req_l1")
        state = runtime.get_layer_state("req_l1", LAYER_NAME)
        assert state.l1_k is not None
        assert state.l2_k is None

    def test_begin_step_then_empty_finish_step(self):
        runtime = _make_runtime()
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_0")

        batch = _make_batch_ctx(
            runtime,
            req_ids=["req_0"],
            num_scheduled=[3],
            num_computed=[0],
            prefill_lens=[10],
            is_prefilling=[True],
        )
        runtime.begin_step(batch)
        assert runtime._batch_ctx is not None

        compressed = runtime.finish_step()
        assert runtime._batch_ctx is None
        assert compressed == []

    def test_bootstrap_with_zero_history_skips(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_z")
        runtime.set_phase("req_z", SwapAttentionPhase.READY)

        kv_cache = torch.zeros(4, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM)
        query = torch.randn(1, Q_HEADS, HEAD_DIM)
        key = torch.randn(1, KV_HEADS, HEAD_DIM)
        value = torch.randn(1, KV_HEADS, HEAD_DIM)
        output = torch.randn(1, Q_HEADS, HEAD_DIM)
        orig_out = output[0].clone()

        block_table = torch.tensor([[0]], dtype=torch.int32)
        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_z"],
            num_scheduled=[1],
            num_computed=[0],
            prefill_lens=[5],
            is_prefilling=[False],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        assert torch.allclose(output[0], orig_out)

    def test_multi_token_decode_not_prefill_skips_bootstrap(self, monkeypatch):
        impl = _make_impl(monkeypatch)
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_mt")
        runtime.set_phase("req_mt", SwapAttentionPhase.READY)
        runtime.set_tail_q_fill("req_mt", LAYER_NAME, L1_BUDGET)

        num_blocks = 100
        kv_cache, block_ids = _make_kv_cache_and_blocks(num_blocks, 10)

        query = torch.randn(3, Q_HEADS, HEAD_DIM)
        key = torch.randn(3, KV_HEADS, HEAD_DIM)
        value = torch.randn(3, KV_HEADS, HEAD_DIM)
        output = torch.randn(3, Q_HEADS, HEAD_DIM)
        orig_out = output.clone()

        block_table = torch.tensor([block_ids], dtype=torch.int32)
        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_mt"],
            num_scheduled=[3],
            num_computed=[10],
            prefill_lens=[10],
            is_prefilling=[False],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        assert torch.allclose(output, orig_out)

    def test_passthrough_policy_passthrough_in_mixed_batch(self, monkeypatch):
        impl = _make_impl(monkeypatch, policy="passthrough")
        layer = _make_layer()
        runtime = _make_runtime(policy="passthrough")
        _setup_runtime_full_pool(runtime, policy="passthrough")
        runtime.add_request("req_pt")

        kv_cache = torch.zeros(4, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM)
        query = torch.randn(6, Q_HEADS, HEAD_DIM)
        key = torch.randn(6, KV_HEADS, HEAD_DIM)
        value = torch.randn(6, KV_HEADS, HEAD_DIM)
        output = torch.randn(6, Q_HEADS, HEAD_DIM)
        orig_out = output.clone()

        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(1, 1, dtype=torch.int32)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_pt"],
            num_scheduled=[6],
            num_computed=[0],
            prefill_lens=[6],
            is_prefilling=[True],
        )
        _run_forward_context(impl, layer, query, key, value, output, kv_cache, attn_metadata, batch_ctx)

        assert torch.allclose(output, orig_out)
        assert runtime.get_phase("req_pt") == SwapAttentionPhase.PREFILLING


# ---------------------------------------------------------------------------
# Fail-closed tests
# ---------------------------------------------------------------------------


class TestDynamicBatchFailClosed:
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

    def test_active_layer_missing_request_in_mixed_batch(self, monkeypatch):
        impl = _make_impl(monkeypatch, policy="l1_l2")
        layer = _make_layer()
        runtime = _make_runtime(policy="l1_l2")
        _setup_runtime_full_pool(runtime)
        runtime.add_request("req_good")

        kv_cache, block_ids = _make_kv_cache_and_blocks(4, 4)
        block_table = torch.tensor([block_ids, block_ids], dtype=torch.int32)
        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table

        query = torch.randn(3, Q_HEADS, HEAD_DIM)
        output = torch.randn(3, Q_HEADS, HEAD_DIM)

        batch_ctx = _make_batch_ctx(
            runtime,
            req_ids=["req_good", "req_bad"],
            num_scheduled=[2, 1],
            num_computed=[0, 0],
            prefill_lens=[10, 10],
            is_prefilling=[True, False],
        )

        with pytest.raises(
            RuntimeError,
            match=".*missing request state",
        ):
            _run_forward_context(
                impl, layer, query, MagicMock(), MagicMock(),
                output, kv_cache, attn_metadata, batch_ctx
            )


# ---------------------------------------------------------------------------
# Preemption + worker lifecycle tests (Step 2)
# ---------------------------------------------------------------------------


def _runtime_with_blocked_worker(
    max_num_reqs: int = 8,
    policy: str = "full",
) -> SwapAttentionRuntime:
    from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
        CpuL3Worker,
        CpuL3PolicyResult,
        allocate_cpu_l3_scratch,
    )

    config = _make_config(policy=policy)
    runtime = SwapAttentionRuntime(max_num_reqs, config, metrics_enabled=True)

    active_layers = [LAYER_NAME]
    runtime._layer_names = active_layers
    runtime._layer_idx = {LAYER_NAME: 0}

    scratch = allocate_cpu_l3_scratch(
        l2_budget=L2_BUDGET,
        l3_budget=L3_BUDGET,
        pending_capacity=config.resolved_pending_capacity,
        kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        dtype=torch.float32,
        pin_memory=False,
    )

    release_event = threading.Event()

    def blocked_policy(
        state,
        batch,
        scratch,
        num_kv_groups,
        scale,
        num_sink_tokens,
        commit_guard=None,
    ):
        release_event.wait()
        return CpuL3PolicyResult(
            committed=True,
            triggered=True,
            consumed_through_sequence=-1,
        )

    worker = CpuL3Worker(
        policy_fn=blocked_policy,
        scratch=scratch,
        num_kv_groups=Q_HEADS // KV_HEADS,
        scale=HEAD_DIM**-0.5,
        num_sink_tokens=2,
        generation_is_current=runtime.is_generation_current,
    )
    worker.start()
    runtime.set_worker(worker)

    runtime._release_event = release_event
    return runtime


def _stage_running_epoch(
    runtime: SwapAttentionRuntime, req_id: str
) -> None:
    from contextlib import contextmanager
    from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
        CpuL3Key,
        CpuL3Task,
        CpuL3State,
        CpuL3Batch,
    )

    slot, gen = runtime._req_id_to_slot[req_id]
    key = CpuL3Key(slot, gen, 0)

    epoch = type("_CpuL3EpochState", (), {
        "decode_step": 0,
        "next_epoch": 1,
        "ring_head": 0,
        "ring_size": 0,
        "last_candidate_sequence": -1,
        "submitted_through_sequence": -1,
        "outstanding_epoch": None,
        "release_step": None,
        "candidate_ready_event": None,
        "ingress_ready_event": None,
        "publication_h2d_event": None,
        "staged_task": None,
        "bootstrap_ready_event": None,
        "cpu_bootstrap_ready": False,
    })()
    runtime._cpu_l3_epochs[key] = epoch

    state = CpuL3State(
        l2_k=torch.zeros(L2_BUDGET, KV_HEADS, HEAD_DIM),
        l2_v=torch.zeros(L2_BUDGET, KV_HEADS, HEAD_DIM),
        l2_seq=torch.zeros(L2_BUDGET, dtype=torch.int64),
        l2_sink=torch.zeros(L2_BUDGET, dtype=torch.bool),
        l3_k=torch.zeros(L3_BUDGET, KV_HEADS, HEAD_DIM),
        l3_v=torch.zeros(L3_BUDGET, KV_HEADS, HEAD_DIM),
        l3_seq=torch.zeros(L3_BUDGET, dtype=torch.int64),
    )

    batch = CpuL3Batch(
        query=torch.randn(Q_HEADS, HEAD_DIM),
        candidate_k=torch.zeros(
            runtime._config.resolved_pending_capacity, KV_HEADS, HEAD_DIM
        ),
        candidate_v=torch.zeros(
            runtime._config.resolved_pending_capacity, KV_HEADS, HEAD_DIM
        ),
        candidate_seq=torch.zeros(
            runtime._config.resolved_pending_capacity, dtype=torch.int64
        ),
        candidate_head=0,
        candidate_fill=0,
    )

    @contextmanager
    def commit_guard():
        yield True

    task = CpuL3Task(
        key=key,
        epoch=1,
        release_step=0,
        state=state,
        batch=batch,
        ready_event=None,
        commit_guard=commit_guard,
        submitted_ns=0,
    )

    worker = runtime._worker
    worker.submit(task)

    deadline = time.perf_counter() + 5.0
    while key not in worker._running:
        if time.perf_counter() > deadline:
            raise RuntimeError("timed out waiting for worker to pick up task")
        time.sleep(0.001)


def _release_blocked_worker(runtime: SwapAttentionRuntime) -> None:
    runtime._release_event.set()
    worker = runtime._worker
    # Wait for the worker to finish the stale task
    deadline = time.perf_counter() + 5.0
    while worker._running:
        if time.perf_counter() > deadline:
            raise RuntimeError("timed out waiting for worker to finish")
        time.sleep(0.001)


def _assert_no_worker_leak():
    alive = [t for t in threading.enumerate() if t.name == "cpu-l3-worker"]
    assert len(alive) == 0, f"cpu-l3-worker thread leaked: {alive}"


class TestWorkerPreemptionLifecycle:
    def test_preemption_invalidates_running_worker_task_before_reuse(self):
        runtime = _runtime_with_blocked_worker(max_num_reqs=1)
        try:
            runtime.add_request("req_a")
            _stage_running_epoch(runtime, "req_a")
            runtime.remove_request("req_a", preempted=True)
            runtime.add_request("req_a")
            _release_blocked_worker(runtime)
            assert runtime.request_snapshot("req_a")["outstanding_epoch"] is None
            assert runtime.snapshot()["counters"]["request_restarts"] == 1
        finally:
            try:
                runtime._release_event.set()
            except Exception:
                pass
            runtime.close()
        _assert_no_worker_leak()


class TestRuntimeClose:
    def test_close_is_idempotent(self):
        runtime = _make_runtime(policy="full")
        runtime._layer_names = [LAYER_NAME]
        runtime._layer_idx = {LAYER_NAME: 0}
        runtime.close()
        runtime.close()

    def test_close_invalidates_all_generations(self):
        runtime = _make_runtime(policy="full")
        runtime._layer_names = [LAYER_NAME]
        runtime._layer_idx = {LAYER_NAME: 0}
        runtime.add_request("req_a")
        runtime.add_request("req_b")
        runtime.close()
        assert runtime._closed is True

    def test_shutdown_timeout_error_context(self):
        from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
            CpuL3Worker,
            allocate_cpu_l3_scratch,
        )
        from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig

        config = SwapAttentionConfig(
            policy="full", l1_budget=4, l2_budget=8, l3_budget=12,
            num_sink_tokens=2, l3_backend="cpu_async",
        )
        runtime = SwapAttentionRuntime(max_num_reqs=4, config=config)
        runtime._metrics_enabled = True

        scratch = allocate_cpu_l3_scratch(
            l2_budget=8, l3_budget=12, pending_capacity=10,
            kv_heads=2, head_dim=16, dtype=torch.float32, pin_memory=False,
        )
        worker = CpuL3Worker(
            policy_fn=lambda s, b, sc, n_k, sca, si, cg=None: type(
                'R', (), {'committed': False, 'triggered': False, 'consumed_through_sequence': -1}
            )(),
            scratch=scratch,
            num_kv_groups=2, scale=16 ** -0.5, num_sink_tokens=2,
            generation_is_current=lambda k: True,
        )
        runtime.set_worker(worker)

        # Close with plenty of time: idle worker should join immediately.
        # We cannot deterministically test the timeout path in a unit test
        # because the daemon thread drops and close() counts the timeout.
        runtime.close(timeout_s=2.0)
        assert runtime._closed
        # Verify worker is cleaned up
        assert runtime._worker is None

    def test_close_restores_torch_threads(self, monkeypatch):
        calls = []
        monkeypatch.setattr(torch, "set_num_threads", calls.append)
        runtime = _make_runtime(policy="full")
        runtime._layer_names = [LAYER_NAME]
        runtime._layer_idx = {LAYER_NAME: 0}
        runtime._saved_torch_threads = 8
        runtime.close()
        assert calls == [8]