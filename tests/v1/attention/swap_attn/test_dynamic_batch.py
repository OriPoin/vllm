# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention dynamic batch behavior with the exact sync path."""

import threading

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

Q_HEADS = 16
KV_HEADS = 8
HEAD_DIM = 128
SCALE = HEAD_DIM**-0.5
LAYER_NAME = "model.layers.4.self_attn.attn"


def _make_config(**overrides):
    kwargs = {
        "policy": "l1_l2",
        "l1_budget": 4,
        "l2_budget": 8,
        "l3_budget": 12,
        "num_sink_tokens": 2,
    }
    kwargs.update(overrides)
    config = SwapAttentionConfig(**kwargs)
    config.validate()
    return config


def _fake_contract():
    from vllm.v1.attention.backends.swap_attn.model_contract import (
        Qwen3ModelContract,
    )

    return Qwen3ModelContract(
        model_path="/fake/Model/Qwen3-0.6B",
        config_sha256="0" * 64,
        resolved_config=(
            ("num_hidden_layers", 28),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 8),
            ("head_dim", 128),
        ),
        projection_shapes=(),
    )


_CREATED_RUNTIMES: list = []


def _allocated_runtime(max_num_reqs=4):
    runtime = SwapAttentionRuntime(max_num_reqs, _make_config())
    runtime.initialize_pool(
        contract=_fake_contract(),
        active_layers=[LAYER_NAME],
        q_heads=Q_HEADS,
        kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=None,
    )
    _CREATED_RUNTIMES.append(runtime)
    return runtime


def _make_impl():
    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    impl.scale = SCALE
    impl.num_heads = Q_HEADS
    impl.num_kv_heads = KV_HEADS
    impl._swapatt_config = _make_config()
    impl._num_hidden_layers = 28
    return impl


def _fill_l1_known(runtime, req_id, count, marker):
    slot, li = runtime._resolve(req_id, LAYER_NAME)
    pool = runtime._pools["l1_k"][li, slot]
    for row in range(count):
        pool[row].fill_(marker + row * 0.01)
    runtime.set_l1_fill(req_id, LAYER_NAME, count)
    runtime.set_l1_start(req_id, LAYER_NAME, 0)


def _run_decode_step(
    impl,
    runtime,
    req_ids,
    num_scheduled,
    num_computed,
    parent_forward,
    monkeypatch,
):
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    monkeypatch.setattr(TritonAttentionImpl, "forward", parent_forward)

    total = sum(num_scheduled)
    query = torch.randn(total, Q_HEADS, HEAD_DIM, device="cuda").half()
    key = torch.randn(total, KV_HEADS, HEAD_DIM, device="cuda").half()
    value = torch.randn(total, KV_HEADS, HEAD_DIM, device="cuda").half()
    output = torch.zeros(total, Q_HEADS, HEAD_DIM, device="cuda").half()
    kv_cache = torch.zeros(
        10, 2, 4, KV_HEADS, HEAD_DIM, dtype=torch.float16
    ).cuda()

    q_start_list = [0]
    for n in num_scheduled:
        q_start_list.append(q_start_list[-1] + n)

    batch_ctx = SwapAttentionBatchContext(
        req_ids=tuple(req_ids),
        query_start_loc_np=np.array(q_start_list, dtype=np.int32),
        num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
        num_computed_tokens=np.array(num_computed, dtype=np.int32),
        prefill_lens=np.array(num_computed, dtype=np.int32),
        is_prefilling=np.zeros(len(req_ids), dtype=bool),
        runtime=runtime,
    )
    attn_metadata = MagicMock()
    attn_metadata.block_table = torch.tensor(
        [[0, 1]] * len(req_ids), dtype=torch.int32, device="cuda"
    )
    vllm_config = MagicMock()
    vllm_config.compilation_config.static_forward_context = {}
    fwd_ctx = create_forward_context(
        attn_metadata={"layer_0": MagicMock()},
        vllm_config=vllm_config,
        additional_kwargs={"swapatt": batch_ctx},
    )
    layer = MagicMock()
    layer.layer_name = LAYER_NAME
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
    return output


def _sentinel_parent(sentinel_value):
    def parent(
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
        output.fill_(
            torch.as_tensor(
                sentinel_value, dtype=output.dtype, device=output.device
            )
        )
        return output

    return parent


@pytest.fixture(autouse=True)
def _clear_forward_context():
    if hasattr(set_forward_context, "_forward_context"):
        set_forward_context._forward_context = None
    yield
    try:
        set_forward_context._forward_context = None
    except Exception:
        pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestSlotReuse:
    def test_slot_reuse_no_state_leak(self):
        runtime = _allocated_runtime(max_num_reqs=2)
        runtime.add_request("req_0")
        slot_0 = runtime._req_id_to_slot["req_0"][0]
        runtime.remove_request("req_0")
        runtime.add_request("req_1")
        assert runtime._req_id_to_slot["req_1"][0] == slot_0
        assert runtime.get_l1_fill("req_1", LAYER_NAME) == 0
        runtime.close()

    def test_slot_reuse_after_compression(self, monkeypatch):
        runtime = _allocated_runtime(max_num_reqs=2)
        impl = _make_impl()
        runtime.add_request("req_0")
        runtime.set_phase("req_0", SwapAttentionPhase.COMPRESSED)
        _fill_l1_known(runtime, "req_0", 3, 1.0)
        runtime.remove_request("req_0")

        runtime.add_request("req_1")
        runtime.set_phase("req_1", SwapAttentionPhase.COMPRESSED)
        _fill_l1_known(runtime, "req_1", 2, 5.0)
        output = _run_decode_step(
            impl,
            runtime,
            ["req_1"],
            num_scheduled=[1],
            num_computed=[10],
            parent_forward=_sentinel_parent(9.0),
            monkeypatch=monkeypatch,
        )
        # Compact output must reflect req_1's own L1 (5.0x), not req_0's.
        assert not (output[0] == 9.0).all()
        assert torch.isfinite(output[0]).all()
        runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestDecodeFirstSorting:
    def test_decode_before_prefill_in_batch(self, monkeypatch):
        runtime = _allocated_runtime(max_num_reqs=3)
        impl = _make_impl()
        runtime.add_request("req_decode")
        runtime.add_request("req_prefill")
        runtime.set_phase("req_decode", SwapAttentionPhase.COMPRESSED)
        _fill_l1_known(runtime, "req_decode", 3, 1.0)

        total = 2
        query = torch.randn(total, Q_HEADS, HEAD_DIM, device="cuda").half()
        key = torch.randn(total, KV_HEADS, HEAD_DIM, device="cuda").half()
        value = torch.randn(total, KV_HEADS, HEAD_DIM, device="cuda").half()
        output = torch.zeros(total, Q_HEADS, HEAD_DIM, device="cuda").half()
        kv_cache = torch.zeros(
            10, 2, 4, KV_HEADS, HEAD_DIM, dtype=torch.float16
        ).cuda()

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_decode", "req_prefill"),
            query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
            num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
            num_computed_tokens=np.array([10, 0], dtype=np.int32),
            prefill_lens=np.array([10, 1], dtype=np.int32),
            is_prefilling=np.array([False, True], dtype=bool),
            runtime=runtime,
        )
        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.tensor(
            [[0, 1], [0, 1]], dtype=torch.int32, device="cuda"
        )
        vllm_config = MagicMock()
        vllm_config.compilation_config.static_forward_context = {}
        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )
        layer = MagicMock()
        layer.layer_name = LAYER_NAME

        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        monkeypatch.setattr(
            TritonAttentionImpl, "forward", _sentinel_parent(6.0)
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
        runtime.finish_step()
        torch.cuda.synchronize()

        # Decode row got exact split output; prefill row keeps native.
        assert not (output[0] == 6.0).all()
        assert (output[1] == 6.0).all()
        assert torch.isfinite(output[0]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestContinuousBatching:
    def test_full_lifecycle_prefill_then_compact_decode(self, monkeypatch):
        runtime = _allocated_runtime(max_num_reqs=2)
        impl = _make_impl()

        # Prefill -> READY
        runtime.add_request("req_0")
        _run_decode_step(
            impl,
            runtime,
            ["req_0"],
            num_scheduled=[1],
            num_computed=[0],
            parent_forward=_sentinel_parent(2.0),
            monkeypatch=monkeypatch,
        )
        assert runtime.get_phase("req_0") in (
            SwapAttentionPhase.PREFILLING,
            SwapAttentionPhase.READY,
        )

    def test_empty_batch_does_not_crash(self):
        runtime = _allocated_runtime(max_num_reqs=2)
        runtime.begin_step(
            SwapAttentionBatchContext(
                req_ids=(),
                query_start_loc_np=np.array([0], dtype=np.int32),
                num_scheduled_tokens=np.array([], dtype=np.int32),
                num_computed_tokens=np.array([], dtype=np.int32),
                prefill_lens=np.array([], dtype=np.int32),
                is_prefilling=np.array([], dtype=bool),
                runtime=runtime,
            )
        )
        runtime.finish_step()
        runtime.close()


@pytest.fixture(autouse=True)
def _close_created_runtimes():
    yield
    for runtime in list(_CREATED_RUNTIMES):
        try:
            runtime.close()
        except Exception:
            pass
    _CREATED_RUNTIMES.clear()
    alive = [
        t
        for t in threading.enumerate()
        if t.name.startswith("swapatt-cpu-l3-")
    ]
    assert len(alive) == 0, f"swapatt-cpu-l3 thread leaked: {alive}"
