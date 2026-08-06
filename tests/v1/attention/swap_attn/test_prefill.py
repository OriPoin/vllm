# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention native prefill and READY barriers.

Task 6 keeps prefill output native, but every prefill chunk now appends its
trailing post-RoPE query rows into the runtime's fixed bootstrap query-tail
ring (l1_budget rows per request layer), which the final-prefill bootstrap
scores against paged history. The final prefill chunk still marks the
request READY for the phase barrier.
"""

import contextlib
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


def _allocated_runtime(policy="l1_l2", l1_budget=4):
    config = _make_config(policy=policy, l1_budget=l1_budget)
    runtime = SwapAttentionRuntime(4, config, metrics_enabled=True)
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


def _make_impl(policy="l1_l2"):
    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    impl.scale = SCALE
    impl.num_heads = Q_HEADS
    impl.num_kv_heads = KV_HEADS
    impl._swapatt_config = _make_config(policy=policy)
    impl._num_hidden_layers = 28
    return impl


def _run_prefill_forward(
    impl,
    runtime,
    req_ids,
    num_scheduled,
    num_computed,
    prefill_lens,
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
    kv_cache = torch.zeros(10, 2, 4, KV_HEADS, HEAD_DIM, dtype=torch.float16).cuda()

    q_start_list = [0]
    for n in num_scheduled:
        q_start_list.append(q_start_list[-1] + n)

    batch_ctx = SwapAttentionBatchContext(
        req_ids=tuple(req_ids),
        query_start_loc_np=np.array(q_start_list, dtype=np.int32),
        num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
        num_computed_tokens=np.array(num_computed, dtype=np.int32),
        prefill_lens=np.array(prefill_lens, dtype=np.int32),
        is_prefilling=np.ones(len(req_ids), dtype=bool),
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
    return query, output


@pytest.fixture(autouse=True)
def _clear_forward_context():
    if hasattr(set_forward_context, "_forward_context"):
        set_forward_context._forward_context = None
    yield
    with contextlib.suppress(Exception):
        set_forward_context._forward_context = None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestNativePrefill:
    def test_prefill_keeps_native_output_and_captures_query_tail(self, monkeypatch):
        runtime = _allocated_runtime()
        runtime.add_request("req_0")

        def sentinel_parent(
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
            output.fill_(3.0)
            return output

        _query, output = _run_prefill_forward(
            impl=_make_impl(),
            runtime=runtime,
            req_ids=["req_0"],
            num_scheduled=[4],
            num_computed=[0],
            prefill_lens=[4],
            parent_forward=sentinel_parent,
            monkeypatch=monkeypatch,
        )
        assert (output == 3.0).all()
        # The bootstrap query tail is a fixed ring, not the legacy tail_q
        # pools; a 4-token single-chunk prefill fills it completely.
        assert "tail_q" not in runtime._pools
        assert "tail_q_fill" not in runtime._pools
        slot, li = runtime._resolve("req_0", LAYER_NAME)
        assert int(runtime._pools["bootstrap_tail_fill"][li, slot]) == 4
        assert int(runtime._pools["bootstrap_tail_start"][li, slot]) == 0
        assert runtime.get_phase("req_0") is SwapAttentionPhase.READY

    def test_prefill_tail_ring_keeps_only_the_latest_window(self, monkeypatch):
        runtime = _allocated_runtime(l1_budget=2)
        runtime.add_request("req_0")

        def sentinel_parent(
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
            output.fill_(3.0)
            return output

        _query, output = _run_prefill_forward(
            impl=_make_impl(),
            runtime=runtime,
            req_ids=["req_0"],
            num_scheduled=[6],
            num_computed=[0],
            prefill_lens=[6],
            parent_forward=sentinel_parent,
            monkeypatch=monkeypatch,
        )
        assert (output == 3.0).all()
        # The ring holds the final l1_budget rows (absolute rows 4, 5) in
        # capture order, wrapped to fill == capacity.
        slot, li = runtime._resolve("req_0", LAYER_NAME)
        tail = runtime._pools["bootstrap_query_tail"][li, slot]
        assert int(runtime._pools["bootstrap_tail_fill"][li, slot]) == 2
        assert torch.equal(tail[0], _query[4])
        assert torch.equal(tail[1], _query[5])

    def test_final_prefill_chunk_marks_ready_only_at_completion(self, monkeypatch):
        runtime = _allocated_runtime()
        runtime.add_request("req_0")

        def sentinel_parent(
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
            output.fill_(3.0)
            return output

        # Chunk 1 of 2: still PREFILLING after finish_step.
        _query, _output = _run_prefill_forward(
            impl=_make_impl(),
            runtime=runtime,
            req_ids=["req_0"],
            num_scheduled=[2],
            num_computed=[0],
            prefill_lens=[4],
            parent_forward=sentinel_parent,
            monkeypatch=monkeypatch,
        )
        assert runtime.get_phase("req_0") is SwapAttentionPhase.PREFILLING

        # Chunk 2 of 2: READY after the final prefill chunk.
        _query, _output = _run_prefill_forward(
            impl=_make_impl(),
            runtime=runtime,
            req_ids=["req_0"],
            num_scheduled=[2],
            num_computed=[2],
            prefill_lens=[4],
            parent_forward=sentinel_parent,
            monkeypatch=monkeypatch,
        )
        assert runtime.get_phase("req_0") is SwapAttentionPhase.READY

    def test_two_prefills_independent_ready_marks(self, monkeypatch):
        runtime = _allocated_runtime()
        runtime.add_request("req_a")
        runtime.add_request("req_b")

        def sentinel_parent(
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
            output.fill_(3.0)
            return output

        # req_a finishes prefill; req_b still has one chunk left.
        _query, _output = _run_prefill_forward(
            impl=_make_impl(),
            runtime=runtime,
            req_ids=["req_a", "req_b"],
            num_scheduled=[2, 2],
            num_computed=[2, 0],
            prefill_lens=[4, 4],
            parent_forward=sentinel_parent,
            monkeypatch=monkeypatch,
        )
        assert runtime.get_phase("req_a") is SwapAttentionPhase.READY
        assert runtime.get_phase("req_b") is SwapAttentionPhase.PREFILLING


@pytest.fixture(autouse=True)
def _close_created_runtimes():
    yield
    for runtime in list(_CREATED_RUNTIMES):
        with contextlib.suppress(Exception):
            runtime.close()
    _CREATED_RUNTIMES.clear()
    alive = [t for t in threading.enumerate() if t.name.startswith("swapatt-cpu-l3-")]
    assert len(alive) == 0, f"swapatt-cpu-l3 thread leaked: {alive}"
