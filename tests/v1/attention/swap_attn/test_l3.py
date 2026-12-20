# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention L3 exact-coverage bootstrap and commit."""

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
BLOCK_SIZE = 4
SCALE = HEAD_DIM**-0.5
LAYER_NAME = "model.layers.5.self_attn.attn"


def _make_config(l3_backend="gpu_sync", **overrides):
    kwargs = {
        "policy": "full",
        "l1_budget": 128,
        "l2_budget": 256,
        "l3_budget": 512,
        "num_sink_tokens": 2,
        "l3_backend": l3_backend,
    }
    kwargs.update(overrides)
    config = SwapAttentionConfig(**kwargs)
    config.validate()
    return config


def _cpu_topology():
    from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
        CpuTopology,
    )

    return CpuTopology(
        requested_threads=1,
        resolved_threads=1,
        resolved_cpu_ids=(0,),
        gpu_pci_bus_id="0000:01:00.0",
        gpu_numa_node=0,
        affinity_pinned=True,
        warnings=(),
        fallback_kind="none",
    )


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


def _allocated_runtime(l3_backend="gpu_sync", **budgets):
    config = _make_config(l3_backend=l3_backend, **budgets)
    runtime = SwapAttentionRuntime(4, config, metrics_enabled=True)
    runtime.initialize_pool(
        contract=_fake_contract(),
        active_layers=[LAYER_NAME],
        q_heads=Q_HEADS,
        kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=_cpu_topology() if l3_backend == "cpu_sync" else None,
    )
    _CREATED_RUNTIMES.append(runtime)
    return runtime


def _make_impl(l3_backend="gpu_sync"):
    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    impl.scale = SCALE
    impl.num_heads = Q_HEADS
    impl.num_kv_heads = KV_HEADS
    impl._swapatt_config = _make_config(l3_backend=l3_backend)
    impl._num_hidden_layers = 28
    return impl


def _make_paged_history(num_history):
    kv_cache = torch.zeros(
        (num_history + BLOCK_SIZE - 1) // BLOCK_SIZE,
        2,
        BLOCK_SIZE,
        KV_HEADS,
        HEAD_DIM,
        dtype=torch.float16,
    ).cuda()
    block_ids = []
    for t in range(num_history):
        bid = t // BLOCK_SIZE
        off = t % BLOCK_SIZE
        kv = torch.randn(KV_HEADS, HEAD_DIM, device="cuda") * 0.1 + t * 0.01
        kv_cache[bid, 0, off] = kv
        kv_cache[bid, 1, off] = kv + 1.0
        if off == 0:
            block_ids.append(bid)
    block_ids = list(range((num_history + BLOCK_SIZE - 1) // BLOCK_SIZE))
    return kv_cache, block_ids


def _capture_zero_tail(runtime, req_id, layer):
    """Fill the bootstrap query-tail ring with zero queries so the paged
    history can be scored (scores are irrelevant for coverage assertions)."""
    budget = runtime.config.l1_budget
    runtime.capture_bootstrap_query_tail(
        req_id,
        layer,
        torch.zeros(budget, Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"),
    )


@pytest.fixture(autouse=True)
def _clear_forward_context():
    if hasattr(set_forward_context, "_forward_context"):
        set_forward_context._forward_context = None
    yield
    with contextlib.suppress(Exception):
        set_forward_context._forward_context = None


# ---------------------------------------------------------------------------
# L3 bootstrap and commit tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestL3Bootstrap:
    @pytest.mark.parametrize("l3_backend", ["gpu_sync", "cpu_sync"])
    def test_bootstrap_512_rows_fills_l2_exactly_and_l3_partially(self, l3_backend):
        """Bootstrap 512 rows: L2 exactly full (256), L3 gets 128 rows."""
        runtime = _allocated_runtime(l3_backend=l3_backend)
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.COMPRESSED)
        state = runtime.require_layer_state("r", LAYER_NAME)
        impl = _make_impl(l3_backend=l3_backend)
        _capture_zero_tail(runtime, "r", LAYER_NAME)

        num_history = 512
        kv_cache, block_ids = _make_paged_history(num_history)
        block_table = torch.tensor(block_ids, dtype=torch.int64, device="cuda")

        impl._bootstrap_sync_exact_coverage(
            runtime,
            state,
            "r",
            LAYER_NAME,
            kv_cache,
            block_table,
            num_history,
            BLOCK_SIZE,
        )
        torch.cuda.synchronize()

        assert runtime.get_l1_fill("r", LAYER_NAME) == 128
        assert runtime.get_l2_fill("r", LAYER_NAME) == 256
        assert runtime.get_l3_fill("r", LAYER_NAME) == 128
        assert runtime.get_l1_start("r", LAYER_NAME) == 0

        # L3 rows [256, 384) must match the paged cache. In the exact-coverage
        # regime L3 arena rows start at the L2 budget (256) and arena row
        # index == absolute position.
        l3 = runtime._pools["cold_k"]
        slot, li = runtime._resolve("r", LAYER_NAME)
        l2_budget = runtime.config.l2_budget
        for row in range(128):
            pos = 256 + row
            torch.testing.assert_close(
                l3[li, slot, l2_budget + row].float().cpu(),
                kv_cache[block_ids[pos // BLOCK_SIZE], 0, pos % BLOCK_SIZE]
                .float()
                .cpu(),
                atol=1e-3,
                rtol=1e-3,
            )

    def test_commit_one_row_appends_displaced_l1_row_to_l3(self):
        """Bootstrap 512 rows then commit one row through the per-token
        transaction: the displaced oldest L1 row is copied byte-for-byte into
        the cold arena and every position 0..512 is retained exactly once."""
        runtime = _allocated_runtime(l3_backend="gpu_sync")
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.COMPRESSED)
        state = runtime.require_layer_state("r", LAYER_NAME)
        impl = _make_impl()
        _capture_zero_tail(runtime, "r", LAYER_NAME)

        num_history = 512
        kv_cache, block_ids = _make_paged_history(num_history)
        block_table = torch.tensor(block_ids, dtype=torch.int64, device="cuda")
        impl._bootstrap_sync_exact_coverage(
            runtime,
            state,
            "r",
            LAYER_NAME,
            kv_cache,
            block_table,
            num_history,
            BLOCK_SIZE,
        )
        torch.cuda.synchronize()

        l3_fill_before = runtime.get_l3_fill("r", LAYER_NAME)
        slot, li = runtime._resolve("r", LAYER_NAME)
        l1_k_before = runtime._pools["l1_k"][li, slot]
        expected = l1_k_before[0].clone()  # pre-commit oldest L1 row

        query_row = torch.randn(Q_HEADS, HEAD_DIM, device="cuda").half()
        key_row = torch.randn(KV_HEADS, HEAD_DIM, device="cuda").half()
        value_row = torch.randn_like(key_row)
        impl._commit_sync_input_to_tiers(
            runtime, state, "r", LAYER_NAME, query_row, key_row, value_row, 512
        )
        torch.cuda.synchronize()

        assert runtime.get_l3_fill("r", LAYER_NAME) == l3_fill_before + 1
        assert state.l2_span.start == 0
        assert state.l3_span.start == runtime.config.l2_budget

        # The displaced row (absolute 384) is re-selected by score into the
        # cold arena with its original content.
        cold_pos = runtime._pools["cold_pos"][li, slot]
        cold_valid = runtime._pools["cold_valid"][li, slot]
        displaced_row = (cold_pos == 384).logical_and(cold_valid).nonzero()
        assert displaced_row.numel() == 1
        cold_k = runtime._pools["cold_k"][li, slot]
        torch.testing.assert_close(
            cold_k[int(displaced_row[0].item())].float().cpu(),
            expected.float().cpu(),
        )

        l1_seq = runtime._pools["l1_seq"][li, slot]
        all_seqs = list(l1_seq.tolist()) + list(cold_pos[cold_valid].tolist())
        assert len(all_seqs) == len(set(all_seqs))
        assert sorted(all_seqs) == list(range(513))

    def test_cpu_commit_stages_only_the_displaced_row(self):
        """CPU sync commit transfers only the displaced oldest L1 row, never
        the complete L3.

        The count of crossings is bounded rather than pinned: the transfer
        scratch is one of several ways a row can move (the arena copy now
        issues a direct D2H into pinned cold storage), so which consumers use
        it is an implementation choice. What must hold is that it is used for
        the displaced row and not for all 512 L3 rows, and that the displaced
        row reaches the L2 tier."""
        runtime = _allocated_runtime(l3_backend="cpu_sync")
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.COMPRESSED)
        state = runtime.require_layer_state("r", LAYER_NAME)
        impl = _make_impl(l3_backend="cpu_sync")
        _capture_zero_tail(runtime, "r", LAYER_NAME)

        num_history = 512
        kv_cache, block_ids = _make_paged_history(num_history)
        block_table = torch.tensor(block_ids, dtype=torch.int64, device="cuda")
        impl._bootstrap_sync_exact_coverage(
            runtime,
            state,
            "r",
            LAYER_NAME,
            kv_cache,
            block_table,
            num_history,
            BLOCK_SIZE,
        )
        torch.cuda.synchronize()

        import vllm.v1.attention.backends.swap_attn.runtime as runtime_module

        real_copy = runtime_module.copy_ring_row_to_transfer_scratch
        calls = []

        def tracking_copy(ring_k, ring_v, scratch_k, scratch_v, physical_row):
            calls.append(int(physical_row))
            return real_copy(ring_k, ring_v, scratch_k, scratch_v, physical_row)

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            runtime_module, "copy_ring_row_to_transfer_scratch", tracking_copy
        )
        try:
            query_row = torch.randn(Q_HEADS, HEAD_DIM, device="cuda").half()
            key_row = torch.randn(KV_HEADS, HEAD_DIM, device="cuda").half()
            value_row = torch.randn_like(key_row)
            impl._commit_sync_input_to_tiers(
                runtime, state, "r", LAYER_NAME, query_row, key_row, value_row, 512
            )
            torch.cuda.synchronize()
        finally:
            monkeypatch.undo()

        # Only the oldest L1 physical row (l1_start == 0) may cross the
        # scratch, and at most once per consumer -- never once per L3 row.
        assert len(calls) <= 2, calls
        assert set(calls) <= {0}, calls

        slot, li = runtime._resolve("r", LAYER_NAME)
        l2_budget = runtime.config.l2_budget
        assert int(runtime._pools["cold_valid"][li, slot, l2_budget + 128]) == 1

    def test_bootstrap_897_rows_evicts_one_without_mutating_other_tiers(self):
        """history = B+1 (897 > 896) fills every tier to budget and evicts
        exactly one row; L2 keeps its budget-full contents."""
        runtime = _allocated_runtime()
        runtime.add_request("r")
        runtime.set_phase("r", SwapAttentionPhase.COMPRESSED)
        state = runtime.require_layer_state("r", LAYER_NAME)
        impl = _make_impl()
        _capture_zero_tail(runtime, "r", LAYER_NAME)

        num_history = 897
        kv_cache, block_ids = _make_paged_history(num_history)
        block_table = torch.tensor(block_ids, dtype=torch.int64, device="cuda")

        impl._bootstrap_sync_exact_coverage(
            runtime,
            state,
            "r",
            LAYER_NAME,
            kv_cache,
            block_table,
            num_history,
            BLOCK_SIZE,
        )
        torch.cuda.synchronize()
        assert runtime.get_l1_fill("r", LAYER_NAME) == 128
        assert runtime.get_l2_fill("r", LAYER_NAME) == 256
        assert runtime.get_l3_fill("r", LAYER_NAME) == 512

        slot, li = runtime._resolve("r", LAYER_NAME)
        cold_pos = runtime._pools["cold_pos"][li, slot]
        cold_valid = runtime._pools["cold_valid"][li, slot]
        l1_seq = runtime._pools["l1_seq"][li, slot]
        retained = set(cold_pos[cold_valid].tolist()) | set(l1_seq[:128].tolist())
        assert len(retained) == 896
        assert len(set(range(num_history)) - retained) == 1


# ---------------------------------------------------------------------------
# L3 exact-split decode through the forward path
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestL3DecodePath:
    def test_full_policy_decode_uses_exact_split_and_updates_tiers(self, monkeypatch):
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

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
            output.fill_(7.0)
            return output

        monkeypatch.setattr(TritonAttentionImpl, "forward", sentinel_parent)

        runtime = _allocated_runtime(l1_budget=4, l2_budget=8, l3_budget=12)
        runtime.add_request("req_0")
        runtime.set_phase("req_0", SwapAttentionPhase.READY)
        impl = _make_impl()
        impl._swapatt_config = _make_config(l1_budget=4, l2_budget=8, l3_budget=12)
        _capture_zero_tail(runtime, "req_0", LAYER_NAME)

        num_history = 20
        kv_cache, block_ids = _make_paged_history(num_history)
        block_table = torch.tensor([block_ids], dtype=torch.int64, device="cuda")

        query = torch.randn(1, Q_HEADS, HEAD_DIM, device="cuda").half()
        key = torch.randn(1, KV_HEADS, HEAD_DIM, device="cuda").half()
        value = torch.randn(1, KV_HEADS, HEAD_DIM, device="cuda").half()
        output = torch.zeros(1, Q_HEADS, HEAD_DIM, device="cuda").half()

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc_np=np.array([0, 1], dtype=np.int32),
            num_scheduled_tokens=np.array([1], dtype=np.int32),
            num_computed_tokens=np.array([num_history], dtype=np.int32),
            prefill_lens=np.array([num_history], dtype=np.int32),
            is_prefilling=np.array([False], dtype=bool),
            runtime=runtime,
        )
        attn_metadata = MagicMock()
        attn_metadata.block_table = block_table
        vllm_config = MagicMock()
        vllm_config.compilation_config.static_forward_context = {}
        fwd_ctx = create_forward_context(
            attn_metadata={"layer_0": MagicMock()},
            vllm_config=vllm_config,
            additional_kwargs={"swapatt": batch_ctx},
        )
        runtime.begin_step(batch_ctx)
        layer = MagicMock()
        layer.layer_name = LAYER_NAME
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

        # READY -> COMPRESSED after bootstrap + first compact decode.
        assert runtime.get_phase("req_0") is SwapAttentionPhase.COMPRESSED
        assert 0 < runtime.get_l1_fill("req_0", LAYER_NAME) <= 4
        assert runtime.get_l3_fill("req_0", LAYER_NAME) > 0
        assert not (output == 7.0).all()
        assert torch.isfinite(output).all()


@pytest.fixture(autouse=True)
def _close_created_runtimes():
    yield
    for runtime in list(_CREATED_RUNTIMES):
        with contextlib.suppress(Exception):
            runtime.close()
    _CREATED_RUNTIMES.clear()
    alive = [t for t in threading.enumerate() if t.name.startswith("swapatt-cpu-l3-")]
    assert len(alive) == 0, f"swapatt-cpu-l3 thread leaked: {alive}"
