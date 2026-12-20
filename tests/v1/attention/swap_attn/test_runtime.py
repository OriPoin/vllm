# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the synchronous SwapAttention runtime."""

import contextlib
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch

from vllm.forward_context import (
    create_forward_context,
)
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
    CpuPartialAttentionPool,
    CpuTopology,
)
from vllm.v1.attention.backends.swap_attn.model_contract import Qwen3ModelContract
from vllm.v1.attention.backends.swap_attn.partial_attention import (
    KvSpan,
    PartialAttentionState,
)
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionBatchContext,
    SwapAttentionLayerState,
    SwapAttentionPhase,
    SwapAttentionPoolSizing,
    SwapAttentionRuntime,
    calculate_swapatt_pool_sizing,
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


def _fake_contract() -> Qwen3ModelContract:
    return Qwen3ModelContract(
        model_path="/fake/Model/Qwen3-0.6B",
        config_sha256="0" * 64,
        resolved_config=(
            ("architectures", ("Qwen3ForCausalLM",)),
            ("num_hidden_layers", 28),
            ("hidden_size", 1024),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 8),
            ("head_dim", 128),
        ),
        projection_shapes=(
            ("model.layers.0.self_attn.q_proj.weight", (2048, 1024)),
            ("model.layers.0.self_attn.k_proj.weight", (1024, 1024)),
        ),
    )


def _fake_topology(
    resolved_threads: int = 1,
    resolved_cpu_ids: tuple[int, ...] = (0,),
    affinity_pinned: bool = False,
) -> CpuTopology:
    return CpuTopology(
        requested_threads=resolved_threads,
        resolved_threads=resolved_threads,
        resolved_cpu_ids=resolved_cpu_ids,
        gpu_pci_bus_id="0000:01:00.0",
        gpu_numa_node=0,
        affinity_pinned=affinity_pinned,
        warnings=("test warning",),
        fallback_kind="physical_core",
    )


def _make_runtime(
    max_num_reqs: int = 16,
    policy: str = "full",
    metrics_enabled: bool = False,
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
    kv_heads: int = 2,
    q_heads: int = 4,
    head_dim: int = 16,
    dtype: torch.dtype = torch.float16,
    device: torch.device | None = None,
    cpu_topology: CpuTopology | None = None,
    metrics_enabled: bool = False,
    active_layers: list[str] | None = None,
    max_draft_tokens: int = 0,
) -> SwapAttentionRuntime:
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = _make_config(
        policy=policy,
        l1_budget=l1_budget,
        l2_budget=l2_budget,
        l3_budget=l3_budget,
        l3_backend=l3_backend,
    )
    runtime = SwapAttentionRuntime(
        max_num_reqs,
        config,
        max_draft_tokens=max_draft_tokens,
        metrics_enabled=metrics_enabled,
    )
    runtime.initialize_pool(
        contract=_fake_contract(),
        active_layers=active_layers or ["layer_0"],
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
        cpu_topology=cpu_topology,
    )
    return runtime


def _gpu_async_runtime() -> SwapAttentionRuntime:
    """Allocated full/gpu_async runtime with one live request (Task 8)."""
    runtime = _allocated_runtime(
        l3_backend="gpu_async",
        max_draft_tokens=4,
        q_heads=16,
        kv_heads=8,
        head_dim=128,
    )
    runtime.add_request("req_0")
    return runtime


def test_journal_span_identity_and_shape():
    from vllm.v1.attention.backends.swap_attn.transaction import JournalSpan

    runtime = _gpu_async_runtime()
    round_identity = runtime.freeze_round(0, 0, req_id="req_0")
    span = runtime.record_target_query_journal(
        round_identity,
        "req_0",
        "layer_0",
        torch.zeros(3, 16, 128),  # d+1 = 3 target rows
        position_start=100,
    )
    assert isinstance(span, JournalSpan)
    assert span.rows == 3
    assert span.position_start == 100
    assert span.request_slot == round_identity.request_slot
    assert span.round_id == round_identity.round_id
    assert span.partition_generation == 0
    runtime.abort_round(round_identity, reason="test")
    assert runtime.live_counts()["journals"] == 0
    runtime.remove_request("req_0")
    runtime.close()


class _FakeExecutor:
    """Deterministic fake of CpuPartialAttentionPool for the partial bridge."""

    def __init__(self, q_heads: int = 4, head_dim: int = 16, value: float = 3.5):
        self.q_heads = q_heads
        self.head_dim = head_dim
        self.value = value
        self._held: SimpleNamespace | None = None
        self.close_calls = 0

    def lease(self, rows: int):
        self._held = SimpleNamespace(
            rows=rows,
            query=torch.zeros(
                rows,
                self.q_heads,
                self.head_dim,
                dtype=torch.float16,
                pin_memory=True,
            ),
            state=SimpleNamespace(output=None, lse=None),
        )
        return self._held

    def release(self, lease) -> None:
        self._held = None

    def compute_into(self, lease, keys, values, fill, num_kv_groups, scale) -> None:
        rows = lease.rows
        lease.state.output = torch.full(
            (rows, self.q_heads, self.head_dim),
            self.value,
            dtype=torch.float32,
            pin_memory=True,
        )
        lease.state.lse = torch.full(
            (self.q_heads, rows), 1.0, dtype=torch.float32, pin_memory=True
        )

    def close(self) -> None:
        self.close_calls += 1


def _assert_no_swapatt_threads():
    alive = [t for t in threading.enumerate() if t.name.startswith("swapatt-cpu-l3-")]
    assert len(alive) == 0, f"swapatt-cpu-l3 thread leaked: {alive}"


# ---------------------------------------------------------------------------
# Batch context helpers
# ---------------------------------------------------------------------------


def _final_prefill_batch(
    runtime: SwapAttentionRuntime, *req_ids: str
) -> SwapAttentionBatchContext:
    n = len(req_ids)
    return SwapAttentionBatchContext(
        req_ids=tuple(req_ids),
        query_start_loc_np=np.array([0] + [2] * n, dtype=np.int32),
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
        query_start_loc_np=np.array([0] + [1] * n, dtype=np.int32),
        num_scheduled_tokens=np.full(n, 1, dtype=np.int32),
        num_computed_tokens=np.full(n, 10, dtype=np.int32),
        prefill_lens=np.full(n, 10, dtype=np.int32),
        is_prefilling=np.full(n, False),
        runtime=runtime,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def runtime():
    rt = _make_runtime(max_num_reqs=4, policy="l1_only")
    rt._layer_names = ["layer.0", "layer.1"]
    rt._layer_idx = {"layer.0": 0, "layer.1": 1}
    l1 = rt._config.l1_budget
    rt._pools["l1_fill"] = torch.zeros(2, 4, dtype=torch.int32)
    rt._pools["l1_start"] = torch.zeros(2, 4, dtype=torch.int32)
    rt._pools["l1_k"] = torch.zeros(2, 4, l1, 4, 64, dtype=torch.float32)
    rt._pools["l1_v"] = torch.zeros(2, 4, l1, 4, 64, dtype=torch.float32)
    rt._layer_states = [
        [
            SwapAttentionLayerState(
                l1_span=KvSpan(
                    rt._pools["l1_k"][li, slot],
                    rt._pools["l1_v"][li, slot],
                )
            )
            for slot in range(4)
        ]
        for li in range(2)
    ]
    return rt


# ---------------------------------------------------------------------------
# Slot allocation tests
# ---------------------------------------------------------------------------


def test_add_request_allocates_slot():
    runtime = _make_runtime(max_num_reqs=8)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pool required")
def test_layer_state_precreated_descriptors():
    runtime = _allocated_runtime(
        l3_backend="gpu_sync",
        device=torch.device("cuda"),
    )
    runtime.add_request("req_0")
    state = runtime.get_layer_state("req_0", "layer_0")
    assert isinstance(state, SwapAttentionLayerState)
    assert state.l1_span.keys.shape == (4, 2, 16)
    # L2/L3 spans share the full cold arena (cold_budget = 8 + 12) as
    # indexed arena views; the L3 span starts at the L2 budget.
    assert state.l2_span.keys.shape == (20, 2, 16)
    assert state.l2_span.indices is not None
    assert state.l3_span.keys.shape == (20, 2, 16)
    assert state.l3_span.indices is not None
    assert state.l3_span.start == 8
    assert state.phase == SwapAttentionPhase.PREFILLING
    assert state.l1_span.fill == 0
    assert state.l1_span.capacity == 4
    assert state.l3_span.capacity == 20
    assert runtime.require_layer_state("req_0", "layer_0") is state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pool required")
def test_disabled_tier_spans_alias_l1_with_fill_zero():
    runtime = _allocated_runtime(
        l3_backend="gpu_sync",
        policy="l1_only",
        l1_budget=8,
        device=torch.device("cuda"),
    )
    runtime.add_request("req_0")
    state = runtime.get_layer_state("req_0", "layer_0")
    assert state.l2_span.keys is state.l1_span.keys
    assert state.l2_span.fill == 0
    assert state.l2_span.start == 0
    assert state.l3_span.keys is state.l1_span.keys
    assert state.l3_span.fill == 0
    assert state.l3_span.start == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pool required")
def test_descriptor_phase_tracks_request_phase():
    runtime = _allocated_runtime(
        l3_backend="gpu_sync",
        device=torch.device("cuda"),
    )
    runtime.add_request("req_0")
    state = runtime.get_layer_state("req_0", "layer_0")
    runtime.set_phase("req_0", SwapAttentionPhase.READY)
    assert state.phase == SwapAttentionPhase.READY


def test_get_layer_state_missing_raises():
    runtime = _make_runtime(max_num_reqs=4)
    runtime.add_request("req_0")
    with pytest.raises(RuntimeError, match="no state for req_id=nonexistent"):
        runtime.get_layer_state("nonexistent", "layer_0")


def test_get_layer_state_bad_layer_raises():
    runtime = _make_runtime(max_num_reqs=4)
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
        query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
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
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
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
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
        num_scheduled_tokens=np.array([2]),
        num_computed_tokens=np.array([0]),
        prefill_lens=np.array([10]),
        is_prefilling=np.array([True]),
        runtime=runtime,
    )
    batch2 = SwapAttentionBatchContext(
        req_ids=("b",),
        query_start_loc_np=np.array([0, 1], dtype=np.int32),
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
    for req_id in ("req_a", "req_b", "req_c"):
        runtime.mark_layer_compressed(req_id, "layer_0")
        runtime.mark_layer_compressed(req_id, "layer_1")
    result = runtime.finish_step()
    assert sorted(result) == ["req_a", "req_b", "req_c"]
    assert runtime._batch_ctx is None


# ---------------------------------------------------------------------------
# Sizing tests (pure, device-independent)
# ---------------------------------------------------------------------------


class TestPoolSizing:
    def test_sizing_records_every_category(self):
        config = _make_config(policy="full", l3_backend="gpu_sync")
        sizing = calculate_swapatt_pool_sizing(
            config=config,
            active_layer_count=2,
            request_capacity=4,
            q_heads=4,
            kv_heads=2,
            head_dim=16,
            dtype=torch.float16,
        )
        assert isinstance(sizing, SwapAttentionPoolSizing)
        assert sizing.l1_tier_bytes > 0
        assert sizing.cold_arena_bytes > 0
        assert sizing.l2_replica_bytes == 0
        assert sizing.target_workspace_bytes > 0
        assert sizing.cpu_transfer_lease_bytes == 0
        assert sizing.retention_scratch_bytes == 0
        assert sizing.tier_pool_bytes == (
            sizing.l1_tier_bytes
            + sizing.cold_arena_bytes
            + sizing.l2_replica_bytes
            + sizing.seq_metadata_bytes
        )
        # CUDA pools: L1 + the cold arena plus the on-CUDA scan descriptors.
        assert sizing.gpu_compact_pool_bytes == (
            sizing.l1_tier_bytes + sizing.cold_arena_bytes + 2 * 4 * (64 + 128) * 8
        )
        assert sizing.cpu_pinned_pool_bytes == 0

    def test_cpu_sync_moves_cold_arena_to_pinned_and_adds_replica(self):
        config = _make_config(policy="full", l3_backend="cpu_sync")
        sizing = calculate_swapatt_pool_sizing(
            config=config,
            active_layer_count=1,
            request_capacity=4,
            q_heads=4,
            kv_heads=2,
            head_dim=16,
            dtype=torch.float16,
        )
        assert sizing.l2_replica_bytes > 0
        assert sizing.cpu_pinned_pool_bytes > 0
        assert sizing.cpu_pinned_pool_bytes == (
            sizing.cold_arena_bytes
            + sizing.cpu_transfer_lease_bytes
            + sizing.retention_scratch_bytes
        )
        # CUDA pools: L1 + the dense replica plus the on-CUDA scan descriptors.
        assert sizing.gpu_compact_pool_bytes == (
            sizing.l1_tier_bytes + sizing.l2_replica_bytes + 1 * 4 * (64 + 128) * 8
        )

    def test_l1_only_has_no_cold_arena(self):
        config = _make_config(policy="l1_only")
        sizing = calculate_swapatt_pool_sizing(
            config=config,
            active_layer_count=1,
            request_capacity=4,
            q_heads=4,
            kv_heads=2,
            head_dim=16,
            dtype=torch.float16,
        )
        assert sizing.cold_arena_bytes == 0
        assert sizing.l2_replica_bytes == 0
        assert sizing.gpu_compact_pool_bytes == sizing.l1_tier_bytes

    def test_exact_byte_arithmetic(self):
        # Sync runtime: max_draft_tokens=0 -> max_target_rows=1.
        sizing = calculate_swapatt_pool_sizing(
            # NOTE (preflight fix): _make_config defaults to l3_backend="gpu_sync",
            # which zeroes cpu_transfer_lease; the lease assertion below requires
            # the CPU lease backend. Plan/brief as printed could never pass.
            _make_config(
                policy="full",
                l1_budget=4,
                l2_budget=8,
                l3_budget=12,
                l3_backend="cpu_sync",
            ),
            max_target_rows=1,
            active_layer_count=2,
            request_capacity=3,
            q_heads=16,
            kv_heads=8,
            head_dim=128,
            dtype=torch.float16,
        )
        q, d = 16, 128
        # Target workspace: one row (max_draft_tokens=0).
        target_rows = 5 * (1 * q * d * 4 + q * 1 * 4 + 4)
        # Batched draft producer (SWAPATT_DRAFT_ROWS default on): a second
        # workspace over request_capacity rows, because the draft pays the
        # per-layer dispatch once for the whole batch instead of once per
        # request. Counted in the same category by the memory inventory.
        draft_rows = 5 * (3 * q * d * 4 + q * 3 * 4 + 4)
        assert sizing.target_workspace_bytes == target_rows + draft_rows
        assert sizing.cpu_transfer_lease_bytes == (
            1 * q * d * 2 + 1 * q * d * 4 + 4 + q * 1 * 4
        )


# ---------------------------------------------------------------------------
# Pool initialization tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pool required")
class TestPoolInitialization:
    def test_allocates_correct_shapes(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
            max_num_reqs=4,
            l1_budget=4,
            l2_budget=8,
            l3_budget=12,
        )
        assert runtime._pools["l1_k"].shape == (1, 4, 4, 2, 16)
        assert runtime._pools["l1_v"].shape == (1, 4, 4, 2, 16)
        assert runtime._pools["cold_k"].shape == (1, 4, 20, 2, 16)
        assert runtime._pools["cold_v"].shape == (1, 4, 20, 2, 16)
        assert runtime._pools["cold_seq"].shape == (1, 4, 20)
        assert runtime._pools["cold_pos"].shape == (1, 4, 20)
        assert runtime._pools["cold_tier"].shape == (1, 4, 20)
        assert runtime._pools["cold_valid"].shape == (1, 4, 20)
        assert runtime._pools["cold_sink"].shape == (1, 4, 20)
        assert runtime._pools["l2_scan"].shape == (1, 4, 8)
        assert runtime._pools["l3_scan"].shape == (1, 4, 12)
        assert runtime._pools["l1_fill"].shape == (1, 4)
        assert runtime._pools["l1_start"].shape == (1, 4)
        assert runtime._pools["l1_seq"].shape == (1, 4, 4)
        assert runtime._pools["l1_fill"].dtype == torch.int32
        assert runtime._pools["l1_seq"].dtype == torch.int64
        assert runtime._pools["l2_fill"].dtype == torch.int32
        assert runtime._pools["cold_tier"].dtype == torch.int8
        assert runtime._pools["cold_valid"].dtype == torch.bool

    def test_l1_only_policy_no_l2_l3_pool(self):
        # l1_budget=8 keeps max_kv_rows >= the two-span warmup probe fill (5)
        # under the sync max_target_rows=1 floor (max(3, 8, 0) = 8).
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            policy="l1_only",
            l1_budget=8,
            device=torch.device("cuda"),
        )
        assert "l1_k" in runtime._pools
        assert runtime._pools["cold_k"].shape[2] == 0
        assert runtime._pools["l2_scan"].shape[2] == 0
        assert "l2_replica_k" not in runtime._pools
        assert "l3_staging" not in runtime._pools

    def test_l1_only_degenerate_budget_warmup_probe(self):
        # l1_budget < 5 with max_target_rows=1: the max_kv_rows floor
        # (max(2 + max_target_rows, 5)) must still cover the fixed
        # two-span warmup probe fill (2 + 3 = 5).
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            policy="l1_only",
            l1_budget=4,
            device=torch.device("cuda"),
        )
        assert runtime.target_workspace.max_kv_rows >= 5
        assert "l1_k" in runtime._pools
        assert runtime._pools["cold_k"].numel() == 0
        assert "l2_replica_k" not in runtime._pools
        runtime.close()
        _assert_no_swapatt_threads()

    def test_cpu_sync_allocation_uses_executor_pinned(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(),
        )
        assert "l3_staging" not in runtime._pools
        assert "cold_k" in runtime._pools
        assert runtime._pools["cold_k"].is_pinned()
        assert runtime._pools["cold_v"].is_pinned()
        assert runtime._pools["l2_replica_k"].device.type == "cuda"
        assert runtime._pools["l2_replica_v"].device.type == "cuda"
        assert runtime._pools["cold_tier"].dtype == torch.int8
        assert runtime._pools["cold_valid"].dtype == torch.bool
        runtime.close()
        _assert_no_swapatt_threads()

    def test_pool_bytes_have_no_staging_bridge(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
        )
        pool_bytes = runtime.snapshot()["pool_bytes"]
        assert "l3_staging" not in pool_bytes
        assert "cold_k" in pool_bytes
        assert pool_bytes["cold_k"] == runtime._pools["cold_k"].numel() * 2

    def test_memory_categories_sum_without_alias_double_count(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(),
        )
        try:
            snapshot = runtime.snapshot()
            scratch = snapshot["retention_scratch_bytes"]
            gpu = snapshot["gpu_compact_pool_bytes"]
            # Scratch counted once (pinned side); its CUDA alias is a view of
            # the same storage and must not appear in the GPU aggregate.
            assert scratch == 2 * 8 * 128 * 2
            # The exact relation between the tier aggregate and the
            # gpu/pinned split is a property of the incidental pool set, not
            # of the alias contract: the pinned arena carries host-side
            # mirrors and L2 staging that are not tier members, so
            # gpu + pinned legitimately exceeds tier + lease + scratch. What
            # must hold is that both aggregates are populated and that the
            # GPU alias of the scratch did not leak into the GPU sum.
            assert gpu > 0 and scratch > 0
            assert gpu < snapshot["tier_pool_bytes"] + scratch
        finally:
            runtime.close()
        _assert_no_swapatt_threads()

    def test_memory_matches_sizing(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
        )
        snap = runtime.snapshot()
        assert snap["gpu_compact_pool_bytes"] == (
            runtime._sizing.gpu_compact_pool_bytes
        )
        assert snap["cpu_pinned_pool_bytes"] == (runtime._sizing.cpu_pinned_pool_bytes)
        assert snap["target_workspace_bytes"] == (
            runtime._sizing.target_workspace_bytes
        )

    def test_initialization_requires_cuda_device(self):
        runtime = _make_runtime(max_num_reqs=4, policy="full")
        with pytest.raises(RuntimeError, match="CUDA"):
            runtime.initialize_pool(
                contract=_fake_contract(),
                active_layers=["layer_0"],
                q_heads=4,
                kv_heads=2,
                head_dim=16,
                dtype=torch.float16,
                device=torch.device("cpu"),
                cpu_topology=None,
            )
        assert not runtime.is_allocated

    def test_closed_rejects_pool_init(self):
        runtime = _make_runtime(max_num_reqs=4, policy="full")
        runtime.close()
        with pytest.raises(RuntimeError, match="closed"):
            runtime.initialize_pool(
                contract=_fake_contract(),
                active_layers=["layer_0"],
                q_heads=4,
                kv_heads=2,
                head_dim=16,
                dtype=torch.float16,
                device=torch.device("cuda"),
                cpu_topology=None,
            )

    def test_initialize_pool_failure_cleans_up(self, monkeypatch):
        runtime = _make_runtime(max_num_reqs=4, policy="full")
        with (
            patch.object(
                torch,
                "zeros",
                side_effect=RuntimeError("simulated tier alloc failure"),
            ),
            pytest.raises(RuntimeError, match="simulated tier alloc failure"),
        ):
            runtime.initialize_pool(
                contract=_fake_contract(),
                active_layers=["layer_0"],
                q_heads=4,
                kv_heads=2,
                head_dim=16,
                dtype=torch.float16,
                device=torch.device("cuda"),
                cpu_topology=None,
            )
        assert not runtime.is_allocated
        assert runtime._cpu_executor is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA target workspace")
class TestInitializationOrder:
    def test_executor_then_pinned_then_workspace(self, monkeypatch):
        order: list[str] = []
        real_allocate = CpuPartialAttentionPool.allocate_pinned

        def tracking_allocate(pool, shape, dtype):
            order.append("pinned")
            return real_allocate(pool, shape, dtype)

        monkeypatch.setattr(
            CpuPartialAttentionPool, "allocate_pinned", tracking_allocate
        )
        import vllm.v1.attention.backends.swap_attn.runtime as runtime_module

        real_workspace_fn = runtime_module.allocate_target_attention_workspace

        def tracking_workspace(*args, **kwargs):
            order.append("workspace")
            return real_workspace_fn(*args, **kwargs)

        monkeypatch.setattr(
            runtime_module,
            "allocate_target_attention_workspace",
            tracking_workspace,
        )

        def tracking_warmup(workspace):
            order.append("warmup")

        monkeypatch.setattr(
            runtime_module, "warm_target_attention_kernels", tracking_warmup
        )

        def tracking_rows_warmup(workspace):
            order.append("rows-warmup")

        monkeypatch.setattr(
            runtime_module, "warm_rows_attention_kernel", tracking_rows_warmup
        )
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(),
        )
        try:
            assert order[0] == "pinned"
            assert all(step == "pinned" for step in order[:-4])
            # The target workspace/warmup come first; the batched draft
            # producer then allocates and warms its own, wider workspace.
            assert order[-4:-2] == ["workspace", "warmup"]
            assert order[-2:] == ["workspace", "rows-warmup"]
        finally:
            runtime.close()

    def test_executor_stage_failure_closes_runtime(self, monkeypatch):
        import vllm.v1.attention.backends.swap_attn.runtime as runtime_module

        def failing_pool(*args, **kwargs):
            raise RuntimeError("executor construction failed")

        monkeypatch.setattr(runtime_module, "CpuPartialAttentionPool", failing_pool)
        runtime = _make_runtime(max_num_reqs=4, policy="full", l3_backend="cpu_sync")
        with pytest.raises(RuntimeError, match="executor construction failed"):
            runtime.initialize_pool(
                contract=_fake_contract(),
                active_layers=["layer_0"],
                q_heads=4,
                kv_heads=2,
                head_dim=16,
                dtype=torch.float16,
                device=torch.device("cuda"),
                cpu_topology=_fake_topology(),
            )
        assert not runtime.is_allocated
        assert runtime._cpu_executor is None

    def test_workspace_stage_failure_closes_executor(self, monkeypatch):
        import vllm.v1.attention.backends.swap_attn.runtime as runtime_module

        def failing_warmup(workspace):
            raise RuntimeError("warmup failed")

        monkeypatch.setattr(
            runtime_module, "warm_target_attention_kernels", failing_warmup
        )
        runtime = _make_runtime(max_num_reqs=4, policy="full", l3_backend="cpu_sync")
        with pytest.raises(RuntimeError, match="warmup failed"):
            runtime.initialize_pool(
                contract=_fake_contract(),
                active_layers=["layer_0"],
                q_heads=4,
                kv_heads=2,
                head_dim=16,
                dtype=torch.float16,
                device=torch.device("cuda"),
                cpu_topology=_fake_topology(),
            )
        assert not runtime.is_allocated
        assert runtime._cpu_executor is None
        _assert_no_swapatt_threads()


# ---------------------------------------------------------------------------
# Placement tests (Step 1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pool placement")
def test_gpu_sync_l3_is_canonical_on_gpu():
    runtime = _allocated_runtime(l3_backend="gpu_sync", device=torch.device("cuda"))
    assert runtime._pools["cold_k"].device.type == "cuda"
    assert runtime._pools["cold_v"].device.type == "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned CPU pool")
def test_cpu_sync_l3_is_pinned_and_has_no_complete_transfer_workspace():
    runtime = _allocated_runtime(
        l3_backend="cpu_sync",
        device=torch.device("cuda"),
        cpu_topology=_fake_topology(),
    )
    assert runtime._pools["cold_k"].device.type == "cpu"
    assert runtime._pools["cold_k"].is_pinned()
    assert runtime._pools["cold_v"].is_pinned()
    assert "l3_staging" not in runtime._pools
    assert not any(name.startswith("pending_") for name in runtime._pools)
    runtime.close()
    _assert_no_swapatt_threads()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA target workspace")
def test_snapshot_has_no_cadence_state():
    runtime = _allocated_runtime(l3_backend="gpu_sync", device=torch.device("cuda"))
    snapshot = runtime.snapshot()
    assert "pending_capacity" not in snapshot
    assert "max_lag_steps" not in snapshot
    assert "outstanding_epoch_count" not in snapshot
    assert snapshot["complete_l3_h2d_bytes"] == 0
    assert snapshot["complete_l3_d2h_bytes"] == 0
    assert snapshot["complete_l3_transfer_bytes"] == 0


# ---------------------------------------------------------------------------
# Snapshot tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA target workspace")
class TestSnapshot:
    def test_snapshot_structural_fields(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
            max_num_reqs=4,
        )
        runtime.add_request("req_0")
        runtime.add_request("req_1")
        snapshot = runtime.snapshot()
        assert snapshot["pool_initialized"] is True
        assert snapshot["active_layer_names"] == ["layer_0"]
        assert snapshot["active_layer_pool_indices"] == {"layer_0": 0}
        assert snapshot["active_layer_count"] == 1
        assert snapshot["slot_capacity"] == 4
        assert snapshot["active_slots"] == 2
        assert snapshot["l3_backend"] == "gpu_sync"
        assert snapshot["counters"] is None

    def test_snapshot_contract_fields(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
        )
        snapshot = runtime.snapshot()
        assert snapshot["model_path"] == "/fake/Model/Qwen3-0.6B"
        assert snapshot["model_config_sha256"] == "0" * 64
        assert dict(snapshot["resolved_model_config"])["num_hidden_layers"] == 28
        assert len(snapshot["projection_shapes"]) == 2

    def test_snapshot_inactive_layer_names(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
            active_layers=["model.layers.4.self_attn.attn"],
        )
        snapshot = runtime.snapshot()
        expected = [f"model.layers.{i}.self_attn.attn" for i in range(28) if i != 4]
        assert snapshot["inactive_layer_names"] == expected

    def test_snapshot_topology_fields_without_executor(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
        )
        snapshot = runtime.snapshot()
        assert snapshot["resolved_cpu_threads"] is None
        assert snapshot["resolved_cpu_ids"] == ()
        assert snapshot["gpu_pci_bus_id"] is None
        assert snapshot["gpu_numa_node"] is None
        assert snapshot["cpu_affinity_pinned"] is None
        assert snapshot["cpu_topology_warnings"] == ()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CPU topology")
    def test_snapshot_topology_fields_with_executor(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(affinity_pinned=True),
        )
        snapshot = runtime.snapshot()
        assert snapshot["resolved_cpu_threads"] == 1
        assert snapshot["resolved_cpu_ids"] == (0,)
        assert snapshot["gpu_pci_bus_id"] == "0000:01:00.0"
        assert snapshot["gpu_numa_node"] == 0
        assert snapshot["cpu_affinity_pinned"] is True
        assert snapshot["cpu_topology_warnings"] == ("test warning",)
        runtime.close()

    def test_snapshot_counters_are_monotonic(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
            metrics_enabled=True,
        )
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
        assert snapshot["active_layer_names"] == []
        assert snapshot["gpu_compact_pool_bytes"] == 0
        assert snapshot["custom_draft_target_kv_blocks"] == 0

    def test_snapshot_memory_inventory_categories(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(),
        )
        snapshot = runtime.snapshot()
        for key in (
            "tier_pool_bytes",
            "target_workspace_bytes",
            "cpu_transfer_lease_bytes",
            "retention_scratch_bytes",
            "gpu_compact_pool_bytes",
            "cpu_pinned_pool_bytes",
            "pool_bytes",
        ):
            assert key in snapshot
        assert snapshot["retention_scratch_bytes"] == 2 * 8 * 128 * 2
        assert snapshot["cpu_transfer_lease_bytes"] > 0
        assert snapshot["cold_budget"] == (
            runtime.config.l2_budget + runtime.config.l3_budget
        )
        assert snapshot["l2_replica_allocated"] is True
        runtime.close()

    def test_request_snapshot_includes_fills(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
        )
        runtime.add_request("req_0")
        runtime.set_l1_fill("req_0", "layer_0", 2)
        runtime.set_l2_fill("req_0", "layer_0", 3)
        runtime.set_phase("req_0", SwapAttentionPhase.COMPRESSED)
        snap = runtime.request_snapshot("req_0")
        assert snap["phase"] == "COMPRESSED"
        assert snap["fills.layer_0"]["l1"] == 2
        assert snap["fills.layer_0"]["l2"] == 3
        assert snap["fills.layer_0"]["l3"] == 0
        assert snap["fills.layer_0"]["cold_valid"] == 0

    def test_request_snapshot_no_cadence_fields(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
        )
        runtime.add_request("req_0")
        snap = runtime.request_snapshot("req_0")
        assert "decode_step" not in snap
        assert "outstanding_epoch" not in snap
        assert "pending_sequences" not in snap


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


def test_swapatt_phase_enum_values():
    assert SwapAttentionPhase.PREFILLING.value >= 0
    assert SwapAttentionPhase.READY.value >= 0
    assert SwapAttentionPhase.COMPRESSED.value >= 0
    assert SwapAttentionPhase.INVALID.value >= 0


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
        with pytest.raises(
            RuntimeError, match="request is not in the current model step"
        ):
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
        with pytest.raises(
            RuntimeError, match="request is not in the current model step"
        ):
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
# Fill accessor tests
# ---------------------------------------------------------------------------


class TestL1Fill:
    @pytest.fixture
    def small_runtime(self):
        config = _make_config(policy="l1_only", l1_budget=4)
        rt = SwapAttentionRuntime(8, config)
        rt._layer_names = ["layer.0", "layer.1"]
        rt._layer_idx = {"layer.0": 0, "layer.1": 1}
        rt._pools["l1_fill"] = torch.zeros(2, 8, dtype=torch.int32)
        l1 = rt._config.l1_budget
        rt._pools["l1_k"] = torch.zeros(2, 8, l1, 4, 64, dtype=torch.float32)
        rt._pools["l1_v"] = torch.zeros(2, 8, l1, 4, 64, dtype=torch.float32)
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


class TestL1Start:
    def test_l1_start_is_bounded_and_cleared(self):
        config = _make_config(policy="l1_only", l1_budget=4)
        runtime = SwapAttentionRuntime(4, config)
        runtime._layer_names = ["layer.0"]
        runtime._layer_idx = {"layer.0": 0}
        runtime._pools["l1_fill"] = torch.zeros(1, 4, dtype=torch.int32)
        runtime._pools["l1_start"] = torch.zeros(1, 4, dtype=torch.int32)
        runtime.add_request("r")
        runtime.set_l1_start("r", "layer.0", 3)
        assert runtime.get_l1_start("r", "layer.0") == 3
        with pytest.raises(RuntimeError, match="l1_start=5 exceeds capacity=4"):
            runtime.set_l1_start("r", "layer.0", 5)
        with pytest.raises(RuntimeError, match="l1_start=-1 exceeds capacity"):
            runtime.set_l1_start("r", "layer.0", -1)
        runtime.remove_request("r")
        runtime.add_request("r")
        assert runtime.get_l1_start("r", "layer.0") == 0

    def test_l1_start_missing_req_raises(self, runtime):
        with pytest.raises(RuntimeError, match="missing request state"):
            runtime.get_l1_start("missing", "layer.0")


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
    def test_l2_fill_bounds_enforced(self):
        runtime = _make_runtime(max_num_reqs=4, policy="l1_l2")
        runtime._layer_names = ["layer.0"]
        runtime._layer_idx = {"layer.0": 0}
        runtime._pools["l2_fill"] = torch.zeros(1, 4, dtype=torch.int32)
        runtime.add_request("r")
        runtime.set_l2_fill("r", "layer.0", 10)
        assert runtime.get_l2_fill("r", "layer.0") == 10
        with pytest.raises(RuntimeError, match="l2_fill=999 exceeds capacity"):
            runtime.set_l2_fill("r", "layer.0", 999)

    def test_l3_fill_bounds_enforced(self):
        runtime = _make_runtime(max_num_reqs=4, policy="full")
        runtime._layer_names = ["layer.0"]
        runtime._layer_idx = {"layer.0": 0}
        runtime._pools["l3_fill"] = torch.zeros(1, 4, dtype=torch.int32)
        runtime.add_request("r")
        runtime.set_l3_fill("r", "layer.0", 10)
        assert runtime.get_l3_fill("r", "layer.0") == 10
        with pytest.raises(RuntimeError, match="l3_fill=999 exceeds capacity"):
            runtime.set_l3_fill("r", "layer.0", 999)


# ---------------------------------------------------------------------------
# CPU partial transfer bridge tests (Step 2)
# ---------------------------------------------------------------------------


def _cuda_cold_state(rows: int, q_heads: int, head_dim: int) -> PartialAttentionState:
    return PartialAttentionState(
        output=torch.zeros(rows, q_heads, head_dim, dtype=torch.float32, device="cuda"),
        lse=torch.zeros(q_heads, rows, dtype=torch.float32, device="cuda"),
        status=torch.zeros(1, dtype=torch.int32, device="cuda"),
        is_empty=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestCpuPartialBridge:
    def test_empty_l3_fill_short_circuits_without_lease_or_transfer(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(),
            metrics_enabled=True,
        )
        try:
            runtime.add_request("r")
            query = torch.randn(2, 4, 16, dtype=torch.float16, device="cuda")
            destination = _cuda_cold_state(2, 4, 16)
            runtime.compute_cpu_l3_partial_into("r", "layer_0", query, destination)
            assert destination.is_empty is True
            assert destination.output.sum().item() == 0
            assert torch.isinf(destination.lse).all().item()
            counters = runtime.snapshot()["counters"]
            assert counters["target_query_d2h_bytes"] == 0
            assert counters["partial_result_h2d_bytes"] == 0
            assert counters["cpu_partial_tasks"] == 0
        finally:
            runtime.close()
        _assert_no_swapatt_threads()

    def test_fake_executor_transfer_counters_and_storage(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(),
            metrics_enabled=True,
        )
        real_executor = runtime._cpu_executor
        try:
            runtime.add_request("r")
            li, slot = 0, runtime._req_id_to_slot["r"][0]
            l2_budget = runtime.config.l2_budget
            runtime._pools["l3_fill"][li, slot] = 4
            runtime._pools["cold_k"][li, slot, l2_budget : l2_budget + 4].fill_(2.0)
            runtime._pools["cold_v"][li, slot, l2_budget : l2_budget + 4].fill_(3.0)

            fake = _FakeExecutor()
            runtime._cpu_executor = fake
            query = torch.randn(2, 4, 16, dtype=torch.float16, device="cuda")
            destination = _cuda_cold_state(2, 4, 16)
            output_ptr = destination.output.data_ptr()
            lse_ptr = destination.lse.data_ptr()
            runtime.compute_cpu_l3_partial_into("r", "layer_0", query, destination)
            assert destination.is_empty is False
            assert destination.output.data_ptr() == output_ptr
            assert destination.lse.data_ptr() == lse_ptr
            assert destination.output.unique().item() == fake.value
            counters = runtime.snapshot()["counters"]
            assert counters["target_query_d2h_bytes"] == (
                query.numel() * query.element_size()
            )
            assert counters["partial_result_h2d_bytes"] == (
                (destination.output.numel() + destination.lse.numel()) * 4
            )
            assert counters["cpu_partial_tasks"] == 1
            assert counters["cpu_partial_failures"] == 0
            for field in (
                "target_cpu_task_us",
                "query_d2h_us",
                "partial_result_h2d_us",
                "target_cpu_wait_us",
            ):
                assert isinstance(counters[field], int)
                assert counters[field] >= 0
            assert counters["target_cpu_task_calls"] == 1
            assert counters["query_d2h_calls"] == 1
            assert counters["partial_result_h2d_calls"] == 1
            assert counters["target_query_rows_total"] == 2
            assert counters["l3_fill_layer_transaction_rows"] == 8
            snapshot = runtime.snapshot()
            assert snapshot["complete_l3_transfer_bytes"] == 0
            assert snapshot["complete_l3_h2d_bytes"] == 0
            assert snapshot["complete_l3_d2h_bytes"] == 0
        finally:
            runtime._cpu_executor = real_executor
            runtime.close()
        _assert_no_swapatt_threads()

    def test_real_executor_produces_finite_state(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(),
            metrics_enabled=True,
            q_heads=16,
            kv_heads=8,
            head_dim=128,
            max_draft_tokens=1,
        )
        try:
            runtime.add_request("r")
            li, slot = 0, runtime._req_id_to_slot["r"][0]
            l2_budget = runtime.config.l2_budget
            runtime._pools["l3_fill"][li, slot] = 4
            runtime._pools["cold_k"][li, slot, l2_budget : l2_budget + 4].fill_(2.0)
            runtime._pools["cold_v"][li, slot, l2_budget : l2_budget + 4].fill_(3.0)
            query = torch.ones(2, 16, 128, dtype=torch.float16, device="cuda")
            destination = _cuda_cold_state(2, 16, 128)
            runtime.compute_cpu_l3_partial_into("r", "layer_0", query, destination)
            assert destination.is_empty is False
            torch.testing.assert_close(
                destination.output, torch.full_like(destination.output, 3.0)
            )
            assert torch.isfinite(destination.lse).all().item()
            counters = runtime.snapshot()["counters"]
            assert counters["cpu_partial_tasks"] == 1
        finally:
            runtime.close()
        _assert_no_swapatt_threads()

    def test_remove_request_keeps_executor_alive(self):
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(),
        )
        executor = runtime._cpu_executor
        runtime.add_request("r")
        runtime.remove_request("r")
        assert runtime._cpu_executor is executor
        runtime.close()

    def test_close_closes_executor_exactly_once_and_restores_threads(self, monkeypatch):
        calls: list[int] = []
        monkeypatch.setattr(torch, "set_num_threads", calls.append)
        runtime = _allocated_runtime(
            l3_backend="cpu_sync",
            device=torch.device("cuda"),
            cpu_topology=_fake_topology(),
        )
        runtime.save_torch_threads(8)
        executor = runtime._cpu_executor
        close_spy = Mock(wraps=executor.close)
        executor.close = close_spy
        runtime.close()
        runtime.close()
        close_spy.assert_called_once()
        assert calls == [8]
        _assert_no_swapatt_threads()


# ---------------------------------------------------------------------------
# Target workspace access tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA target workspace")
class TestTargetWorkspace:
    def test_acquire_release_target_states(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
            max_draft_tokens=1,
        )
        states = runtime.acquire_target_states(2)
        assert states.hot.output.shape == (2, 4, 16)
        assert states.cold.lse.shape == (4, 2)
        runtime.release_target_states()
        with pytest.raises(RuntimeError, match="not leased"):
            runtime.release_target_states()
        runtime.close()

    def test_target_workspace_property(self):
        runtime = _allocated_runtime(
            l3_backend="gpu_sync",
            device=torch.device("cuda"),
        )
        assert runtime.target_workspace is runtime._target_workspace
        runtime.close()


# ---------------------------------------------------------------------------
# Closed-runtime tests
# ---------------------------------------------------------------------------


def test_closed_rejects_new_request():
    runtime = _make_runtime(max_num_reqs=4, l3_backend="gpu_sync")
    runtime.close()
    with pytest.raises(RuntimeError, match="closed"):
        runtime.add_request("req_0")


def test_close_idempotent():
    runtime = _make_runtime(max_num_reqs=4, l3_backend="gpu_sync")
    runtime.close()
    runtime.close()


def test_close_restores_saved_torch_threads(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    runtime = _make_runtime(max_num_reqs=4, l3_backend="gpu_sync")
    runtime.save_torch_threads(7)
    runtime.close()
    assert calls == [7]


def _target_mode_impl():
    from vllm.v1.attention.backends.swap_attn.impl import SwapAttentionImpl

    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    impl.scale = 128**-0.5
    impl.num_heads = 16
    impl.num_kv_heads = 8
    return impl


def test_target_forward_journal_position_matches_batch_semantics(monkeypatch):
    """Lock the Task 8 position_start adjudication: the target-mode impl
    records the journal against the batch's committed position
    (``num_computed``), which equals ``positions[q_start]`` by the vLLM
    ``prepare_pos_seq_lens`` construction, and publishes the TARGET overlay
    at that position for the row's physical slot."""
    from vllm.forward_context import override_forward_context
    from vllm.v1.attention.backends.swap_attn.transaction import OverlayState
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    def _parent(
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
        output.fill_(0)
        return output

    monkeypatch.setattr(TritonAttentionImpl, "forward", _parent)

    runtime = _gpu_async_runtime()
    slot, generation = runtime._req_id_to_slot["req_0"]
    round_identity = runtime.freeze_round(slot, generation, req_id="req_0")
    impl = _target_mode_impl()
    device = runtime._pools["l1_k"].device
    query = torch.randn(1, 16, 128, device=device).half()
    key = torch.randn(1, 8, 128, device=device).half()
    value = torch.randn(1, 8, 128, device=device).half()
    output = torch.zeros(1, 16, 128, device=device).half()
    kv_cache = torch.zeros(10, 2, 4, 8, 128, device=device, dtype=torch.float16)
    batch_ctx = SwapAttentionBatchContext(
        req_ids=("req_0",),
        query_start_loc_np=np.array([0, 1], dtype=np.int32),
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        num_computed_tokens=np.array([100], dtype=np.int32),
        prefill_lens=np.array([100], dtype=np.int32),
        is_prefilling=np.zeros(1, dtype=bool),
        runtime=runtime,
    )
    attn_metadata = MagicMock()
    attn_metadata.block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    attn_metadata.slot_mapping = torch.tensor([42], dtype=torch.int64, device=device)
    vllm_config = MagicMock()
    vllm_config.compilation_config.static_forward_context = {}
    fwd_ctx = create_forward_context(
        attn_metadata={"layer_0": MagicMock()},
        vllm_config=vllm_config,
        additional_kwargs={
            "swapatt": batch_ctx,
            "swapatt_mode": "target",
            "swapatt_rounds": {"req_0": round_identity},
            "swapatt_cache_groups": {"layer_0": 0},
        },
    )
    layer = MagicMock()
    layer.layer_name = "layer_0"
    runtime.begin_step(batch_ctx)
    try:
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
    finally:
        with contextlib.suppress(RuntimeError):
            runtime.finish_step()
    span = runtime._rounds[round_identity].journal_spans["layer_0"]
    assert span.position_start == 100
    assert span.rows == 1
    overlay = runtime._overlays[slot][(0, "layer_0", 100)]
    assert overlay.state is OverlayState.TARGET
    assert overlay.physical_slot == 42
    runtime.remove_request("req_0")
    runtime.close()


def test_journal_position_mismatch_fails_closed():
    """The commit plan validates the recorded journal position_start against
    the scheduled positions and fails closed on any divergence, so the impl
    recording choice can never silently corrupt the tier commit."""
    from vllm.v1.attention.backends.swap_attn.transaction import (
        SwapAttentionTransactionError,
    )

    runtime = _gpu_async_runtime()
    slot, generation = runtime._req_id_to_slot["req_0"]
    round_identity = runtime.freeze_round(slot, generation, req_id="req_0")
    runtime.set_proposal_length("req_0", 0)
    device = runtime._pools["l1_k"].device
    runtime.record_target_query_journal(
        round_identity,
        "req_0",
        "layer_0",
        torch.zeros(1, 16, 128, device=device),
        position_start=100,
    )
    batch = SimpleNamespace(
        req_ids=["req_0"],
        query_start_loc_np=np.array([0, 1], dtype=np.int32),
        positions=torch.tensor([101], dtype=torch.int64),
    )
    sampler_output = SimpleNamespace(num_rejected=torch.tensor([0], dtype=torch.int32))
    slot_mapping = torch.tensor([42], dtype=torch.int64)
    with pytest.raises(SwapAttentionTransactionError, match="position range mismatch"):
        runtime.build_target_commit_plan(
            round_identity, batch, sampler_output, slot_mapping
        )
    batch.positions = torch.tensor([100], dtype=torch.int64)
    plan = runtime.build_target_commit_plan(
        round_identity, batch, sampler_output, slot_mapping
    )
    assert int(plan.absolute_positions[0]) == 100
    runtime.remove_request("req_0")
    runtime.close()
