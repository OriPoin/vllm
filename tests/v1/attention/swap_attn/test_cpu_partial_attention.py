# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the deterministic CPU FP32 partial-attention producer.

The CPU producer must be allocation-free and deterministic: every
(target_row, query_head) work unit is owned by exactly one worker and
traverses its complete mapped KV head in increasing row order, so disjoint
work ranges over the same buffers produce bit-identical partial states.
"""

import ast
import inspect
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch

import vllm.v1.attention.backends.swap_attn.cpu_partial_attention as cpa_module
from vllm.platforms import current_platform
from vllm.utils.cpu_resource_utils import LogicalCPUInfo
from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
    CpuPartialAttentionLease,
    CpuPartialAttentionPool,
    CpuPartialWork,
    CpuTopology,
    cpu_partial_attention,
    resolve_cpu_topology,
)
from vllm.v1.attention.backends.swap_attn.retention import IndexedKeySpan
from vllm.v1.attention.backends.swap_attn.retention_scores import (
    cpu_retention_scores_into,
)

_NATIVE_OP = torch.ops._C.swapatt_cpu_partial_attention


def _head_oracle(query, keys, values, groups, scale):
    rows, heads, head_dim = query.shape
    output = torch.empty(rows, heads, head_dim, dtype=torch.float32)
    lse = torch.empty(heads, rows, dtype=torch.float32)
    for row in range(rows):
        for q_head in range(heads):
            kv_head = q_head // groups
            logits = []
            for token in range(keys.shape[0]):
                logits.append(
                    torch.dot(
                        query[row, q_head].float(),
                        keys[token, kv_head].float(),
                    )
                    * scale
                )
            stacked = torch.stack(logits)
            weights = torch.softmax(stacked, dim=0)
            output[row, q_head] = torch.sum(
                weights[:, None] * values[:, kv_head].float(), dim=0
            )
            lse[q_head, row] = torch.logsumexp(stacked, dim=0)
    return output, lse


@pytest.mark.parametrize("rows", [1, 4, 5])
@pytest.mark.parametrize("l3_fill", [1, 7, 512])
def test_cpu_partial_matches_independent_fp32_oracle(rows, l3_fill):
    generator = torch.Generator().manual_seed(123 + rows + l3_fill)
    query = torch.randn(rows, 16, 128, generator=generator).half()
    keys = torch.randn(l3_fill, 8, 128, generator=generator).half()
    values = torch.randn(l3_fill, 8, 128, generator=generator).half()
    output = torch.empty(rows, 16, 128, dtype=torch.float32)
    lse = torch.empty(16, rows, dtype=torch.float32)
    cpu_partial_attention(
        query,
        keys,
        values,
        l3_fill,
        2,
        128**-0.5,
        output,
        lse,
        range(rows * 16),
    )
    expected_output, expected_lse = _head_oracle(query, keys, values, 2, 128**-0.5)
    torch.testing.assert_close(output, expected_output, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, expected_lse, atol=1e-5, rtol=1e-5)


def test_static_shards_equal_single_range():
    generator = torch.Generator().manual_seed(207)
    query = torch.randn(4, 16, 128, generator=generator).half()
    keys = torch.randn(19, 8, 128, generator=generator).half()
    values = torch.randn(19, 8, 128, generator=generator).half()
    single_o = torch.empty(4, 16, 128, dtype=torch.float32)
    single_lse = torch.empty(16, 4, dtype=torch.float32)
    shard_o = torch.empty_like(single_o)
    shard_lse = torch.empty_like(single_lse)
    cpu_partial_attention(
        query,
        keys,
        values,
        keys.shape[0],
        2,
        128**-0.5,
        single_o,
        single_lse,
        range(64),
    )
    for start, end in ((0, 11), (11, 31), (31, 50), (50, 64)):
        cpu_partial_attention(
            query,
            keys,
            values,
            keys.shape[0],
            2,
            128**-0.5,
            shard_o,
            shard_lse,
            range(start, end),
        )
    assert torch.equal(shard_o, single_o)
    assert torch.equal(shard_lse, single_lse)


def test_cpu_partial_rejects_nonfinite_query():
    query = torch.zeros(1, 16, 128, dtype=torch.float16)
    query[0, 0, 0] = torch.inf
    keys = torch.zeros(1, 8, 128, dtype=torch.float16)
    values = torch.zeros_like(keys)
    with pytest.raises(RuntimeError, match="non-finite"):
        cpu_partial_attention(
            query,
            keys,
            values,
            1,
            2,
            128**-0.5,
            torch.empty(1, 16, 128),
            torch.empty(16, 1),
            range(16),
        )


def test_cpu_partial_zero_fill_native_sentinel():
    generator = torch.Generator().manual_seed(401)
    query = torch.randn(1, 16, 128, generator=generator).half()
    keys = torch.randn(8, 8, 128, generator=generator).half()
    values = torch.randn(8, 8, 128, generator=generator).half()
    output = torch.full((1, 16, 128), 7.0, dtype=torch.float32)
    lse = torch.full((16, 1), 7.0, dtype=torch.float32)
    _NATIVE_OP(
        query,
        keys,
        values,
        output,
        lse,
        0,
        128**-0.5,
        2,
        0,
        16,
    )
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.isneginf(lse).all()


def test_cpu_partial_threaded_disjoint_ranges():
    generator = torch.Generator().manual_seed(311)
    query = torch.randn(4, 16, 128, generator=generator).half()
    keys = torch.randn(23, 8, 128, generator=generator).half()
    values = torch.randn(23, 8, 128, generator=generator).half()
    single_o = torch.empty(4, 16, 128, dtype=torch.float32)
    single_lse = torch.empty(16, 4, dtype=torch.float32)
    cpu_partial_attention(
        query,
        keys,
        values,
        keys.shape[0],
        2,
        128**-0.5,
        single_o,
        single_lse,
        range(64),
    )
    shard_o = torch.empty_like(single_o)
    shard_lse = torch.empty_like(single_lse)
    bounds = ((0, 16), (16, 32), (32, 48), (48, 64))
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(
                cpu_partial_attention,
                query,
                keys,
                values,
                keys.shape[0],
                2,
                128**-0.5,
                shard_o,
                shard_lse,
                range(start, end),
            )
            for start, end in bounds
        ]
        for future in futures:
            future.result()
    assert torch.equal(shard_o, single_o)
    assert torch.equal(shard_lse, single_lse)


def test_cpu_partial_producer_avoids_allocating_ops():
    import vllm.v1.attention.backends.swap_attn.cpu_partial_attention as module

    tree = ast.parse(inspect.getsource(module))
    banned = {"empty", "zeros", "cat"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name != "cpu_partial_attention":
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            if not isinstance(func, ast.Attribute):
                continue
            if func.attr == "float":
                raise AssertionError("cpu_partial_attention() casts with .float()")
            if func.attr == "clone":
                raise AssertionError("cpu_partial_attention() clones tensors")
            torch_called = (
                func.attr in banned
                and isinstance(func.value, ast.Name)
                and func.value.id == "torch"
            )
            if torch_called:
                raise AssertionError(f"cpu_partial_attention() calls torch.{func.attr}")


def test_cpu_partial_native_kernel_avoids_forbidden_constructs():
    root = Path(__file__).resolve().parents[4]
    kernel = root / "csrc/libtorch_stable/attention/swapatt_cpu_partial_attention.cpp"
    text = kernel.read_text(encoding="utf-8")
    banned = (
        "std::vector",
        "new",
        "malloc",
        "at::empty",
        "torch::stable::empty",
        "omp",
        "parallel_for",
    )
    for term in banned:
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])"
        if re.search(pattern, text):
            raise AssertionError(
                f"{kernel.name} must not use forbidden construct {term!r}"
            )


# ---------------------------------------------------------------------------
# Topology resolution
# ---------------------------------------------------------------------------


def _cpus():
    return [
        LogicalCPUInfo(id=0, physical_core=0, numa_node=0),
        LogicalCPUInfo(id=8, physical_core=0, numa_node=0),
        LogicalCPUInfo(id=1, physical_core=1, numa_node=0),
        LogicalCPUInfo(id=9, physical_core=1, numa_node=0),
        LogicalCPUInfo(id=2, physical_core=0, numa_node=1),
        LogicalCPUInfo(id=10, physical_core=0, numa_node=1),
        LogicalCPUInfo(id=3, physical_core=1, numa_node=1),
        LogicalCPUInfo(id=11, physical_core=1, numa_node=1),
    ]


def test_auto_selects_one_sibling_per_gpu_local_core(monkeypatch):
    monkeypatch.setattr(f"{cpa_module.__name__}.get_allowed_cpu_list", _cpus)
    topology = resolve_cpu_topology(
        torch.device("cuda:0"),
        requested_threads=0,
        gpu_pci_bus_id="0000:41:00.0",
        gpu_numa_node=1,
    )
    assert topology.resolved_cpu_ids == (2, 3)
    assert topology.resolved_threads == 2
    assert topology.gpu_numa_node == 1
    assert topology.fallback_kind == "none"


def test_explicit_count_rejects_remote_or_smt_overflow(monkeypatch):
    monkeypatch.setattr(f"{cpa_module.__name__}.get_allowed_cpu_list", _cpus)
    with pytest.raises(ValueError, match="eligible CPU count 4"):
        resolve_cpu_topology(
            torch.device("cuda:0"),
            requested_threads=9,
            gpu_pci_bus_id="0000:41:00.0",
            gpu_numa_node=1,
        )


def test_explicit_count_allows_smt_siblings(monkeypatch):
    # SMT oversubscription: 2 physical cores admit their 2 siblings.
    monkeypatch.setattr(f"{cpa_module.__name__}.get_allowed_cpu_list", _cpus)
    topology = resolve_cpu_topology(
        torch.device("cuda:0"),
        requested_threads=4,
        gpu_pci_bus_id="0000:41:00.0",
        gpu_numa_node=1,
    )
    assert topology.resolved_threads == 4


def test_missing_gpu_numa_uses_physical_core_fallback(monkeypatch):
    monkeypatch.setattr(f"{cpa_module.__name__}.get_allowed_cpu_list", _cpus)
    topology = resolve_cpu_topology(
        torch.device("cuda:0"),
        requested_threads=0,
        gpu_pci_bus_id="0000:41:00.0",
        gpu_numa_node=None,
    )
    assert topology.resolved_cpu_ids == (0, 1, 2, 3)
    assert topology.fallback_kind == "physical_core"
    assert topology.warnings


def test_explicit_count_selects_lowest_local_siblings(monkeypatch):
    monkeypatch.setattr(f"{cpa_module.__name__}.get_allowed_cpu_list", _cpus)
    topology = resolve_cpu_topology(
        torch.device("cuda:0"),
        requested_threads=2,
        gpu_pci_bus_id="0000:41:00.0",
        gpu_numa_node=1,
    )
    assert topology.resolved_cpu_ids == (2, 3)
    assert topology.resolved_threads == 2
    assert topology.requested_threads == 2


def test_platform_resolution_used_when_not_injected(monkeypatch):
    monkeypatch.setattr(f"{cpa_module.__name__}.get_allowed_cpu_list", _cpus)
    monkeypatch.setattr(
        current_platform,
        "get_all_gpu_pci_bus_ids",
        lambda: {0: "0000:41:00.0"},
    )
    monkeypatch.setattr(current_platform, "get_device_numa_node", lambda device_id=0: 1)
    topology = resolve_cpu_topology(torch.device("cuda:0"), requested_threads=0)
    assert topology.gpu_pci_bus_id == "0000:41:00.0"
    assert topology.gpu_numa_node == 1
    assert topology.resolved_cpu_ids == (2, 3)
    assert topology.fallback_kind == "none"


def test_unusable_physical_core_info_uses_logical_cpu_fallback(monkeypatch):
    monkeypatch.setattr(
        f"{cpa_module.__name__}.get_allowed_cpu_list",
        lambda: [
            LogicalCPUInfo(id=0, physical_core=-1, numa_node=0),
            LogicalCPUInfo(id=1, physical_core=-1, numa_node=1),
        ],
    )
    topology = resolve_cpu_topology(
        torch.device("cuda:0"),
        requested_threads=0,
        gpu_pci_bus_id="0000:41:00.0",
        gpu_numa_node=None,
    )
    assert topology.resolved_cpu_ids == (0, 1)
    assert topology.resolved_threads == 2
    assert topology.fallback_kind == "logical_cpu"
    assert topology.warnings


def test_negative_requested_threads_rejected(monkeypatch):
    monkeypatch.setattr(f"{cpa_module.__name__}.get_allowed_cpu_list", _cpus)
    with pytest.raises(ValueError, match="requested_threads"):
        resolve_cpu_topology(
            torch.device("cuda:0"),
            requested_threads=-1,
            gpu_pci_bus_id="0000:41:00.0",
            gpu_numa_node=1,
        )


def test_cpu_topology_is_frozen():
    topology = CpuTopology(0, 0, (), None, None, False, (), "none")
    with pytest.raises(FrozenInstanceError):
        topology.resolved_threads = 1  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Fixed CPU partial-attention pool
# ---------------------------------------------------------------------------

_PAGE_SIZE = 4096


def _pool(n_workers, monkeypatch, max_rows=5, affinity_calls=None, max_slots=1):
    if affinity_calls is None:
        affinity_calls = []
    monkeypatch.setattr(
        os,
        "sched_setaffinity",
        lambda pid, cpus: affinity_calls.append(
            (threading.current_thread().name, tuple(cpus))
        ),
    )
    topology = CpuTopology(
        requested_threads=n_workers,
        resolved_threads=n_workers,
        resolved_cpu_ids=tuple(range(2, 2 + n_workers)),
        gpu_pci_bus_id="0000:41:00.0",
        gpu_numa_node=0,
        affinity_pinned=False,
        warnings=(),
        fallback_kind="none",
    )
    return CpuPartialAttentionPool(
        topology,
        max_target_rows=max_rows,
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        max_slots=max_slots,
    )


def test_pool_assigns_one_static_shard_per_worker(monkeypatch):
    affinity_calls = []
    monkeypatch.setattr(
        os,
        "sched_setaffinity",
        lambda pid, cpus: affinity_calls.append((pid, tuple(cpus))),
    )
    topology = CpuTopology(
        requested_threads=4,
        resolved_threads=4,
        resolved_cpu_ids=(2, 3, 4, 5),
        gpu_pci_bus_id="0000:41:00.0",
        gpu_numa_node=0,
        affinity_pinned=False,
        warnings=(),
        fallback_kind="none",
    )
    pool = CpuPartialAttentionPool(
        topology,
        max_target_rows=5,
        q_heads=16,
        kv_heads=8,
        head_dim=128,
    )
    try:
        ranges = pool.partition_work(80)
        assert ranges == (range(0, 20), range(20, 40), range(40, 60), range(60, 80))
        assert {call[1] for call in affinity_calls} == {(2,), (3,), (4,), (5,)}
    finally:
        pool.close()
        pool.close()
    assert not any(t.name.startswith("swapatt-cpu-l3-") for t in threading.enumerate())


def test_pool_allocate_pinned_runs_on_worker_zero_after_affinity(monkeypatch):
    affinity_events = []
    alloc_events = []
    pool = _pool(4, monkeypatch, affinity_calls=affinity_events)
    try:
        real_empty = torch.empty

        def recording_empty(*args, **kwargs):
            alloc_events.append(threading.current_thread().name)
            return real_empty(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", recording_empty)
        tensor = pool.allocate_pinned((16, 1024), torch.float32)
        assert tensor.shape == (16, 1024)
        assert tensor.dtype == torch.float32
        assert tensor.is_pinned()
        assert alloc_events == ["swapatt-cpu-l3-0"]
        assert ("swapatt-cpu-l3-0", (2,)) in affinity_events
        worker_zero_affinity = next(
            i
            for i, (name, _cpus) in enumerate(affinity_events)
            if name == "swapatt-cpu-l3-0"
        )
        assert worker_zero_affinity < len(affinity_events)
    finally:
        pool.close()


def test_pool_first_touch_zeroes_on_worker_threads_page_aligned(monkeypatch):
    pool = _pool(4, monkeypatch)
    try:
        tensor = pool.allocate_pinned((16, 1024), torch.float32)
        zero_calls = []
        real_zero = torch.Tensor.zero_

        def recording_zero(self, *args, **kwargs):
            zero_calls.append(threading.current_thread().name)
            return real_zero(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "zero_", recording_zero)
        pool.first_touch([tensor])
        assert zero_calls
        assert all(name.startswith("swapatt-cpu-l3-") for name in zero_calls)
        assert torch.count_nonzero(tensor) == 0
        total = tensor.untyped_storage().nbytes()
        ranges = [
            (pool._jobs[i].touch_start, pool._jobs[i].touch_stop) for i in range(4)
        ]
        assert ranges[0][0] == 0
        assert all(start % _PAGE_SIZE == 0 for start, _ in ranges)
        for i in range(1, 4):
            assert ranges[i][0] == ranges[i - 1][1]
        assert ranges[-1][1] == total
    finally:
        pool.close()


def test_pool_compute_matches_independent_oracle(monkeypatch):
    pool = _pool(4, monkeypatch)
    try:
        lease = pool.lease(5)
        generator = torch.Generator().manual_seed(503)
        query = torch.randn(5, 16, 128, generator=generator).half()
        keys = torch.randn(32, 8, 128, generator=generator).half()
        values = torch.randn(32, 8, 128, generator=generator).half()
        lease.query.copy_(query)
        pool.compute_into(lease, keys, values, 32, 2, 128**-0.5)
        expected_output, expected_lse = _head_oracle(query, keys, values, 2, 128**-0.5)
        torch.testing.assert_close(
            lease.state.output, expected_output, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(lease.state.lse, expected_lse, atol=1e-5, rtol=1e-5)
        assert lease.state.is_empty is False
        assert lease.state.status.item() == 0
        assert isinstance(lease, CpuPartialAttentionLease)
        for i, shard in enumerate(pool.partition_work(80)):
            assert pool._jobs[i].work_range == shard
    finally:
        pool.release(lease)
        pool.close()


def test_pool_lease_is_exclusive_until_released(monkeypatch):
    pool = _pool(4, monkeypatch)
    try:
        lease = pool.lease(1)
        with pytest.raises(RuntimeError, match="already leased"):
            pool.lease(1)
        # A different row count is a different lease: the batched target path
        # holds one lease per request of a layer at the same time.
        other = pool.lease(5)
        assert pool.held_count == 2
        pool.release(lease)
        again = pool.lease(1)
        assert again is lease
        pool.release(again)
        pool.release(other)
        assert pool.held_count == 0
    finally:
        pool.close()


def test_pool_leases_are_isolated_per_slot(monkeypatch):
    """Requests sharing a row count must never share buffers."""
    pool = _pool(4, monkeypatch, max_slots=3)
    try:
        first = pool.lease(1, slot=0)
        second = pool.lease(1, slot=1)
        third = pool.lease(1, slot=2)
        assert first is not second is not third
        assert len({id(lease) for lease in (first, second, third)}) == 3
        assert first.query.data_ptr() != second.query.data_ptr()
        assert first.state.output.data_ptr() != second.state.output.data_ptr()
        assert first.state.lse.data_ptr() != second.state.lse.data_ptr()
        # Distinct slots coexist even with an identical row count.
        assert pool.held_count == 3
        for lease in (first, second, third):
            pool.release(lease)
        with pytest.raises(ValueError, match="slot must be in"):
            pool.lease(1, slot=3)
    finally:
        pool.close()


def test_pool_rejects_release_of_unheld_lease(monkeypatch):
    pool = _pool(2, monkeypatch)
    try:
        lease = pool.lease(1)
        pool.release(lease)
        with pytest.raises(RuntimeError, match="not currently held"):
            pool.release(lease)
    finally:
        pool.close()


def test_batch_submit_matches_per_request_submit_bit_for_bit(monkeypatch):
    """One batched generation must equal N single-request generations exactly.

    This is the contract the batched target-layer path relies on: batching may
    only change how many generations a layer publishes, never the arithmetic.
    Every request below uses a distinct slot, fill, and retention permutation
    whose entries address rows across the whole cold slab, so a double-indexed
    ``cold_k[..., :fill]`` slice (the bug this test exists to catch) cannot pass.
    """
    hd = 128
    pool = _pool(4, monkeypatch, max_rows=5, max_slots=4)
    specs = [
        # (slot, fill, retention permutation over the cold slab)
        (0, 5, [4, 0, 3, 1, 2]),
        (1, 3, [2, 0, 1]),
        (2, 5, [0, 1, 2, 3, 4]),
        (3, 2, [1, 0]),
    ]
    g = torch.Generator().manual_seed(1234)
    cases = []
    for slot, fill, order in specs:
        cases.append(
            (
                slot,
                torch.randn(1, 16, hd, generator=g).half(),
                torch.randn(5, 8, hd, generator=g).half(),
                torch.randn(5, 8, hd, generator=g).half(),
                fill,
                torch.tensor(order[:fill], dtype=torch.int64),
            )
        )
    try:
        # Reference: one generation per request, identical inputs.
        reference = {}
        for slot, query, keys, values, fill, indices in cases:
            lease = pool.lease(1, slot=slot)
            lease.query.copy_(query)
            pool.compute_into(lease, keys, values, fill, 2, hd**-0.5, indices)
            reference[slot] = (lease.state.output.clone(), lease.state.lse.clone())
            pool.release(lease)

        # One generation covering every request.
        leases = {}
        for slot, query, keys, values, fill, indices in cases:
            lease = pool.lease(1, slot=slot)
            lease.query.copy_(query)
            leases[slot] = lease
        pool.compute_submit_batch(
            [
                CpuPartialWork(leases[slot], keys, values, fill, indices)
                for slot, _q, keys, values, fill, indices in cases
            ],
            2,
            hd**-0.5,
        )
        pool.compute_join_batch()
        for slot in leases:
            expected_output, expected_lse = reference[slot]
            assert torch.equal(leases[slot].state.output, expected_output)
            assert torch.equal(leases[slot].state.lse, expected_lse)
            pool.release(leases[slot])
    finally:
        pool.close()


def test_batch_submit_rejects_double_indexed_slab(monkeypatch):
    """``row_indices`` must address the whole slab, never a pre-sliced prefix.

    This is the exact misuse that produced a worker-thread ``IndexError`` when
    the batched target path sliced ``cold_k[..., l2_budget:l2_budget+l3_fill]``
    while still applying ``l3_scan`` (whose ids run past that window).
    """
    hd = 128
    pool = _pool(2, monkeypatch, max_rows=5)
    g = torch.Generator().manual_seed(7)
    try:
        lease = pool.lease(1)
        lease.query.copy_(torch.randn(1, 16, hd, generator=g).half())
        slab = torch.randn(5, 8, hd, generator=g).half()
        # Permutation ids deliberately reach past the sliced window.
        indices = torch.tensor([3, 4], dtype=torch.int64)
        with pytest.raises(ValueError, match="pass the unsliced slab"):
            pool.compute_submit_batch(
                [CpuPartialWork(lease, slab[:2], slab[:2], 2, indices)],
                2,
                hd**-0.5,
            )
        # The same permutation against the full slab is accepted.
        pool.compute_submit_batch(
            [CpuPartialWork(lease, slab, slab, 2, indices)], 2, hd**-0.5
        )
        pool.compute_join_batch()
        pool.release(lease)
    finally:
        pool.close()


def test_pool_poisons_generation_on_worker_failure(monkeypatch):
    pool = _pool(4, monkeypatch)
    try:
        lease = pool.lease(1)
        lease.query.copy_(torch.zeros(1, 16, 128, dtype=torch.float16))
        keys = torch.zeros(4, 8, 128, dtype=torch.float16)
        keys[3, 0, 5] = torch.inf
        values = torch.zeros_like(keys)
        with pytest.raises(RuntimeError, match="non-finite"):
            pool.compute_into(lease, keys, values, 4, 2, 128**-0.5)
        with pytest.raises(RuntimeError, match="non-finite"):
            pool.compute_into(lease, keys, values, 4, 2, 128**-0.5)
        assert lease.state.is_empty is True
    finally:
        pool.close()
        pool.close()
    assert not any(t.name.startswith("swapatt-cpu-l3-") for t in threading.enumerate())


def test_pool_closed_raises_on_lease_alloc_touch_and_compute(monkeypatch):
    pool = _pool(2, monkeypatch)
    lease = pool.lease(1)
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool.lease(1)
    with pytest.raises(RuntimeError, match="closed"):
        pool.allocate_pinned((8,), torch.float32)
    with pytest.raises(RuntimeError, match="closed"):
        pool.first_touch([torch.zeros(8, dtype=torch.float32)])
    with pytest.raises(RuntimeError, match="closed"):
        pool.compute_into(
            lease,
            torch.zeros(4, 8, 128, dtype=torch.float16),
            torch.zeros(4, 8, 128, dtype=torch.float16),
            4,
            2,
            128**-0.5,
        )
    pool.close()


def test_cpu_indexed_rows_match_dense_bits(monkeypatch):
    import torch

    from vllm.v1.attention.backends.swap_attn.partial_attention import (
        reference_fp32_partial_attention,
    )

    pool = _pool(1, monkeypatch, max_rows=4)
    g = torch.Generator().manual_seed(21)
    query = torch.randn(2, 16, 128, generator=g).half()
    keys = torch.randn(9, 8, 128, generator=g).half()
    values = torch.randn_like(keys)
    indices = torch.tensor([7, 2, 5], dtype=torch.int64)
    dense = keys[indices]
    dense_v = values[indices]
    expected = reference_fp32_partial_attention(
        query, dense, dense_v, 2, 128**-0.5, causal=False
    )
    lease = pool.lease(2)
    lease.query.copy_(query)
    try:
        pool.compute_into(lease, keys, values, 3, 2, 128**-0.5, row_indices=indices)
    finally:
        pool.release(lease)
    torch.testing.assert_close(
        lease.state.output, expected.output, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(lease.state.lse, expected.lse, atol=1e-5, rtol=1e-5)
    pool.close()


# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""retention_score channel tests for the fixed CPU pool (Subproject D)."""

Q_HEADS, KV_HEADS, HEAD_DIM = 16, 8, 128


def _topology(n: int) -> CpuTopology:
    return CpuTopology(
        requested_threads=n,
        resolved_threads=n,
        resolved_cpu_ids=tuple(range(n)),
        gpu_pci_bus_id=None,
        gpu_numa_node=None,
        affinity_pinned=True,
        warnings=(),
        fallback_kind="none",
    )


def _score_pool(n: int = 2, max_score_rows: int = 64, capacity: int = 8):
    return CpuPartialAttentionPool(
        _topology(n),
        max_target_rows=5,
        q_heads=Q_HEADS,
        kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        max_score_rows=max_score_rows,
        score_capacity=capacity,
    )


def _publish(pool, *, rows: int = 16, head_dim: int = HEAD_DIM):
    query = torch.randn(Q_HEADS, HEAD_DIM, dtype=torch.float16)
    keys = torch.randn(rows, KV_HEADS, head_dim, dtype=torch.float16)
    return pool.publish_score(
        query=query,
        keys=keys,
        kv_fill=rows,
        num_kv_groups=Q_HEADS // KV_HEADS,
        scale=HEAD_DIM**-0.5,
        score_out=torch.empty(rows, dtype=torch.float32),
    )


def test_score_channel_publishes_and_completes():
    pool = _score_pool()
    gen = _publish(pool, rows=16)
    assert gen == 1
    assert pool.pending_score_count == 1
    pool.wait_score_all()
    assert pool.pending_score_count == 0
    pool.close()


def test_score_partition_writes_disjoint_slices():
    pool = _score_pool(n=4)
    query = torch.randn(Q_HEADS, HEAD_DIM, dtype=torch.float16)
    keys = torch.randn(64, KV_HEADS, HEAD_DIM, dtype=torch.float16)
    scores = torch.empty(64, dtype=torch.float32)
    pool.publish_score(
        query=query,
        keys=keys,
        kv_fill=64,
        num_kv_groups=Q_HEADS // KV_HEADS,
        scale=HEAD_DIM**-0.5,
        score_out=scores,
    )
    pool.wait_score_all()
    reference = torch.empty_like(scores)
    cpu_retention_scores_into(
        reference,
        query,
        keys,
        IndexedKeySpan(0, 64),
        HEAD_DIM**-0.5,
        Q_HEADS // KV_HEADS,
    )
    assert torch.equal(scores, reference)
    pool.close()


def test_score_queue_capacity_bounded():
    pool = _score_pool(capacity=1)
    original = pool._execute_score
    entered = threading.Event()
    release = threading.Event()

    def blocked(desc, index):
        entered.set()
        release.wait(1.0)
        return original(desc, index)

    pool._execute_score = blocked
    _publish(pool, rows=4)
    assert entered.wait(1.0)
    with pytest.raises(RuntimeError, match="score queue"):
        _publish(pool, rows=4)
    release.set()
    pool.wait_score_all()
    pool.close()


def test_score_worker_error_poisons_pool():
    pool = _score_pool()
    _publish(pool, rows=4, head_dim=64)  # invalid head dim -> worker error
    with pytest.raises((RuntimeError, ValueError)):
        pool.wait_score_all()
    with pytest.raises((RuntimeError, ValueError)):
        _publish(pool, rows=4)
    pool.close()


def test_score_timeout_permanently_poisons_pool(monkeypatch):
    pool = _score_pool()
    original = pool._execute_score
    entered = threading.Event()
    release = threading.Event()

    def blocked(desc, index):
        entered.set()
        release.wait(1.0)
        return original(desc, index)

    monkeypatch.setattr(pool, "_execute_score", blocked)
    _publish(pool, rows=4)
    assert entered.wait(1.0)
    with pytest.raises(RuntimeError, match="timed out"):
        pool.wait_score_all(timeout=0.001)
    with pytest.raises(RuntimeError, match="timed out"):
        _publish(pool, rows=4)
    assert pool._poisoned
    release.set()
    pool.close()


def test_partial_and_score_kinds_share_workers():
    pool = _score_pool(n=2)
    lease = pool.lease(1)
    pool.compute_into(
        lease,
        torch.randn(4, KV_HEADS, HEAD_DIM, dtype=torch.float16),
        torch.randn(4, KV_HEADS, HEAD_DIM, dtype=torch.float16),
        4,
        Q_HEADS // KV_HEADS,
        HEAD_DIM**-0.5,
    )
    pool.release(lease)
    _publish(pool, rows=8)
    pool.wait_score_all()
    pool.close()


def test_publish_after_close_raises():
    pool = _score_pool()
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        _publish(pool, rows=4)


def test_timing_stats_snapshot_drains_atomically():
    import threading

    from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
        CpuPartialAttentionPool,
    )

    pool = CpuPartialAttentionPool.__new__(CpuPartialAttentionPool)
    pool._cond = threading.Condition()
    pool._timing_totals = {
        "promotion_score_us": 11,
        "promotion_score_calls": 2,
    }
    first = pool.snapshot_and_drain_timing_stats()
    second = pool.snapshot_and_drain_timing_stats()
    assert first == {
        "promotion_score_us": 11,
        "promotion_score_calls": 2,
    }
    assert second == {
        "promotion_score_us": 0,
        "promotion_score_calls": 0,
    }
