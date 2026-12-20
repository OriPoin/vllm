# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic CPU FP32 partial attention for SwapAttention.

The native producer is allocation-free: it reads FP16 Q/K/V directly from
``uint16_t`` pointers, keeps per-work-unit state on the stack, and writes into
caller-preallocated FP32 output/LSE storage. Each ``(target_row, query_head)``
work unit is owned by exactly one caller-provided worker and traverses its
complete mapped KV head in increasing row order, so disjoint work ranges over
the same buffers produce bit-identical partial states.

This module also owns the fixed CPU worker pool: ``resolve_cpu_topology()``
selects one persistent worker per resolved physical core (or per logical CPU
when core information is unusable), and ``CpuPartialAttentionPool`` prebuilds
one mutable job record and one static shard table per supported work count so
decode never allocates query/output/LSE or job objects.
"""

import os
import threading
import time

from vllm.v1.attention.backends.swap_attn._perf_debug import (
    ENABLED as _STAMP_ENABLED,
)

_dbg_now_ns = time.perf_counter_ns
from dataclasses import dataclass, replace
from typing import Literal

import torch

from vllm.platforms import current_platform
from vllm.utils.cpu_resource_utils import get_allowed_cpu_list
from vllm.v1.attention.backends.swap_attn.partial_attention import (
    PartialAttentionState,
)
from vllm.v1.attention.backends.swap_attn.retention import IndexedKeySpan
from vllm.v1.attention.backends.swap_attn.retention_scores import (
    cpu_retention_scores_into,
)

_PAGE_SIZE = 4096
_STARTUP_TIMEOUT_S = 30.0
_GENERATION_TIMEOUT_S = 60.0
_SHUTDOWN_TIMEOUT_S = 60.0
_THREAD_PREFIX = "swapatt-cpu-l3-"

_HEAD_DIM = 128


@dataclass(frozen=True)
class CpuTopology:
    requested_threads: int
    resolved_threads: int
    resolved_cpu_ids: tuple[int, ...]
    gpu_pci_bus_id: str | None
    gpu_numa_node: int | None
    affinity_pinned: bool
    warnings: tuple[str, ...]
    fallback_kind: Literal["none", "physical_core", "logical_cpu"]


def resolve_cpu_topology(
    device: torch.types.Device,
    requested_threads: int,
    *,
    gpu_pci_bus_id: str | None = None,
    gpu_numa_node: int | None = None,
) -> CpuTopology:
    """Resolve the CPU worker set for CPU partial attention.

    ``requested_threads == 0`` auto-selects one sibling per GPU-local physical
    core; a positive count must not exceed the eligible physical-core count
    (SMT siblings and remote NUMA cores are never used). When the GPU NUMA
    node is unknown the resolver falls back to one sibling per physical core
    across all nodes, and when physical-core information is unusable it falls
    back to selecting logical CPUs directly. Fallbacks are always reported as
    warnings instead of silently changing the topology.

    The resolver initially reports ``affinity_pinned=False``; the pool updates
    its topology with the aggregate worker pinning result after startup.
    """
    device = torch.device(device) if not isinstance(device, torch.device) else device
    warnings: list[str] = []
    fallback_kind: Literal["none", "physical_core", "logical_cpu"] = "none"

    if gpu_pci_bus_id is None and gpu_numa_node is None and device.type == "cuda":
        try:
            bus_ids = current_platform.get_all_gpu_pci_bus_ids()
            gpu_pci_bus_id = bus_ids.get(device.index or 0)
        except Exception as exc:
            warnings.append(f"failed to resolve GPU PCI bus ID: {exc}")
        try:
            gpu_numa_node = current_platform.get_device_numa_node(device.index or 0)
        except Exception as exc:
            warnings.append(f"failed to resolve GPU NUMA node: {exc}")

    if requested_threads < 0:
        raise ValueError(f"requested_threads must be >= 0, got {requested_threads}")

    cpus = get_allowed_cpu_list()
    if not cpus:
        raise ValueError("no allowed CPUs available for CPU partial attention")

    if any(cpu.physical_core < 0 for cpu in cpus):
        fallback_kind = "logical_cpu"
        warnings.append(
            "CPU physical-core mapping unavailable; selecting logical CPUs directly"
        )
        node_cpus = [cpu.id for cpu in cpus]
        if gpu_numa_node is not None:
            node_cpus = [cpu.id for cpu in cpus if cpu.numa_node == gpu_numa_node]
            if not node_cpus:
                warnings.append(
                    f"no allowed CPUs on GPU NUMA node {gpu_numa_node}; "
                    "using all NUMA nodes"
                )
                node_cpus = [cpu.id for cpu in cpus]
        else:
            warnings.append(
                "GPU NUMA node unknown; selecting logical CPUs across all NUMA nodes"
            )
        candidates = sorted(node_cpus)
    else:
        core_siblings: dict[tuple[int, int], int] = {}
        for cpu in cpus:
            key = (cpu.numa_node, cpu.physical_core)
            if key not in core_siblings or cpu.id < core_siblings[key]:
                core_siblings[key] = cpu.id
        if gpu_numa_node is not None:
            node_siblings = sorted(
                cpu_id
                for (node, _core), cpu_id in core_siblings.items()
                if node == gpu_numa_node
            )
            if not node_siblings:
                warnings.append(
                    f"no allowed CPUs on GPU NUMA node {gpu_numa_node}; "
                    "falling back across all NUMA nodes"
                )
                fallback_kind = "physical_core"
                node_siblings = sorted(core_siblings.values())
            candidates = node_siblings
        else:
            warnings.append(
                "GPU NUMA node unknown; selecting one CPU per physical core "
                "across all NUMA nodes"
            )
            fallback_kind = "physical_core"
            candidates = sorted(core_siblings.values())

    if requested_threads > 0 and requested_threads > len(candidates):
        # SMT oversubscription: allow up to 2x physical cores (both siblings)
        # for throughput-bound FP32 attention math. Order siblings so that
        # the first len(candidates) entries remain the one-per-core set
        # (identical topology for requests <= physical count).
        try:
            from vllm.utils.cpu_resource_utils import get_allowed_cpu_list as _allow
            _all = _allow()
            _node = {c.id: c for c in _all}
            _sib: dict[tuple[int, int], list[int]] = {}
            for cid in candidates:
                c = _node.get(cid)
                if c is None:
                    continue
                _sib.setdefault((c.numa_node, c.physical_core), []).append(cid)
            for cid in sorted(_node):
                c = _node[cid]
                key = (c.numa_node, c.physical_core)
                if key in _sib and cid not in _sib[key]:
                    _sib[key].append(cid)
            _extra: list[int] = []
            for key in sorted(_sib):
                _extra.extend(sorted(_sib[key])[1:])
            candidates = candidates + [c for c in _extra
                                       if c not in candidates]
        except Exception:
            pass
    if requested_threads > 0 and requested_threads > len(candidates):
        raise ValueError(
            f"requested_threads {requested_threads} exceeds eligible "
            f"CPU count {len(candidates)} on GPU NUMA node "
            f"{gpu_numa_node}"
        )
    if requested_threads > 0:
        candidates = candidates[:requested_threads]

    return CpuTopology(
        requested_threads=requested_threads,
        resolved_threads=len(candidates),
        resolved_cpu_ids=tuple(candidates),
        gpu_pci_bus_id=gpu_pci_bus_id,
        gpu_numa_node=gpu_numa_node,
        affinity_pinned=False,
        warnings=tuple(warnings),
        fallback_kind=fallback_kind,
    )


@dataclass
class CpuPartialAttentionLease:
    rows: int
    query: torch.Tensor
    state: PartialAttentionState


@dataclass
class CpuPartialWork:
    """One request's K/V range inside a batched pool generation.

    ``lease`` supplies the query/output/lse buffers; the remaining fields are
    exactly the arguments of the single-request ``compute_submit``, so the
    per-request arithmetic is unchanged by batching.
    """

    lease: CpuPartialAttentionLease
    keys: torch.Tensor
    values: torch.Tensor
    fill: int
    row_indices: torch.Tensor | None = None


class _WorkerJob:
    """One mutable, reusable job record owned by a single pool worker."""

    __slots__ = (
        "kind",
        "generation",
        "done_generation",
        "error",
        "num_kv_groups",
        "scale",
        "work_range",
        "batch_works",
        "batch_offset",
        "tensors",
        "touch_start",
        "touch_stop",
        "alloc_shape",
        "alloc_dtype",
        "alloc_result",
        "started_ns",
        "finished_ns",
    )

    def __init__(self) -> None:
        self.kind: str = "idle"
        self.started_ns: int = 0
        self.finished_ns: int = 0
        self.generation: int = 0
        self.done_generation: int = 0
        self.error: BaseException | None = None
        self.num_kv_groups: int = 1
        self.scale: float = 1.0
        self.work_range: range = range(0)
        # Batched publication (kind == "partial"): the per-request work list
        # shared by all workers plus the flattened offset of each request. The
        # shard of every worker is ``work_range``, taken from the shared static
        # table keyed by the total flattened work count.
        self.batch_works: list[tuple[CpuPartialWork, int, int]] | None = None
        self.batch_offset: tuple[int, ...] | None = None
        self.tensors: tuple[torch.Tensor, ...] = ()
        self.touch_start: int = 0
        self.touch_stop: int = 0
        self.alloc_shape: tuple[int, ...] = ()
        self.alloc_dtype: torch.dtype | None = None
        self.alloc_result: torch.Tensor | None = None


_SCORE_TIMEOUT_S = 60.0


@dataclass
class _ScoreDescriptor:
    """One mutable, reusable retention-score record in the bounded ring."""

    __slots__ = (
        "generation",
        "query",
        "keys",
        "score_out",
        "kv_fill",
        "num_kv_groups",
        "scale",
        "completed",
        "error",
        "started_ns",
        "ready_event",
    )

    def __init__(self) -> None:
        self.generation: int = 0
        self.query: torch.Tensor | None = None
        self.keys: torch.Tensor | None = None
        self.score_out: torch.Tensor | None = None
        self.kv_fill: int = 0
        self.num_kv_groups: int = 1
        self.scale: float = 1.0
        self.completed: int = 0
        self.error: BaseException | None = None
        self.started_ns: int = 0
        self.ready_event: torch.cuda.Event | None = None


def _zero_storage_bytes(
    tensors: tuple[torch.Tensor, ...], start: int, stop: int
) -> None:
    """Zero ``tensors`` storage bytes in ``[start, stop)`` without allocating."""
    offset = 0
    for tensor in tensors:
        nbytes = tensor.untyped_storage().nbytes()
        low = max(start, offset)
        high = min(stop, offset + nbytes)
        if low < high:
            flat = tensor.view(torch.uint8).reshape(-1)
            flat[low - offset : high - offset].zero_()
        offset += nbytes
        if offset >= stop:
            break


class CpuPartialAttentionPool:
    """Fixed pool of affinity-pinned workers over one preallocated workspace.

    Creates exactly one persistent daemon thread per resolved CPU; each worker
    pins itself, reports startup, then waits on one ``Condition`` generation.
    The pool prebuilds one mutable job record per worker and one static shard
    table per supported work count (``rows * q_heads`` for rows 1 through
    ``max_target_rows``), so ``compute_into()`` only updates references and
    scalars in existing records. A failed generation is permanently poisoned:
    the first worker exception is stored and re-raised by every later pool
    call. The single workspace is guarded by a reentrant lock shared with the
    worker condition, and ``close()`` performs bounded joins of every worker.
    """

    def __init__(
        self,
        topology: CpuTopology,
        max_target_rows: int,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        max_score_rows: int = 0,
        score_capacity: int = 0,
        max_slots: int = 1,
    ) -> None:
        if max_target_rows < 1:
            raise ValueError(f"max_target_rows must be >= 1, got {max_target_rows}")
        if max_slots < 1:
            raise ValueError(f"max_slots must be >= 1, got {max_slots}")
        n_workers = len(topology.resolved_cpu_ids)
        if n_workers < 1:
            raise ValueError("resolved CPU list must not be empty")
        if topology.resolved_threads != n_workers:
            raise ValueError("resolved_threads must match resolved_cpu_ids length")
        if q_heads < 1 or kv_heads < 1 or head_dim < 1:
            raise ValueError("q_heads, kv_heads, and head_dim must be >= 1")

        self._topology = topology
        self._max_rows = max_target_rows
        self._max_slots = max_slots
        self._q_heads = q_heads
        self._kv_heads = kv_heads
        self._head_dim = head_dim
        self._n_workers = n_workers

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._generation = 0
        self._completed = 0
        self._target = 0
        self._started = 0
        self._startup_results = [False] * n_workers
        self._stored_error: BaseException | None = None
        self._poisoned = False
        # Leases are held by identity, not by a single slot: the batched target
        # path holds one lease per request of a layer simultaneously (one decode
        # row each), so the pool must allow several holders at once.
        self._held_leases: set[int] = set()

        self._jobs = [_WorkerJob() for _ in range(n_workers)]
        # Static shard tables keyed by the number of (row, head) work units in
        # one generation. The single-request path uses ``rows * q_heads``; the
        # batched path uses the SUM over its requests, which can exceed the
        # prebuilt range, so the table grows on demand.
        self._partitions = {
            rows * q_heads: self._static_partition(rows * q_heads, n_workers)
            for rows in range(1, max_target_rows + 1)
        }

        if max_score_rows < 0:
            raise ValueError("max_score_rows must be >= 0")
        if score_capacity < 0:
            raise ValueError("score_capacity must be >= 0")
        self._max_score_rows = max_score_rows
        self._score_capacity = score_capacity
        self._score_partitions = {
            count: self._static_partition(count, n_workers)
            for count in range(1, max_score_rows + 1)
        }
        self._score_ring = [_ScoreDescriptor() for _ in range(score_capacity)]
        self._score_gen = 0
        self._score_done = 0
        self._score_worker_done = [0] * n_workers
        self._timing_totals = {
            "promotion_score_us": 0,
            "promotion_score_calls": 0,
        }

        self._threads = [
            threading.Thread(
                target=self._worker_loop,
                args=(index, cpu_id),
                name=f"{_THREAD_PREFIX}{index}",
                daemon=True,
            )
            for index, cpu_id in enumerate(topology.resolved_cpu_ids)
        ]
        for thread in self._threads:
            thread.start()
        self._wait_startup()
        self._topology = replace(
            self._topology, affinity_pinned=all(self._startup_results)
        )

        query_buf = self.allocate_pinned(
            (max_slots, max_target_rows, q_heads, head_dim), torch.float16
        )
        output_buf = self.allocate_pinned(
            (max_slots, max_target_rows, q_heads, head_dim), torch.float32
        )
        status_buf = self.allocate_pinned((max_slots,), torch.int32)
        # Flat 1-D head-major LSE: per-row views must be contiguous. One
        # contiguous slab per resource, sliced per slot, so a slot's buffers
        # keep the exact views the single-lease layout had.
        lse_buf = self.allocate_pinned(
            (max_slots, q_heads * max_target_rows), torch.float32
        )
        self.first_touch([query_buf, output_buf, status_buf, lse_buf])
        # One lease per (slot, row count): the batched target path holds one
        # lease per request of a layer simultaneously, and the runtime keys its
        # requests by slot, so buffers must never be shared across slots.
        self._leases = {
            (slot, rows): CpuPartialAttentionLease(
                rows=rows,
                query=query_buf[slot, :rows],
                state=PartialAttentionState(
                    output=output_buf[slot, :rows],
                    lse=lse_buf[slot, : q_heads * rows].view(q_heads, rows),
                    status=status_buf[slot : slot + 1],
                    is_empty=True,
                ),
            )
            for slot in range(max_slots)
            for rows in range(1, max_target_rows + 1)
        }

    @property
    def topology(self) -> CpuTopology:
        return self._topology

    @staticmethod
    def _static_partition(work_count: int, n_workers: int) -> tuple[range, ...]:
        base, remainder = divmod(work_count, n_workers)
        ranges: list[range] = []
        start = 0
        for index in range(n_workers):
            size = base + (1 if index < remainder else 0)
            ranges.append(range(start, start + size))
            start += size
        return tuple(ranges)

    def partition_work(self, work_count: int) -> tuple[range, ...]:
        """Return the prebuilt static shard table for ``work_count``."""
        partition = self._partitions.get(work_count)
        if partition is None:
            partition = self._static_partition(work_count, self._n_workers)
        return partition

    # ------------------------------------------------------------------
    # Workspace lease
    # ------------------------------------------------------------------

    def lease(self, rows: int, slot: int = 0) -> CpuPartialAttentionLease:
        """Return the prebuilt lease for ``(slot, rows)``, or raise.

        Several leases may be held at once (the batched target path holds one
        per request of a layer); each distinct lease may be held only once, and
        two requests with the same row count but different slots never share
        buffers.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("CPU partial-attention pool is closed")
            self._raise_if_poisoned()
            if rows < 1 or rows > self._max_rows:
                raise ValueError(f"rows must be in [1, {self._max_rows}], got {rows}")
            if slot < 0 or slot >= self._max_slots:
                raise ValueError(
                    f"slot must be in [0, {self._max_slots - 1}], got {slot}"
                )
            lease = self._leases[(slot, rows)]
            if id(lease) in self._held_leases:
                raise RuntimeError(f"workspace already leased: rows={lease.rows}")
            self._held_leases.add(id(lease))
            return lease

    def release(self, lease: CpuPartialAttentionLease) -> None:
        """Release a held lease so it can be reacquired."""
        with self._lock:
            if id(lease) not in self._held_leases:
                raise RuntimeError("lease is not currently held")
            self._held_leases.discard(id(lease))

    @property
    def held_count(self) -> int:
        """Number of leases currently held (0 = the workspace is free)."""
        with self._lock:
            return len(self._held_leases)

    # ------------------------------------------------------------------
    # Generation publication
    # ------------------------------------------------------------------

    def compute_into(
        self,
        lease: CpuPartialAttentionLease,
        keys: torch.Tensor,
        values: torch.Tensor,
        fill: int,
        num_kv_groups: int,
        scale: float,
        row_indices: torch.Tensor | None = None,
    ) -> None:
        """Compute the partial attention for ``lease`` over K/V rows.

        Publishes one static shard per worker, waits for every shard, and
        marks the lease state non-empty only after every shard succeeds. The
        status is zeroed before publication; a failed generation is
        permanently poisoned and the first worker exception is re-raised.
        When ``row_indices`` is set, worker logical row ``i`` reads physical
        row ``row_indices[i]`` instead of the contiguous prefix, so retained
        cold K/V is never physically reordered.

        Equivalent to ``compute_submit`` followed by ``compute_join``; a
        caller with independent work to overlap may split the pair.
        """
        self.compute_submit(
            lease, keys, values, fill, num_kv_groups, scale, row_indices
        )
        self.compute_join(lease)

    def compute_submit(
        self,
        lease: CpuPartialAttentionLease,
        keys: torch.Tensor,
        values: torch.Tensor,
        fill: int,
        num_kv_groups: int,
        scale: float,
        row_indices: torch.Tensor | None = None,
    ) -> None:
        """Publish the partial generation without waiting for completion."""
        self.compute_submit_batch(
            [CpuPartialWork(lease, keys, values, fill, row_indices)],
            num_kv_groups,
            scale,
        )

    def compute_submit_batch(
        self,
        works: list[CpuPartialWork],
        num_kv_groups: int,
        scale: float,
    ) -> None:
        """Publish one generation covering every request in ``works``.

        One request per element: each keeps its own query/output/LSE buffers,
        fill, and retention permutation, so the per-request arithmetic and its
        accumulation order are exactly those of the single-request path. Only
        the number of generations per layer changes.
        """
        if not works:
            raise ValueError("works must not be empty")
        for work in works:
            row_indices = work.row_indices
            if row_indices is not None:
                if row_indices.dtype != torch.int64 or row_indices.ndim != 1:
                    raise ValueError("row_indices must be rank-1 int64")
                if row_indices.numel() != work.fill:
                    raise ValueError("row_indices numel must equal fill")
                # ``row_indices`` addresses physical rows of the *whole* slab,
                # never a pre-sliced prefix of it. Slicing ``keys``/``values``
                # down to ``fill`` and then applying these indices double-counts
                # the offset and reads out of bounds; reject that combination
                # here so the caller gets a precise error instead of a worker
                # IndexError.
                if row_indices.numel() > 0:
                    highest = int(row_indices.max())
                    if highest >= work.keys.shape[0]:
                        raise ValueError(
                            f"row_indices max {highest} exceeds keys rows "
                            f"{work.keys.shape[0]}: pass the unsliced slab"
                        )
        with self._lock:
            if self._closed:
                raise RuntimeError("CPU partial-attention pool is closed")
            self._raise_if_poisoned()
            for work in works:
                if id(work.lease) not in self._held_leases:
                    raise RuntimeError("lease is not currently held")
            # Flatten every request's (row, head) work into one index space and
            # shard THAT, so a worker owns whole work units across requests.
            offsets: list[int] = []
            total = 0
            entries: list[tuple[CpuPartialWork, int, int]] = []
            for work in works:
                work_count = work.lease.rows * self._q_heads
                offsets.append(total)
                entries.append((work, total, work_count))
                total += work_count
            partition = self._partitions.get(total)
            if partition is None:
                partition = self._static_partition(total, self._n_workers)
                self._partitions[total] = partition
            offset_tuple = tuple(offsets)
            for work in works:
                # The pool owns the whole status vector per lease; zeroing it
                # before publication is what makes a failed generation
                # detectable, exactly as in the single-request path.
                work.lease.state.is_empty = True
                work.lease.state.status.zero_()
            for index, job in enumerate(self._jobs):
                job.num_kv_groups = num_kv_groups
                job.scale = scale
                job.work_range = partition[index]
                job.batch_works = entries
                job.batch_offset = offset_tuple
            self._publish("partial", self._n_workers)

    def compute_join(self, lease: CpuPartialAttentionLease) -> None:
        """Wait for the published partial generation and validate its shards."""
        self.compute_join_batch()
        lease.state.is_empty = False

    def compute_join_batch(self) -> None:
        """Wait for the published batched generation and validate its shards.

        The ``is_empty`` flag of every participating lease is left alone: the
        caller sets it per request once its result has been consumed, exactly
        as the single-request path did at this point.
        """
        with self._lock:
            self._raise_if_poisoned()
            self._wait_completion()
            for job in self._jobs:
                if job.error is not None:
                    self._stored_error = job.error
                    self._poisoned = True
                    raise self._stored_error

    def allocate_pinned(
        self, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Allocate a pinned tensor on affinity-pinned worker zero."""
        with self._lock:
            if self._closed:
                raise RuntimeError("CPU partial-attention pool is closed")
            self._raise_if_poisoned()
            job = self._jobs[0]
            job.alloc_shape = tuple(shape)
            job.alloc_dtype = dtype
            job.alloc_result = None
            self._publish("alloc", 1)
            self._wait_completion()
            if job.error is not None:
                self._stored_error = job.error
                self._poisoned = True
                raise self._stored_error
            result = job.alloc_result
            assert result is not None
            return result

    def first_touch(self, tensors: list[torch.Tensor]) -> None:
        """Publish a first-touch generation across every worker.

        The storage bytes of ``tensors`` are partitioned into page-aligned,
        gap-free, non-overlapping ranges, one per worker, and each worker
        zeroes its range so NUMA pages are first-touched on worker threads.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("CPU partial-attention pool is closed")
            self._raise_if_poisoned()
            total = sum(tensor.untyped_storage().nbytes() for tensor in tensors)
            pages_total = (total + _PAGE_SIZE - 1) // _PAGE_SIZE
            base, remainder = divmod(pages_total, self._n_workers)
            ranges: list[tuple[int, int]] = []
            start = 0
            for index in range(self._n_workers):
                pages = base + (1 if index < remainder else 0)
                stop = min(start + pages * _PAGE_SIZE, total)
                ranges.append((start, stop))
                start += pages * _PAGE_SIZE
            for index, job in enumerate(self._jobs):
                job.tensors = tuple(tensors)
                job.touch_start, job.touch_stop = ranges[index]
            self._publish("first_touch", self._n_workers)
            self._wait_completion()
            for job in self._jobs:
                if job.error is not None:
                    self._stored_error = job.error
                    self._poisoned = True
                    raise self._stored_error

    # ------------------------------------------------------------------
    # Score channel
    # ------------------------------------------------------------------

    @property
    def pending_score_count(self) -> int:
        with self._cond:
            return self._score_gen - self._score_done

    @property
    def poisoned(self) -> bool:
        with self._cond:
            return self._poisoned

    def _raise_if_poisoned(self) -> None:
        if self._poisoned:
            assert self._stored_error is not None
            raise self._stored_error

    def publish_score(
        self,
        *,
        query: torch.Tensor,
        keys: torch.Tensor,
        kv_fill: int,
        num_kv_groups: int,
        scale: float,
        score_out: torch.Tensor,
        ready_event: torch.cuda.Event | None = None,
    ) -> int:
        """Enqueue one retention-score descriptor; returns its generation.

        Nonblocking. The bounded ring is sized by ``score_capacity``; the
        runtime contract publishes at most one draft token's jobs per step
        and drains with ``wait_score_all`` before the next step, so the ring
        never wraps over in-flight descriptors. A poisoned pool rejects new
        work. ``ready_event``, when given, gates the input D2H: each worker
        blocks on it before touching ``query``, so the publishing host
        thread never stalls on the transfer.
        """
        with self._cond:
            if self._closed:
                raise RuntimeError("CPU partial-attention pool is closed")
            self._raise_if_poisoned()
            if kv_fill < 1 or kv_fill > self._max_score_rows:
                raise ValueError(
                    f"kv_fill ({kv_fill}) outside [1, {self._max_score_rows}]"
                )
            if (
                self._score_capacity == 0
                or self._score_gen - self._score_done >= self._score_capacity
            ):
                raise RuntimeError("score queue full")
            self._score_gen += 1
            desc = self._score_ring[(self._score_gen - 1) % self._score_capacity]
            desc.generation = self._score_gen
            desc.query = query
            desc.keys = keys
            desc.score_out = score_out
            desc.kv_fill = kv_fill
            desc.num_kv_groups = num_kv_groups
            desc.scale = scale
            desc.completed = 0
            desc.error = None
            desc.started_ns = 0
            desc.ready_event = ready_event
            self._cond.notify_all()
            return desc.generation

    def wait_score_all(self, timeout: float = _SCORE_TIMEOUT_S) -> None:
        """Block until every published descriptor completes.

        A worker exception or a generation timeout poisons the pool
        permanently: ``_stored_error`` is set and every later pool call
        raises it.
        """
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        deadline = time.monotonic() + timeout
        with self._cond:
            target_generation = self._score_gen
            while self._score_done < target_generation and self._stored_error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._stored_error is None:
                        self._stored_error = RuntimeError(
                            "CPU retention-score generation timed out"
                        )
                    self._poisoned = True
                    raise self._stored_error
                self._cond.wait(remaining)
            if self._stored_error is not None:
                self._poisoned = True
                raise self._stored_error

    def snapshot_and_drain_timing_stats(self) -> dict[str, int]:
        """Atomically drain the accumulated score-channel timing totals."""
        with self._cond:
            result = dict(self._timing_totals)
            self._timing_totals = {
                "promotion_score_us": 0,
                "promotion_score_calls": 0,
            }
            return result

    # ------------------------------------------------------------------
    # Worker machinery
    # ------------------------------------------------------------------

    def _publish(self, kind: str, participants: int) -> None:
        # Dispatch stamps, read by drain_phase_split. They exist to separate
        # pool wake latency from shard work when SWAPATT_TIME_DEBUG=1; the
        # instrumented path costs a handful of int stores per dispatch.
        if _STAMP_ENABLED:
            self._published_ns = _dbg_now_ns()
            for index in range(participants):
                self._jobs[index].started_ns = 0
                self._jobs[index].finished_ns = 0
        self._generation += 1
        self._completed = 0
        self._target = participants
        with self._cond:
            for index in range(participants):
                job = self._jobs[index]
                job.generation = self._generation
                job.kind = kind
                job.error = None
            self._cond.notify_all()

    def drain_phase_split(self) -> tuple[int, int]:
        """(wake latency, work span) ns for the last completed generation.

        Wake latency is publish -> first worker starting; work span is first
        worker starting -> last worker finishing. Measured at conc=16: 104 us
        of wake against 1221 us of work, so the pool handoff is not the cost --
        the shard arithmetic is.
        """
        if not _STAMP_ENABLED:
            return 0, 0
        started = [j.started_ns for j in self._jobs if j.started_ns]
        finished = [j.finished_ns for j in self._jobs if j.finished_ns]
        if not started or not finished:
            return 0, 0
        first = min(started)
        return max(0, first - self._published_ns), max(0, max(finished) - first)

    def _wait_completion(self) -> None:
        deadline = time.monotonic() + _GENERATION_TIMEOUT_S
        with self._cond:
            while self._completed < self._target:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._stored_error is None:
                        self._stored_error = RuntimeError(
                            "CPU partial-attention pool generation timed out"
                        )
                    self._poisoned = True
                    raise self._stored_error
                self._cond.wait(remaining)

    def _wait_startup(self) -> None:
        deadline = time.monotonic() + _STARTUP_TIMEOUT_S
        with self._cond:
            while self._started < self._n_workers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        "CPU partial-attention pool workers failed to "
                        "report affinity startup"
                    )
                self._cond.wait(remaining)

    def _execute_job(self, job: _WorkerJob) -> None:
        if not _STAMP_ENABLED:
            self._execute_job_inner(job)
            return
        try:
            self._execute_job_inner(job)
        finally:
            job.finished_ns = _dbg_now_ns()

    def _execute_job_inner(self, job: _WorkerJob) -> None:
        if job.kind == "partial":
            self._execute_batch_partial(job)
        elif job.kind == "first_touch":
            _zero_storage_bytes(job.tensors, job.touch_start, job.touch_stop)
        elif job.kind == "alloc":
            assert job.alloc_dtype is not None
            job.alloc_result = torch.empty(
                job.alloc_shape, dtype=job.alloc_dtype, pin_memory=True
            )

    def _execute_batch_partial(self, job: _WorkerJob) -> None:
        """Run this worker's shard of the flattened batched work.

        The shard is one global ``[start, stop)`` range over the concatenation
        of every request's ``(row, head)`` units, split at each request's
        offset, so each request is served by its own native kernel call over
        the identical buffers the single-request path used.
        """
        assert job.batch_works is not None
        assert job.batch_offset is not None
        entries = job.batch_works
        offsets = job.batch_offset
        start, stop = job.work_range.start, job.work_range.stop
        if start >= stop:
            return
        # Locate the first request whose span ends after ``start``.
        index = 0
        while index + 1 < len(entries) and offsets[index] + entries[index][2] <= start:
            index += 1
        while index < len(entries) and start < stop:
            work, base, count = entries[index]
            local_start = max(start, base) - base
            local_stop = min(stop, base + count) - base
            if local_start < local_stop:
                self._run_partial_unit(
                    work,
                    job.num_kv_groups,
                    job.scale,
                    range(local_start, local_stop),
                )
            start = base + count
            index += 1

    def _run_partial_unit(
        self,
        work: CpuPartialWork,
        num_kv_groups: int,
        scale: float,
        work_range: range,
    ) -> None:
        """Execute one request's slice of a batched generation."""
        lease = work.lease
        keys = work.keys
        values = work.values
        if work.row_indices is not None:
            keys = keys[work.row_indices]
            values = values[work.row_indices]
        rows = lease.rows
        q_heads = self._q_heads
        start, stop = work_range.start, work_range.stop
        if (
            work.fill < 0
            or work.fill > keys.shape[0]
            or start < 0
            or stop > rows * q_heads
            or num_kv_groups < 1
            or num_kv_groups > q_heads
        ):
            raise RuntimeError(
                "inconsistent CPU partial batch entry: "
                f"rows={rows} q_heads={q_heads} kv_fill={work.fill} "
                f"keys_rows={keys.shape[0]} work=[{start},{stop}) "
                f"num_kv_groups={num_kv_groups}"
            )
        cpu_partial_attention(
            lease.query,
            keys,
            values,
            work.fill,
            num_kv_groups,
            scale,
            lease.state.output,
            lease.state.lse,
            work_range,
        )

    def _execute_score(self, desc: _ScoreDescriptor, index: int) -> None:
        assert desc.query is not None and desc.keys is not None
        assert desc.score_out is not None
        event = desc.ready_event
        if event is not None:
            # Gate the input D2H here instead of on the publishing host
            # thread: the copy is issued on the transfer stream well before
            # the workers pick the job up, so this is normally a no-op check
            # and the host never stalls inside dispatch.
            event.synchronize()
        shards = self._score_partitions[desc.kv_fill]
        start, stop = shards[index].start, shards[index].stop
        if start >= stop:
            return
        cpu_retention_scores_into(
            desc.score_out[start:stop],
            desc.query,
            desc.keys,
            IndexedKeySpan(start, stop - start),
            desc.scale,
            desc.num_kv_groups,
        )

    def _worker_loop(self, index: int, cpu_id: int) -> None:
        affinity_ok = False
        if hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, (cpu_id,))
                affinity_ok = True
            except OSError:
                pass
        job = self._jobs[index]
        with self._cond:
            self._startup_results[index] = affinity_ok
            self._started += 1
            self._cond.notify_all()
        while True:
            desc: _ScoreDescriptor | None = None
            with self._cond:
                while (
                    job.generation == job.done_generation
                    and self._score_worker_done[index] >= self._score_gen
                    and not self._closed
                ):
                    self._cond.wait()
                if self._closed:
                    return
                if job.generation != job.done_generation:
                    generation = job.generation
                    if _STAMP_ENABLED and job.kind == "partial" and job.started_ns == 0:
                        job.started_ns = _dbg_now_ns()
                else:
                    generation = self._score_worker_done[index] + 1
                    desc = self._score_ring[(generation - 1) % self._score_capacity]
                    if desc.generation != generation:
                        if self._stored_error is None:
                            self._stored_error = RuntimeError(
                                "score ring generation mismatch"
                            )
                        self._poisoned = True
                        self._cond.notify_all()
                        return
            error: BaseException | None = None
            try:
                if desc is not None:
                    with self._cond:
                        if desc.started_ns == 0:
                            desc.started_ns = time.perf_counter_ns()
                    self._execute_score(desc, index)
                else:
                    self._execute_job(job)
            except Exception as exc:
                error = exc
            with self._cond:
                if desc is not None:
                    self._score_worker_done[index] = generation
                    desc.completed += 1
                    if error is not None and desc.error is None:
                        desc.error = error
                    if desc.completed == self._n_workers:
                        if generation != self._score_done + 1:
                            raise RuntimeError("score completion reordered")
                        self._score_done = generation
                        if desc.error is not None and self._stored_error is None:
                            self._stored_error = desc.error
                            self._poisoned = True
                        elif desc.started_ns:
                            elapsed_us = (
                                time.perf_counter_ns() - desc.started_ns
                            ) // 1_000
                            self._timing_totals["promotion_score_us"] += elapsed_us
                            self._timing_totals["promotion_score_calls"] += 1
                else:
                    job.done_generation = generation
                    job.error = error
                    self._completed += 1
                self._cond.notify_all()

    def close(self) -> None:
        """Set the closed flag, notify the shared condition, and join workers.

        Joins all workers against one ``_SHUTDOWN_TIMEOUT_S`` deadline and
        raises a ``RuntimeError`` naming any still-live worker. Repeated
        calls retry the bounded joins rather than returning before liveness
        is checked.
        """
        with self._lock:
            self._closed = True
        with self._cond:
            self._cond.notify_all()
        deadline = time.monotonic() + _SHUTDOWN_TIMEOUT_S
        for thread in self._threads:
            remaining = deadline - time.monotonic()
            thread.join(remaining)
            if thread.is_alive():
                raise RuntimeError(
                    f"CPU partial-attention worker {thread.name} still alive "
                    f"after {_SHUTDOWN_TIMEOUT_S:.0f}s shutdown deadline"
                )


def cpu_partial_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    kv_fill: int,
    num_kv_groups: int,
    scale: float,
    output: torch.Tensor,
    lse: torch.Tensor,
    work_range: range,
) -> None:
    """Produce a partial-attention state over CPU K/V rows.

    Args:
        query: [rows, heads, head_dim] FP16 query tensor
        keys: [kv_rows, kv_heads, head_dim] FP16 key tensor
        values: [kv_rows, kv_heads, head_dim] FP16 value tensor
        kv_fill: number of leading K/V rows to attend to
        num_kv_groups: GQA group count (heads / kv_heads)
        scale: attention scale factor
        output: [rows, heads, head_dim] FP32 output buffer
        lse: [heads, rows] FP32 log-sum-exp buffer
        work_range: disjoint ``range(start, stop)`` of (row, head) work IDs
            assigned to this worker; the whole range must be owned by exactly
            one worker

    The native op writes zero output and -infinity LSE for every work ID when
    ``kv_fill == 0``, which is the empty-state sentinel.
    """
    _validate_inputs(
        query, keys, values, kv_fill, num_kv_groups, output, lse, work_range
    )
    torch.ops._C.swapatt_cpu_partial_attention(
        query,
        keys,
        values,
        output,
        lse,
        kv_fill,
        scale,
        num_kv_groups,
        work_range.start,
        work_range.stop,
    )


def _validate_inputs(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    kv_fill: int,
    num_kv_groups: int,
    output: torch.Tensor,
    lse: torch.Tensor,
    work_range: range,
) -> None:
    if query.ndim != 3 or keys.ndim != 3 or values.ndim != 3:
        raise ValueError("query, keys, and values must be rank-3")
    if keys.shape != values.shape:
        raise ValueError("key/value shape mismatch")
    if query.shape[1] != keys.shape[1] * num_kv_groups:
        raise ValueError("invalid GQA head mapping")
    if query.shape[2] != keys.shape[2] or query.shape[2] != _HEAD_DIM:
        raise ValueError("head dimension mismatch")
    if (
        query.dtype != torch.float16
        or keys.dtype != torch.float16
        or values.dtype != torch.float16
    ):
        raise ValueError("partial-attention Q/K/V must be FP16")
    if (
        not query.is_contiguous()
        or not keys.is_contiguous()
        or not values.is_contiguous()
    ):
        raise ValueError("partial-attention Q/K/V must be contiguous")
    if (
        query.device.type != "cpu"
        or keys.device.type != "cpu"
        or values.device.type != "cpu"
    ):
        raise ValueError("partial-attention Q/K/V must be on CPU")
    if output.dtype != torch.float32 or lse.dtype != torch.float32:
        raise ValueError("partial-attention output and LSE must be FP32")
    if not output.is_contiguous() or not lse.is_contiguous():
        raise ValueError("partial-attention output and LSE must be contiguous")
    rows, heads, head_dim = query.shape
    if output.shape != (rows, heads, head_dim):
        raise ValueError("partial-attention output shape mismatch")
    if lse.shape != (heads, rows):
        raise ValueError("partial-attention LSE shape mismatch")
    if kv_fill < 0 or kv_fill > keys.shape[0]:
        raise ValueError(f"kv_fill ({kv_fill}) out of range")
    if num_kv_groups < 1:
        raise ValueError("num_kv_groups must be >= 1")
    if not isinstance(work_range, range) or work_range.step != 1:
        raise ValueError("work_range must be a contiguous range")
    if work_range.start < 0 or work_range.stop > rows * heads:
        raise ValueError("work_range out of bounds")
