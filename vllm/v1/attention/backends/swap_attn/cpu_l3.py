# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure deterministic CPU L3 policy for SwapAttention.

No CUDA, no threads, no request lifecycle.  All computations on CPU tensors.
"""

from __future__ import annotations

import time
import threading
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable, ContextManager, Protocol, Sequence

import torch


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_keys_cpu(
    query: torch.Tensor,
    keys: torch.Tensor,
    num_kv_groups: int,
    scale: float,
    out: torch.Tensor,
    key_head_fp32: torch.Tensor,
    query_head_fp32: torch.Tensor,
    head_scores: torch.Tensor,
) -> torch.Tensor:
    """Score keys using query with FP32 accumulation and preallocated buffers.

    Args:
        query: [Hq, D] single-token query.
        keys: [T, Hkv, D] candidate keys.
        num_kv_groups: GQA group size (Hq / Hkv).
        scale: attention scale factor.
        out: [T] float32 output buffer.
        key_head_fp32: [T, D] float32 scratch for one KV head.
        query_head_fp32: [D] float32 scratch for one query head.
        head_scores: [T] float32 scratch for per-head dot products.

    Returns:
        [T] float32 attention-logit scores, view of ``out``.
    """
    assert query.device.type == "cpu", "score_keys_cpu requires CPU tensors"
    assert keys.device.type == "cpu", "score_keys_cpu requires CPU tensors"
    assert query.ndim == 2, f"query must be [Hq, D], got shape {query.shape}"
    assert keys.ndim == 3, f"keys must be [T, Hkv, D], got shape {keys.shape}"
    Hq, D = query.shape
    T, Hkv, Dk = keys.shape
    assert D == Dk, f"head_dim mismatch: query {D} vs keys {Dk}"
    assert Hq == Hkv * num_kv_groups, (
        f"Hq={Hq} != Hkv={Hkv} * num_kv_groups={num_kv_groups}"
    )
    assert out.shape == (T,), f"out must be [{T}], got {out.shape}"
    assert out.dtype == torch.float32
    assert key_head_fp32.shape == (T, D)
    assert query_head_fp32.shape == (D,)
    assert head_scores.shape == (T,)

    out.zero_()

    for kv_h in range(Hkv):
        key_head_fp32.copy_(keys[:, kv_h].float())
        for q_h in range(kv_h * num_kv_groups, (kv_h + 1) * num_kv_groups):
            query_head_fp32.copy_(query[q_h].float())
            torch.mv(key_head_fp32, query_head_fp32, out=head_scores)
            out.add_(head_scores)

    out.div_(Hq)
    out.mul_(scale)

    if not torch.isfinite(out).all():
        raise RuntimeError("non-finite CPU L3 score")

    return out


# ---------------------------------------------------------------------------
# Stable selection
# ---------------------------------------------------------------------------


def stable_select_cpu(
    scores: torch.Tensor,
    sequences: torch.Tensor,
    sink_mask: torch.Tensor,
    budget: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Select indices deterministically with sink protection and tie-breaking.

    Args:
        scores: [N] float32 scores.
        sequences: [N] int64 sequence identifiers for tie-breaking.
        sink_mask: [N] bool, True for sink positions.
        budget: maximum number of indices to return.
        out: [N] int64 output buffer.

    Returns:
        [K] int64 view of selected indices, K = min(N, budget).

    Raises:
        RuntimeError: if any score is non-finite.
    """
    if not torch.isfinite(scores).all():
        raise RuntimeError("non-finite CPU L3 score")

    n = scores.shape[0]
    if n <= budget:
        for i in range(n):
            out[i] = i
        return out[:n]

    sink_indices = [int(i) for i in range(n) if bool(sink_mask[i])]
    sink_indices.sort(key=lambda i: int(sequences[i]))

    non_sink_indices = [int(i) for i in range(n) if not bool(sink_mask[i])]
    ranked = sorted(
        non_sink_indices,
        key=lambda i: (-float(scores[i]), int(sequences[i])),
    )

    selected = sink_indices[:budget] + ranked[: max(0, budget - len(sink_indices))]
    for position, idx in enumerate(selected):
        out[position] = idx
    return out[: len(selected)]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CpuL3Batch:
    """Input batch for one CPU policy invocation.

    The candidate ring is accessed in logical order starting at
    ``candidate_head`` for ``candidate_fill`` entries, wrapping when the
    physical tail is reached.
    """

    query: torch.Tensor
    """[Hq, D] single-token query."""

    candidate_k: torch.Tensor
    """[pending_capacity, Hkv, D] ring of candidate keys."""

    candidate_v: torch.Tensor
    """[pending_capacity, Hkv, D] ring of candidate values."""

    candidate_seq: torch.Tensor
    """[pending_capacity] int64 ring of candidate sequence ids."""

    candidate_head: int
    """Start index of the logical ring."""

    candidate_fill: int
    """Number of valid entries in the ring."""


@dataclass
class CpuL3State:
    """Mutable canonical state for L2 and L3 tiers of one request-layer."""

    l2_k: torch.Tensor
    """[l2_budget, Hkv, D] L2 keys."""

    l2_v: torch.Tensor
    """[l2_budget, Hkv, D] L2 values."""

    l2_seq: torch.Tensor
    """[l2_budget] int64 L2 sequence ids."""

    l2_sink: torch.Tensor
    """[l2_budget] bool L2 sink flags."""

    l3_k: torch.Tensor
    """[l3_budget, Hkv, D] L3 keys (pinned)."""

    l3_v: torch.Tensor
    """[l3_budget, Hkv, D] L3 values (pinned)."""

    l3_seq: torch.Tensor
    """[l3_budget] int64 L3 sequence ids."""

    l2_fill: int = 0
    """Current number of valid L2 entries."""

    l3_fill: int = 0
    """Current number of valid L3 entries."""


@dataclass
class CpuL3Scratch:
    """Preallocated zero-allocation workspace for one policy invocation.

    Allocated once at runtime initialisation and reused; no dynamic tensor
    allocation during policy execution.
    """

    pool_k: torch.Tensor
    pool_v: torch.Tensor
    pool_seq: torch.Tensor
    pool_sink: torch.Tensor

    next_l2_k: torch.Tensor
    next_l2_v: torch.Tensor
    next_l2_seq: torch.Tensor
    next_l2_sink: torch.Tensor

    next_l3_k: torch.Tensor
    next_l3_v: torch.Tensor
    next_l3_seq: torch.Tensor

    scores: torch.Tensor
    indices: torch.Tensor
    selected_mask: torch.Tensor
    key_head_fp32: torch.Tensor
    query_head_fp32: torch.Tensor
    head_scores: torch.Tensor


@dataclass(frozen=True)
class CpuL3PolicyResult:
    """Result of one policy invocation."""

    committed: bool
    """True when the canonical state has been updated."""

    triggered: bool
    """True when an L3→L2 promotion occurred (swap was triggered)."""

    consumed_through_sequence: int
    """Maximum candidate sequence id consumed, or -1 for empty batch."""


# ---------------------------------------------------------------------------
# Scratch allocation
# ---------------------------------------------------------------------------


def allocate_cpu_l3_scratch(
    l2_budget: int,
    l3_budget: int,
    pending_capacity: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    pin_memory: bool,
) -> CpuL3Scratch:
    """Allocate reusable scratch for the CPU L3 policy.

    Args:
        l2_budget: maximum L2 slots.
        l3_budget: maximum L3 slots.
        pending_capacity: maximum candidate ring size.
        kv_heads: number of KV heads.
        head_dim: per-head dimension.
        dtype: storage dtype for K/V tensors in the scratch pool.
        pin_memory: whether to pin the allocations.

    Returns:
        Fully allocated ``CpuL3Scratch``.
    """
    pool_capacity = l2_budget + l3_budget + pending_capacity

    def _make(shape, *, dt=torch.float32, **kw):
        return torch.empty(*shape, dtype=dt, pin_memory=pin_memory, **kw)

    pool_shape = (pool_capacity, kv_heads, head_dim)
    pool_meta_shape = (pool_capacity,)
    budget_l2_shape = (l2_budget, kv_heads, head_dim)
    budget_l3_shape = (l3_budget, kv_heads, head_dim)

    return CpuL3Scratch(
        pool_k=_make(pool_shape, dt=dtype),
        pool_v=_make(pool_shape, dt=dtype),
        pool_seq=_make(pool_meta_shape, dt=torch.int64),
        pool_sink=_make(pool_meta_shape, dt=torch.bool),
        next_l2_k=_make(budget_l2_shape, dt=dtype),
        next_l2_v=_make(budget_l2_shape, dt=dtype),
        next_l2_seq=_make((l2_budget,), dt=torch.int64),
        next_l2_sink=_make((l2_budget,), dt=torch.bool),
        next_l3_k=_make(budget_l3_shape, dt=dtype),
        next_l3_v=_make(budget_l3_shape, dt=dtype),
        next_l3_seq=_make((l3_budget,), dt=torch.int64),
        scores=_make(pool_meta_shape, dt=torch.float32),
        indices=_make(pool_meta_shape, dt=torch.int64),
        selected_mask=_make(pool_meta_shape, dt=torch.bool),
        key_head_fp32=_make((pool_capacity, head_dim), dt=torch.float32),
        query_head_fp32=_make((head_dim,), dt=torch.float32),
        head_scores=_make(pool_meta_shape, dt=torch.float32),
    )


# ---------------------------------------------------------------------------
# Policy engine
# ---------------------------------------------------------------------------


def _read_candidate_ring(
    scratch: CpuL3Scratch,
    offset: int,
    batch: CpuL3Batch,
) -> tuple[int, int]:
    """Copy candidate ring into pool at *offset*. Returns (new_offset, max_seq)."""
    fill = batch.candidate_fill
    if fill == 0:
        return offset, -1
    cap = batch.candidate_k.shape[0]
    consumed_through = -1
    idx = int(batch.candidate_head)
    for i in range(fill):
        if idx >= cap:
            idx = 0
        scratch.pool_k[offset + i] = batch.candidate_k[idx]
        scratch.pool_v[offset + i] = batch.candidate_v[idx]
        scratch.pool_seq[offset + i] = batch.candidate_seq[idx]
        scratch.pool_sink[offset + i] = False
        seq = int(batch.candidate_seq[idx])
        if seq > consumed_through:
            consumed_through = seq
        idx += 1
    return offset + fill, consumed_through


def _select_into_next_l2(
    scratch: CpuL3Scratch,
    query: torch.Tensor,
    num_kv_groups: int,
    scale: float,
    pool_fill: int,
    l2_budget: int,
) -> int:
    """Score pool[:pool_fill], select L2, write into next_l2. Returns n_l2."""
    if pool_fill == 0:
        return 0

    l2_score = score_keys_cpu(
        query,
        scratch.pool_k[:pool_fill],
        num_kv_groups,
        scale,
        scratch.scores[:pool_fill],
        scratch.key_head_fp32[:pool_fill],
        scratch.query_head_fp32,
        scratch.head_scores[:pool_fill],
    )
    n_keep = min(l2_budget, pool_fill)
    indices = stable_select_cpu(
        l2_score,
        scratch.pool_seq[:pool_fill],
        scratch.pool_sink[:pool_fill],
        n_keep,
        scratch.indices[:pool_fill],
    )
    n_keep = indices.shape[0]
    for i in range(n_keep):
        pi = int(indices[i])
        scratch.next_l2_k[i] = scratch.pool_k[pi]
        scratch.next_l2_v[i] = scratch.pool_v[pi]
        scratch.next_l2_seq[i] = scratch.pool_seq[pi]
        scratch.next_l2_sink[i] = scratch.pool_sink[pi]
    return n_keep


def _select_into_next_l3(
    scratch: CpuL3Scratch,
    query: torch.Tensor,
    num_kv_groups: int,
    scale: float,
    pool_fill: int,
    l3_budget: int,
) -> int:
    """Score pool[:pool_fill], select L3, write into next_l3. Returns n_l3."""
    if pool_fill == 0:
        return 0

    l3_score = score_keys_cpu(
        query,
        scratch.pool_k[:pool_fill],
        num_kv_groups,
        scale,
        scratch.scores[:pool_fill],
        scratch.key_head_fp32[:pool_fill],
        scratch.query_head_fp32,
        scratch.head_scores[:pool_fill],
    )
    n_keep = min(l3_budget, pool_fill)
    indices = stable_select_cpu(
        l3_score,
        scratch.pool_seq[:pool_fill],
        scratch.pool_sink[:pool_fill],
        n_keep,
        scratch.indices[:pool_fill],
    )
    n_keep = indices.shape[0]
    for i in range(n_keep):
        pi = int(indices[i])
        scratch.next_l3_k[i] = scratch.pool_k[pi]
        scratch.next_l3_v[i] = scratch.pool_v[pi]
        scratch.next_l3_seq[i] = scratch.pool_seq[pi]
    return n_keep


def _build_complement_in_place(
    scratch: CpuL3Scratch,
    pool_fill: int,
    keep_indices: torch.Tensor,
) -> int:
    """Compact pool entries not in *keep_indices* to front. Returns new fill."""
    scratch.selected_mask[:pool_fill] = False
    scratch.selected_mask[keep_indices.long()] = True
    dst = 0
    for i in range(pool_fill):
        if not scratch.selected_mask[i]:
            scratch.pool_k[dst] = scratch.pool_k[i]
            scratch.pool_v[dst] = scratch.pool_v[i]
            scratch.pool_seq[dst] = scratch.pool_seq[i]
            scratch.pool_sink[dst] = False
            dst += 1
    return dst


def _check_trigger(
    scratch: CpuL3Scratch,
    query: torch.Tensor,
    num_kv_groups: int,
    scale: float,
    n_l2: int,
    n_l3: int,
) -> bool:
    """Return True when max(L3 score) > min(non-sink L2 score)."""
    if n_l2 == 0 or n_l3 == 0:
        return False

    l2_scores = score_keys_cpu(
        query,
        scratch.next_l2_k[:n_l2],
        num_kv_groups,
        scale,
        scratch.scores[:n_l2],
        scratch.key_head_fp32[:n_l2],
        scratch.query_head_fp32,
        scratch.head_scores[:n_l2],
    )
    non_sink_scores = [
        float(l2_scores[i])
        for i in range(n_l2)
        if not bool(scratch.next_l2_sink[i])
    ]
    if not non_sink_scores:
        return False

    l3_scores = score_keys_cpu(
        query,
        scratch.next_l3_k[:n_l3],
        num_kv_groups,
        scale,
        scratch.scores[:n_l3],
        scratch.key_head_fp32[:n_l3],
        scratch.query_head_fp32,
        scratch.head_scores[:n_l3],
    )
    max_l3 = float(l3_scores.max())
    return max_l3 > min(non_sink_scores)


def _validate_and_commit(
    state: CpuL3State,
    scratch: CpuL3Scratch,
    n_l2: int,
    n_l3: int,
    commit_guard: Callable[[], ContextManager[bool]] | None,
) -> bool:
    """Validate finite values, then copy next-L2/next-L3 into canonical state.

    Returns:
        True when the commit succeeded, False when the guard denied it.
    """
    for i in range(n_l2):
        if not torch.isfinite(scratch.next_l2_k[i]).all():
            raise RuntimeError("non-finite CPU L3 tier value in next L2 K")
        if not torch.isfinite(scratch.next_l2_v[i]).all():
            raise RuntimeError("non-finite CPU L3 tier value in next L2 V")
    for i in range(n_l3):
        if not torch.isfinite(scratch.next_l3_k[i]).all():
            raise RuntimeError("non-finite CPU L3 tier value in next L3 K")
        if not torch.isfinite(scratch.next_l3_v[i]).all():
            raise RuntimeError("non-finite CPU L3 tier value in next L3 V")

    guard = commit_guard() if commit_guard is not None else nullcontext(True)
    with guard as should_commit:
        if should_commit:
            state.l2_k[:n_l2] = scratch.next_l2_k[:n_l2]
            state.l2_v[:n_l2] = scratch.next_l2_v[:n_l2]
            state.l2_seq[:n_l2] = scratch.next_l2_seq[:n_l2]
            state.l2_sink[:n_l2] = scratch.next_l2_sink[:n_l2]
            state.l2_fill = n_l2

            state.l3_k[:n_l3] = scratch.next_l3_k[:n_l3]
            state.l3_v[:n_l3] = scratch.next_l3_v[:n_l3]
            state.l3_seq[:n_l3] = scratch.next_l3_seq[:n_l3]
            state.l3_fill = n_l3
            return True
        return False


def apply_cpu_l3_policy(
    state: CpuL3State,
    batch: CpuL3Batch,
    scratch: CpuL3Scratch,
    num_kv_groups: int,
    scale: float,
    num_sink_tokens: int,
    commit_guard: Callable[[], ContextManager[bool]] | None = None,
) -> CpuL3PolicyResult:
    """Run one full CPU tier-policy invocation.

    The policy computes next-L2 / next-L3 into the scratch output buffers,
    checks for an L3→L2 trigger, and then atomically copies into *state* only
    after all validations pass.  Old fills are held in local variables so
    a NaN / shape / capacity failure leaves canonical state unchanged.

    Args:
        state: current canonical L2/L3 state (mutated on commit).
        batch: input query and candidate ring.
        scratch: preallocated workspace.
        num_kv_groups: GQA group size.
        scale: attention scale factor.
        num_sink_tokens: number of leading L2 sink tokens.
        commit_guard: optional callable returning a ``ContextManager[bool]``
            used to hold a generation lock during the canonical copy.

    Returns:
        ``CpuL3PolicyResult`` describing outcome.
    """
    _ = num_sink_tokens  # sink protection is handled by stable_select_cpu
    l2_budget = state.l2_k.shape[0]
    l3_budget = state.l3_k.shape[0]

    # ---- Step 1: copy L2 + candidates into pool ----
    pool_fill = 0
    l2_fill_old = state.l2_fill
    if l2_fill_old > 0:
        scratch.pool_k[:l2_fill_old] = state.l2_k[:l2_fill_old]
        scratch.pool_v[:l2_fill_old] = state.l2_v[:l2_fill_old]
        scratch.pool_seq[:l2_fill_old] = state.l2_seq[:l2_fill_old]
        scratch.pool_sink[:l2_fill_old] = state.l2_sink[:l2_fill_old]
        pool_fill += l2_fill_old

    pool_fill, consumed_through = _read_candidate_ring(
        scratch, pool_fill, batch
    )

    # ---- Step 2: score pool and select provisional L2 ----
    n_l2 = _select_into_next_l2(
        scratch, batch.query, num_kv_groups, scale, pool_fill, l2_budget
    )

    # ---- Step 3: copy displaced + existing L3 into pool ----
    disp_fill = _build_complement_in_place(scratch, pool_fill, scratch.indices[:n_l2])

    l3_fill_old = state.l3_fill
    if l3_fill_old > 0:
        scratch.pool_k[disp_fill : disp_fill + l3_fill_old] = (
            state.l3_k[:l3_fill_old]
        )
        scratch.pool_v[disp_fill : disp_fill + l3_fill_old] = (
            state.l3_v[:l3_fill_old]
        )
        scratch.pool_seq[disp_fill : disp_fill + l3_fill_old] = (
            state.l3_seq[:l3_fill_old]
        )
        scratch.pool_sink[disp_fill : disp_fill + l3_fill_old] = False
        disp_fill += l3_fill_old

    # ---- Step 4: score and prune to L3 budget ----
    n_l3 = _select_into_next_l3(
        scratch, batch.query, num_kv_groups, scale, disp_fill, l3_budget
    )

    # ---- Step 5: compare max(L3) vs min(non-sink L2) ----
    triggered = _check_trigger(
        scratch, batch.query, num_kv_groups, scale, n_l2, n_l3
    )

    # ---- Step 6: if triggered, combine and re-select ----
    if triggered:
        merge_fill = n_l2 + n_l3
        scratch.pool_k[:n_l2] = scratch.next_l2_k[:n_l2]
        scratch.pool_v[:n_l2] = scratch.next_l2_v[:n_l2]
        scratch.pool_seq[:n_l2] = scratch.next_l2_seq[:n_l2]
        scratch.pool_sink[:n_l2] = scratch.next_l2_sink[:n_l2]

        scratch.pool_k[n_l2:merge_fill] = scratch.next_l3_k[:n_l3]
        scratch.pool_v[n_l2:merge_fill] = scratch.next_l3_v[:n_l3]
        scratch.pool_seq[n_l2:merge_fill] = scratch.next_l3_seq[:n_l3]
        scratch.pool_sink[n_l2:merge_fill] = False

        n_l2 = _select_into_next_l2(
            scratch, batch.query, num_kv_groups, scale, merge_fill, l2_budget
        )
        compl_fill = _build_complement_in_place(
            scratch, merge_fill, scratch.indices[:n_l2]
        )
        n_l3 = _select_into_next_l3(
            scratch, batch.query, num_kv_groups, scale, compl_fill, l3_budget
        )

    # ---- Step 7: validate and commit ----
    committed = _validate_and_commit(state, scratch, n_l2, n_l3, commit_guard)

    # ---- Step 8: return result ----
    return CpuL3PolicyResult(
        committed=committed,
        triggered=triggered,
        consumed_through_sequence=consumed_through,
    )


# ---------------------------------------------------------------------------
# Worker protocol records
# ---------------------------------------------------------------------------


class Synchronizable(Protocol):
    """Ingress synchronisation contract for the CPU worker."""

    def synchronize(self) -> None:
        pass


@dataclass(frozen=True, order=True)
class CpuL3Key:
    """Stable worker key: unique per-request-layer identity."""

    slot: int
    generation: int
    layer_idx: int


@dataclass(frozen=True)
class CpuL3Task:
    """Immutable task submitted to the CPU L3 background worker."""

    key: CpuL3Key
    epoch: int
    release_step: int
    state: CpuL3State
    batch: CpuL3Batch
    ready_event: Synchronizable | None
    commit_guard: Callable[[], ContextManager[bool]]
    submitted_ns: int


@dataclass(frozen=True)
class CpuL3Publication:
    """Immutable result published by the worker after policy execution."""

    key: CpuL3Key
    epoch: int
    release_step: int
    result: CpuL3PolicyResult
    queue_ns: int
    score_ns: int


class CpuL3WorkerError(RuntimeError):
    """A CPU L3 worker run encountered an unrecoverable exception."""

    def __init__(
        self,
        key: CpuL3Key,
        epoch: int,
        original: BaseException,
    ) -> None:
        msg = (
            f"CPU L3 worker failed: slot={key.slot} "
            f"generation={key.generation} "
            f"layer={key.layer_idx} epoch={epoch}"
        )
        super().__init__(msg)
        self.key = key
        self.epoch = epoch
        self.__cause__ = original


@dataclass
class CpuL3WorkerStats:
    """Monotonically-incrementing worker counters."""

    tasks_submitted: int = 0
    tasks_completed: int = 0
    mailbox_coalesced: int = 0
    tasks_stale: int = 0
    tasks_cancelled: int = 0
    worker_errors: int = 0
    worker_queue_ns: int = 0
    worker_score_ns: int = 0


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


class CpuL3Worker:
    """Single-threaded background worker that runs CPU L3 policy on a daemon.

    Owns one daemon thread, one ``Condition``, a FIFO ``deque[CpuL3Key]``,
    a queued-task dictionary, a running-key set, a publication dictionary,
    one stored exception, and the Task-2 scratch set.
    """

    def __init__(
        self,
        policy_fn: Callable[..., CpuL3PolicyResult],
        scratch: CpuL3Scratch,
        num_kv_groups: int,
        scale: float,
        num_sink_tokens: int,
        generation_is_current: Callable[[CpuL3Key], bool],
    ) -> None:
        self._policy_fn = policy_fn
        self._scratch = scratch
        self._num_kv_groups = num_kv_groups
        self._scale = scale
        self._num_sink_tokens = num_sink_tokens
        self._generation_is_current = generation_is_current

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._closed = False

        self._fifo: deque[tuple[CpuL3Key, int]] = deque()
        self._tasks: dict[tuple[CpuL3Key, int], CpuL3Task] = {}
        self._running: set[CpuL3Key] = set()
        self._publications: dict[tuple[CpuL3Key, int], CpuL3Publication] = {}
        self._stored_error: CpuL3WorkerError | None = None

        self.stats = CpuL3WorkerStats()

        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Create and start the background daemon thread.

        Idempotent: no-op when the thread is already alive.
        """
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run, name="cpu-l3-worker", daemon=True
            )
            self._thread.start()

    def close(self, timeout_s: float | None = None, *, raise_worker_error: bool = False) -> None:
        """Stop the worker, cancel pending tasks, and join the thread.

        After this call the worker cannot receive new submissions.  The
        thread is always daemonized on join so the interpreter can exit.

        Args:
            timeout_s: maximum seconds to wait for the run loop to finish.
                ``None`` means unbounded wait.
            raise_worker_error: when ``True``, re-raise a stored worker
                error after the thread is joined.
        """
        with self._cond:
            self._closed = True
            self._fifo.clear()
            self._tasks.clear()
            self._cond.notify_all()

        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
            if thread.is_alive():
                self._thread = None
                return
        self._thread = None

        if raise_worker_error and self._stored_error is not None:
            raise self._stored_error  # noqa: R503

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    def submit(self, task: CpuL3Task) -> bool:
        """Enqueue *task* for FIFO processing. Returns ``False`` on coalesce."""
        results = self.submit_many([task])
        return results[0]

    def submit_many(self, tasks: Sequence[CpuL3Task]) -> list[bool]:
        """Atomically validate every task, then enqueue all or none.

        Returns a per-task ``bool``: ``True`` when the task was newly
        enqueued, ``False`` when it was coalesced into an existing
        identical (key, epoch) queued task.
        """
        if not tasks:
            return []

        with self._cond:
            if self._stored_error is not None:
                if isinstance(self._stored_error, CpuL3WorkerError):
                    raise self._stored_error
                raise CpuL3WorkerError(
                    self._stored_error.key,
                    self._stored_error.epoch,
                    self._stored_error,
                )

            if self._closed:
                raise RuntimeError("worker closed")

            results: list[bool] = []
            for task in tasks:
                key = task.key
                epoch = task.epoch
                pair = (key, epoch)

                if pair in self._publications:
                    raise RuntimeError(
                        f"duplicate epoch: {key} ep={epoch} already published"
                    )
                if key in self._running:
                    raise RuntimeError(
                        f"key still running: {key} ep={epoch}"
                    )

                # Reject any task with the same key -- at most one task per
                # key may exist in the worker (queued or running) at a time.
                if any(k[0] == key for k in self._tasks):
                    results.append(False)
                    self.stats.mailbox_coalesced += 1
                    continue

                if pair in self._tasks:
                    results.append(False)
                    self.stats.mailbox_coalesced += 1
                    continue

                self._tasks[pair] = task
                self._fifo.append(pair)
                self.stats.tasks_submitted += 1
                results.append(True)
                self._cond.notify_all()

            return results

    # ------------------------------------------------------------------
    # Poll / Wait / Acknowledge
    # ------------------------------------------------------------------

    def poll(self, key: CpuL3Key, epoch: int) -> CpuL3Publication | None:
        """Return a matching publication or ``None``, raising stored errors."""
        with self._cond:
            if self._stored_error is not None:
                raise self._stored_error
            return self._publications.get((key, epoch))

    def wait(
        self, key: CpuL3Key, epoch: int, timeout_s: float | None = None
    ) -> CpuL3Publication:
        """Block until a matching publication appears, a stored error, or timeout.

        Args:
            key: task key to wait for.
            epoch: expected epoch.
            timeout_s: maximum wait time in seconds. ``None`` waits forever.

        Returns:
            Matching ``CpuL3Publication``.

        Raises:
            CpuL3WorkerError: when the worker stored an error.
            RuntimeError: when the timeout expires.
        """
        deadline = None
        if timeout_s is not None:
            deadline = time.perf_counter() + timeout_s

        with self._cond:
            while True:
                if self._stored_error is not None:
                    raise self._stored_error
                pub = self._publications.get((key, epoch))
                if pub is not None:
                    return pub

                if timeout_s is not None:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        raise RuntimeError(
                            f"wait timeout for {key} epoch={epoch}"
                        )
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait()

    def acknowledge(self, key: CpuL3Key, epoch: int) -> None:
        """Remove a publication, proving the caller consumed it.

        Raises:
            RuntimeError: when no matching publication is found.
        """
        with self._cond:
            pair = (key, epoch)
            if pair not in self._publications:
                raise RuntimeError(
                    f"no publication for {key} epoch={epoch}"
                )
            del self._publications[pair]

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel_slot(
        self, slot: int, timeout_s: float | None = None
    ) -> None:
        """Remove queued tasks for *slot*.

        When *timeout_s* is not ``None``, waits (up to the timeout) for a
        currently-running stale task on this slot to finish before
        canonical state can be safely cleared upstream.

        Args:
            slot: the request slot to cancel.
            timeout_s: optional max wait for a running task to exit.
        """
        with self._cond:
            keys_to_remove = [
                k for k in self._tasks if k[0].slot == slot
            ]
            for k in keys_to_remove:
                self.stats.tasks_cancelled += 1
                del self._tasks[k]
            self._fifo = deque(
                k for k in self._fifo if k[0].slot != slot
            )

        if timeout_s is None:
            return

        deadline = time.perf_counter() + timeout_s
        with self._cond:
            while any(k.slot == slot for k in self._running):
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return
                self._cond.wait(timeout=remaining)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def snapshot_and_drain_stats(self) -> CpuL3WorkerStats:
        """Atomically return a copy of worker stats and reset counters.

        Returns:
            Snapshot of ``CpuL3WorkerStats`` since the previous call.
        """
        with self._cond:
            snap = CpuL3WorkerStats(
                tasks_submitted=self.stats.tasks_submitted,
                tasks_completed=self.stats.tasks_completed,
                mailbox_coalesced=self.stats.mailbox_coalesced,
                tasks_stale=self.stats.tasks_stale,
                tasks_cancelled=self.stats.tasks_cancelled,
                worker_errors=self.stats.worker_errors,
                worker_queue_ns=self.stats.worker_queue_ns,
                worker_score_ns=self.stats.worker_score_ns,
            )
            self.stats = CpuL3WorkerStats()
            return snap

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """Single-worker FIFO run loop (target of the daemon thread)."""
        while True:
            with self._cond:
                while not self._closed and not self._fifo:
                    self._cond.wait()
                if self._closed:
                    return
                pair = self._fifo.popleft()
                key = pair[0]
                if key in self._running:
                    self._tasks.pop(pair, None)
                    continue
                task = self._tasks.pop(pair, None)
                if task is None:
                    continue
                self._running.add(key)

            self._process_one(task)

    def _process_one(self, task: CpuL3Task) -> None:
        """Execute one task: ingress, generation check, policy, publish."""
        key = task.key
        start_ns = time.perf_counter_ns()

        try:
            if task.ready_event is not None:
                task.ready_event.synchronize()

            if not self._generation_is_current(key):
                with self._cond:
                    self.stats.tasks_stale += 1
                    publication = CpuL3Publication(
                        key=key,
                        epoch=task.epoch,
                        release_step=task.release_step,
                        result=CpuL3PolicyResult(
                            committed=False,
                            triggered=False,
                            consumed_through_sequence=-1,
                        ),
                        queue_ns=task.submitted_ns,
                        score_ns=start_ns,
                    )
                    self._publications[(key, task.epoch)] = publication
                    self._cond.notify_all()
                return

            score_ns = time.perf_counter_ns()
            queue_ns = task.submitted_ns

            with torch.inference_mode():
                result = self._policy_fn(
                    task.state,
                    task.batch,
                    self._scratch,
                    self._num_kv_groups,
                    self._scale,
                    self._num_sink_tokens,
                    commit_guard=task.commit_guard,
                )

            done_ns = time.perf_counter_ns()

            with self._cond:
                self.stats.tasks_completed += 1
                self.stats.worker_queue_ns += queue_ns - start_ns
                self.stats.worker_score_ns += done_ns - score_ns
                publication = CpuL3Publication(
                    key=key,
                    epoch=task.epoch,
                    release_step=task.release_step,
                    result=result,
                    queue_ns=queue_ns,
                    score_ns=score_ns,
                )
                self._publications[(key, task.epoch)] = publication
                self._cond.notify_all()

        except BaseException as exc:
            with self._cond:
                if self._stored_error is None:
                    self._stored_error = CpuL3WorkerError(key, task.epoch, exc)
                    self.stats.worker_errors += 1
                self._cond.notify_all()

        finally:
            with self._cond:
                self._running.discard(key)
                self._cond.notify_all()
