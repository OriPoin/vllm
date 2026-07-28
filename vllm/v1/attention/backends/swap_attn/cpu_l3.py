# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure deterministic CPU L3 policy for SwapAttention.

No CUDA, no threads, no request lifecycle.  All computations on CPU tensors.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, ContextManager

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
) -> None:
    """Validate finite values, then copy next-L2/next-L3 into canonical state."""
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
    _validate_and_commit(state, scratch, n_l2, n_l3, commit_guard)

    # ---- Step 8: return result ----
    return CpuL3PolicyResult(
        committed=True,
        triggered=triggered,
        consumed_through_sequence=consumed_through,
    )
