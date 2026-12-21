# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Allocation-free native retention score and selection entry points.

Every ``*_into`` function writes into caller-preallocated storage and never
allocates a result tensor. Score producers follow the design Section 8.1
FP32 accumulation contract; CPU and CUDA outputs must be bit-identical. The
CUDA status tensors are the fail-closed channel (``0`` means ok); the
wrappers read them synchronously in B1 (Subproject B2 replaces this with
event-driven waits).
"""

import math
import os
import sys
import traceback
from dataclasses import dataclass

import torch

from vllm.v1.attention.backends.swap_attn.retention import (
    IndexedKeySpan,
    StableSelection,
)

_HEAD_DIM = 128
_INT64_MAX = 2**63 - 1

_NAN_DIAG = os.environ.get("SWAPATT_NAN_DIAG") == "1"
_NAN_DIAG_FIRED = False


def _nan_diag(
    query: torch.Tensor, keys: torch.Tensor, span: IndexedKeySpan
) -> None:
    """Report the first non-finite query row and whether its key span is bad.

    Diagnostic only (``SWAPATT_NAN_DIAG=1``); latches after the first hit so a
    long run cannot flood the log. Distinguishes a poisoned model activation
    (query bad, keys clean) from arena corruption (both bad).
    """
    global _NAN_DIAG_FIRED
    if _NAN_DIAG_FIRED:
        return
    q_fin = torch.isfinite(query)
    if bool(q_fin.all()):
        return
    _NAN_DIAG_FIRED = True
    window = keys[span.start : span.start + span.length]
    k_fin = torch.isfinite(window)
    bad_heads = (~q_fin).any(dim=1).nonzero().flatten().tolist()
    ctx: dict[str, object] = {}
    frame = sys._getframe(1)
    while frame is not None and len(ctx) < 5:
        for name in ("layer_idx", "layer_name", "slot", "step", "round_idx"):
            if name in frame.f_locals and name not in ctx:
                ctx[name] = frame.f_locals[name]
        frame = frame.f_back
    print(
        f"[swapatt-nan-diag] non-finite query: bad_heads={bad_heads[:8]} "
        f"bad_cells={int((~q_fin).sum())}/{q_fin.numel()} "
        f"key_bad_cells={int((~k_fin).sum())}/{k_fin.numel()} "
        f"span=({span.start},{span.length}) keys={tuple(keys.shape)} "
        f"q_absmax={float(torch.nan_to_num(query).abs().max())} "
        f"ctx={ctx}",
        flush=True,
    )
    for line in traceback.format_stack()[-5:-1]:
        print(
            "[swapatt-nan-diag] at " + line.strip().replace("\n", " | "),
            flush=True,
        )


def _validate_score_common(
    scores: torch.Tensor,
    query: torch.Tensor,
    span: IndexedKeySpan,
    num_kv_groups: int,
) -> None:
    if query.ndim != 2 or query.shape[1] != _HEAD_DIM or query.shape[0] < 1:
        raise ValueError("retention query must be [q_heads, 128]")
    if query.dtype != torch.float16:
        raise ValueError("retention query must be FP16")
    if scores.dtype != torch.float32 or scores.ndim != 1:
        raise ValueError("retention scores must be rank-1 FP32")
    if scores.shape[0] != span.length:
        raise ValueError("retention score count mismatch")
    if span.start < 0 or span.length < 0:
        raise ValueError("retention key span must be non-negative")
    if num_kv_groups <= 0 or query.shape[0] % num_kv_groups != 0:
        raise ValueError("invalid num_kv_groups")


def cpu_retention_scores_into(
    scores: torch.Tensor,
    query: torch.Tensor,
    keys: torch.Tensor,
    span: IndexedKeySpan,
    scale: float,
    num_kv_groups: int = 2,
) -> None:
    """Score one FP16 query row against a dense FP16 key-arena span on CPU.

    Args:
        scores: ``[span.length]`` FP32 CPU buffer to fill
        query: ``[16, 128]`` FP16 CPU post-RoPE query row
        keys: ``[num_rows, 8, 128]`` FP16 CPU dense post-RoPE keys
        span: window of key rows to score
        scale: attention scale; rounded once to FP32 inside the native op
        num_kv_groups: GQA groups (2 for the supported Qwen model)
    """
    _validate_score_common(scores, query, span, num_kv_groups)
    if (
        keys.dim() != 3
        or keys.shape[1] * num_kv_groups != query.shape[0]
        or keys.shape[2] != _HEAD_DIM
    ):
        raise ValueError("retention keys must be [num_rows, kv_heads, 128]")
    if keys.dtype != torch.float16:
        raise ValueError("retention keys must be FP16")
    if span.start + span.length > keys.shape[0]:
        raise ValueError("retention key span out of range")
    if (
        keys.device.type != "cpu"
        or query.device.type != "cpu"
        or scores.device.type != "cpu"
    ):
        raise ValueError("cpu_retention_scores_into requires CPU tensors")
    if _NAN_DIAG:
        _nan_diag(query, keys, span)
    if span.length == 1:
        # Serial fast path: the OpenMP team launch costs ~7us, nearly half
        # the single-row time. Bit-identical (same accumulation, proven by
        # the score_one parity test).
        torch.ops._C.swapatt_cpu_retention_score_one(
            query, keys, scores, span.start, scale, num_kv_groups
        )
        return
    torch.ops._C.swapatt_cpu_retention_scores(
        query, keys, scores, span.start, span.length, scale, num_kv_groups
    )


def cpu_retention_scores_batch_into(
    scores: torch.Tensor,
    queries: torch.Tensor,
    keys: torch.Tensor,
    key_count: int,
    scale: float,
    num_kv_groups: int = 2,
) -> None:
    """Score L FP16 query rows against L per-layer key arenas on CPU.

    Args:
        scores: ``[L, C]`` FP32 CPU buffer (C >= key_count) to fill.
        queries: ``[L, 16, 128]`` FP16 CPU query rows (one per layer).
        keys: ``[L, R, 8, 128]`` FP16 CPU dense key arenas.
        key_count: rows scored per layer (prefix of each arena).
        scale: attention scale.
        num_kv_groups: GQA groups (2 for the supported Qwen model).

    One native call replaces L per-layer ``cpu_retention_scores_into``
    dispatches; math is identical (same per-(layer,row) accumulation
    order, OpenMP collapse(2) over independent (layer, row) pairs).
    """
    if queries.dim() != 3 or queries.shape[2] != _HEAD_DIM:
        raise ValueError("batch queries must be [L, q_heads, 128]")
    if (
        keys.dim() != 4
        or keys.shape[2] * num_kv_groups != queries.shape[1]
        or keys.shape[3] != _HEAD_DIM
    ):
        raise ValueError("batch keys must be [L, R, kv_heads, 128]")
    if scores.dim() != 2 or scores.shape[0] != queries.shape[0]:
        raise ValueError("batch scores must be [L, C]")
    if keys.shape[0] != queries.shape[0]:
        raise ValueError("batch layer count mismatch")
    if queries.dtype != torch.float16 or keys.dtype != torch.float16:
        raise ValueError("batch Q/K must be FP16")
    if scores.dtype != torch.float32:
        raise ValueError("batch scores must be FP32")
    if (
        queries.device.type != "cpu"
        or keys.device.type != "cpu"
        or scores.device.type != "cpu"
    ):
        raise ValueError("cpu_retention_scores_batch_into requires CPU tensors")
    if _NAN_DIAG:
        for _li in range(queries.shape[0]):
            if not bool(torch.isfinite(queries[_li]).all()):
                _nan_diag(
                    queries[_li], keys[_li], IndexedKeySpan(0, key_count)
                )
                break
    if (
        not queries.is_contiguous()
        or not keys.is_contiguous()
        or not scores.is_contiguous()
    ):
        raise ValueError("batch inputs must be contiguous")
    if key_count < 0 or key_count > keys.shape[1] or key_count > scores.shape[1]:
        raise ValueError("batch key_count out of range")
    torch.ops._C.swapatt_cpu_retention_scores_batch(
        queries, keys, scores, key_count, scale, num_kv_groups
    )


def _resolve_status(status: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    if status is None:
        return torch.zeros(1, dtype=torch.int32, device=device)
    if (
        status.ndim != 1
        or status.shape[0] != 1
        or status.dtype != torch.int32
        or status.device != device
        or not status.is_contiguous()
    ):
        raise ValueError("status must be int32 contiguous [1] on the op device")
    status.zero_()
    return status


def check_status_once(status: torch.Tensor, op: str) -> None:
    """Public deferred-status read for callers that batch many ops.

    ``cuda_paged_retention_scores_into`` checks its status by default, which
    costs one full device synchronization per call: ``int(status.item())``
    blocks the host until the kernel retires. A caller issuing thousands of
    tiny launches (the final-prefill bootstrap scores one query row per launch)
    must pass ``check_status=False`` and resolve the shared status here instead
    -- once per batch instead of once per launch.

    The device op zeroes the status on every call, so a read after a batch
    reports the failure of the last call in it. The guarded conditions (an
    out-of-range paged block id, a non-finite key) depend only on inputs shared
    by every call of a batch, so they fail the last call too and are still
    caught; only a lone non-finite *query* row mid-batch would be masked, and
    that would already have invalidated the whole forward pass.
    """
    _check_status(status, op)


def _check_status(status: torch.Tensor, op: str) -> None:
    code = int(status.item())
    if code:
        raise RuntimeError(
            f"{op}: non-finite or invalid retention input (status={code})"
        )


def cuda_retention_scores_into(
    scores: torch.Tensor,
    query: torch.Tensor,
    keys: torch.Tensor,
    span: IndexedKeySpan,
    scale: float,
    num_kv_groups: int = 2,
    status: torch.Tensor | None = None,
    *,
    check_status: bool = True,
) -> None:
    _validate_score_common(scores, query, span, num_kv_groups)
    if (
        keys.ndim != 3
        or keys.shape[1] * num_kv_groups != query.shape[0]
        or keys.shape[2] != _HEAD_DIM
    ):
        raise ValueError("retention keys must be [num_rows, kv_heads, 128]")
    if keys.dtype != torch.float16:
        raise ValueError("retention keys must be FP16")
    if span.start > keys.shape[0] or span.length > keys.shape[0] - span.start:
        raise ValueError("retention key span out of range")
    if (
        query.device.type != "cuda"
        or keys.device != query.device
        or scores.device != query.device
    ):
        raise ValueError("cuda_retention_scores_into requires same-device CUDA tensors")
    if not check_status and status is None:
        raise ValueError("deferred check requires a caller-owned status tensor")
    if not math.isfinite(float(scale)):
        raise ValueError("non-finite retention scale")
    status_t = _resolve_status(status, scores.device)
    torch.ops._C.swapatt_cuda_retention_scores(
        query, keys, scores, status_t, span.start, span.length, scale, num_kv_groups
    )
    if check_status:
        _check_status(status_t, "cuda_retention_scores_into")


def cuda_paged_retention_scores_into(
    scores: torch.Tensor,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    abs_start: int,
    count: int,
    scale: float,
    num_kv_groups: int = 2,
    status: torch.Tensor | None = None,
    *,
    check_status: bool = True,
) -> None:
    """Score one FP16 query row directly against paged KV rows on CUDA.

    Scores absolute rows ``abs_start .. abs_start + count - 1`` read through
    ``block_table``. This is the final-prefill bootstrap entry point: it
    scores the full paged prompt history before any cold arena exists, and
    its output must be bit-identical to the dense CPU scorer.

    Args:
        scores: ``[count]`` FP32 CUDA buffer to fill
        query: ``[16, 128]`` FP16 CUDA post-RoPE query row
        kv_cache: ``[num_blocks, 2, block_size, 8, 128]`` FP16 CUDA cache
        block_table: 1-D int64 CUDA block ids for the request
        abs_start: first absolute position to score
        count: number of rows to score
        scale: attention scale; rounded once to FP32 inside the native op
        num_kv_groups: GQA groups (2 for the supported Qwen model)
        status: optional ``int32 [1]`` CUDA scratch
        check_status: synchronously check status by default. Async callers
            may set this false only with caller-owned status storage and must
            resolve it before consuming the scores.
    """
    _validate_score_common(
        scores, query, IndexedKeySpan(abs_start, count), num_kv_groups
    )
    if (
        kv_cache.dim() != 5
        or kv_cache.shape[1] != 2
        or kv_cache.shape[2] <= 0
        or kv_cache.shape[3] * num_kv_groups != query.shape[0]
        or kv_cache.shape[4] != _HEAD_DIM
    ):
        raise ValueError(
            "kv_cache must be [num_blocks, 2, block_size, kv_heads, 128] "
            "with positive block_size"
        )
    if kv_cache.dtype != torch.float16:
        raise ValueError("kv_cache must be FP16")
    if block_table.dim() != 1 or block_table.dtype != torch.int64:
        raise ValueError("block_table must be rank-1 int64")
    if abs_start < 0 or count < 0:
        raise ValueError("paged retention range must be non-negative")
    if abs_start > _INT64_MAX - count:
        raise ValueError("paged retention int64 range overflow")
    if (
        query.device.type != "cuda"
        or kv_cache.device != query.device
        or block_table.device != query.device
        or scores.device != query.device
    ):
        raise ValueError("cuda_paged_retention_scores_into requires same CUDA device")
    if not (
        query.is_contiguous()
        and kv_cache.is_contiguous()
        and block_table.is_contiguous()
        and scores.is_contiguous()
    ):
        raise ValueError("paged retention inputs must be contiguous")
    if not math.isfinite(float(scale)):
        raise ValueError("non-finite retention scale")
    if count > 0:
        block_size = kv_cache.shape[2]
        block_table_start = abs_start // block_size
        full_blocks, remainder = divmod(count, block_size)
        required_blocks = full_blocks + (remainder != 0)
        block_offset = abs_start % block_size
        if (
            (
                remainder != 0
                and block_offset != 0
                and remainder > block_size - block_offset
            )
            or remainder == 0
            and block_offset != 0
        ):
            required_blocks += 1
        if (
            block_table_start > block_table.shape[0]
            or required_blocks > block_table.shape[0] - block_table_start
        ):
            raise ValueError("paged retention block-table coverage is insufficient")
    if not check_status and status is None:
        raise ValueError("deferred check requires a caller-owned status tensor")
    status_t = _resolve_status(status, scores.device)
    torch.ops._C.swapatt_cuda_paged_retention_scores(
        query,
        kv_cache,
        block_table,
        scores,
        status_t,
        abs_start,
        count,
        scale,
        num_kv_groups,
    )
    if check_status:
        _check_status(status_t, "cuda_paged_retention_scores_into")


@dataclass(frozen=True)
class RetentionSelectionBuffers:
    """Preallocated storage shared by the native selection producers.

    ``scores[:N]`` holds the candidate scores written by a score producer;
    the selection ops read them, rank (using ``rank_scratch``), and write
    tier indices plus one trigger bit. All tensors live on the configured
    device.
    """

    l2_budget: int
    l3_budget: int
    capacity: int
    scores: torch.Tensor
    rank_scratch: torch.Tensor
    l2_indices: torch.Tensor
    l3_indices: torch.Tensor
    evicted_indices: torch.Tensor
    counts: torch.Tensor

    @classmethod
    def make(
        cls,
        device: torch.device,
        l2_budget: int,
        l3_budget: int,
        capacity: int,
    ) -> "RetentionSelectionBuffers":
        if l2_budget < 1 or l3_budget < 1:
            raise ValueError("selection budgets must be >= 1")
        if capacity < l2_budget + l3_budget:
            raise ValueError("capacity must cover l2_budget + l3_budget")
        return cls(
            l2_budget=l2_budget,
            l3_budget=l3_budget,
            capacity=capacity,
            scores=torch.empty(capacity, dtype=torch.float32, device=device),
            rank_scratch=torch.empty(capacity, dtype=torch.int64, device=device),
            l2_indices=torch.empty(l2_budget, dtype=torch.int64, device=device),
            l3_indices=torch.empty(l3_budget, dtype=torch.int64, device=device),
            evicted_indices=torch.empty(capacity, dtype=torch.int64, device=device),
            counts=torch.empty(4, dtype=torch.int64, device=device),
        )


def _validate_selection_inputs(
    buffers: RetentionSelectionBuffers,
    candidate_positions: torch.Tensor,
    sink_positions: torch.Tensor,
    current_l3_positions: torch.Tensor,
    *,
    content_checks: bool = True,
) -> None:
    for name, t in (
        ("candidate_positions", candidate_positions),
        ("sink_positions", sink_positions),
        ("current_l3_positions", current_l3_positions),
    ):
        if t.dim() != 1 or t.dtype != torch.int64:
            raise ValueError(f"{name} must be rank-1 int64")
    n = candidate_positions.shape[0]
    if n > buffers.capacity:
        raise ValueError("candidate count exceeds selection capacity")
    if sink_positions.shape[0] > buffers.l2_budget:
        raise ValueError("sink count exceeds l2 budget")
    if not content_checks:
        return
    if sink_positions.unique().numel() != sink_positions.shape[0]:
        raise ValueError("duplicate sink positions")
    if candidate_positions.unique().numel() != n:
        raise ValueError("duplicate candidate positions")


def cpu_select_retention_into(
    buffers: RetentionSelectionBuffers,
    candidate_positions: torch.Tensor,
    sink_positions: torch.Tensor,
    current_l3_positions: torch.Tensor,
) -> None:
    """Run the stable selection on CPU, writing tier indices into buffers.

    Candidate scores must already be present in ``buffers.scores[:N]`` in
    parallel with ``candidate_positions``.
    """
    _validate_selection_inputs(
        buffers, candidate_positions, sink_positions, current_l3_positions
    )
    n = candidate_positions.shape[0]
    torch.ops._C.swapatt_cpu_select_retention(
        candidate_positions,
        buffers.scores[:n],
        sink_positions,
        current_l3_positions,
        buffers.l2_indices,
        buffers.l3_indices,
        buffers.evicted_indices,
        buffers.counts,
        buffers.l2_budget,
        buffers.l3_budget,
    )


def cpu_select_retention_fast_into(
    buffers: RetentionSelectionBuffers,
    candidate_positions: torch.Tensor,
    sink_positions: torch.Tensor,
    current_l3_positions: torch.Tensor,
) -> None:
    """Structural-validity fast path of :func:`cpu_select_retention_into`.

    Same sort+assign core; skips the O(N^2) content validation. The caller
    guarantees unique non-negative positions and sink membership (replay
    candidates are built from a position set plus one checked displaced
    row); score finiteness is still enforced inside the op.
    Candidate scores must already be present in ``buffers.scores[:N]``.
    """
    _validate_selection_inputs(
        buffers, candidate_positions, sink_positions, current_l3_positions,
        content_checks=False,
    )
    n = candidate_positions.shape[0]
    torch.ops._C.swapatt_cpu_select_retention_fast(
        candidate_positions,
        buffers.scores[:n],
        sink_positions,
        current_l3_positions,
        buffers.l2_indices,
        buffers.l3_indices,
        buffers.evicted_indices,
        buffers.counts,
        buffers.l2_budget,
        buffers.l3_budget,
    )


def cuda_select_retention_into(
    buffers: RetentionSelectionBuffers,
    candidate_positions: torch.Tensor,
    sink_positions: torch.Tensor,
    current_l3_positions: torch.Tensor,
    status: torch.Tensor | None = None,
    *,
    check_status: bool = True,
) -> None:
    """Run the stable selection on CUDA, writing tier indices into buffers.

    Candidate scores must already be present in ``buffers.scores[:N]`` in
    parallel with ``candidate_positions``. Synchronous status checking is the
    default; an async caller may defer it only with caller-owned status storage
    and must check before reading ``buffers`` or advancing the request.
    """
    # Content validation (duplicates) runs asynchronously inside the kernel;
    # torch.unique here would launch a GPU sort and sync the host.
    _validate_selection_inputs(
        buffers,
        candidate_positions,
        sink_positions,
        current_l3_positions,
        content_checks=False,
    )
    n = candidate_positions.shape[0]
    if not check_status and status is None:
        raise ValueError("deferred check requires a caller-owned status tensor")
    status_t = _resolve_status(status, buffers.scores.device)
    torch.ops._C.swapatt_cuda_select_retention(
        candidate_positions,
        buffers.scores[:n],
        sink_positions,
        current_l3_positions,
        buffers.rank_scratch[:n],
        buffers.l2_indices,
        buffers.l3_indices,
        buffers.evicted_indices,
        buffers.counts,
        status_t,
        buffers.l2_budget,
        buffers.l3_budget,
    )
    if check_status:
        _check_status(status_t, "cuda_select_retention_into")


def read_selection(buffers: RetentionSelectionBuffers) -> StableSelection:
    """Read the last selection result from ``buffers`` into metadata.

    Output tuples are ascending absolute-position order; ``trigger`` is
    ``counts[3] != 0``.

    Decode-hot on CPU: reads go through zero-copy numpy views instead of four
    separate ``torch.Tensor.tolist()`` dispatches (same values). CUDA buffers
    keep the tensor path, which must copy to host anyway.
    """
    counts = buffers.counts
    if counts.device.type != "cpu":
        l2_count, l3_count, evicted_count, trigger = counts.tolist()
        return StableSelection(
            l2_positions=tuple(buffers.l2_indices[:l2_count].tolist()),
            l3_positions=tuple(buffers.l3_indices[:l3_count].tolist()),
            evicted_positions=tuple(
                buffers.evicted_indices[:evicted_count].tolist()),
            trigger=bool(trigger),
        )
    counts_np = counts.numpy()
    l2_count = int(counts_np[0])
    l3_count = int(counts_np[1])
    evicted_count = int(counts_np[2])
    trigger = bool(counts_np[3])
    return StableSelection(
        l2_positions=tuple(buffers.l2_indices.numpy()[:l2_count].tolist()),
        l3_positions=tuple(buffers.l3_indices.numpy()[:l3_count].tolist()),
        evicted_positions=tuple(
            buffers.evicted_indices.numpy()[:evicted_count].tolist()),
        trigger=trigger,
    )


def read_selection_trigger(buffers: RetentionSelectionBuffers) -> bool:
    """Read only the promotion-trigger bit (``counts[3] != 0``).

    Hot paths that need no positions (draft boundary, promotion barrier)
    must use this instead of :func:`read_selection`, which materializes
    three full index tuples per call.
    """
    return bool(buffers.counts[3].item())
