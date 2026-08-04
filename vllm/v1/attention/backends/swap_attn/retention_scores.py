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
from dataclasses import dataclass

import torch

from vllm.v1.attention.backends.swap_attn.retention import (
    IndexedKeySpan,
    StableSelection,
)

_Q_HEAD = 16
_KV_HEAD = 8
_HEAD_DIM = 128
_INT64_MAX = 2**63 - 1


def _validate_score_common(
    scores: torch.Tensor,
    query: torch.Tensor,
    span: IndexedKeySpan,
    num_kv_groups: int,
) -> None:
    if query.ndim != 2 or query.shape != (_Q_HEAD, _HEAD_DIM):
        raise ValueError("retention query must be [16, 128]")
    if query.dtype != torch.float16:
        raise ValueError("retention query must be FP16")
    if scores.dtype != torch.float32 or scores.ndim != 1:
        raise ValueError("retention scores must be rank-1 FP32")
    if scores.shape[0] != span.length:
        raise ValueError("retention score count mismatch")
    if span.start < 0 or span.length < 0:
        raise ValueError("retention key span must be non-negative")
    if num_kv_groups <= 0 or _Q_HEAD % num_kv_groups != 0:
        raise ValueError("invalid num_kv_groups")
    if _Q_HEAD // num_kv_groups != _KV_HEAD:
        raise ValueError("GQA head mapping mismatch")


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
    if keys.dim() != 3 or keys.shape[1:] != (_KV_HEAD, _HEAD_DIM):
        raise ValueError("retention keys must be [num_rows, 8, 128]")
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
    torch.ops._C.swapatt_cpu_retention_scores(
        query, keys, scores, span.start, span.length, scale, num_kv_groups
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
    if keys.ndim != 3 or keys.shape[1:] != (_KV_HEAD, _HEAD_DIM):
        raise ValueError("retention keys must be [num_rows, 8, 128]")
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
        or kv_cache.shape[3:] != (_KV_HEAD, _HEAD_DIM)
    ):
        raise ValueError(
            "kv_cache must be [num_blocks, 2, block_size, 8, 128] "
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
    """
    l2_count, l3_count, evicted_count, trigger = buffers.counts.tolist()
    return StableSelection(
        l2_positions=tuple(buffers.l2_indices[:l2_count].tolist()),
        l3_positions=tuple(buffers.l3_indices[:l3_count].tolist()),
        evicted_positions=tuple(buffers.evicted_indices[:evicted_count].tolist()),
        trigger=bool(trigger),
    )
