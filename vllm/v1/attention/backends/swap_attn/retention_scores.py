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

import torch

from vllm.v1.attention.backends.swap_attn.retention import IndexedKeySpan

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
