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
        status.ndim != 1 or status.shape[0] != 1 or status.dtype != torch.int32
        or status.device != device or not status.is_contiguous()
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
