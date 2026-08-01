# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic CPU FP32 partial attention for SwapAttention.

The native producer is allocation-free: it reads FP16 Q/K/V directly from
``uint16_t`` pointers, keeps per-work-unit state on the stack, and writes into
caller-preallocated FP32 output/LSE storage. Each ``(target_row, query_head)``
work unit is owned by exactly one caller-provided worker and traverses its
complete mapped KV head in increasing row order, so disjoint work ranges over
the same buffers produce bit-identical partial states.
"""

import torch

_HEAD_DIM = 128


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
