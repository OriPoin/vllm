# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Allocation-free paged and ring row copy kernels for SwapAttention."""

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _copy_paged_range_kernel(
    kv_cache,
    block_table,
    destination_k,
    destination_v,
    absolute_start,
    block_size,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
):
    """Copy one absolute paged row's K/V for one kv head."""
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    position = absolute_start + row
    block_id = tl.load(block_table + position // block_size).to(tl.int64)
    block_offset = position % block_size
    dims = tl.arange(0, head_dim)
    kv_stride = kv_heads * head_dim
    block_stride = 2 * block_size * kv_heads * head_dim
    base = (
        block_id * block_stride
        + block_offset * kv_stride
        + kv_head * head_dim
        + dims
    )
    k = tl.load(kv_cache + base)
    v = tl.load(kv_cache + block_size * kv_stride + base)
    dest = row * kv_stride + kv_head * head_dim + dims
    tl.store(destination_k + dest, k)
    tl.store(destination_v + dest, v)


def copy_paged_range_to_gpu(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    absolute_start: int,
    count: int,
    destination_k: torch.Tensor,
    destination_v: torch.Tensor,
) -> None:
    """Copy a contiguous absolute token range from paged cache into dense K/V.

    Args:
        kv_cache: [num_blocks, 2, block_size, kv_heads, head_dim] FP16 cache
        block_table: 1D integer tensor of the request's block ids; the
            existing dtype is accepted as-is
        absolute_start: first absolute position within the request prompt
        count: number of rows to copy
        destination_k: [count, kv_heads, head_dim] preallocated FP16 CUDA K
        destination_v: [count, kv_heads, head_dim] preallocated FP16 CUDA V

    One Triton kernel writes both K and V for ``count * kv_heads`` (row,
    head) programs; no index, gather, or output tensor is allocated.
    """
    block_size = kv_cache.shape[2]
    kv_heads = kv_cache.shape[3]
    head_dim = kv_cache.shape[4]
    _copy_paged_range_kernel[(count, kv_heads)](
        kv_cache,
        block_table,
        destination_k,
        destination_v,
        absolute_start,
        block_size,
        kv_heads,
        head_dim,
    )


@triton.jit
def _copy_ring_row_kernel(
    ring_k,
    ring_v,
    scratch_k,
    scratch_v,
    physical_row,
    scratch_head_stride,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
):
    """Copy one circular ring row's K/V for one kv head into the scratch."""
    kv_head = tl.program_id(0)
    dims = tl.arange(0, head_dim)
    kv_stride = kv_heads * head_dim
    base = physical_row * kv_stride + kv_head * head_dim + dims
    tl.store(
        scratch_k + kv_head * scratch_head_stride + dims,
        tl.load(ring_k + base),
    )
    tl.store(
        scratch_v + kv_head * scratch_head_stride + dims,
        tl.load(ring_v + base),
    )


def copy_ring_row_to_transfer_scratch(
    ring_k: torch.Tensor,
    ring_v: torch.Tensor,
    scratch_k: torch.Tensor,
    scratch_v: torch.Tensor,
    physical_row: int,
) -> None:
    """Copy one circular GPU L1 physical row through the transfer scratch.

    Args:
        ring_k: [capacity, kv_heads, head_dim] contiguous GPU FP16 K
        ring_v: [capacity, kv_heads, head_dim] contiguous GPU FP16 V
        scratch_k: CUDA UVA alias of the pinned ``[2, 8, 128]`` scratch's K
            row (``alias[0]``)
        scratch_v: CUDA UVA alias of the pinned scratch's V row (``alias[1]``)
        physical_row: physical index ``(start + logical_row) % capacity``

    Allocates no index, gather, or output tensor.
    """
    kv_heads = ring_k.shape[1]
    head_dim = ring_k.shape[2]
    _copy_ring_row_kernel[(kv_heads,)](
        ring_k,
        ring_v,
        scratch_k,
        scratch_v,
        physical_row,
        scratch_k.stride(0),
        kv_heads,
        head_dim,
    )
