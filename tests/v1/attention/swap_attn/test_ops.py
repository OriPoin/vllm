# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention allocation-free paged/ring row copy kernels."""

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.ops import (
    copy_paged_range_to_gpu,
    copy_ring_row_to_transfer_scratch,
)

KV_HEADS = 2
HEAD_DIM = 16
BLOCK_SIZE = 4


def _make_paged_cache(
    num_blocks: int, kv_heads: int = KV_HEADS, head_dim: int = HEAD_DIM
) -> torch.Tensor:
    torch.manual_seed(42)
    return torch.randn(num_blocks, 2, BLOCK_SIZE, kv_heads, head_dim)


def _reference_gather(kv_cache, block_table, absolute_start, count):
    """Reference: direct indexing gather of the paged range."""
    keys = []
    values = []
    for pos in range(absolute_start, absolute_start + count):
        block_id = block_table[pos // BLOCK_SIZE]
        offset = pos % BLOCK_SIZE
        keys.append(kv_cache[block_id, 0, offset])
        values.append(kv_cache[block_id, 1, offset])
    return torch.stack(keys), torch.stack(values)


# ---------------------------------------------------------------------------
# copy_paged_range_to_gpu
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_copy_paged_range_single_block():
    kv_cache = _make_paged_cache(4).cuda()
    block_table = torch.tensor([2, 3, 0, 1], dtype=torch.int32, device="cuda")
    dest_k = torch.zeros(4, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    dest_v = torch.zeros_like(dest_k)

    copy_paged_range_to_gpu(kv_cache, block_table, 0, 4, dest_k, dest_v)

    ref_k, ref_v = _reference_gather(kv_cache, block_table, 0, 4)
    torch.testing.assert_close(dest_k, ref_k.to(torch.float16))
    torch.testing.assert_close(dest_v, ref_v.to(torch.float16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_copy_paged_range_crosses_blocks():
    kv_cache = _make_paged_cache(4).cuda()
    block_table = torch.tensor([1, 0, 2, 3], dtype=torch.int64, device="cuda")
    dest_k = torch.zeros(6, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    dest_v = torch.zeros_like(dest_k)

    copy_paged_range_to_gpu(kv_cache, block_table, 2, 6, dest_k, dest_v)

    ref_k, ref_v = _reference_gather(kv_cache, block_table, 2, 6)
    torch.testing.assert_close(dest_k, ref_k.to(torch.float16))
    torch.testing.assert_close(dest_v, ref_v.to(torch.float16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_copy_paged_range_partial_tail():
    kv_cache = _make_paged_cache(4).cuda()
    block_table = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    dest_k = torch.zeros(3, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    dest_v = torch.zeros_like(dest_k)

    copy_paged_range_to_gpu(kv_cache, block_table, 5, 3, dest_k, dest_v)

    ref_k, ref_v = _reference_gather(kv_cache, block_table, 5, 3)
    torch.testing.assert_close(dest_k, ref_k.to(torch.float16))
    torch.testing.assert_close(dest_v, ref_v.to(torch.float16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_copy_paged_range_accepts_existing_block_table_dtype():
    kv_cache = _make_paged_cache(4).cuda()
    for dtype in (torch.int32, torch.int64):
        block_table = torch.tensor([3, 2, 1, 0], dtype=dtype, device="cuda")
        dest_k = torch.zeros(4, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
        dest_v = torch.zeros_like(dest_k)
        copy_paged_range_to_gpu(kv_cache, block_table, 0, 4, dest_k, dest_v)
        ref_k, ref_v = _reference_gather(kv_cache, block_table, 0, 4)
        torch.testing.assert_close(dest_k, ref_k.to(torch.float16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_copy_paged_range_gqa_shape():
    kv_cache = _make_paged_cache(4, kv_heads=8, head_dim=128).cuda()
    block_table = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    dest_k = torch.zeros(5, 8, 128, dtype=torch.float16, device="cuda")
    dest_v = torch.zeros_like(dest_k)
    copy_paged_range_to_gpu(kv_cache, block_table, 1, 5, dest_k, dest_v)
    ref_k, ref_v = _reference_gather(kv_cache, block_table, 1, 5)
    torch.testing.assert_close(dest_k, ref_k.to(torch.float16))
    torch.testing.assert_close(dest_v, ref_v.to(torch.float16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_copy_paged_range_leaves_other_dest_rows_untouched():
    kv_cache = _make_paged_cache(4).cuda()
    block_table = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    dest_k = torch.full(
        (8, KV_HEADS, HEAD_DIM), 7.0, dtype=torch.float16, device="cuda"
    )
    dest_v = torch.full_like(dest_k, 9.0)
    copy_paged_range_to_gpu(kv_cache, block_table, 0, 4, dest_k, dest_v)
    ref_k, ref_v = _reference_gather(kv_cache, block_table, 0, 4)
    torch.testing.assert_close(dest_k[:4], ref_k.to(torch.float16))
    torch.testing.assert_close(dest_v[:4], ref_v.to(torch.float16))
    assert (dest_k[4:] == 7.0).all()
    assert (dest_v[4:] == 9.0).all()


# ---------------------------------------------------------------------------
# copy_ring_row_to_transfer_scratch
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_copy_ring_row_to_scratch():
    ring_k = torch.randn(8, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    ring_v = torch.randn_like(ring_k)
    scratch = torch.zeros(2, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")

    copy_ring_row_to_transfer_scratch(ring_k, ring_v, scratch[0], scratch[1], 3)
    torch.cuda.synchronize()
    torch.testing.assert_close(scratch[0], ring_k[3])
    torch.testing.assert_close(scratch[1], ring_v[3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_copy_ring_row_physical_index_mapping():
    ring_k = torch.randn(4, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    ring_v = torch.randn_like(ring_k)
    scratch = torch.zeros(2, KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")

    # physical row = (start + logical) % capacity
    for start, logical in ((1, 3), (2, 0), (3, 2)):
        physical = (start + logical) % 4
        scratch.zero_()
        copy_ring_row_to_transfer_scratch(
            ring_k, ring_v, scratch[0], scratch[1], physical
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(scratch[0], ring_k[physical])
        torch.testing.assert_close(scratch[1], ring_v[physical])
