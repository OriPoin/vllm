# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention compact cache tensor operations."""

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.ops import (
    complement_indices,
    dense_decode_attention,
    gather_paged_kv,
    score_keys,
    select_with_sink,
)


# ---------------------------------------------------------------------------
# score_keys
# ---------------------------------------------------------------------------

def _score_keys_torch(query, keys, scale):
    """Reference: mean logit score using full MHA matmul."""
    logits = torch.einsum("qhd,thd->qht", query, keys) * scale
    return logits.float().mean(dim=(0, 1))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_score_keys_mha(dtype):
    Q, T, H, D = 2, 8, 4, 16
    scale = D**-0.5
    query = torch.randn(Q, H, D, dtype=dtype)
    keys = torch.randn(T, H, D, dtype=dtype)

    result = score_keys(query, keys, num_kv_groups=1, scale=scale)
    expected = _score_keys_torch(query.float(), keys.float(), scale)

    assert result.shape == (T,)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_score_keys_gqa(dtype):
    Q, T, Hkv = 2, 8, 2
    D = 16
    num_kv_groups = 4
    Hq = Hkv * num_kv_groups
    scale = D**-0.5

    query = torch.randn(Q, Hq, D, dtype=dtype)
    keys = torch.randn(T, Hkv, D, dtype=dtype)

    result = score_keys(query, keys, num_kv_groups=num_kv_groups, scale=scale)

    keys_expanded = (
        keys.unsqueeze(1)
        .expand(-1, num_kv_groups, -1, -1)
        .reshape(T, Hq, D)
    )
    expected = _score_keys_torch(query.float(), keys_expanded.float(), scale)

    assert result.shape == (T,)
    torch.testing.assert_close(result, expected)


def test_score_keys_single_query():
    T, H, D = 8, 4, 16
    scale = D**-0.5
    query = torch.randn(1, H, D)
    keys = torch.randn(T, H, D)

    result = score_keys(query, keys, num_kv_groups=1, scale=scale)

    assert result.shape == (T,)
    print("single_query ok")


# ---------------------------------------------------------------------------
# select_with_sink
# ---------------------------------------------------------------------------

def test_select_with_sink_total_le_budget():
    scores = torch.tensor([0.1, 0.5, 0.3, 0.7, 0.2])
    result = select_with_sink(scores, budget=10, sink_count=2)
    assert result.tolist() == [0, 1, 2, 3, 4]


def test_select_with_sink_partial():
    scores = torch.tensor([0.1, 0.8, 0.3, 0.9, 0.2, 0.4, 0.1, 0.7])
    result = select_with_sink(scores, budget=4, sink_count=2)

    assert result.shape == (4,)
    assert result[0] == 0
    assert result[1] == 1
    remaining = set(result[2:].tolist())
    top_two = set((scores[2:].topk(2).indices + 2).tolist())
    assert remaining == top_two


def test_select_with_sink_zero_sink():
    scores = torch.tensor([0.1, 0.8, 0.3, 0.9, 0.2])
    result = select_with_sink(scores, budget=3, sink_count=0)

    assert result.shape == (3,)
    expected = set(scores.topk(3).indices.tolist())
    assert set(result.tolist()) == expected


def test_select_with_sink_sinks_only():
    scores = torch.tensor([0.1, 0.8, 0.3, 0.9])
    result = select_with_sink(scores, budget=2, sink_count=5)

    assert result.tolist() == [0, 1]


# ---------------------------------------------------------------------------
# complement_indices
# ---------------------------------------------------------------------------

def test_complement_indices():
    total = 10
    keep = torch.tensor([1, 3, 5, 7])
    comp = complement_indices(total, keep, device=torch.device("cpu"))

    assert comp.shape == (6,)
    assert set(keep.tolist()) | set(comp.tolist()) == set(range(total))
    assert len(set(keep.tolist()) & set(comp.tolist())) == 0


def test_complement_indices_empty_keep():
    total = 5
    keep = torch.tensor([], dtype=torch.long)
    comp = complement_indices(total, keep, device=torch.device("cpu"))
    assert comp.tolist() == list(range(total))


def test_complement_indices_full_keep():
    total = 5
    keep = torch.arange(total)
    comp = complement_indices(total, keep, device=torch.device("cpu"))
    assert comp.numel() == 0


# ---------------------------------------------------------------------------
# gather_paged_kv
# ---------------------------------------------------------------------------

def test_gather_paged_kv_full_blocks():
    num_blocks, num_kv_heads, head_size = 4, 2, 8
    block_size = 16
    kv_cache = torch.randn(num_blocks, 2, block_size, num_kv_heads, head_size)
    block_ids = [0, 1, 2]

    keys, values = gather_paged_kv(kv_cache, block_ids, token_count=32, block_size=block_size)

    assert keys.shape == (32, num_kv_heads, head_size)
    assert values.shape == (32, num_kv_heads, head_size)

    torch.testing.assert_close(keys[:16], kv_cache[0, 0])
    torch.testing.assert_close(keys[16:32], kv_cache[1, 0])


def test_gather_paged_kv_partial_tail():
    num_blocks, num_kv_heads, head_size = 3, 2, 8
    block_size = 16
    kv_cache = torch.randn(num_blocks, 2, block_size, num_kv_heads, head_size)
    block_ids = [0, 1]

    keys, values = gather_paged_kv(kv_cache, block_ids, token_count=20, block_size=block_size)

    assert keys.shape == (20, num_kv_heads, head_size)
    torch.testing.assert_close(keys[:16], kv_cache[0, 0])
    torch.testing.assert_close(keys[16:20], kv_cache[1, 0, :4])


def test_gather_paged_kv_noncontiguous_blocks():
    num_blocks, num_kv_heads, head_size = 5, 2, 8
    block_size = 16
    kv_cache = torch.randn(num_blocks, 2, block_size, num_kv_heads, head_size)

    block_ids_tensor = torch.tensor([3, 0, 4])
    keys, values = gather_paged_kv(kv_cache, block_ids_tensor, token_count=48, block_size=block_size)

    assert keys.shape == (48, num_kv_heads, head_size)
    torch.testing.assert_close(keys[0:16], kv_cache[3, 0])
    torch.testing.assert_close(keys[16:32], kv_cache[0, 0])
    torch.testing.assert_close(keys[32:48], kv_cache[4, 0])


# ---------------------------------------------------------------------------
# dense_decode_attention
# ---------------------------------------------------------------------------

def _reference_decode_attention(query, keys, values, scale):
    weights = torch.softmax(
        torch.einsum("qhd,thd->qht", query.float(), keys.float()) * scale,
        dim=-1,
    ).to(query.dtype)
    return torch.einsum("qht,thd->qhd", weights.float(), values.float()).to(query.dtype)


def test_dense_decode_attention_mha():
    T, H, D = 8, 4, 16
    scale = D**-0.5
    query = torch.randn(1, H, D)
    keys = torch.randn(T, H, D)
    values = torch.randn(T, H, D)

    result = dense_decode_attention(query, keys, values, num_kv_groups=1, scale=scale)
    expected = _reference_decode_attention(query, keys, values, scale)

    assert result.shape == (1, H, D)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)


def test_dense_decode_attention_gqa():
    T, Hkv = 8, 2
    D = 16
    num_kv_groups = 4
    Hq = Hkv * num_kv_groups
    scale = D**-0.5

    query = torch.randn(1, Hq, D)
    keys = torch.randn(T, Hkv, D)
    values = torch.randn(T, Hkv, D)

    result = dense_decode_attention(query, keys, values, num_kv_groups=num_kv_groups, scale=scale)

    keys_expanded = (
        keys.unsqueeze(1)
        .expand(-1, num_kv_groups, -1, -1)
        .reshape(T, Hq, D)
    )
    values_expanded = (
        values.unsqueeze(1)
        .expand(-1, num_kv_groups, -1, -1)
        .reshape(T, Hq, D)
    )
    expected = _reference_decode_attention(query, keys_expanded, values_expanded, scale)

    assert result.shape == (1, Hq, D)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# fp16 stability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "func_name",
    ["score_keys", "dense_decode_attention"],
)
def test_all_dtype_fp16(func_name):
    if func_name == "score_keys":
        Q, T, H, D = 2, 16, 4, 16
        scale = D**-0.5
        query = torch.randn(Q, H, D, dtype=torch.float16)
        keys = torch.randn(T, H, D, dtype=torch.float16)
        result = score_keys(query, keys, num_kv_groups=1, scale=scale)
    else:
        T, H, D = 16, 4, 16
        scale = D**-0.5
        query = torch.randn(1, H, D, dtype=torch.float16)
        keys = torch.randn(T, H, D, dtype=torch.float16)
        values = torch.randn(T, H, D, dtype=torch.float16)
        result = dense_decode_attention(query, keys, values, num_kv_groups=1, scale=scale)

    assert not torch.isnan(result).any()
    assert not torch.isinf(result).any()
