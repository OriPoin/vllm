# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact cache tensor operations for SwapAttention."""

import torch


def score_keys(
    query: torch.Tensor,
    keys: torch.Tensor,
    num_kv_groups: int,
    scale: float,
) -> torch.Tensor:
    """Score keys using query.

    Args:
        query: [Q, Hq, D] or [1, Hq, D] decode query tensor
        keys: [T, Hkv, D] candidate keys
        num_kv_groups: GQA group size (Hq / Hkv)
        scale: attention scale factor

    Returns:
        [T] float32 attention-logit scores, averaged over heads and queries
    """
    if num_kv_groups > 1:
        keys_expanded = (
            keys.unsqueeze(2)
            .expand(-1, -1, num_kv_groups, -1)
            .reshape(-1, query.shape[-2], keys.shape[-1])
        )
    else:
        keys_expanded = keys

    logits = torch.einsum("qhd,thd->qht", query.float(), keys_expanded.float()) * scale
    return logits.mean(dim=(0, 1))


def select_with_sink(
    scores: torch.Tensor,
    budget: int,
    sink_count: int,
) -> torch.Tensor:
    """Select top-scoring indices, forcing first sink_count positions.

    Args:
        scores: [T] float32 scores
        budget: total number of indices to return
        sink_count: number of leading positions forcibly kept

    Returns:
        indices tensor [budget] or [T] if T <= budget
    """
    total = scores.numel()
    if total <= budget:
        return torch.arange(total, device=scores.device)

    sink_indices = torch.arange(sink_count, device=scores.device)
    remaining = budget - sink_count
    if remaining <= 0:
        return sink_indices[:budget]

    masked = scores.clone()
    masked[:sink_count] = -float("inf")
    _, top = torch.topk(masked, k=min(remaining, total - sink_count))
    return torch.cat([sink_indices, top])


def complement_indices(
    total: int,
    keep: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Return indices NOT in keep.

    Args:
        total: size of the full range [0, total)
        keep: indices to exclude
        device: target device

    Returns:
        tensor of indices not in keep
    """
    mask = torch.ones(total, dtype=torch.bool, device=device)
    mask[keep] = False
    return torch.arange(total, device=device)[mask]


def gather_paged_kv(
    kv_cache: torch.Tensor,
    block_ids: torch.Tensor,
    token_count: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather K/V from paged KV cache for first token_count tokens.

    Args:
        kv_cache: [num_blocks, 2, block_size, num_kv_heads, head_size]
        block_ids: flat list of ints or 1D tensor
        token_count: number of tokens to gather
        block_size: tokens per block

    Returns:
        (keys [token_count, Hkv, D], values [token_count, Hkv, D])
    """
    device = kv_cache.device
    keys_list = []
    values_list = []
    remaining = token_count

    for bid in block_ids:
        if remaining <= 0:
            break
        take = min(remaining, block_size)
        blk_keys = kv_cache[int(bid), 0, :take].contiguous()
        blk_values = kv_cache[int(bid), 1, :take].contiguous()
        keys_list.append(blk_keys)
        values_list.append(blk_values)
        remaining -= take

    return torch.cat(keys_list, dim=0), torch.cat(values_list, dim=0)


def dense_decode_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    num_kv_groups: int,
    scale: float,
) -> torch.Tensor:
    """Single-token decode attention.

    Args:
        query: [1, Hq, D]
        keys: [T, Hkv, D]
        values: [T, Hkv, D]
        num_kv_groups: GQA group size (Hq / Hkv)
        scale: attention scale factor

    Returns:
        [1, Hq, D]
    """
    if num_kv_groups > 1:
        keys = (
            keys.unsqueeze(2)
            .expand(-1, -1, num_kv_groups, -1)
            .reshape(-1, query.shape[-2], keys.shape[-1])
        )
        values = (
            values.unsqueeze(2)
            .expand(-1, -1, num_kv_groups, -1)
            .reshape(-1, query.shape[-2], values.shape[-1])
        )

    weights = torch.softmax(
        torch.einsum("qhd,thd->qht", query.float(), keys.float()) * scale,
        dim=-1,
    ).to(query.dtype)

    return torch.einsum("qht,thd->qhd", weights.float(), values.float()).to(query.dtype)
