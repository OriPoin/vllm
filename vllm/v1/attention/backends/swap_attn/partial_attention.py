# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical FP32 partial-attention math for SwapAttention.

This module owns the exact FP32 partial-state math used by the synchronous
target-attention paths: a preallocated ``TargetAttentionWorkspace``, an
allocation-free CUDA producer over one or two fixed K/V spans, empty-state
semantics, stable LSE-weighted merges, and the final one-time cast into the
caller's FP16 output. ``reference_fp32_partial_attention()`` is an allocating
PyTorch oracle for source tests only; production modules must not import it.
"""

from dataclasses import dataclass

import os

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

_VALIDATE_STATES = os.environ.get("VLLM_SWAPATT_VALIDATE", "0") == "1"


@dataclass
class PartialAttentionState:
    output: torch.Tensor
    lse: torch.Tensor
    status: torch.Tensor
    is_empty: bool = True


@dataclass
class KvSpan:
    keys: torch.Tensor
    values: torch.Tensor
    fill: int = 0
    start: int = 0
    indices: torch.Tensor | None = None

    @property
    def capacity(self) -> int:
        return self.keys.shape[0]


@dataclass(frozen=True)
class TargetAttentionStates:
    hot: PartialAttentionState
    block: PartialAttentionState
    cold: PartialAttentionState
    gpu_union: PartialAttentionState
    final: PartialAttentionState


_STATE_COUNT = 5


def workspace_storage_bytes(max_target_rows: int, q_heads: int, head_dim: int) -> int:
    """Flat O(K) bytes of the five partial-state groups (design Section 17)."""
    return _STATE_COUNT * (
        max_target_rows * q_heads * head_dim * 4 + q_heads * max_target_rows * 4 + 4
    )


class TargetAttentionWorkspace:
    """Preallocated flat partial-state storage with prebuilt row views.

    Five state groups (hot, block, cold, gpu_union, final) share flat
    maximum-size FP32 output/LSE buffers. ``states(rows)`` returns prebuilt
    row views ``[:rows]`` over the shared storage; only one row count may be
    leased at a time, so the total footprint is O(K), never O(K^2).
    """

    def __init__(
        self,
        max_target_rows,
        max_kv_rows,
        q_heads,
        head_dim,
        device,
        num_kv_groups: int = 1,
    ):
        self.max_target_rows = max_target_rows
        self.max_kv_rows = max_kv_rows
        self.num_kv_groups = num_kv_groups
        output_flat = [
            torch.empty(
                max_target_rows,
                q_heads,
                head_dim,
                dtype=torch.float32,
                device=device,
            )
            for _ in range(_STATE_COUNT)
        ]
        # Flat 1-D head-major LSE backing: per-row views must be contiguous,
        # so each state's lse view is flat[: q_heads * rows].view(q_heads, rows).
        lse_flat = [
            torch.empty(
                q_heads * max_target_rows,
                dtype=torch.float32,
                device=device,
            )
            for _ in range(_STATE_COUNT)
        ]
        status_flat = [
            torch.empty(1, dtype=torch.int32, device=device)
            for _ in range(_STATE_COUNT)
        ]
        self._states = {
            rows: TargetAttentionStates(
                PartialAttentionState(
                    output_flat[0][:rows],
                    lse_flat[0][: q_heads * rows].view(q_heads, rows),
                    status_flat[0],
                ),
                PartialAttentionState(
                    output_flat[1][:rows],
                    lse_flat[1][: q_heads * rows].view(q_heads, rows),
                    status_flat[1],
                ),
                PartialAttentionState(
                    output_flat[2][:rows],
                    lse_flat[2][: q_heads * rows].view(q_heads, rows),
                    status_flat[2],
                ),
                PartialAttentionState(
                    output_flat[3][:rows],
                    lse_flat[3][: q_heads * rows].view(q_heads, rows),
                    status_flat[3],
                ),
                PartialAttentionState(
                    output_flat[4][:rows],
                    lse_flat[4][: q_heads * rows].view(q_heads, rows),
                    status_flat[4],
                ),
            )
            for rows in range(1, max_target_rows + 1)
        }
        self._leased = False

    def states(self, rows: int) -> TargetAttentionStates:
        if self._leased:
            raise RuntimeError("target-attention workspace already leased")
        self._leased = True
        return self._states[rows]

    def release(self) -> None:
        if not self._leased:
            raise RuntimeError("target-attention workspace is not leased")
        self._leased = False


def allocate_target_attention_workspace(
    max_target_rows: int,
    max_kv_rows: int,
    q_heads: int,
    head_dim: int,
    device,
    num_kv_groups: int = 1,
) -> TargetAttentionWorkspace:
    """Allocate the preallocated target-attention workspace.

    The workspace and every row-specific contiguous tensor are created here,
    once at runtime initialization; ``states()`` performs no tensor operation
    and creates no view. ``num_kv_groups`` must divide ``q_heads``; it is the
    GQA group count used by warmup so inference kernel variants are compiled
    out of decode.
    """
    device = torch.device(device)
    if max_target_rows < 1:
        raise ValueError(f"max_target_rows must be >= 1, got {max_target_rows}")
    if max_kv_rows < 1:
        raise ValueError(f"max_kv_rows must be >= 1, got {max_kv_rows}")
    if q_heads < 1 or head_dim < 1:
        raise ValueError("q_heads and head_dim must be >= 1")
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim must be a power of two")
    if num_kv_groups < 1 or q_heads % num_kv_groups != 0:
        raise ValueError(
            f"num_kv_groups ({num_kv_groups}) must divide q_heads ({q_heads})"
        )
    return TargetAttentionWorkspace(
        max_target_rows,
        max_kv_rows,
        q_heads,
        head_dim,
        device,
        num_kv_groups=num_kv_groups,
    )


def validate_partial_state_layout(state: PartialAttentionState) -> None:
    if state.output.dtype != torch.float32 or state.lse.dtype != torch.float32:
        raise RuntimeError("partial-attention state must be FP32")
    if not state.output.is_contiguous() or not state.lse.is_contiguous():
        raise RuntimeError("partial-attention state must be contiguous")
    rows, heads, _ = state.output.shape
    if state.lse.shape != (heads, rows):
        raise RuntimeError("partial-attention state shape mismatch")
    if state.status.dtype != torch.int32 or state.status.numel() != 1:
        raise RuntimeError("partial-attention status must be one int32")


def empty_partial_state_(state: PartialAttentionState) -> None:
    state.output.zero_()
    state.lse.fill_(-torch.inf)
    state.status.zero_()
    state.is_empty = True


def _validate_reference_inputs(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    num_kv_groups: int,
    causal: bool,
) -> None:
    if query.ndim != 3 or keys.ndim != 3 or values.ndim != 3:
        raise ValueError("query, keys, and values must be rank-3")
    if keys.shape != values.shape:
        raise ValueError("key/value shape mismatch")
    if query.shape[1] != keys.shape[1] * num_kv_groups:
        raise ValueError("invalid GQA head mapping")
    if query.shape[2] != keys.shape[2]:
        raise ValueError("head dimension mismatch")
    if causal and query.shape[0] != keys.shape[0]:
        raise ValueError("causal target block requires equal query and KV rows")
    if not torch.isfinite(query).all():
        raise RuntimeError("non-finite partial-attention query")
    if not torch.isfinite(keys).all() or not torch.isfinite(values).all():
        raise RuntimeError("non-finite partial-attention KV")


def _expand_kv_heads(x: torch.Tensor, num_kv_groups: int) -> torch.Tensor:
    if num_kv_groups == 1:
        return x
    mapping = torch.arange(x.shape[1] * num_kv_groups, device=x.device) // num_kv_groups
    return x.index_select(1, mapping)


def reference_fp32_partial_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    num_kv_groups: int,
    scale: float,
    *,
    causal: bool,
) -> PartialAttentionState:
    """Explicit allocating PyTorch oracle for source tests only."""
    _validate_reference_inputs(query, keys, values, num_kv_groups, causal)
    rows, heads, head_dim = query.shape
    state = PartialAttentionState(
        output=torch.zeros(
            rows, heads, head_dim, dtype=torch.float32, device=query.device
        ),
        lse=torch.full(
            (heads, rows), -torch.inf, dtype=torch.float32, device=query.device
        ),
        status=torch.empty(1, dtype=torch.int32, device=query.device),
    )
    if keys.shape[0] == 0:
        state.is_empty = True
        return state
    expanded_keys = _expand_kv_heads(keys.float(), num_kv_groups)
    expanded_values = _expand_kv_heads(values.float(), num_kv_groups)
    logits = torch.einsum("qhd,thd->qht", query.float(), expanded_keys) * scale
    if causal:
        q_count = query.shape[0]
        mask = torch.ones(q_count, q_count, dtype=torch.bool, device=query.device).triu(
            diagonal=1
        )
        logits.masked_fill_(mask[:, None, :], -torch.inf)
    lse = torch.logsumexp(logits, dim=-1).transpose(0, 1).contiguous()
    weights = torch.softmax(logits, dim=-1)
    output = torch.einsum("qht,thd->qhd", weights, expanded_values)
    state.output.copy_(output.contiguous())
    state.lse.copy_(lse)
    state.is_empty = False
    return state


@triton.jit
def _partial_attention_kernel(
    query,
    key0,
    value0,
    key1,
    value1,
    indices0,
    indices1,
    output,
    lse,
    status,
    rows: tl.constexpr,
    heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    fill0,
    start0,
    capacity0,
    fill1,
    start1,
    capacity1,
    num_kv_groups: tl.constexpr,
    scale: tl.constexpr,
    causal: tl.constexpr,
    max_kv_rows: tl.constexpr,
    block_kv: tl.constexpr,
    use_indices0: tl.constexpr,
    use_indices1: tl.constexpr,
):
    row = tl.program_id(0)
    query_head = tl.program_id(1)
    kv_head = query_head // num_kv_groups
    dims = tl.arange(0, head_dim)
    q = tl.load(query + (row * heads + query_head) * head_dim + dims).to(tl.float32)
    invalid = tl.sum((q != q) | (tl.abs(q) == float("inf")), axis=0) > 0
    running_max = float("-inf")
    denominator = 0.0
    accumulator = tl.zeros((head_dim,), tl.float32)
    total_fill = fill0 + fill1

    for start in tl.range(0, max_kv_rows, block_kv):
        token = start + tl.arange(0, block_kv)
        valid = token < total_fill
        if causal:
            valid &= token <= row
        first = token < fill0
        logical = tl.where(first, token, token - fill0)
        local0 = tl.where(
            use_indices0,
            tl.load(indices0 + logical, mask=first, other=0).to(tl.int64),
            (start0 + logical) % capacity0,
        )
        local1 = tl.where(
            use_indices1,
            tl.load(indices1 + logical, mask=(~first) & valid, other=0).to(tl.int64),
            (start1 + logical) % capacity1,
        )
        k0 = tl.load(
            key0 + (local0[:, None] * kv_heads + kv_head) * head_dim + dims[None, :],
            mask=valid[:, None] & first[:, None],
            other=0.0,
        ).to(tl.float32)
        k1 = tl.load(
            key1 + (local1[:, None] * kv_heads + kv_head) * head_dim + dims[None, :],
            mask=valid[:, None] & ~first[:, None],
            other=0.0,
        ).to(tl.float32)
        v0 = tl.load(
            value0 + (local0[:, None] * kv_heads + kv_head) * head_dim + dims[None, :],
            mask=valid[:, None] & first[:, None],
            other=0.0,
        ).to(tl.float32)
        v1 = tl.load(
            value1 + (local1[:, None] * kv_heads + kv_head) * head_dim + dims[None, :],
            mask=valid[:, None] & ~first[:, None],
            other=0.0,
        ).to(tl.float32)
        key = k0 + k1
        value = v0 + v1
        invalid_matrix = (
            (key != key)
            | (tl.abs(key) == float("inf"))
            | (value != value)
            | (tl.abs(value) == float("inf"))
        ) & valid[:, None]
        invalid |= tl.sum(tl.sum(invalid_matrix, axis=1), axis=0) > 0
        logits = tl.sum(q[None, :] * key, axis=1) * scale
        logits = tl.where(valid, logits, float("-inf"))
        tile_max = tl.max(logits, axis=0)
        next_max = tl.maximum(running_max, tile_max)
        old_weight = tl.exp(running_max - next_max)
        weights = tl.exp(logits - next_max)
        accumulator = accumulator * old_weight + tl.sum(
            weights[:, None] * value, axis=0
        )
        denominator = denominator * old_weight + tl.sum(weights, axis=0)
        running_max = next_max

    out = accumulator / denominator
    out_lse = tl.log(denominator) + running_max
    invalid |= tl.sum((out != out) | (tl.abs(out) == float("inf")), axis=0) > 0
    invalid |= (out_lse != out_lse) | (tl.abs(out_lse) == float("inf"))
    tl.store(output + (row * heads + query_head) * head_dim + dims, out)
    tl.store(lse + query_head * rows + row, out_lse)
    tl.atomic_or(status, tl.where(invalid, 1, 0))


@triton.jit
def _validate_state_values_kernel(
    output,
    lse,
    status,
    rows: tl.constexpr,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    require_empty: tl.constexpr,
):
    row = tl.program_id(0)
    query_head = tl.program_id(1)
    dims = tl.arange(0, head_dim)
    out = tl.load(output + (row * heads + query_head) * head_dim + dims)
    out_lse = tl.load(lse + query_head * rows + row)
    invalid = tl.sum((out != out) | (tl.abs(out) == float("inf")), axis=0) > 0
    if require_empty:
        invalid |= out_lse != float("-inf")
        invalid |= tl.sum(out != 0.0, axis=0) > 0
    else:
        invalid |= (out_lse != out_lse) | (tl.abs(out_lse) == float("inf"))
    tl.atomic_or(status, tl.where(invalid, 1, 0))


def _validate_cuda_producer_inputs(
    query: torch.Tensor,
    span0: KvSpan,
    span1: KvSpan | None,
    state: PartialAttentionState,
    num_kv_groups: int,
    max_kv_rows: int,
) -> None:
    if query.ndim != 3 or span0.keys.ndim != 3 or span0.values.ndim != 3:
        raise ValueError("query, keys, and values must be rank-3")
    if span0.keys.shape != span0.values.shape:
        raise ValueError("key/value shape mismatch")
    if (
        query.dtype != torch.float16
        or span0.keys.dtype != torch.float16
        or span0.values.dtype != torch.float16
    ):
        raise ValueError("partial-attention Q/K/V must be FP16")
    if (
        not query.is_contiguous()
        or not span0.keys.is_contiguous()
        or not span0.values.is_contiguous()
    ):
        raise ValueError("partial-attention Q/K/V must be contiguous")
    if (
        query.device.type != "cuda"
        or span0.keys.device != query.device
        or span0.values.device != query.device
    ):
        raise ValueError("partial-attention Q/K/V must be on CUDA")
    if query.shape[1] != span0.keys.shape[1] * num_kv_groups:
        raise ValueError("invalid GQA head mapping")
    if query.shape[2] != span0.keys.shape[2]:
        raise ValueError("head dimension mismatch")
    if num_kv_groups < 1:
        raise ValueError("num_kv_groups must be >= 1")
    if span0.capacity < 1:
        raise ValueError("span0 capacity must be >= 1")
    if span0.fill < 0 or span0.fill > span0.capacity:
        raise ValueError(
            f"span0 fill ({span0.fill}) exceeds capacity ({span0.capacity})"
        )
    if span0.indices is not None and (
        span0.indices.dtype != torch.int64
        or span0.indices.device != query.device
        or span0.indices.ndim != 1
        or span0.indices.numel() != span0.fill
    ):
        raise ValueError(
            "span0 indices must be rank-1 int64 on CUDA with numel == fill"
        )
    if span1 is not None:
        if span1.keys.ndim != 3 or span1.keys.shape != span1.values.shape:
            raise ValueError("key/value shape mismatch")
        if span1.keys.dtype != torch.float16 or span1.values.dtype != torch.float16:
            raise ValueError("partial-attention Q/K/V must be FP16")
        if not span1.keys.is_contiguous() or not span1.values.is_contiguous():
            raise ValueError("partial-attention Q/K/V must be contiguous")
        if span1.keys.device != query.device or span1.values.device != query.device:
            raise ValueError("partial-attention Q/K/V must be on CUDA")
        if span1.keys.shape[1:] != span0.keys.shape[1:]:
            raise ValueError("span shape mismatch")
        if span1.capacity < 1:
            raise ValueError("span1 capacity must be >= 1")
        if span1.fill < 0 or span1.fill > span1.capacity:
            raise ValueError(
                f"span1 fill ({span1.fill}) exceeds capacity ({span1.capacity})"
            )
        if span1.indices is not None and (
            span1.indices.dtype != torch.int64
            or span1.indices.device != query.device
            or span1.indices.ndim != 1
            or span1.indices.numel() != span1.fill
        ):
            raise ValueError(
                "span1 indices must be rank-1 int64 on CUDA with numel == fill"
            )
    if max_kv_rows < 1:
        raise ValueError(f"max_kv_rows must be >= 1, got {max_kv_rows}")
    validate_partial_state_layout(state)
    rows, heads, head_dim = query.shape
    if state.output.shape != (rows, heads, head_dim):
        raise ValueError("partial-attention state shape mismatch")
    if state.lse.shape != (heads, rows):
        raise ValueError("partial-attention state shape mismatch")


def cuda_partial_attention_into(
    query: torch.Tensor,
    span0: KvSpan,
    span1: KvSpan | None,
    state: PartialAttentionState,
    num_kv_groups: int,
    scale: float,
    max_kv_rows: int,
    *,
    causal: bool,
) -> None:
    """Produce a partial-attention state over one or two K/V spans.

    The kernel traverses logical span 0 then logical span 1, mapping each ring
    through ``(start + logical_row) % capacity`` so chronological order is
    preserved without shifting or concatenating K/V. A span whose ``indices``
    descriptor is set maps logical row ``i`` to physical row ``indices[i]``
    instead, so retained cold K/V is never physically reordered. When
    ``span1`` is absent the first span's pointers are reused with fill 0; no
    empty tensor is created. Empty segments must call ``empty_partial_state_()``
    instead.
    """
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for CUDA partial attention")
    _validate_cuda_producer_inputs(
        query, span0, span1, state, num_kv_groups, max_kv_rows
    )
    rows, heads, head_dim = query.shape
    kv_heads = span0.keys.shape[1]
    fill0 = span0.fill
    fill1 = 0 if span1 is None else span1.fill
    total_fill = fill0 + fill1
    if total_fill <= 0:
        raise ValueError("total fill must be > 0; use empty_partial_state_()")
    if total_fill > max_kv_rows:
        raise ValueError(
            f"total fill ({total_fill}) exceeds max_kv_rows ({max_kv_rows})"
        )
    if causal and rows > total_fill:
        raise ValueError(
            "causal target block requires total fill >= query rows "
            f"(fill={total_fill}, rows={rows})"
        )
    state.status.zero_()
    indices0 = span0.indices if span0.indices is not None else span0.keys
    indices1 = (
        span1.indices
        if span1 is not None and span1.indices is not None
        else (span1.keys if span1 is not None else span0.keys)
    )
    _partial_attention_kernel[(rows, heads)](
        query,
        span0.keys,
        span0.values,
        span0.keys if span1 is None else span1.keys,
        span0.values if span1 is None else span1.values,
        indices0,
        indices1,
        state.output,
        state.lse,
        state.status,
        rows,
        heads,
        kv_heads,
        head_dim,
        fill0,
        span0.start,
        span0.capacity,
        fill1,
        0 if span1 is None else span1.start,
        span0.capacity if span1 is None else span1.capacity,
        num_kv_groups,
        scale,
        causal,
        max_kv_rows,
        block_kv=64,
        use_indices0=span0.indices is not None,
        use_indices1=span1 is not None and span1.indices is not None,
    )
    state.is_empty = False
    if state.status.item() != 0:
        raise RuntimeError("non-finite partial-attention state")


def validate_partial_state_values_cuda(state: PartialAttentionState) -> None:
    """Reject NaN/Inf output or LSE via a second small Triton kernel.

    ``LSE=-inf`` is accepted only when ``state.is_empty`` is true, which also
    requires a zero output.
    """
    if state.output.device.type != "cuda":
        raise RuntimeError("partial-attention state validation requires CUDA")
    validate_partial_state_layout(state)
    rows, heads, head_dim = state.output.shape
    state.status.zero_()
    _validate_state_values_kernel[(rows, heads)](
        state.output,
        state.lse,
        state.status,
        rows,
        heads,
        head_dim,
        state.is_empty,
    )
    if state.status.item() != 0:
        raise RuntimeError("non-finite partial-attention state")


def merge_partial_states_into(
    destination: PartialAttentionState,
    left: PartialAttentionState,
    right: PartialAttentionState,
) -> None:
    if left.is_empty and right.is_empty:
        raise RuntimeError("cannot merge two empty partial-attention states")
    destination.status.zero_()
    if left.is_empty or right.is_empty:
        source = right if left.is_empty else left
        destination.output.copy_(source.output)
        destination.lse.copy_(source.lse)
    else:
        merge_attn_states(
            destination.output,
            left.output,
            left.lse,
            right.output,
            right.lse,
            output_lse=destination.lse,
            prefill_tokens_with_context=None,
        )
    destination.is_empty = False
    if _VALIDATE_STATES:
        validate_partial_state_values_cuda(destination)


def merge_target_states_into(
    output: torch.Tensor, states: TargetAttentionStates
) -> torch.Tensor:
    merge_partial_states_into(states.gpu_union, states.hot, states.block)
    merge_partial_states_into(states.final, states.gpu_union, states.cold)
    output.copy_(states.final.output)
    return output


def warm_target_attention_kernels(workspace: TargetAttentionWorkspace) -> None:
    """Force Triton compilation and the merge module import out of decode.

    Allocates temporary finite FP16 Q/K/V and output tensors during
    initialization, runs the derived warmup row set (1, 2, and the workspace
    maximum), one- and two-span, causal/static, empty-copy, pairwise merge,
    and value-validation variants, synchronizes, releases every lease, and
    drops the temporaries before inference.
    """
    probe = workspace._states[1].hot
    device = probe.output.device
    if device.type != "cuda":
        return
    heads = probe.output.shape[1]
    head_dim = probe.output.shape[2]
    num_kv_groups = workspace.num_kv_groups
    kv_heads = heads // num_kv_groups
    scale = head_dim**-0.5
    fp16 = torch.float16
    generator = torch.Generator(device="cuda").manual_seed(0xC0FFEE)
    warmup_rows = sorted({1, 2, workspace.max_target_rows})
    for rows in warmup_rows:
        if rows > workspace.max_target_rows:
            continue
        states = workspace.states(rows)
        query = torch.randn(
            rows,
            heads,
            head_dim,
            generator=generator,
            device=device,
            dtype=fp16,
        )
        probe_rows = max(warmup_rows[-1], 3)
        keys = torch.randn(
            probe_rows,
            kv_heads,
            head_dim,
            generator=generator,
            device=device,
            dtype=fp16,
        )
        values = torch.randn_like(keys)
        keys2 = torch.randn(
            probe_rows,
            kv_heads,
            head_dim,
            generator=generator,
            device=device,
            dtype=fp16,
        )
        values2 = torch.randn_like(keys2)
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, 3),
            None,
            states.hot,
            num_kv_groups,
            scale,
            workspace.max_kv_rows,
            causal=False,
        )
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, 2),
            KvSpan(keys2, values2, 3),
            states.block,
            num_kv_groups,
            scale,
            workspace.max_kv_rows,
            causal=False,
        )
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, rows),
            None,
            states.cold,
            num_kv_groups,
            scale,
            workspace.max_kv_rows,
            causal=True,
        )
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, rows, indices=torch.arange(rows, device=device)),
            None,
            states.cold,
            num_kv_groups,
            scale,
            workspace.max_kv_rows,
            causal=True,
        )
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, 2),
            KvSpan(keys2, values2, rows),
            states.gpu_union,
            num_kv_groups,
            scale,
            workspace.max_kv_rows,
            causal=True,
        )
        merge_partial_states_into(states.final, states.hot, states.block)
        empty_partial_state_(states.cold)
        merge_partial_states_into(states.gpu_union, states.hot, states.cold)
        output = torch.empty(rows, heads, head_dim, dtype=torch.float16, device=device)
        merge_target_states_into(output, states)
        validate_partial_state_values_cuda(states.final)
        validate_partial_state_values_cuda(states.cold)
        workspace.release()
    torch.cuda.synchronize()
