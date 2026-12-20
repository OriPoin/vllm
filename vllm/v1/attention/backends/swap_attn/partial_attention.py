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

_PARTIAL_STATUS_CHECK = os.environ.get("SWAPATT_PARTIAL_CHECK", "1") == "1"

_VALIDATE_STATES = os.environ.get("VLLM_SWAPATT_VALIDATE", "0") == "1"

# Opt-in containment for a latched status flag: instead of aborting the engine
# at the step boundary, report the latched codes and re-arm the latch. Only for
# measurement of configurations whose precision loss is already accepted; the
# default stays fail-closed.
_TOLERATE_STATUS = os.environ.get("SWAPATT_TOLERATE_STATUS", "0") == "1"

_tolerated_status_total = 0


@dataclass
class PartialAttentionState:
    output: torch.Tensor
    lse: torch.Tensor
    status: torch.Tensor
    is_empty: bool = True
    # Pooled workspace states set this: their status plane is zeroed once at
    # allocation and then latched, so the non-finite flag survives until the
    # step boundary reads it instead of being consumed -- and re-zeroed -- by
    # every launch. Freshly allocated states leave it False and keep the
    # per-launch check.
    status_deferred: bool = False


def _arm_status(state: PartialAttentionState) -> None:
    """Zero a state's status plane if a per-launch check is going to read it.

    Pooled states latch their flag across the whole step instead, so clearing
    them here would discard a failure an earlier launch in the same step has
    already recorded -- the step-boundary drain is what re-arms those.
    """
    if not state.status_deferred:
        state.status.zero_()


def _check_status(state: PartialAttentionState) -> None:
    """Raise if the kernel flagged a non-finite partial state.

    Pooled workspace states defer this to the step boundary (see
    ``read_status_planes``); freshly allocated ones keep the per-launch check.
    """
    if state.status_deferred:
        return
    if state.status.item() != 0:
        raise RuntimeError("non-finite partial-attention state")


def read_status_planes(planes: list[torch.Tensor]) -> None:
    """Drain every pooled status plane's latched non-finite flag in one readback.

    A pooled status plane is zeroed once at allocation and latched thereafter,
    so one ``.item()`` here covers every launch that used that workspace slot
    since the last drain -- the same coverage as the per-launch check, at one
    device synchronization per step instead of one per launch. Callers run this
    at the step boundary, where a synchronization already precedes the next
    step's host work. Returns immediately when there is nothing to read.
    """
    if not planes:
        return
    status = torch.stack([p.reshape(-1) for p in planes])
    if int(status.max().item()) != 0:
        flat = status.tolist()
        bad = [i for i, row in enumerate(flat) if any(row)]
        codes = sorted({int(v) for row in flat for v in row if v != 0})
        if not _TOLERATE_STATUS:
            raise RuntimeError(
                f"non-finite partial-attention state in {len(bad)} of "
                f"{len(planes)} pooled status planes (indices {bad[:8]}, "
                f"codes {codes})"
            )
        # Containment: the state group this flag belongs to already produced
        # non-finite partial output at a precision the caller accepts, so
        # report and continue rather than aborting the engine.
        global _tolerated_status_total
        _tolerated_status_total += 1
        now = _tolerated_status_total
        prev = 1
        while prev < now:
            prev *= 10
        if now == prev:
            print(
                f"[swapatt] tolerated non-finite partial-attention state "
                f"{now} times so far (planes {bad[:8]}, codes {codes})",
                flush=True,
            )
        for plane in planes:
            plane.zero_()
        return
    for plane in planes:
        # Re-arm the latch for the next step; a failure would have raised.
        plane.zero_()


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


def workspace_storage_bytes(
    max_target_rows: int, q_heads: int, head_dim: int, max_slots: int = 1
) -> int:
    """Flat O(K) bytes of the five partial-state groups (design Section 17).

    ``max_slots`` accounts for one independent state set per concurrent
    request, which the layer-wide CPU target path requires.
    """
    return max_slots * _STATE_COUNT * (
        max_target_rows * q_heads * head_dim * 4 + q_heads * max_target_rows * 4 + 4
    )


class TargetAttentionWorkspace:
    """Preallocated flat partial-state storage with prebuilt row views.

    Five state groups (hot, block, cold, gpu_union, final) share flat
    maximum-size FP32 output/LSE buffers. ``states(rows)`` returns prebuilt
    row views ``[:rows]`` over the shared storage; only one row count may be
    leased at a time, so the total footprint is O(K), never O(K^2).

    ``max_slots`` adds one independent state set per slot so that a whole
    layer's requests can hold their partial states simultaneously (the batched
    target path); slot ``s`` always maps to the same request slot index the
    tier pools use, so two live requests never share a state set. With the
    default ``max_slots == 1`` the layout and behaviour are unchanged.
    """

    def __init__(
        self,
        max_target_rows,
        max_kv_rows,
        q_heads,
        head_dim,
        device,
        num_kv_groups: int = 1,
        max_slots: int = 1,
    ):
        if max_slots < 1:
            raise ValueError(f"max_slots must be >= 1, got {max_slots}")
        self.max_target_rows = max_target_rows
        self.max_kv_rows = max_kv_rows
        self.num_kv_groups = num_kv_groups
        self.max_slots = max_slots
        output_flat = [
            torch.empty(
                max_slots,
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
                max_slots,
                q_heads * max_target_rows,
                dtype=torch.float32,
                device=device,
            )
            for _ in range(_STATE_COUNT)
        ]
        status_flat = [
            torch.zeros(max_slots, dtype=torch.int32, device=device)
            for _ in range(_STATE_COUNT)
        ]
        self._states: dict[tuple[int, int], TargetAttentionStates] = {}
        for slot in range(max_slots):
            for rows in range(1, max_target_rows + 1):
                self._states[(slot, rows)] = TargetAttentionStates(
                    PartialAttentionState(
                        output_flat[0][slot, :rows],
                        lse_flat[0][slot, : q_heads * rows].view(q_heads, rows),
                        status_flat[0][slot : slot + 1],
                        status_deferred=True,
                    ),
                    PartialAttentionState(
                        output_flat[1][slot, :rows],
                        lse_flat[1][slot, : q_heads * rows].view(q_heads, rows),
                        status_flat[1][slot : slot + 1],
                        status_deferred=True,
                    ),
                    PartialAttentionState(
                        output_flat[2][slot, :rows],
                        lse_flat[2][slot, : q_heads * rows].view(q_heads, rows),
                        status_flat[2][slot : slot + 1],
                        status_deferred=True,
                    ),
                    PartialAttentionState(
                        output_flat[3][slot, :rows],
                        lse_flat[3][slot, : q_heads * rows].view(q_heads, rows),
                        status_flat[3][slot : slot + 1],
                        status_deferred=True,
                    ),
                    PartialAttentionState(
                        output_flat[4][slot, :rows],
                        lse_flat[4][slot, : q_heads * rows].view(q_heads, rows),
                        status_flat[4][slot : slot + 1],
                        status_deferred=True,
                    ),
                )
        # Every pooled status plane starts zeroed and is only re-zeroed when a
        # scheduled drain reads it clear, so the first step's readback is
        # already covered.
        self._status_planes = status_flat
        # Rows leased per slot; a slot's states are unavailable until released.
        self._leased: dict[int, int] = {}

    def states(self, rows: int, slot: int = 0) -> TargetAttentionStates:
        if slot in self._leased:
            raise RuntimeError("target-attention workspace already leased")
        self._leased[slot] = rows
        return self._states[(slot, rows)]

    def read_status(self) -> None:
        """Drain every pooled status plane's latched non-finite flag."""
        read_status_planes(self._status_planes)

    def release(self, slot: int = 0) -> None:
        if slot not in self._leased:
            raise RuntimeError("target-attention workspace is not leased")
        del self._leased[slot]


def allocate_target_attention_workspace(
    max_target_rows: int,
    max_kv_rows: int,
    q_heads: int,
    head_dim: int,
    device,
    num_kv_groups: int = 1,
    max_slots: int = 1,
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
        max_slots=max_slots,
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
    _arm_status(state)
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
def _partial_attention_rows_kernel(
    query,
    key0,
    value0,
    key1,
    value1,
    indices0,
    indices1,
    row_base0,
    row_start0,
    row_fill0,
    row_ibase0,
    row_base1,
    row_start1,
    row_fill1,
    row_ibase1,
    row_causal,
    output,
    lse,
    status,
    rows,
    heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    capacity0,
    capacity1,
    num_kv_groups: tl.constexpr,
    scale: tl.constexpr,
    max_kv_rows: tl.constexpr,
    block_kv: tl.constexpr,
    use_indices0: tl.constexpr,
    use_indices1: tl.constexpr,
):
    """One row per (request, draft step) with per-row span descriptors.

    Identical arithmetic to ``_partial_attention_kernel`` for a single row; the
    only difference is that each row reads its own physical base, ring start,
    and fill from ``[rows]`` int32 descriptors. That lets one launch cover
    every active request's slot in a layer -- the per-row cost is unchanged, so
    the result is bit-identical to running the rows one call at a time, while
    the fixed dispatch cost is paid once per layer instead of once per request.
    ``row_causal[row] < 0`` disables the causal mask for that row.

    ``use_indices0``/``use_indices1`` switch a span from the ring mapping to a
    shared rank-1 int64 logical->physical table, exactly like the per-row
    kernel's ``use_indices``; ``row_ibase0``/``row_ibase1`` are ``[rows]``
    int32 descriptors giving each row its offset into that shared table, read
    only when the matching flag is set.
    """
    row = tl.program_id(0)
    query_head = tl.program_id(1)
    kv_head = query_head // num_kv_groups
    dims = tl.arange(0, head_dim)
    fill0 = tl.load(row_fill0 + row)
    fill1 = tl.load(row_fill1 + row)
    base0 = tl.load(row_base0 + row)
    start0 = tl.load(row_start0 + row)
    if use_indices0:
        ibase0 = tl.load(row_ibase0 + row)
    else:
        ibase0 = 0
    base1 = tl.load(row_base1 + row)
    start1 = tl.load(row_start1 + row)
    if use_indices1:
        ibase1 = tl.load(row_ibase1 + row)
    else:
        ibase1 = 0
    causal_limit = tl.load(row_causal + row)
    q = tl.load(query + (row * heads + query_head) * head_dim + dims).to(tl.float32)
    invalid = tl.sum((q != q) | (tl.abs(q) == float("inf")), axis=0) > 0
    running_max = float("-inf")
    denominator = 0.0
    accumulator = tl.zeros((head_dim,), tl.float32)
    total_fill = fill0 + fill1

    for start in tl.range(0, max_kv_rows, block_kv):
        token = start + tl.arange(0, block_kv)
        valid = token < total_fill
        if causal_limit >= 0:
            valid &= token <= causal_limit
        first = token < fill0
        logical = tl.where(first, token, token - fill0)
        local0 = tl.where(
            use_indices0,
            tl.load(indices0 + ibase0 + logical, mask=first, other=0).to(tl.int64),
            base0 + (start0 + logical) % capacity0,
        )
        local1 = tl.where(
            use_indices1,
            tl.load(indices1 + ibase1 + logical, mask=(~first) & valid, other=0).to(
                tl.int64
            ),
            base1 + (start1 + logical) % capacity1,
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
    # The status tensor is only read by the check below (and by
    # validate_partial_state_values_cuda, which resets it itself). Pooled
    # states latch it across the whole step instead, which removes both this
    # reset launch and the per-launch readback.
    _arm_status(state)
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
        total_fill,
        block_kv=64,
        use_indices0=span0.indices is not None,
        use_indices1=span1 is not None and span1.indices is not None,
    )
    state.is_empty = False
    if _PARTIAL_STATUS_CHECK:
        _check_status(state)


@dataclass(frozen=True)
class BatchedSpan:
    """Per-row K/V span over one layer's dense pool slab.

    ``keys``/``values`` are the whole layer slab (``capacity * rows_per_slot``
    ``kv`` rows), so every request's slot is addressable without slicing or
    copying. ``base``, ``start`` and ``fill`` are ``[rows]`` int32 CUDA
    descriptors giving each row its physical row offset, ring start, and fill
    depth; ``capacity`` is the shared per-slot ring capacity. The descriptor
    tensors are the only per-step host->device traffic, and they are built once
    per draft step and reused by every layer of that step.

    ``indices`` optionally replaces the ring mapping with a rank-1 int64
    logical->physical table shared by all rows, and ``indices_base`` is the
    ``[rows]`` int32 descriptor giving each row its offset into that table;
    both must be set together, and ``indices`` then supplies every row's
    physical rows exactly as ``KvSpan.indices`` does for the per-row path.
    """

    keys: torch.Tensor
    values: torch.Tensor
    capacity: int
    base: torch.Tensor
    start: torch.Tensor
    fill: torch.Tensor
    indices: torch.Tensor | None = None
    indices_base: torch.Tensor | None = None


def cuda_partial_attention_rows_into(
    query: torch.Tensor,
    span0: BatchedSpan,
    span1: BatchedSpan | None,
    state: PartialAttentionState,
    num_kv_groups: int,
    scale: float,
    max_kv_rows: int,
    max_total_fill: int,
    *,
    causal_limit: torch.Tensor,
) -> None:
    """Produce one partial-attention state for many rows in a single launch.

    Rows are independent in the kernel, so a row's arithmetic is unchanged by
    co-scheduling: the batched result is bit-identical to the per-row calls it
    replaces. ``causal_limit[row] < 0`` disables causality for that row, which
    is how the draft's non-causal hot span and its row-local causal block span
    share one entry point. ``max_total_fill`` is the caller's own integer bound
    on the widest row; it is never read back from the device, so the launch
    performs no host synchronization. A span carrying ``indices`` maps logical
    rows through that shared int64 table plus its per-row ``indices_base``
    offset instead of through ``base + (start + logical) % capacity``, which is
    the batched equivalent of the per-row ``KvSpan.indices``.
    """
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for CUDA partial attention")
    validate_partial_state_layout(state)
    rows, heads, head_dim = query.shape
    if state.output.shape != (rows, heads, head_dim):
        raise ValueError("partial-attention state shape mismatch")
    if span0.base.numel() != rows or span0.fill.numel() != rows:
        raise ValueError("span0 descriptors must have one entry per query row")
    if span0.indices is not None and (
        span0.indices_base is None or span0.indices_base.numel() != rows
    ):
        raise ValueError("span0 indices_base must have one entry per query row")
    if causal_limit.numel() != rows:
        raise ValueError("causal_limit must have one entry per query row")
    if max_total_fill > max_kv_rows:
        raise ValueError(
            f"total fill ({max_total_fill}) exceeds max_kv_rows ({max_kv_rows})"
        )
    kv_heads = span0.keys.shape[1]
    if span1 is None:
        key1, value1 = span0.keys, span0.values
        base1, start1 = span0.base, span0.start
        fill1, capacity1 = span0.fill, 1
        indices1 = span0.indices
        ibase1 = span0.indices_base
    else:
        key1, value1 = span1.keys, span1.values
        base1, start1 = span1.base, span1.start
        fill1, capacity1 = span1.fill, span1.capacity
        if span1.indices is not None and (
            span1.indices_base is None or span1.indices_base.numel() != rows
        ):
            raise ValueError("span1 indices_base must have one entry per query row")
        indices1 = span1.indices
        ibase1 = span1.indices_base
    use_indices0 = span0.indices is not None
    use_indices1 = use_indices0 if span1 is None else span1.indices is not None
    _arm_status(state)
    _partial_attention_rows_kernel[(rows, heads)](
        query,
        span0.keys,
        span0.values,
        key1,
        value1,
        span0.indices if span0.indices is not None else span0.keys,
        indices1 if indices1 is not None else key1,
        span0.base,
        span0.start,
        span0.fill,
        span0.indices_base if span0.indices_base is not None else span0.base,
        base1,
        start1,
        fill1,
        ibase1 if ibase1 is not None else base1,
        causal_limit,
        state.output,
        state.lse,
        state.status,
        rows,
        heads,
        kv_heads,
        head_dim,
        span0.capacity,
        capacity1,
        num_kv_groups,
        scale,
        max_kv_rows,
        block_kv=64,
        use_indices0=use_indices0,
        use_indices1=use_indices1,
    )
    state.is_empty = False
    if _PARTIAL_STATUS_CHECK:
        _check_status(state)


def warm_rows_attention_kernel(workspace: TargetAttentionWorkspace) -> None:
    """Compile the per-row producer once, outside decode.

    ``rows`` is a runtime argument of the per-row kernel, so one launch at the
    workspace maximum covers every draft-step row count and neither the first
    draft step nor a change in the number of active requests pays a JIT
    compile.
    """
    probe = workspace._states[(0, 1)].hot
    device = probe.output.device
    if device.type != "cuda":
        return
    rows = workspace.max_target_rows
    heads = probe.output.shape[1]
    head_dim = probe.output.shape[2]
    num_kv_groups = workspace.num_kv_groups
    kv_heads = heads // num_kv_groups
    states = workspace.states(rows)
    fp16 = torch.float16
    query = torch.zeros(rows, heads, head_dim, dtype=fp16, device=device)
    keys = torch.zeros(rows, kv_heads, head_dim, dtype=fp16, device=device)
    values = torch.zeros_like(keys)
    base = torch.zeros(rows, dtype=torch.int32, device=device)
    start = torch.zeros(rows, dtype=torch.int32, device=device)
    fill = torch.full((rows,), 2, dtype=torch.int32, device=device)
    causal = torch.full((rows,), -1, dtype=torch.int32, device=device)
    span = BatchedSpan(keys, values, rows, base, start, fill)
    cuda_partial_attention_rows_into(
        query,
        span,
        None,
        states.hot,
        num_kv_groups,
        head_dim**-0.5,
        workspace.max_kv_rows,
        2,
        causal_limit=causal,
    )
    cuda_partial_attention_rows_into(
        query,
        span,
        span,
        states.block,
        num_kv_groups,
        head_dim**-0.5,
        workspace.max_kv_rows,
        4,
        causal_limit=causal,
    )
    merge_rows_into(
        torch.empty(rows, heads, head_dim, dtype=fp16, device=device), states
    )
    workspace.release()
    torch.cuda.synchronize()


def merge_rows_into(
    output: torch.Tensor, states: TargetAttentionStates
) -> torch.Tensor:
    """Merge a batched draft step's hot and block states into ``output``.

    The draft never populates its cold state, so hot and block merge straight
    into ``final`` -- exactly as ``merge_target_states_into`` does for one row.
    """
    merge_partial_states_into(states.final, states.hot, states.block)
    output.copy_(states.final.output)
    return output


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
    # Same as above: the destination status is only read by the optional
    # validation, which resets it before its own kernel.
    if _VALIDATE_STATES:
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
    """Merge hot+block(+cold) into ``output``.

    Draft steps never populate the cold state (``include_cold=False``), so the
    second merge would only copy ``gpu_union`` into ``final`` — a Triton-kernel
    launch plus a full state copy per layer. Merging hot+block straight into
    ``final`` is the same arithmetic over the same inputs.
    """
    if states.cold.is_empty:
        merge_partial_states_into(states.final, states.hot, states.block)
    else:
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
    probe = workspace._states[(0, 1)].hot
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
