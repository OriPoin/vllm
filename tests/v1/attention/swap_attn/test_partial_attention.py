# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention canonical FP32 partial-attention math.

The CUDA target path must never allocate: it writes into a preallocated
TargetAttentionWorkspace, and the oracle used by source tests is a separate
allocating reference implementation that production modules must not import.
"""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import vllm
from vllm.v1.attention.backends.swap_attn.partial_attention import (
    KvSpan,
    PartialAttentionState,
    allocate_target_attention_workspace,
    cuda_partial_attention_into,
    empty_partial_state_,
    merge_partial_states_into,
    merge_target_states_into,
    reference_fp32_partial_attention,
    validate_partial_state_values_cuda,
    warm_target_attention_kernels,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


@pytest.fixture(autouse=True)
def _ieee_float32_matmul():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _repeat_gqa(x: torch.Tensor, groups: int) -> torch.Tensor:
    mapping = torch.arange(x.shape[1] * groups, device=x.device) // groups
    return x.index_select(1, mapping)


def _oracle(query, keys, values, groups, scale, causal):
    keys = _repeat_gqa(keys.float(), groups)
    values = _repeat_gqa(values.float(), groups)
    logits = torch.einsum("qhd,thd->qht", query.float(), keys) * scale
    if causal:
        q_count, kv_count = query.shape[0], keys.shape[0]
        assert q_count == kv_count
        mask = torch.ones(
            q_count, kv_count, dtype=torch.bool, device=query.device
        ).triu(diagonal=1)
        logits.masked_fill_(mask[:, None, :], -torch.inf)
    lse = torch.logsumexp(logits, dim=-1).transpose(0, 1).contiguous()
    weights = torch.softmax(logits, dim=-1)
    output = torch.einsum("qht,thd->qhd", weights, values).contiguous()
    return output, lse


def _reference_merge_partial_states(left, right):
    if left.is_empty and right.is_empty:
        raise RuntimeError("cannot merge two empty states")
    if left.is_empty:
        return SimpleNamespace(
            output=right.output.clone(), lse=right.lse.clone(), is_empty=False
        )
    if right.is_empty:
        return SimpleNamespace(
            output=left.output.clone(), lse=left.lse.clone(), is_empty=False
        )
    merged_lse = torch.logaddexp(left.lse, right.lse)
    left_weight = torch.exp(left.lse - merged_lse).T.unsqueeze(-1)
    right_weight = torch.exp(right.lse - merged_lse).T.unsqueeze(-1)
    return SimpleNamespace(
        output=(left.output * left_weight + right.output * right_weight).contiguous(),
        lse=merged_lse.contiguous(),
        is_empty=False,
    )


def _reference_merge_target_states(hot, block, cold):
    return _reference_merge_partial_states(
        _reference_merge_partial_states(hot, block), cold
    ).output


@pytest.mark.parametrize("rows", [1, 4, 5])
@pytest.mark.parametrize("kv_count", [0, 3, 17])
def test_partial_attention_fp16_gqa(rows, kv_count):
    generator = torch.Generator().manual_seed(31 + rows + kv_count)
    query = torch.randn(rows, 16, 128, generator=generator).half()
    keys = torch.randn(kv_count, 8, 128, generator=generator).half()
    values = torch.randn(kv_count, 8, 128, generator=generator).half()
    state = reference_fp32_partial_attention(
        query, keys, values, 2, 128**-0.5, causal=False
    )
    assert state.output.shape == (rows, 16, 128)
    assert state.output.dtype == torch.float32
    assert state.output.is_contiguous()
    assert state.lse.shape == (16, rows)
    assert state.lse.dtype == torch.float32
    assert state.lse.is_contiguous()
    if kv_count == 0:
        assert state.is_empty
        assert torch.count_nonzero(state.output) == 0
        assert torch.isneginf(state.lse).all()
    else:
        expected_output, expected_lse = _oracle(
            query, keys, values, 2, 128**-0.5, False
        )
        torch.testing.assert_close(state.output, expected_output)
        torch.testing.assert_close(state.lse, expected_lse)


@pytest.mark.parametrize("rows", [1, 4, 5])
def test_block_causal_state_matches_full_oracle(rows):
    generator = torch.Generator().manual_seed(71 + rows)
    query = torch.randn(rows, 16, 128, generator=generator).half()
    keys = torch.randn(rows, 8, 128, generator=generator).half()
    values = torch.randn(rows, 8, 128, generator=generator).half()
    state = reference_fp32_partial_attention(
        query, keys, values, 2, 128**-0.5, causal=True
    )
    expected_output, expected_lse = _oracle(query, keys, values, 2, 128**-0.5, True)
    torch.testing.assert_close(state.output, expected_output)
    torch.testing.assert_close(state.lse, expected_lse)


@pytest.mark.parametrize("rows", [1, 4, 5])
def test_three_way_merge_matches_union_oracle(rows):
    generator = torch.Generator().manual_seed(91 + rows)
    query = torch.randn(rows, 16, 128, generator=generator).half()
    hot_k = torch.randn(9, 8, 128, generator=generator).half()
    hot_v = torch.randn(9, 8, 128, generator=generator).half()
    block_k = torch.randn(rows, 8, 128, generator=generator).half()
    block_v = torch.randn(rows, 8, 128, generator=generator).half()
    cold_k = torch.randn(13, 8, 128, generator=generator).half()
    cold_v = torch.randn(13, 8, 128, generator=generator).half()

    hot = reference_fp32_partial_attention(
        query, hot_k, hot_v, 2, 128**-0.5, causal=False
    )
    block = reference_fp32_partial_attention(
        query, block_k, block_v, 2, 128**-0.5, causal=True
    )
    cold = reference_fp32_partial_attention(
        query, cold_k, cold_v, 2, 128**-0.5, causal=False
    )
    merged = _reference_merge_target_states(hot, block, cold).half()

    static_k = torch.cat((hot_k, cold_k), dim=0)
    static_v = torch.cat((hot_v, cold_v), dim=0)
    static_logits = torch.einsum(
        "qhd,thd->qht",
        query.float(),
        _repeat_gqa(static_k.float(), 2),
    ) * (128**-0.5)
    block_logits = torch.einsum(
        "qhd,thd->qht",
        query.float(),
        _repeat_gqa(block_k.float(), 2),
    ) * (128**-0.5)
    block_logits.masked_fill_(
        torch.ones(rows, rows, dtype=torch.bool).triu(1)[:, None, :],
        -torch.inf,
    )
    logits = torch.cat((static_logits, block_logits), dim=-1)
    all_values = torch.cat(
        (
            _repeat_gqa(static_v.float(), 2),
            _repeat_gqa(block_v.float(), 2),
        ),
        dim=0,
    )
    expected = torch.einsum(
        "qht,thd->qhd", torch.softmax(logits, dim=-1), all_values
    ).half()
    torch.testing.assert_close(merged, expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("target", ["query", "key", "value"])
def test_partial_attention_rejects_nonfinite_input(target):
    query = torch.zeros(1, 16, 128, dtype=torch.float16)
    keys = torch.zeros(2, 8, 128, dtype=torch.float16)
    values = torch.zeros_like(keys)
    tensor = {"query": query, "key": keys, "value": values}[target]
    tensor.view(-1)[0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        reference_fp32_partial_attention(
            query, keys, values, 2, 128**-0.5, causal=False
        )


def test_merge_rejects_two_empty_states():
    query = torch.zeros(4, 16, 128, dtype=torch.float16)
    empty = reference_fp32_partial_attention(
        query,
        torch.empty(0, 8, 128, dtype=torch.float16),
        torch.empty(0, 8, 128, dtype=torch.float16),
        2,
        128**-0.5,
        causal=False,
    )
    with pytest.raises(RuntimeError, match="two empty"):
        _reference_merge_partial_states(empty, empty)


def test_reference_rejects_shape_mismatches():
    query = torch.zeros(2, 16, 128, dtype=torch.float16)
    keys = torch.zeros(3, 8, 128, dtype=torch.float16)
    values = torch.zeros(3, 7, 128, dtype=torch.float16)
    with pytest.raises(ValueError, match="key/value shape mismatch"):
        reference_fp32_partial_attention(
            query, keys, values, 2, 128**-0.5, causal=False
        )
    keys = torch.zeros(3, 4, 128, dtype=torch.float16)
    values = torch.zeros_like(keys)
    with pytest.raises(ValueError, match="invalid GQA head mapping"):
        reference_fp32_partial_attention(
            query, keys, values, 2, 128**-0.5, causal=False
        )


def test_reference_causal_requires_equal_rows():
    query = torch.zeros(3, 16, 128, dtype=torch.float16)
    keys = torch.zeros(2, 8, 128, dtype=torch.float16)
    values = torch.zeros_like(keys)
    with pytest.raises(ValueError, match="equal query and KV rows"):
        reference_fp32_partial_attention(query, keys, values, 2, 128**-0.5, causal=True)


def _cpu_workspace():
    return allocate_target_attention_workspace(5, 512, 16, 128, torch.device("cpu"))


def test_workspace_allocates_states_for_all_rows():
    workspace = _cpu_workspace()
    for rows in range(1, 6):
        states = workspace.states(rows)
        for state in (
            states.hot,
            states.block,
            states.cold,
            states.gpu_union,
            states.final,
        ):
            assert state.output.shape == (rows, 16, 128)
            assert state.output.dtype == torch.float32
            assert state.output.is_contiguous()
            assert state.lse.shape == (16, rows)
            assert state.lse.dtype == torch.float32
            assert state.lse.is_contiguous()
            assert state.status.shape == (1,)
            assert state.status.dtype == torch.int32
            assert state.is_empty
        workspace.release()


def test_workspace_lease_is_exclusive():
    workspace = _cpu_workspace()
    workspace.states(1)
    with pytest.raises(RuntimeError, match="already leased"):
        workspace.states(1)
    workspace.release()
    workspace.states(2)
    workspace.release()


def test_workspace_release_without_lease_raises():
    workspace = _cpu_workspace()
    with pytest.raises(RuntimeError, match="not leased"):
        workspace.release()


def test_production_merge_rejects_two_empty_states():
    workspace = _cpu_workspace()
    states = workspace.states(2)
    with pytest.raises(RuntimeError, match="two empty"):
        merge_partial_states_into(states.final, states.hot, states.block)


def test_warm_target_attention_kernels_is_noop_on_cpu():
    workspace = _cpu_workspace()
    assert warm_target_attention_kernels(workspace) is None


@requires_cuda
@pytest.mark.parametrize("rows", [1, 4, 5])
@pytest.mark.parametrize("l3_fill", [0, 7, 512])
def test_cuda_partial_state_matches_fp32_oracle(rows, l3_fill):
    generator = torch.Generator(device="cuda").manual_seed(401 + rows + l3_fill)
    query = torch.randn(
        rows, 16, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    keys = torch.randn(
        l3_fill,
        8,
        128,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    )
    values = torch.randn_like(keys)
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda")
    )
    states = workspace.states(rows)
    if l3_fill == 0:
        empty_partial_state_(states.cold)
    else:
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, l3_fill),
            None,
            states.cold,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=False,
        )
    state = states.cold
    if l3_fill == 0:
        assert state.is_empty
    else:
        expected_output, expected_lse = _oracle(
            query, keys, values, 2, 128**-0.5, False
        )
        torch.testing.assert_close(state.output, expected_output, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(state.lse, expected_lse, atol=2e-3, rtol=2e-3)
    workspace.release()


@requires_cuda
def test_cuda_two_span_ring_order_matches_concatenation():
    generator = torch.Generator(device="cuda").manual_seed(501)
    capacity = 12
    ring_k = torch.randn(
        capacity,
        8,
        128,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    )
    ring_v = torch.randn_like(ring_k)
    tail_k = torch.randn(
        7, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    tail_v = torch.randn_like(tail_k)
    query = torch.randn(
        4, 16, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda")
    )
    states = workspace.states(4)
    cuda_partial_attention_into(
        query,
        KvSpan(ring_k, ring_v, 5, 9),
        KvSpan(tail_k, tail_v, 7, 3),
        states.hot,
        2,
        128**-0.5,
        workspace.max_kv_rows,
        causal=False,
    )
    idx0 = torch.arange(9, 14) % capacity
    idx1 = torch.arange(3, 10) % 7
    dense_k = torch.cat((ring_k[idx0], tail_k[idx1]), dim=0)
    dense_v = torch.cat((ring_v[idx0], tail_v[idx1]), dim=0)
    expected_output, expected_lse = _oracle(
        query, dense_k, dense_v, 2, 128**-0.5, False
    )
    torch.testing.assert_close(states.hot.output, expected_output, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(states.hot.lse, expected_lse, atol=2e-3, rtol=2e-3)
    workspace.release()


@requires_cuda
@pytest.mark.parametrize("rows", [1, 4, 5])
def test_cuda_causal_block_matches_full_oracle(rows):
    generator = torch.Generator(device="cuda").manual_seed(601 + rows)
    query = torch.randn(
        rows, 16, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    keys = torch.randn(
        rows, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    values = torch.randn_like(keys)
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda")
    )
    states = workspace.states(rows)
    cuda_partial_attention_into(
        query,
        KvSpan(keys, values, rows),
        None,
        states.block,
        2,
        128**-0.5,
        workspace.max_kv_rows,
        causal=True,
    )
    expected_output, expected_lse = _oracle(query, keys, values, 2, 128**-0.5, True)
    torch.testing.assert_close(
        states.block.output, expected_output, atol=2e-3, rtol=2e-3
    )
    torch.testing.assert_close(states.block.lse, expected_lse, atol=2e-3, rtol=2e-3)
    workspace.release()


@requires_cuda
@pytest.mark.parametrize("rows", [1, 4, 5])
def test_cuda_merge_target_path_matches_three_way_oracle(rows):
    generator = torch.Generator(device="cuda").manual_seed(701 + rows)
    query = torch.randn(
        rows, 16, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    hot_k = torch.randn(
        9, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    hot_v = torch.randn_like(hot_k)
    block_k = torch.randn(
        rows, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    block_v = torch.randn_like(block_k)
    cold_k = torch.randn(
        13, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    cold_v = torch.randn_like(cold_k)
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda")
    )
    states = workspace.states(rows)
    cuda_partial_attention_into(
        query,
        KvSpan(hot_k, hot_v, 9),
        None,
        states.hot,
        2,
        128**-0.5,
        workspace.max_kv_rows,
        causal=False,
    )
    cuda_partial_attention_into(
        query,
        KvSpan(block_k, block_v, rows),
        None,
        states.block,
        2,
        128**-0.5,
        workspace.max_kv_rows,
        causal=True,
    )
    cuda_partial_attention_into(
        query,
        KvSpan(cold_k, cold_v, 13),
        None,
        states.cold,
        2,
        128**-0.5,
        workspace.max_kv_rows,
        causal=False,
    )
    output = torch.empty(rows, 16, 128, dtype=torch.float16, device="cuda")
    merge_target_states_into(output, states)
    hot = reference_fp32_partial_attention(
        query, hot_k, hot_v, 2, 128**-0.5, causal=False
    )
    block = reference_fp32_partial_attention(
        query, block_k, block_v, 2, 128**-0.5, causal=True
    )
    cold = reference_fp32_partial_attention(
        query, cold_k, cold_v, 2, 128**-0.5, causal=False
    )
    expected = _reference_merge_target_states(hot, block, cold).half()
    torch.testing.assert_close(output, expected, atol=2e-3, rtol=2e-3)
    workspace.release()


@requires_cuda
@pytest.mark.parametrize("rows", [1, 5])
def test_cuda_merge_copies_hot_when_cold_empty(rows):
    generator = torch.Generator(device="cuda").manual_seed(801 + rows)
    query = torch.randn(
        rows, 16, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    hot_k = torch.randn(
        6, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    hot_v = torch.randn_like(hot_k)
    block_k = torch.randn(
        rows, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    block_v = torch.randn_like(block_k)
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda")
    )
    states = workspace.states(rows)
    cuda_partial_attention_into(
        query,
        KvSpan(hot_k, hot_v, 6),
        None,
        states.hot,
        2,
        128**-0.5,
        workspace.max_kv_rows,
        causal=False,
    )
    cuda_partial_attention_into(
        query,
        KvSpan(block_k, block_v, rows),
        None,
        states.block,
        2,
        128**-0.5,
        workspace.max_kv_rows,
        causal=True,
    )
    empty_partial_state_(states.cold)
    output = torch.empty(rows, 16, 128, dtype=torch.float16, device="cuda")
    merge_target_states_into(output, states)
    hot = reference_fp32_partial_attention(
        query, hot_k, hot_v, 2, 128**-0.5, causal=False
    )
    block = reference_fp32_partial_attention(
        query, block_k, block_v, 2, 128**-0.5, causal=True
    )
    cold = reference_fp32_partial_attention(
        query,
        torch.empty(0, 8, 128, dtype=torch.float16, device="cuda"),
        torch.empty(0, 8, 128, dtype=torch.float16, device="cuda"),
        2,
        128**-0.5,
        causal=False,
    )
    expected = _reference_merge_target_states(hot, block, cold).half()
    torch.testing.assert_close(output, expected, atol=2e-3, rtol=2e-3)
    workspace.release()


@requires_cuda
@pytest.mark.parametrize("target", ["query", "key", "value"])
def test_cuda_producer_rejects_nonfinite_input(target):
    query = torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda")
    keys = torch.zeros(2, 8, 128, dtype=torch.float16, device="cuda")
    values = torch.zeros_like(keys)
    tensor = {"query": query, "key": keys, "value": values}[target]
    tensor.view(-1)[0] = float("nan")
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda")
    )
    states = workspace.states(1)
    with pytest.raises(RuntimeError, match="non-finite"):
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, 2),
            None,
            states.cold,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=False,
        )
        # Pooled states latch the flag for the step-boundary drain, so the
        # rejection surfaces there rather than inside the launch.
        workspace.read_status()
    workspace.release()


@requires_cuda
def test_cuda_producer_rejects_invalid_fills():
    query = torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda")
    keys = torch.zeros(8, 8, 128, dtype=torch.float16, device="cuda")
    values = torch.zeros_like(keys)
    big_keys = torch.zeros(600, 8, 128, dtype=torch.float16, device="cuda")
    big_values = torch.zeros_like(big_keys)
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda")
    )
    states = workspace.states(1)
    with pytest.raises(ValueError, match="total fill must be"):
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, 0),
            None,
            states.cold,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=False,
        )
    with pytest.raises(ValueError, match="exceeds capacity"):
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, 9),
            None,
            states.cold,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=False,
        )
    with pytest.raises(ValueError, match="max_kv_rows"):
        cuda_partial_attention_into(
            query,
            KvSpan(big_keys, big_values, 600),
            None,
            states.cold,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=False,
        )
    workspace.release()


def test_cuda_producer_rejects_non_cuda_inputs():
    query = torch.zeros(1, 16, 128, dtype=torch.float16)
    keys = torch.zeros(2, 8, 128, dtype=torch.float16)
    values = torch.zeros_like(keys)
    workspace = _cpu_workspace()
    states = workspace.states(1)
    with pytest.raises(ValueError, match="CUDA"):
        cuda_partial_attention_into(
            query,
            KvSpan(keys, values, 2),
            None,
            states.cold,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=False,
        )
    workspace.release()


@requires_cuda
def test_warm_target_attention_kernels_compiles_variants():
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda"), num_kv_groups=2
    )
    warm_target_attention_kernels(workspace)
    generator = torch.Generator(device="cuda").manual_seed(811)
    query = torch.randn(
        1, 16, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    keys = torch.randn(
        3, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    values = torch.randn_like(keys)
    states = workspace.states(1)
    cuda_partial_attention_into(
        query,
        KvSpan(keys, values, 3),
        None,
        states.hot,
        2,
        128**-0.5,
        workspace.max_kv_rows,
        causal=False,
    )
    empty_partial_state_(states.block)
    merge_partial_states_into(states.final, states.hot, states.block)
    expected_output, expected_lse = _oracle(query, keys, values, 2, 128**-0.5, False)
    torch.testing.assert_close(
        states.final.output, expected_output, atol=2e-3, rtol=2e-3
    )
    workspace.release()


@requires_cuda
def test_cuda_validate_state_values():
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda")
    )
    states = workspace.states(2)
    empty_partial_state_(states.cold)
    validate_partial_state_values_cuda(states.cold)
    query = torch.randn(2, 16, 128, device="cuda", dtype=torch.float16)
    keys = torch.randn(4, 8, 128, device="cuda", dtype=torch.float16)
    values = torch.randn_like(keys)
    cuda_partial_attention_into(
        query,
        KvSpan(keys, values, 4),
        None,
        states.cold,
        2,
        128**-0.5,
        workspace.max_kv_rows,
        causal=False,
    )
    validate_partial_state_values_cuda(states.cold)
    states.cold.output.view(-1)[0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        validate_partial_state_values_cuda(states.cold)
    empty_partial_state_(states.hot)
    states.hot.output.view(-1)[0] = 1.0
    with pytest.raises(RuntimeError, match="non-finite"):
        validate_partial_state_values_cuda(states.hot)
    workspace.release()


@requires_cuda
def test_cuda_target_path_has_stable_allocated_bytes(monkeypatch):
    device = torch.device("cuda")
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, device, num_kv_groups=2
    )
    warm_target_attention_kernels(workspace)
    torch.cuda.synchronize()

    def _banned(*args, **kwargs):
        raise AssertionError("target path materialized tensors")

    monkeypatch.setattr(torch, "cat", _banned)
    monkeypatch.setattr(torch, "index_select", _banned)

    generator = torch.Generator(device="cuda").manual_seed(901)
    query = torch.randn(
        5, 16, 128, generator=generator, device=device, dtype=torch.float16
    )
    hot_k = torch.randn(
        8, 8, 128, generator=generator, device=device, dtype=torch.float16
    )
    hot_v = torch.randn_like(hot_k)
    block_k = torch.randn(
        5, 8, 128, generator=generator, device=device, dtype=torch.float16
    )
    block_v = torch.randn_like(block_k)
    cold_k = torch.randn(
        16, 8, 128, generator=generator, device=device, dtype=torch.float16
    )
    cold_v = torch.randn_like(cold_k)
    output = torch.empty(5, 16, 128, dtype=torch.float16, device=device)

    baseline = torch.cuda.memory_allocated()
    for _ in range(20):
        states = workspace.states(5)
        cuda_partial_attention_into(
            query,
            KvSpan(hot_k, hot_v, 8),
            KvSpan(block_k[:4], block_v[:4], 4),
            states.hot,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=False,
        )
        cuda_partial_attention_into(
            query,
            KvSpan(block_k, block_v, 5),
            None,
            states.block,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=True,
        )
        cuda_partial_attention_into(
            query,
            KvSpan(cold_k, cold_v, 16),
            None,
            states.cold,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=False,
        )
        merge_target_states_into(output, states)
        validate_partial_state_values_cuda(states.final)
        workspace.release()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == baseline


def test_production_target_path_avoids_allocating_ops():
    import vllm.v1.attention.backends.swap_attn.partial_attention as module

    tree = ast.parse(inspect.getsource(module))
    banned = {"softmax", "einsum", "empty", "zeros"}
    targets = {
        "cuda_partial_attention_into",
        "merge_partial_states_into",
        "merge_target_states_into",
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in targets:
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            if not isinstance(func, ast.Attribute):
                continue
            if func.attr == "float":
                raise AssertionError(f"{node.name}() casts with .float()")
            torch_called = (
                func.attr in banned
                and isinstance(func.value, ast.Name)
                and func.value.id == "torch"
            )
            if torch_called:
                raise AssertionError(f"{node.name}() calls torch.{func.attr}")


def test_reference_oracle_not_imported_by_production():
    root = Path(vllm.__file__).resolve().parent
    oracle_name = "reference_fp32_partial_attention"
    production_imports = set()
    for path in root.rglob("*.py"):
        if path.name == "partial_attention.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if "partial_attention" not in text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if any(alias.name == oracle_name for alias in node.names):
                    production_imports.add(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.endswith(oracle_name):
                        production_imports.add(alias.name)
    if reference_fp32_partial_attention.__module__ in production_imports:
        raise AssertionError("reference partial attention imported by production")


# ---------------------------------------------------------------------------
# Task 6 Step 1: exact `_target_partial_attention()` segmented outputs
# ---------------------------------------------------------------------------


def _make_target_impl(monkeypatch):
    """A SwapAttentionImpl instance with Qwen3-0.6B Q/KV/head dims."""
    from vllm.v1.attention.backends.swap_attn.impl import SwapAttentionImpl

    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    impl.scale = 128**-0.5
    impl.num_heads = 16
    impl.num_kv_heads = 8
    return impl


def _make_target_runtime(
    backend: str, l1: int, l2: int, l3: int, max_draft_tokens: int = 0
):
    """Build an allocated runtime with known tier budgets on CUDA."""
    from vllm.v1.attention.backends.swap_attn.config import (
        SwapAttentionConfig,
    )
    from vllm.v1.attention.backends.swap_attn.model_contract import (
        Qwen3ModelContract,
    )
    from vllm.v1.attention.backends.swap_attn.runtime import (
        SwapAttentionRuntime,
    )

    config = SwapAttentionConfig(
        policy="full",
        l1_budget=l1,
        l2_budget=l2,
        l3_budget=l3,
        num_sink_tokens=2,
        l3_backend=backend,
    )
    config.validate()
    runtime = SwapAttentionRuntime(
        2, config, max_draft_tokens=max_draft_tokens, metrics_enabled=True
    )
    topology = None
    if backend == "cpu_sync":
        from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
            CpuTopology,
        )

        topology = CpuTopology(
            requested_threads=1,
            resolved_threads=1,
            resolved_cpu_ids=(0,),
            gpu_pci_bus_id="0000:01:00.0",
            gpu_numa_node=0,
            affinity_pinned=True,
            warnings=(),
            fallback_kind="none",
        )
    contract = Qwen3ModelContract(
        model_path="/fake/Model/Qwen3-0.6B",
        config_sha256="0" * 64,
        resolved_config=(
            ("num_hidden_layers", 28),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 8),
            ("head_dim", 128),
        ),
        projection_shapes=(),
    )
    runtime.initialize_pool(
        contract=contract,
        active_layers=["layer_0"],
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=topology,
    )
    return runtime


def _fill_tier_known(runtime, req_id, layer_name, l1_count, l2_count, l3_count, marker):
    """Fill L1 and the cold arena (plus the CPU L2 replica) with
    row-distinct values and bind the scan descriptors."""
    slot, li = runtime._resolve(req_id, layer_name)
    l2_budget = runtime.config.l2_budget
    l1_k = runtime._pools["l1_k"][li, slot]
    cold_k = runtime._pools["cold_k"][li, slot]
    cold_v = runtime._pools["cold_v"][li, slot]
    for row in range(l1_count):
        value = marker + (row + 1) * 0.01
        l1_k[row].fill_(value)
    for row in range(l2_count):
        value = marker + (row + 1) * 0.01
        cold_k[row].fill_(value)
        cold_v[row].fill_(value)
    for row in range(l3_count):
        value = marker + (row + 1) * 0.01
        cold_k[l2_budget + row].fill_(value)
        cold_v[l2_budget + row].fill_(value)
    if "l2_replica_k" in runtime._pools:
        replica_k = runtime._pools["l2_replica_k"][li, slot]
        replica_v = runtime._pools["l2_replica_v"][li, slot]
        for row in range(l2_count):
            value = marker + (row + 1) * 0.01
            replica_k[row].fill_(value)
            replica_v[row].fill_(value)
    l2_scan = runtime._pools["l2_scan"][li, slot]
    l3_scan = runtime._pools["l3_scan"][li, slot]
    l2_scan[:l2_count].copy_(
        torch.arange(l2_count, dtype=torch.int64, device=l2_scan.device)
    )
    l3_scan[:l3_count].copy_(
        torch.arange(
            l2_budget, l2_budget + l3_count, dtype=torch.int64, device=l3_scan.device
        )
    )
    runtime.set_l1_fill(req_id, layer_name, l1_count)
    runtime.set_l2_fill(req_id, layer_name, l2_count)
    runtime.set_l3_fill(req_id, layer_name, l3_count)
    runtime.set_l1_start(req_id, layer_name, 0)


def _cold_rows(span, fill):
    """Read the filled logical rows of a cold span (arena-indexed or dense)."""
    if span.indices is not None:
        indices = span.indices[:fill]
        if indices.device != span.keys.device:
            indices = indices.to(span.keys.device)
        return span.keys[indices]
    return span.keys[:fill]


@requires_cuda
@pytest.mark.parametrize("backend", ["gpu_sync", "cpu_sync"])
def test_target_partial_attention_matches_union_oracle(backend):
    l1, l2, l3 = 4, 8, 12
    runtime = _make_target_runtime(backend, l1, l2, l3)
    try:
        runtime.add_request("r")
        layer_name = "layer_0"
        _fill_tier_known(runtime, "r", layer_name, 4, 8, 12, marker=1.0)
        state = runtime.require_layer_state("r", layer_name)

        impl = _make_target_impl(None)
        generator = torch.Generator(device="cuda").manual_seed(17)
        query_block = torch.randn(
            1, 16, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        key_block = torch.randn(
            1, 8, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        value_block = torch.randn_like(key_block)
        output_block = torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda")

        impl._target_partial_attention(
            runtime,
            state,
            "r",
            layer_name,
            query_block,
            key_block,
            value_block,
            output_block,
        )
        torch.cuda.synchronize()

        # Independent full-FP32 union oracle in chronological order:
        # L2 (oldest) -> L3 -> L1 -> current block.
        union_k = torch.cat(
            [
                _cold_rows(state.l2_span, 8).float(),
                _cold_rows(state.l3_span, 12).float().cuda(),
                state.l1_span.keys[:4].float(),
                key_block.float(),
            ],
            dim=0,
        )
        union_v = torch.cat(
            [
                _cold_rows(state.l2_span, 8).float(),
                _cold_rows(state.l3_span, 12).float().cuda(),
                state.l1_span.values[:4].float(),
                value_block.float(),
            ],
            dim=0,
        )
        oracle_out, _ = _oracle(
            query_block, union_k, union_v, 2, 128**-0.5, causal=False
        )
        torch.testing.assert_close(
            output_block, oracle_out.half(), atol=2e-3, rtol=2e-3
        )
    finally:
        runtime.close()


@requires_cuda
@pytest.mark.parametrize("backend", ["gpu_sync", "cpu_sync"])
def test_target_partial_attention_l3_empty(backend):
    l1, l2, l3 = 4, 8, 12
    runtime = _make_target_runtime(backend, l1, l2, l3)
    try:
        runtime.add_request("r")
        layer_name = "layer_0"
        _fill_tier_known(runtime, "r", layer_name, 3, 5, 0, marker=2.0)
        state = runtime.require_layer_state("r", layer_name)

        impl = _make_target_impl(None)
        generator = torch.Generator(device="cuda").manual_seed(23)
        query_block = torch.randn(
            1, 16, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        key_block = torch.randn(
            1, 8, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        value_block = torch.randn_like(key_block)
        output_block = torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda")

        impl._target_partial_attention(
            runtime,
            state,
            "r",
            layer_name,
            query_block,
            key_block,
            value_block,
            output_block,
        )
        torch.cuda.synchronize()

        # L3 is empty here, so the chronological union is L2 -> L1 -> block.
        union_k = torch.cat(
            [
                _cold_rows(state.l2_span, 5).float(),
                state.l1_span.keys[:3].float(),
                key_block.float(),
            ],
            dim=0,
        )
        union_v = torch.cat(
            [
                _cold_rows(state.l2_span, 5).float(),
                state.l1_span.values[:3].float(),
                value_block.float(),
            ],
            dim=0,
        )
        oracle_out, _ = _oracle(
            query_block, union_k, union_v, 2, 128**-0.5, causal=False
        )
        torch.testing.assert_close(
            output_block, oracle_out.half(), atol=2e-3, rtol=2e-3
        )
    finally:
        runtime.close()


@requires_cuda
@pytest.mark.parametrize("backend", ["gpu_sync", "cpu_sync"])
def test_target_partial_attention_l2_partially_filled(backend):
    l1, l2, l3 = 4, 8, 12
    runtime = _make_target_runtime(backend, l1, l2, l3)
    try:
        runtime.add_request("r")
        layer_name = "layer_0"
        # L2 partially filled (3 < 8), L3 non-empty.
        _fill_tier_known(runtime, "r", layer_name, 4, 3, 6, marker=3.0)
        state = runtime.require_layer_state("r", layer_name)

        impl = _make_target_impl(None)
        generator = torch.Generator(device="cuda").manual_seed(29)
        query_block = torch.randn(
            1, 16, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        key_block = torch.randn(
            1, 8, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        value_block = torch.randn_like(key_block)
        output_block = torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda")

        impl._target_partial_attention(
            runtime,
            state,
            "r",
            layer_name,
            query_block,
            key_block,
            value_block,
            output_block,
        )
        torch.cuda.synchronize()

        # L2 partially filled (3 rows), L3 has 6 rows: union is
        # L2 -> L3 -> L1 -> block in chronological order.
        union_k = torch.cat(
            [
                _cold_rows(state.l2_span, 3).float(),
                _cold_rows(state.l3_span, 6).float().cuda(),
                state.l1_span.keys[:4].float(),
                key_block.float(),
            ],
            dim=0,
        )
        union_v = torch.cat(
            [
                _cold_rows(state.l2_span, 3).float(),
                _cold_rows(state.l3_span, 6).float().cuda(),
                state.l1_span.values[:4].float(),
                value_block.float(),
            ],
            dim=0,
        )
        oracle_out, _ = _oracle(
            query_block, union_k, union_v, 2, 128**-0.5, causal=False
        )
        torch.testing.assert_close(
            output_block, oracle_out.half(), atol=2e-3, rtol=2e-3
        )
    finally:
        runtime.close()


def test_impl_ast_rejects_legacy_attention_helpers():
    """AST gate: impl.py must not import or call legacy dense helpers."""
    impl_path = Path(vllm.__file__).parent / ("v1/attention/backends/swap_attn/impl.py")
    tree = ast.parse(impl_path.read_text(encoding="utf-8"))
    forbidden = {
        "dense_decode_attention",
        "score_keys",
        "select_with_sink",
        "complement_indices",
        "gather_paged_kv",
    }
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
    present = sorted(forbidden & used)
    assert not present, f"impl.py still references legacy helpers: {present}"


@requires_cuda
@pytest.mark.parametrize("backend", ["gpu_sync", "cpu_sync"])
def test_target_partial_attention_k4_rows(backend):
    """K=4 gate: the exact split helper supports four target rows."""
    l1, l2, l3 = 4, 8, 12
    # Dynamic-K: four target rows require the draft runtime
    # (max_target_rows = max_draft_tokens + 1).
    runtime = _make_target_runtime(backend, l1, l2, l3, max_draft_tokens=3)
    try:
        runtime.add_request("r")
        layer_name = "layer_0"
        _fill_tier_known(runtime, "r", layer_name, 4, 8, 12, marker=4.0)
        state = runtime.require_layer_state("r", layer_name)

        impl = _make_target_impl(None)
        generator = torch.Generator(device="cuda").manual_seed(41)
        query_block = torch.randn(
            4, 16, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        key_block = torch.randn(
            4, 8, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        value_block = torch.randn_like(key_block)
        output_block = torch.zeros(4, 16, 128, dtype=torch.float16, device="cuda")

        impl._target_partial_attention(
            runtime,
            state,
            "r",
            layer_name,
            query_block,
            key_block,
            value_block,
            output_block,
        )
        torch.cuda.synchronize()
        assert output_block.shape == (4, 16, 128)
        assert torch.isfinite(output_block).all()
        assert not torch.allclose(output_block, torch.zeros_like(output_block))
    finally:
        runtime.close()


@requires_cuda
def test_indexed_span_matches_dense_bits_after_shuffle():
    """Shuffled physical rows in logical order must match dense bits."""
    import torch

    from vllm.v1.attention.backends.swap_attn.partial_attention import (
        KvSpan,
        cuda_partial_attention_into,
        reference_fp32_partial_attention,
    )

    g = torch.Generator(device="cuda").manual_seed(11)
    rows, kv_heads, head_dim = 8, 8, 128
    query = torch.randn(3, 16, head_dim, generator=g, device="cuda").half()
    keys = torch.randn(rows, kv_heads, head_dim, generator=g, device="cuda").half()
    values = torch.randn_like(keys)
    permutation = torch.randperm(rows, generator=g, device="cuda")
    logical_order = torch.argsort(permutation)
    indices = torch.gather(permutation, 0, logical_order)

    dense = reference_fp32_partial_attention(
        query, keys, values, 2, 128**-0.5, causal=False
    )
    state = PartialAttentionState(
        output=torch.zeros(3, 16, head_dim, dtype=torch.float32, device="cuda"),
        lse=torch.zeros(16, 3, dtype=torch.float32, device="cuda"),
        status=torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    shuffled = torch.empty_like(keys)
    for i, src in enumerate(indices.tolist()):
        shuffled[i].copy_(keys[src])
    shuffled_v = torch.empty_like(values)
    for i, src in enumerate(indices.tolist()):
        shuffled_v[i].copy_(values[src])
    cuda_partial_attention_into(
        query,
        KvSpan(shuffled, shuffled_v, rows, indices=indices),
        None,
        state,
        2,
        128**-0.5,
        16,
        causal=False,
    )
    torch.testing.assert_close(state.output, dense.output, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(state.lse, dense.lse, atol=2e-3, rtol=2e-3)


@requires_cuda
def test_indexed_two_span_l2_then_l1_ring():
    """L2 arena rows (indexed) followed by the L1 ring (ring-mapped)."""
    import torch

    from vllm.v1.attention.backends.swap_attn.partial_attention import (
        KvSpan,
        cuda_partial_attention_into,
        reference_fp32_partial_attention,
    )

    g = torch.Generator(device="cuda").manual_seed(12)
    head_dim = 128
    query = torch.randn(2, 16, head_dim, generator=g, device="cuda").half()
    arena = torch.randn(10, 8, head_dim, generator=g, device="cuda").half()
    arena_v = torch.randn_like(arena)
    l1 = torch.randn(6, 8, head_dim, generator=g, device="cuda").half()
    l1_v = torch.randn_like(l1)
    # Arena L2 rows [0, 3) in logical order, physically scattered.
    arena_perm = torch.tensor([5, 1, 8], dtype=torch.int64, device="cuda")
    dense_cold = arena[arena_perm]
    dense_cold_v = arena_v[arena_perm]
    dense = torch.cat([dense_cold, l1[2:5]], dim=0)
    dense_v = torch.cat([dense_cold_v, l1_v[2:5]], dim=0)
    expected = reference_fp32_partial_attention(
        query, dense, dense_v, 2, 128**-0.5, causal=False
    )
    state = PartialAttentionState(
        output=torch.zeros(2, 16, head_dim, dtype=torch.float32, device="cuda"),
        lse=torch.zeros(16, 2, dtype=torch.float32, device="cuda"),
        status=torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    cuda_partial_attention_into(
        query,
        KvSpan(arena, arena_v, 3, indices=arena_perm),
        KvSpan(l1, l1_v, 3, start=2),
        state,
        2,
        128**-0.5,
        16,
        causal=False,
    )
    torch.testing.assert_close(state.output, expected.output, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(state.lse, expected.lse, atol=2e-3, rtol=2e-3)


# Batched rows-path fixture: per-row fills and ring starts, plus one shuffled
# int64 arena table per span whose slices no ring mapping can express.
_ROWS_FILLS0 = (4, 6, 3, 7, 5)
_ROWS_FILLS1 = (3, 5, 2, 7, 4)
_ROWS_STARTS0 = (2, 0, 9, 4, 7)
_ROWS_STARTS1 = (1, 6, 0, 3, 7)
_ROWS_CAPACITY0 = 12
_ROWS_CAPACITY1 = 8


def _rows_empty_state(count, heads, head_dim):
    return PartialAttentionState(
        output=torch.zeros(count, heads, head_dim, dtype=torch.float32, device="cuda"),
        lse=torch.zeros(heads, count, dtype=torch.float32, device="cuda"),
        status=torch.zeros(1, dtype=torch.int32, device="cuda"),
    )


def _rows_span_fixture(rows, generator):
    """Concrete spans for the rows path: one ring slab and one arena per span.

    ``span0``/``span1`` each own a dense ring slab with per-slot capacity
    ``_ROWS_CAPACITY*``, plus an arena addressed by a single shuffled int64
    table shared by every row; ``indices_base`` selects each row's slice. The
    arenas carry real K/V for the shuffled rows, so indexing is the only way to
    reach a row's physical rows.
    """
    device = "cuda"
    head_dim, heads, kv_heads = 128, 16, 8
    cap0, cap1 = _ROWS_CAPACITY0, _ROWS_CAPACITY1
    fills0 = list(_ROWS_FILLS0)[:rows]
    fills1 = list(_ROWS_FILLS1)[:rows]
    starts0 = list(_ROWS_STARTS0)[:rows]
    starts1 = list(_ROWS_STARTS1)[:rows]

    def arena(arena_rows, fills):
        """Shared int64 table whose every row slice is a non-cyclic draw.

        The ring mapping can only reach a ``fill``-row cyclic interval of the
        arena, so a slice that is not one proves the comparison really needs
        the int64 table rather than a respelling of ``base + (start + logical)
        % capacity``.
        """
        table = torch.empty(sum(fills), dtype=torch.int64, device=device)
        offsets, cursor = [], 0
        for fill in fills:
            while True:
                draw = torch.randperm(
                    arena_rows, generator=generator, device=device
                )[:fill]
                if fill < 2:
                    break
                deltas = ((draw - draw[0]) % arena_rows).sort().values
                if not torch.equal(deltas, torch.arange(fill, device=device)):
                    break
            table[cursor : cursor + fill] = draw
            offsets.append(cursor)
            cursor += fill
        return table, torch.tensor(offsets, dtype=torch.int32, device=device)

    def slab(slots, capacity):
        key = torch.randn(
            slots * capacity, kv_heads, head_dim, generator=generator, device=device
        ).half()
        return key, torch.randn_like(key)

    arena_rows0, arena_rows1 = sum(fills0) + 5, sum(fills1) + 5
    ring0_k, ring0_v = slab(rows, cap0)
    ring1_k, ring1_v = slab(rows, cap1)
    arena0_k, arena0_v = slab(1, arena_rows0)
    arena1_k, arena1_v = slab(1, arena_rows1)
    scan0, ibase0 = arena(arena_rows0, fills0)
    scan1, ibase1 = arena(arena_rows1, fills1)
    ring_bases0 = torch.arange(rows, dtype=torch.int32, device=device) * cap0
    ring_bases1 = torch.arange(rows, dtype=torch.int32, device=device) * cap1
    return SimpleNamespace(
        rows=rows,
        heads=heads,
        head_dim=head_dim,
        num_kv_groups=2,
        scale=head_dim**-0.5,
        cap0=cap0,
        cap1=cap1,
        arena_rows0=arena_rows0,
        arena_rows1=arena_rows1,
        max_kv_rows=512,
        max_total_fill=max(fills0) + max(fills1),
        query=torch.randn(
            rows, heads, head_dim, generator=generator, device=device
        ).half(),
        causal_limit=torch.full((rows,), -1, dtype=torch.int32, device=device),
        fills0=fills0,
        fills1=fills1,
        fill0=torch.tensor(fills0, dtype=torch.int32, device=device),
        fill1=torch.tensor(fills1, dtype=torch.int32, device=device),
        start0=torch.tensor(starts0, dtype=torch.int32, device=device),
        start1=torch.tensor(starts1, dtype=torch.int32, device=device),
        base0=ring_bases0,
        base1=ring_bases1,
        ibase0=ibase0,
        ibase1=ibase1,
        scan0=scan0,
        scan1=scan1,
        ring0_k=ring0_k,
        ring0_v=ring0_v,
        ring1_k=ring1_k,
        ring1_v=ring1_v,
        arena0_k=arena0_k,
        arena0_v=arena0_v,
        arena1_k=arena1_k,
        arena1_v=arena1_v,
    )


def _assert_arena_slices_need_indices(scan, fills, capacity, ibase):
    """Guard the premise: no row's arena rows are a cyclic interval.

    The ring mapping can only reach a ``fill``-row cyclic interval of the
    physical capacity, so a slice that is not one proves the comparison needs
    the int64 table. Single-row slices are trivially cyclic; the fixture only
    guarantees the property for ``fill >= 2``.
    """
    for index, fill in enumerate(fills):
        if fill < 2:
            continue
        cursor = int(ibase[index])
        physical = scan[cursor : cursor + fill]
        deltas = ((physical - physical[0]) % capacity).sort().values
        assert not torch.equal(
            deltas, torch.arange(fill, device=physical.device)
        ), "arena slice is a cyclic interval the ring mapping could express"


def _batched_rows_state(case, *, span0_indices, span1_indices):
    from vllm.v1.attention.backends.swap_attn.partial_attention import (
        BatchedSpan,
        cuda_partial_attention_rows_into,
    )

    state = _rows_empty_state(case.rows, case.heads, case.head_dim)
    cuda_partial_attention_rows_into(
        case.query,
        BatchedSpan(
            case.arena0_k if span0_indices else case.ring0_k,
            case.arena0_v if span0_indices else case.ring0_v,
            case.arena_rows0 if span0_indices else case.cap0,
            case.base0,
            case.start0,
            case.fill0,
            indices=case.scan0 if span0_indices else None,
            indices_base=case.ibase0 if span0_indices else None,
        ),
        BatchedSpan(
            case.arena1_k if span1_indices else case.ring1_k,
            case.arena1_v if span1_indices else case.ring1_v,
            case.arena_rows1 if span1_indices else case.cap1,
            case.base1,
            case.start1,
            case.fill1,
            indices=case.scan1 if span1_indices else None,
            indices_base=case.ibase1 if span1_indices else None,
        ),
        state,
        case.num_kv_groups,
        case.scale,
        case.max_kv_rows,
        case.max_total_fill,
        causal_limit=case.causal_limit,
    )
    return state


def _per_row_state(case, *, span0_indices, span1_indices):
    """Run the same rows one at a time through the per-row entry point."""
    from vllm.v1.attention.backends.swap_attn.partial_attention import (
        KvSpan,
        cuda_partial_attention_into,
    )

    per_row = _rows_empty_state(case.rows, case.heads, case.head_dim)
    for index in range(case.rows):
        base0, base1 = int(case.base0[index]), int(case.base1[index])
        fill0, fill1 = int(case.fill0[index]), int(case.fill1[index])
        ibase0, ibase1 = int(case.ibase0[index]), int(case.ibase1[index])
        span0 = (
            KvSpan(
                case.arena0_k,
                case.arena0_v,
                fill0,
                indices=case.scan0[ibase0 : ibase0 + fill0],
            )
            if span0_indices
            else KvSpan(
                case.ring0_k[base0 : base0 + case.cap0],
                case.ring0_v[base0 : base0 + case.cap0],
                fill0,
                int(case.start0[index]),
            )
        )
        span1 = (
            KvSpan(
                case.arena1_k,
                case.arena1_v,
                fill1,
                indices=case.scan1[ibase1 : ibase1 + fill1],
            )
            if span1_indices
            else KvSpan(
                case.ring1_k[base1 : base1 + case.cap1],
                case.ring1_v[base1 : base1 + case.cap1],
                fill1,
                int(case.start1[index]),
            )
        )
        state = _rows_empty_state(1, case.heads, case.head_dim)
        cuda_partial_attention_into(
            case.query[index : index + 1],
            span0,
            span1,
            state,
            case.num_kv_groups,
            case.scale,
            case.max_kv_rows,
            causal=False,
        )
        per_row.output[index] = state.output[0]
        per_row.lse[:, index] = state.lse[:, 0]
    return per_row


@requires_cuda
@pytest.mark.parametrize("rows", [1, 3, 5])
def test_rows_kernel_indices_plane_matches_per_row_bits(rows):
    """A shared int64 arena table must let the batched rows launch reproduce
    the per-row ``KvSpan.indices`` calls bit for bit.

    The arena slices are random physical rows, so no ``base + (start + logical)
    % capacity`` mapping reaches them; only the shared table plus each row's
    ``indices_base`` offset can.
    """
    generator = torch.Generator(device="cuda").manual_seed(1301 + rows)
    case = _rows_span_fixture(rows, generator)
    _assert_arena_slices_need_indices(
        case.scan0, case.fills0, case.arena_rows0, case.ibase0
    )
    _assert_arena_slices_need_indices(
        case.scan1, case.fills1, case.arena_rows1, case.ibase1
    )

    for span0_indices, span1_indices in ((True, False), (False, True), (True, True)):
        batched = _batched_rows_state(
            case, span0_indices=span0_indices, span1_indices=span1_indices
        )
        per_row = _per_row_state(
            case, span0_indices=span0_indices, span1_indices=span1_indices
        )
        assert torch.equal(batched.output, per_row.output), (
            f"rows={rows} span0_indices={span0_indices} "
            f"span1_indices={span1_indices}: output differs"
        )
        assert torch.equal(batched.lse, per_row.lse), (
            f"rows={rows} span0_indices={span0_indices} "
            f"span1_indices={span1_indices}: lse differs"
        )


@requires_cuda
@pytest.mark.parametrize("rows", [1, 3, 5])
def test_rows_kernel_without_indices_matches_per_row_bits(rows):
    """Ring-mapped spans must keep the rows path bit-identical to per-row."""
    generator = torch.Generator(device="cuda").manual_seed(1301 + rows)
    case = _rows_span_fixture(rows, generator)
    batched = _batched_rows_state(case, span0_indices=False, span1_indices=False)
    per_row = _per_row_state(case, span0_indices=False, span1_indices=False)
    assert torch.equal(batched.output, per_row.output)
    assert torch.equal(batched.lse, per_row.lse)


@requires_cuda
@pytest.mark.parametrize("rows", [64, 256])
def test_cpu_partial_matches_cuda_within_documented_ulp_bound(rows):
    """The CPU C++ partial kernel and the Triton kernel agree within the
    documented ULP bound (Subproject D gate, Path A).

    The two kernels are not bit-identical: the Triton lowering uses a
    butterfly-tree 128-dim dot, ``ex2.approx(x*log2e)`` (hardware SFU) for
    ``exp``, and the ``__nv_logf`` polynomial for ``log``, while the CPU
    kernel uses sequential sums and ``std::exp``/``std::log``. Probe-measured
    over 32 random grids: output max abs 1.2e-07 / max rel 3.2e-04; LSE max
    abs 1.5e-02 / max rel 3.1e-03. The bounds below include ~2-3x margin.
    """
    torch.manual_seed(7)
    query = torch.randn(1, 16, 128, dtype=torch.float16, device="cuda") * 0.2
    keys = torch.randn(rows, 8, 128, dtype=torch.float16, device="cuda") * 0.2
    values = torch.randn(rows, 8, 128, dtype=torch.float16, device="cuda")
    scale = 128**-0.5
    workspace = allocate_target_attention_workspace(
        1, rows, 16, 128, torch.device("cuda")
    )
    states = workspace.states(1)
    cuda_partial_attention_into(
        query,
        KvSpan(keys, values, rows),
        None,
        states.cold,
        2,
        scale,
        workspace.max_kv_rows,
        causal=False,
    )
    torch.cuda.synchronize()
    gpu_out = states.cold.output[0].clone().cpu()
    gpu_lse = states.cold.lse[:, 0].clone().cpu()
    workspace.release()

    out = torch.zeros(1, 16, 128, dtype=torch.float32)
    lse = torch.zeros(16, 1, dtype=torch.float32)
    torch.ops._C.swapatt_cpu_partial_attention(
        query.cpu().contiguous(),
        keys.cpu().contiguous(),
        values.cpu().contiguous(),
        out,
        lse,
        rows,
        scale,
        2,
        0,
        16,
    )
    torch.testing.assert_close(gpu_out, out[0], atol=2e-6, rtol=1e-3)
    torch.testing.assert_close(gpu_lse, lse[:, 0], atol=3e-2, rtol=1e-2)


def _nonzero_query(rows: int = 1) -> torch.Tensor:
    """A query whose softmax denominator overflows, tripping the status flag."""
    query = torch.zeros(rows, 16, 128, dtype=torch.float16, device="cuda")
    query.view(-1)[0] = float("nan")
    return query


def _dense_span(rows: int = 2) -> "KvSpan":
    keys = torch.zeros(rows, 8, 128, dtype=torch.float16, device="cuda")
    return KvSpan(keys, torch.zeros_like(keys), rows)


@requires_cuda
def test_pooled_status_latches_until_the_step_boundary_drains_it(monkeypatch):
    """One readback per step replaces one device sync per launch.

    The flag has to survive until the drain, and the drain has to clear it so
    the next step starts clean -- clearing it per launch is what made the check
    a sync in the hot path, and *not* clearing it would let a later launch hide
    an earlier failure.
    """
    monkeypatch.setattr(
        "vllm.v1.attention.backends.swap_attn.partial_attention"
        "._PARTIAL_STATUS_CHECK",
        True,
    )
    workspace = allocate_target_attention_workspace(
        5, 512, 16, 128, torch.device("cuda")
    )
    states = workspace.states(1)
    try:
        cuda_partial_attention_into(
            _nonzero_query(),
            _dense_span(),
            None,
            states.cold,
            2,
            128**-0.5,
            workspace.max_kv_rows,
            causal=False,
        )
        assert not states.cold.is_empty
        # The failure is latched, not raised per launch.
        assert int(states.cold.status.item()) == 1

        # Re-arming a *different* pooled state must not discard the latch.
        empty_partial_state_(states.block)
        assert int(states.cold.status.item()) == 1

        with pytest.raises(RuntimeError, match="non-finite"):
            workspace.read_status()
        # A failed drain keeps the latch rather than silently re-arming it.
        with pytest.raises(RuntimeError, match="non-finite"):
            workspace.read_status()

        states.cold.status.zero_()
        workspace.read_status()
    finally:
        workspace.release()


@requires_cuda
def test_unpooled_state_keeps_the_per_launch_check(monkeypatch):
    """States outside a pooled workspace still fail at the launch itself."""
    monkeypatch.setattr(
        "vllm.v1.attention.backends.swap_attn.partial_attention"
        "._PARTIAL_STATUS_CHECK",
        True,
    )
    state = PartialAttentionState(
        output=torch.empty(1, 16, 128, dtype=torch.float32, device="cuda"),
        lse=torch.empty(16, 1, dtype=torch.float32, device="cuda"),
        status=torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    assert not state.status_deferred
    with pytest.raises(RuntimeError, match="non-finite"):
        cuda_partial_attention_into(
            _nonzero_query(),
            _dense_span(),
            None,
            state,
            2,
            128**-0.5,
            512,
            causal=False,
        )
