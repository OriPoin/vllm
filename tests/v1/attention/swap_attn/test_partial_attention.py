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
