# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the deterministic CPU FP32 partial-attention producer.

The CPU producer must be allocation-free and deterministic: every
(target_row, query_head) work unit is owned by exactly one worker and
traverses its complete mapped KV head in increasing row order, so disjoint
work ranges over the same buffers produce bit-identical partial states.
"""

import ast
import inspect
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
    cpu_partial_attention,
)

_NATIVE_OP = torch.ops._C.swapatt_cpu_partial_attention


def _head_oracle(query, keys, values, groups, scale):
    rows, heads, head_dim = query.shape
    output = torch.empty(rows, heads, head_dim, dtype=torch.float32)
    lse = torch.empty(heads, rows, dtype=torch.float32)
    for row in range(rows):
        for q_head in range(heads):
            kv_head = q_head // groups
            logits = []
            for token in range(keys.shape[0]):
                logits.append(
                    torch.dot(
                        query[row, q_head].float(),
                        keys[token, kv_head].float(),
                    ) * scale
                )
            stacked = torch.stack(logits)
            weights = torch.softmax(stacked, dim=0)
            output[row, q_head] = torch.sum(
                weights[:, None] * values[:, kv_head].float(), dim=0
            )
            lse[q_head, row] = torch.logsumexp(stacked, dim=0)
    return output, lse


@pytest.mark.parametrize("rows", [1, 4, 5])
@pytest.mark.parametrize("l3_fill", [1, 7, 512])
def test_cpu_partial_matches_independent_fp32_oracle(rows, l3_fill):
    generator = torch.Generator().manual_seed(123 + rows + l3_fill)
    query = torch.randn(rows, 16, 128, generator=generator).half()
    keys = torch.randn(l3_fill, 8, 128, generator=generator).half()
    values = torch.randn(l3_fill, 8, 128, generator=generator).half()
    output = torch.empty(rows, 16, 128, dtype=torch.float32)
    lse = torch.empty(16, rows, dtype=torch.float32)
    cpu_partial_attention(
        query,
        keys,
        values,
        l3_fill,
        2,
        128**-0.5,
        output,
        lse,
        range(rows * 16),
    )
    expected_output, expected_lse = _head_oracle(
        query, keys, values, 2, 128**-0.5
    )
    torch.testing.assert_close(output, expected_output, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, expected_lse, atol=1e-5, rtol=1e-5)


def test_static_shards_equal_single_range():
    generator = torch.Generator().manual_seed(207)
    query = torch.randn(4, 16, 128, generator=generator).half()
    keys = torch.randn(19, 8, 128, generator=generator).half()
    values = torch.randn(19, 8, 128, generator=generator).half()
    single_o = torch.empty(4, 16, 128, dtype=torch.float32)
    single_lse = torch.empty(16, 4, dtype=torch.float32)
    shard_o = torch.empty_like(single_o)
    shard_lse = torch.empty_like(single_lse)
    cpu_partial_attention(
        query, keys, values, keys.shape[0], 2, 128**-0.5,
        single_o, single_lse, range(64),
    )
    for start, end in ((0, 11), (11, 31), (31, 50), (50, 64)):
        cpu_partial_attention(
            query, keys, values, keys.shape[0], 2, 128**-0.5,
            shard_o, shard_lse, range(start, end),
        )
    assert torch.equal(shard_o, single_o)
    assert torch.equal(shard_lse, single_lse)


def test_cpu_partial_rejects_nonfinite_query():
    query = torch.zeros(1, 16, 128, dtype=torch.float16)
    query[0, 0, 0] = torch.inf
    keys = torch.zeros(1, 8, 128, dtype=torch.float16)
    values = torch.zeros_like(keys)
    with pytest.raises(RuntimeError, match="non-finite"):
        cpu_partial_attention(
            query,
            keys,
            values,
            1,
            2,
            128**-0.5,
            torch.empty(1, 16, 128),
            torch.empty(16, 1),
            range(16),
        )


def test_cpu_partial_zero_fill_native_sentinel():
    generator = torch.Generator().manual_seed(401)
    query = torch.randn(1, 16, 128, generator=generator).half()
    keys = torch.randn(8, 8, 128, generator=generator).half()
    values = torch.randn(8, 8, 128, generator=generator).half()
    output = torch.full((1, 16, 128), 7.0, dtype=torch.float32)
    lse = torch.full((16, 1), 7.0, dtype=torch.float32)
    _NATIVE_OP(
        query, keys, values, output, lse,
        0, 128**-0.5, 2, 0, 16,
    )
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.isneginf(lse).all()


def test_cpu_partial_threaded_disjoint_ranges():
    generator = torch.Generator().manual_seed(311)
    query = torch.randn(4, 16, 128, generator=generator).half()
    keys = torch.randn(23, 8, 128, generator=generator).half()
    values = torch.randn(23, 8, 128, generator=generator).half()
    single_o = torch.empty(4, 16, 128, dtype=torch.float32)
    single_lse = torch.empty(16, 4, dtype=torch.float32)
    cpu_partial_attention(
        query, keys, values, keys.shape[0], 2, 128**-0.5,
        single_o, single_lse, range(64),
    )
    shard_o = torch.empty_like(single_o)
    shard_lse = torch.empty_like(single_lse)
    bounds = ((0, 16), (16, 32), (32, 48), (48, 64))
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(
                cpu_partial_attention,
                query,
                keys,
                values,
                keys.shape[0],
                2,
                128**-0.5,
                shard_o,
                shard_lse,
                range(start, end),
            )
            for start, end in bounds
        ]
        for future in futures:
            future.result()
    assert torch.equal(shard_o, single_o)
    assert torch.equal(shard_lse, single_lse)


def test_cpu_partial_producer_avoids_allocating_ops():
    import vllm.v1.attention.backends.swap_attn.cpu_partial_attention as module

    tree = ast.parse(inspect.getsource(module))
    banned = {"empty", "zeros", "cat"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name != "cpu_partial_attention":
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            if not isinstance(func, ast.Attribute):
                continue
            if func.attr == "float":
                raise AssertionError("cpu_partial_attention() casts with .float()")
            if func.attr == "clone":
                raise AssertionError("cpu_partial_attention() clones tensors")
            torch_called = (
                func.attr in banned
                and isinstance(func.value, ast.Name)
                and func.value.id == "torch"
            )
            if torch_called:
                raise AssertionError(
                    f"cpu_partial_attention() calls torch.{func.attr}"
                )


def test_cpu_partial_native_kernel_avoids_forbidden_constructs():
    root = Path(__file__).resolve().parents[4]
    kernel = (
        root / "csrc/libtorch_stable/attention/"
        "swapatt_cpu_partial_attention.cpp"
    )
    text = kernel.read_text(encoding="utf-8")
    banned = (
        "std::vector",
        "new",
        "malloc",
        "at::empty",
        "torch::stable::empty",
        "omp",
        "parallel_for",
    )
    for term in banned:
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])"
        if re.search(pattern, text):
            raise AssertionError(
                f"{kernel.name} must not use forbidden construct {term!r}"
            )
