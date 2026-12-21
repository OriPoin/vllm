# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the deterministic native retention score producers and
stable selections.

CPU and CUDA producers must emit bit-identical FP32 scores for the
supported Qwen 16/8/128 FP16 GQA shapes (design Section 8.1), and both
selections must match the pure-Python reference exactly. Every parity
assertion uses exact bit equality, never allclose.
"""

import random

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.retention import (
    CandidateRef,
    CandidateSource,
    IndexedKeySpan,
    select_retention,
)
from vllm.v1.attention.backends.swap_attn.retention_scores import (
    RetentionSelectionBuffers,
    cpu_retention_scores_into,
    cpu_select_retention_into,
    read_selection,
)

_SCALE = 128**-0.5


def _score_oracle(query, keys, scale, num_kv_groups):
    """Serial FP32 oracle following the Section 8.1 accumulation order.

    Each 0-dim FP32 tensor operation rounds to FP32 exactly like the C++
    `float` ops in the native producers; products of two finite FP16
    values are exactly representable in FP32, so the fixed order is
    bit-reproducible.
    """
    rows = keys.shape[0]
    out = torch.empty(rows, dtype=torch.float32)
    scale_t = torch.tensor(scale, dtype=torch.float32)
    heads_t = torch.tensor(query.shape[0], dtype=torch.float32)
    for q_head in range(query.shape[0]):
        for d in range(query.shape[1]):
            if not torch.isfinite(query[q_head, d].float()):
                raise ValueError("non-finite retention query")
    for i in range(rows):
        acc = torch.tensor(0.0, dtype=torch.float32)
        for kv in range(keys.shape[1]):
            for qh in range(num_kv_groups):
                q_head = kv * num_kv_groups + qh
                dot = torch.tensor(0.0, dtype=torch.float32)
                for d in range(query.shape[1]):
                    q = query[q_head, d].float()
                    k = keys[i, kv, d].float()
                    if not torch.isfinite(k):
                        raise ValueError("non-finite retention key")
                    dot = dot + q * k
                dot = dot * scale_t
                acc = acc + dot
        acc = acc / heads_t
        if not torch.isfinite(acc):
            raise ValueError("non-finite retention score")
        out[i] = acc
    return out


@pytest.mark.parametrize("rows", [1, 7, 512])
def test_cpu_scores_match_fp32_oracle_bits(rows):
    g = torch.Generator().manual_seed(123 + rows)
    query = torch.randn(16, 128, generator=g).half()
    keys = torch.randn(rows, 8, 128, generator=g).half()
    scores = torch.empty(rows, dtype=torch.float32)
    cpu_retention_scores_into(scores, query, keys, IndexedKeySpan(0, rows), _SCALE, 2)
    assert torch.equal(scores, _score_oracle(query, keys, _SCALE, 2))


def test_cpu_scores_honor_key_span():
    g = torch.Generator().manual_seed(11)
    query = torch.randn(16, 128, generator=g).half()
    keys = torch.randn(11, 8, 128, generator=g).half()
    span = IndexedKeySpan(3, 4)
    scores = torch.empty(4, dtype=torch.float32)
    cpu_retention_scores_into(scores, query, keys, span, _SCALE, 2)
    assert torch.equal(scores, _score_oracle(query, keys[3:7], _SCALE, 2))


def test_cpu_scores_reject_non_finite_query():
    g = torch.Generator().manual_seed(7)
    query = torch.randn(16, 128, generator=g).half()
    query[3, 5] = float("nan")
    keys = torch.randn(4, 8, 128, generator=g).half()
    scores = torch.empty(4, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="non-finite retention query"):
        cpu_retention_scores_into(scores, query, keys, IndexedKeySpan(0, 4), _SCALE, 2)


def test_cpu_scores_reject_non_finite_query_empty_span():
    query = torch.zeros(16, 128, dtype=torch.float16)
    query[0, 0] = float("nan")
    keys = torch.empty(0, 8, 128, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="non-finite retention query"):
        cpu_retention_scores_into(
            torch.empty(0, dtype=torch.float32),
            query,
            keys,
            IndexedKeySpan(0, 0),
            _SCALE,
        )


def test_native_rejects_non_finite_query_empty_span():
    query = torch.zeros(16, 128, dtype=torch.float16)
    query[0, 0] = float("nan")
    keys = torch.empty(0, 8, 128, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="non-finite retention query"):
        torch.ops._C.swapatt_cpu_retention_scores(
            query,
            keys,
            torch.empty(0, dtype=torch.float32),
            0,
            0,
            _SCALE,
            2,
        )


def test_score_oracle_rejects_non_finite_query_empty_span():
    query = torch.zeros(16, 128, dtype=torch.float16)
    query[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite retention query"):
        _score_oracle(query, torch.empty(0, 8, 128, dtype=torch.float16), _SCALE, 2)


def test_cpu_scores_reject_non_finite_key():
    query = torch.zeros(16, 128, dtype=torch.float16)
    keys = torch.zeros(1, 8, 128, dtype=torch.float16)
    keys[0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite retention key"):
        cpu_retention_scores_into(
            torch.empty(1, dtype=torch.float32),
            query,
            keys,
            IndexedKeySpan(0, 1),
            _SCALE,
        )


def test_score_oracle_rejects_non_finite_query():
    query = torch.zeros(16, 128, dtype=torch.float16)
    query[0, 0] = float("nan")
    keys = torch.zeros(1, 8, 128, dtype=torch.float16)
    with pytest.raises(ValueError, match="non-finite retention query"):
        _score_oracle(query, keys, _SCALE, 2)


def test_score_oracle_rejects_non_finite_key():
    query = torch.zeros(16, 128, dtype=torch.float16)
    keys = torch.zeros(1, 8, 128, dtype=torch.float16)
    keys[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite retention key"):
        _score_oracle(query, keys, _SCALE, 2)


def test_score_oracle_rejects_non_finite_generated_score():
    query = torch.ones(16, 128, dtype=torch.float16)
    keys = torch.ones(1, 8, 128, dtype=torch.float16)
    with pytest.raises(ValueError, match="non-finite retention score"):
        _score_oracle(query, keys, float("inf"), 2)


def test_candidate_refs_do_not_advertise_generated_ordering():
    assert "__lt__" not in CandidateRef.__dict__
    refs = [
        CandidateRef(CandidateSource.TARGET, 2),
        CandidateRef(CandidateSource.COLD, 1),
    ]
    with pytest.raises(TypeError):
        assert refs[0] < refs[1]


def test_wrapper_rejects_negative_and_out_of_range_spans():
    query = torch.zeros(16, 128, dtype=torch.float16)
    keys = torch.zeros(4, 8, 128, dtype=torch.float16)
    with pytest.raises(ValueError, match="non-negative"):
        cpu_retention_scores_into(
            torch.empty(1, dtype=torch.float32),
            query,
            keys,
            IndexedKeySpan(-1, 1),
            _SCALE,
        )
    with pytest.raises(ValueError, match="out of range"):
        cpu_retention_scores_into(
            torch.empty(2, dtype=torch.float32),
            query,
            keys,
            IndexedKeySpan(3, 2),
            _SCALE,
        )


def test_native_rejects_invalid_spans_and_non_finite_key_or_score():
    query = torch.zeros(16, 128, dtype=torch.float16)
    keys = torch.zeros(4, 8, 128, dtype=torch.float16)
    scores = torch.empty(1, dtype=torch.float32)
    native = torch.ops._C.swapatt_cpu_retention_scores

    with pytest.raises(RuntimeError, match="span out of range"):
        native(query, keys, scores, -1, 1, _SCALE, 2)
    with pytest.raises(RuntimeError, match="span out of range"):
        native(query, keys, scores, 4, 1, _SCALE, 2)
    with pytest.raises(RuntimeError, match="span out of range"):
        native(query, keys, scores, 2**63 - 1, 1, _SCALE, 2)

    keys[0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite retention key"):
        native(query, keys, scores, 0, 1, _SCALE, 2)

    keys.zero_()
    with pytest.raises(RuntimeError, match="non-finite retention scale"):
        native(query, keys, scores, 0, 1, float("inf"), 2)

    large = torch.full((1, 8, 128), torch.finfo(torch.float16).max, dtype=torch.float16)
    query.fill_(torch.finfo(torch.float16).max)
    with pytest.raises(RuntimeError, match="non-finite retention score"):
        native(query, large, scores, 0, 1, 1e30, 2)


def test_cpu_scores_validate_shapes():
    g = torch.Generator().manual_seed(3)
    query = torch.randn(16, 128, generator=g).half()
    keys = torch.randn(4, 8, 128, generator=g).half()
    with pytest.raises(ValueError, match="q_heads, 128"):
        cpu_retention_scores_into(
            torch.empty(4, dtype=torch.float32),
            torch.randn(16, 64, generator=g).half(),
            keys,
            IndexedKeySpan(0, 4),
            _SCALE,
            2,
        )
    with pytest.raises(ValueError, match="score count mismatch"):
        cpu_retention_scores_into(
            torch.empty(3, dtype=torch.float32),
            query,
            keys,
            IndexedKeySpan(0, 4),
            _SCALE,
            2,
        )
    with pytest.raises(ValueError, match="num_kv_groups"):
        cpu_retention_scores_into(
            torch.empty(4, dtype=torch.float32),
            query,
            keys,
            IndexedKeySpan(0, 4),
            _SCALE,
            3,
        )


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@_CUDA
@pytest.mark.parametrize("rows", [1, 7, 512])
def test_cuda_scores_match_cpu_bits(rows):
    g = torch.Generator().manual_seed(200 + rows)
    query = torch.randn(16, 128, generator=g).half()
    keys = torch.randn(rows, 8, 128, generator=g).half()
    cpu_scores = torch.empty(rows, dtype=torch.float32)
    cpu_retention_scores_into(
        cpu_scores, query, keys, IndexedKeySpan(0, rows), _SCALE, 2
    )
    gpu_scores = torch.empty(rows, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_retention_scores_into,
    )

    cuda_retention_scores_into(
        gpu_scores,
        query.cuda(),
        keys.cuda(),
        IndexedKeySpan(0, rows),
        _SCALE,
        2,
        status,
    )
    assert torch.equal(cpu_scores, gpu_scores.cpu())


@_CUDA
def test_cuda_scores_match_fp32_oracle_bits():
    g = torch.Generator().manual_seed(77)
    query = torch.randn(16, 128, generator=g).half()
    keys = torch.randn(64, 8, 128, generator=g).half()
    scores = torch.empty(64, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_retention_scores_into,
    )

    cuda_retention_scores_into(
        scores, query.cuda(), keys.cuda(), IndexedKeySpan(0, 64), _SCALE, 2, status
    )
    assert torch.equal(scores.cpu(), _score_oracle(query, keys, _SCALE, 2))


@_CUDA
def test_cuda_scores_reject_non_finite_key_via_status():
    g = torch.Generator().manual_seed(9)
    query = torch.randn(16, 128, generator=g).half()
    keys = torch.randn(4, 8, 128, generator=g).half()
    keys[2, 4, 63] = float("inf")
    scores = torch.empty(4, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_retention_scores_into,
    )

    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        cuda_retention_scores_into(
            scores, query.cuda(), keys.cuda(), IndexedKeySpan(0, 4), _SCALE, 2, status
        )


@_CUDA
def test_cuda_scores_can_defer_caller_owned_status_check():
    g = torch.Generator().manual_seed(10)
    query = torch.randn(16, 128, generator=g).half().cuda()
    keys = torch.randn(4, 8, 128, generator=g).half().cuda()
    keys[1, 0, 0] = float("nan")
    scores = torch.empty(4, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        _check_status,
        cuda_retention_scores_into,
    )

    cuda_retention_scores_into(
        scores,
        query,
        keys,
        IndexedKeySpan(0, 4),
        _SCALE,
        2,
        status,
        check_status=False,
    )
    torch.cuda.current_stream().synchronize()
    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        _check_status(status, "cuda_retention_scores_into")


@_CUDA
def test_cuda_scores_reject_deferred_check_without_owned_status():
    query = torch.zeros(16, 128, dtype=torch.float16, device="cuda")
    keys = torch.zeros(1, 8, 128, dtype=torch.float16, device="cuda")
    scores = torch.empty(1, dtype=torch.float32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_retention_scores_into,
    )

    with pytest.raises(ValueError, match="caller-owned status"):
        cuda_retention_scores_into(
            scores,
            query,
            keys,
            IndexedKeySpan(0, 1),
            _SCALE,
            check_status=False,
        )


@_CUDA
def test_cuda_native_rejects_non_finite_query_empty_span():
    query = torch.zeros(16, 128, dtype=torch.float16, device="cuda")
    query[0, 0] = float("nan")
    keys = torch.empty(0, 8, 128, dtype=torch.float16, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.ops._C.swapatt_cuda_retention_scores(
        query,
        keys,
        torch.empty(0, dtype=torch.float32, device="cuda"),
        status,
        0,
        0,
        _SCALE,
        2,
    )
    torch.cuda.current_stream().synchronize()
    from vllm.v1.attention.backends.swap_attn.retention_scores import _check_status

    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        _check_status(status, "swapatt_cuda_retention_scores")


@_CUDA
def test_cuda_wrapper_rejects_non_finite_query_empty_span():
    query = torch.zeros(16, 128, dtype=torch.float16, device="cuda")
    query[0, 0] = float("nan")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_retention_scores_into,
    )

    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        cuda_retention_scores_into(
            torch.empty(0, dtype=torch.float32, device="cuda"),
            query,
            torch.empty(0, 8, 128, dtype=torch.float16, device="cuda"),
            IndexedKeySpan(0, 0),
            _SCALE,
        )


def _paged_case(seed, rows, block_size=16, num_blocks=8):
    g = torch.Generator().manual_seed(seed)
    query = torch.randn(16, 128, generator=g).half()
    keys = torch.randn(rows, 8, 128, generator=g).half()
    kv_cache_cpu = torch.zeros(num_blocks, 2, block_size, 8, 128, dtype=torch.float16)
    for i in range(rows):
        block = i // block_size
        off = i % block_size
        kv_cache_cpu[block, 0, off] = keys[i]
    block_table = torch.arange(num_blocks, dtype=torch.int64)
    return query, keys, kv_cache_cpu, block_table


@_CUDA
def test_cuda_paged_scores_match_dense_cpu_bits():
    query, keys, kv_cache_cpu, block_table = _paged_case(99, 97)
    cpu_scores = torch.empty(97, dtype=torch.float32)
    cpu_retention_scores_into(cpu_scores, query, keys, IndexedKeySpan(0, 97), _SCALE, 2)
    gpu_scores = torch.empty(97, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    cuda_paged_retention_scores_into(
        gpu_scores,
        query.cuda(),
        kv_cache_cpu.cuda(),
        block_table.cuda(),
        0,
        97,
        _SCALE,
        2,
        status,
    )
    assert torch.equal(cpu_scores, gpu_scores.cpu())


@_CUDA
def test_cuda_paged_scores_honor_abs_start():
    query, keys, kv_cache_cpu, block_table = _paged_case(101, 97)
    cpu_scores = torch.empty(50, dtype=torch.float32)
    cpu_retention_scores_into(
        cpu_scores, query, keys[17:67], IndexedKeySpan(0, 50), _SCALE, 2
    )
    gpu_scores = torch.empty(50, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    cuda_paged_retention_scores_into(
        gpu_scores,
        query.cuda(),
        kv_cache_cpu.cuda(),
        block_table.cuda(),
        17,
        50,
        _SCALE,
        2,
        status,
    )
    assert torch.equal(cpu_scores, gpu_scores.cpu())


@_CUDA
def test_cuda_paged_scores_reject_non_finite_key_via_status():
    query, keys, kv_cache_cpu, block_table = _paged_case(103, 4)
    kv_cache_cpu[0, 0, 3, 2, 10] = float("nan")
    scores = torch.empty(4, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        cuda_paged_retention_scores_into(
            scores,
            query.cuda(),
            kv_cache_cpu.cuda(),
            block_table.cuda(),
            0,
            4,
            _SCALE,
            2,
            status,
        )


@_CUDA
def test_cuda_paged_scores_can_defer_caller_owned_status_check():
    query, keys, kv_cache_cpu, block_table = _paged_case(104, 4)
    kv_cache_cpu[0, 0, 2, 1, 9] = float("inf")
    scores = torch.empty(4, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        _check_status,
        cuda_paged_retention_scores_into,
    )

    cuda_paged_retention_scores_into(
        scores,
        query.cuda(),
        kv_cache_cpu.cuda(),
        block_table.cuda(),
        0,
        4,
        _SCALE,
        2,
        status,
        check_status=False,
    )
    torch.cuda.current_stream().synchronize()
    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        _check_status(status, "cuda_paged_retention_scores_into")


@_CUDA
def test_cuda_paged_scores_reject_incomplete_block_table():
    query, _, kv_cache_cpu, block_table = _paged_case(105, 17, num_blocks=2)
    scores = torch.empty(17, dtype=torch.float32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(ValueError, match="block-table coverage"):
        cuda_paged_retention_scores_into(
            scores,
            query.cuda(),
            kv_cache_cpu.cuda(),
            block_table[:1].cuda(),
            0,
            17,
            _SCALE,
        )


@_CUDA
def test_cuda_paged_scores_reject_offset_block_table_coverage():
    query, _, kv_cache_cpu, _ = _paged_case(113, 34)
    block_table = torch.arange(2, dtype=torch.int64)
    scores = torch.empty(17, dtype=torch.float32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(ValueError, match="block-table coverage"):
        cuda_paged_retention_scores_into(
            scores,
            query.cuda(),
            kv_cache_cpu.cuda(),
            block_table.cuda(),
            17,
            17,
            _SCALE,
        )


@_CUDA
def test_cuda_paged_scores_reject_invalid_physical_block_id():
    query, _, kv_cache_cpu, block_table = _paged_case(106, 1, num_blocks=1)
    block_table[0] = 1
    scores = torch.empty(1, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        cuda_paged_retention_scores_into(
            scores,
            query.cuda(),
            kv_cache_cpu.cuda(),
            block_table.cuda(),
            0,
            1,
            _SCALE,
            status=status,
        )


@_CUDA
def test_cuda_paged_scores_validate_non_finite_query_for_empty_range():
    query, _, kv_cache_cpu, block_table = _paged_case(107, 0)
    query[0, 0] = float("nan")
    scores = torch.empty(0, dtype=torch.float32, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        cuda_paged_retention_scores_into(
            scores,
            query.cuda(),
            kv_cache_cpu.cuda(),
            block_table.cuda(),
            0,
            0,
            _SCALE,
            status=status,
        )


@_CUDA
def test_cuda_paged_scores_reject_int64_range_overflow():
    query, _, kv_cache_cpu, block_table = _paged_case(108, 0)
    scores = torch.empty(1, dtype=torch.float32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(ValueError, match="int64 range"):
        cuda_paged_retention_scores_into(
            scores,
            query.cuda(),
            kv_cache_cpu.cuda(),
            block_table.cuda(),
            2**63 - 1,
            1,
            _SCALE,
        )


@_CUDA
def test_cuda_paged_scores_require_same_device_and_contiguous_inputs():
    query, _, kv_cache_cpu, block_table = _paged_case(109, 0)
    query_cuda = query.cuda()
    kv_cache_cuda = kv_cache_cpu.cuda()
    block_table_cuda = block_table.cuda()
    scores = torch.empty(0, dtype=torch.float32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(ValueError, match="same CUDA device"):
        cuda_paged_retention_scores_into(
            scores.cpu(),
            query_cuda,
            kv_cache_cuda,
            block_table_cuda,
            0,
            0,
            _SCALE,
        )

    noncontiguous_query = torch.zeros(16, 256, dtype=torch.float16, device="cuda")[
        :, ::2
    ]
    with pytest.raises(ValueError, match="contiguous"):
        cuda_paged_retention_scores_into(
            scores,
            noncontiguous_query,
            kv_cache_cuda,
            block_table_cuda,
            0,
            0,
            _SCALE,
        )


@_CUDA
@pytest.mark.parametrize(
    "kv_cache",
    [
        torch.empty(8, 1, 16, 8, 128, dtype=torch.float16),
        torch.empty(8, 2, 0, 8, 128, dtype=torch.float16),
    ],
)
def test_cuda_paged_scores_require_two_planes_and_positive_block_size(kv_cache):
    query, _, _, block_table = _paged_case(110, 0)
    scores = torch.empty(0, dtype=torch.float32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(ValueError, match="2.*block_size"):
        cuda_paged_retention_scores_into(
            scores,
            query.cuda(),
            kv_cache.cuda(),
            block_table.cuda(),
            0,
            0,
            _SCALE,
        )


@_CUDA
def test_cuda_paged_scores_require_expected_cache_and_table_dtypes_and_ranks():
    query, _, kv_cache_cpu, block_table = _paged_case(112, 0)
    scores = torch.empty(0, dtype=torch.float32, device="cuda")
    query_cuda = query.cuda()
    cache_cuda = kv_cache_cpu.cuda()
    table_cuda = block_table.cuda()
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(ValueError, match="kv_cache must"):
        cuda_paged_retention_scores_into(
            scores,
            query_cuda,
            cache_cuda[0],
            table_cuda,
            0,
            0,
            _SCALE,
        )
    with pytest.raises(ValueError, match="FP16"):
        cuda_paged_retention_scores_into(
            scores,
            query_cuda,
            cache_cuda.float(),
            table_cuda,
            0,
            0,
            _SCALE,
        )
    with pytest.raises(ValueError, match="rank-1 int64"):
        cuda_paged_retention_scores_into(
            scores,
            query_cuda,
            cache_cuda,
            table_cuda.reshape(2, 4),
            0,
            0,
            _SCALE,
        )
    with pytest.raises(ValueError, match="rank-1 int64"):
        cuda_paged_retention_scores_into(
            scores,
            query_cuda,
            cache_cuda,
            table_cuda.to(torch.int32),
            0,
            0,
            _SCALE,
        )


@_CUDA
@pytest.mark.parametrize("scale", [float("nan"), float("inf")])
def test_cuda_paged_scores_reject_non_finite_scale(scale):
    query, _, kv_cache_cpu, block_table = _paged_case(111, 0)
    scores = torch.empty(0, dtype=torch.float32, device="cuda")
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_paged_retention_scores_into,
    )

    with pytest.raises(ValueError, match="non-finite retention scale"):
        cuda_paged_retention_scores_into(
            scores,
            query.cuda(),
            kv_cache_cpu.cuda(),
            block_table.cuda(),
            0,
            0,
            scale,
        )


def _random_case(seed, l2_budget=16, l3_budget=32, max_rows=200):
    rng = random.Random(seed)
    n = rng.randint(1, max_rows)
    positions = rng.sample(range(3 * max_rows), n)
    scores = [rng.uniform(-20.0, 20.0) for _ in range(n)]
    sinks = set(rng.sample(positions, rng.randint(0, min(n, l2_budget))))
    l3 = set(
        rng.sample(
            [p for p in positions if p not in sinks], rng.randint(0, n - len(sinks))
        )
    )
    return n, positions, scores, sinks, l3


def _reference_selection(positions, scores, sinks, l3, l2_budget, l3_budget):
    return select_retention(
        [CandidateRef(CandidateSource.COLD, p) for p in positions],
        scores,
        frozenset(sinks),
        l2_budget,
        l3_budget,
        frozenset(l3),
    )


@pytest.mark.parametrize("seed", range(40))
def test_cpu_selection_matches_reference(seed):
    n, positions, scores, sinks, l3 = _random_case(seed)
    l2_budget, l3_budget = 16, 32
    buffers = RetentionSelectionBuffers.make(
        torch.device("cpu"), l2_budget, l3_budget, capacity=256
    )
    buffers.scores[:n].copy_(torch.tensor(scores, dtype=torch.float32))
    candidate_positions = torch.tensor(positions, dtype=torch.int64)
    sink_positions = torch.tensor(sorted(sinks), dtype=torch.int64)
    current_l3 = torch.tensor(sorted(l3), dtype=torch.int64)
    cpu_select_retention_into(buffers, candidate_positions, sink_positions, current_l3)
    got = read_selection(buffers)
    want = _reference_selection(positions, scores, sinks, l3, l2_budget, l3_budget)
    assert got == want


def test_cpu_selection_trigger_and_ties():
    l2_budget, l3_budget = 2, 2
    buffers = RetentionSelectionBuffers.make(
        torch.device("cpu"), l2_budget, l3_budget, capacity=8
    )
    positions = [10, 20, 30, 40]
    scores = [1.0, 1.0, 9.9, 1.0]
    buffers.scores[:4].copy_(torch.tensor(scores, dtype=torch.float32))
    cpu_select_retention_into(
        buffers,
        torch.tensor(positions, dtype=torch.int64),
        torch.tensor([], dtype=torch.int64),
        torch.tensor([30], dtype=torch.int64),
    )
    sel = read_selection(buffers)
    assert sel.trigger
    # exact ties resolved by absolute position: 10 before 20 before 40
    assert sel.l2_positions == (10, 30)
    assert sel.l3_positions == (20, 40)


def test_read_selection_trigger_matches_full_read():
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        read_selection_trigger,
    )

    buffers = RetentionSelectionBuffers.make(
        torch.device("cpu"), 2, 2, capacity=8
    )
    positions = [10, 20, 30, 40]
    buffers.scores[:4].copy_(torch.tensor([1.0, 1.0, 9.9, 1.0]))
    cpu_select_retention_into(
        buffers,
        torch.tensor(positions, dtype=torch.int64),
        torch.tensor([], dtype=torch.int64),
        torch.tensor([30], dtype=torch.int64),
    )
    assert read_selection_trigger(buffers) == read_selection(buffers).trigger is True
    buffers.counts[3] = 0
    assert read_selection_trigger(buffers) is False


def test_cpu_selection_rejects_non_finite_score():
    buffers = RetentionSelectionBuffers.make(torch.device("cpu"), 2, 2, capacity=8)
    buffers.scores[0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite retention score"):
        cpu_select_retention_into(
            buffers,
            torch.tensor([10], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
        )


def test_cpu_selection_rejects_sink_not_among_candidates():
    buffers = RetentionSelectionBuffers.make(torch.device("cpu"), 2, 2, capacity=8)
    buffers.scores[:2].copy_(torch.tensor([1.0, 2.0]))
    with pytest.raises(RuntimeError, match="sink row not among candidates"):
        cpu_select_retention_into(
            buffers,
            torch.tensor([10, 20], dtype=torch.int64),
            torch.tensor([30], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
        )


def test_cpu_selection_rejects_duplicate_candidates():
    buffers = RetentionSelectionBuffers.make(torch.device("cpu"), 2, 2, capacity=8)
    buffers.scores[:3].copy_(torch.tensor([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="duplicate candidate positions"):
        cpu_select_retention_into(
            buffers,
            torch.tensor([10, 10, 20], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
        )


def test_cpu_selection_native_rejects_duplicate_candidates():
    with pytest.raises(RuntimeError, match="duplicate candidate positions"):
        torch.ops._C.swapatt_cpu_select_retention(
            torch.tensor([10, 10, 20], dtype=torch.int64),
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
            torch.tensor([], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            torch.empty(8, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            2,
            2,
        )


def test_cpu_selection_native_rejects_non_contiguous_input():
    with pytest.raises(RuntimeError, match="contiguous"):
        torch.ops._C.swapatt_cpu_select_retention(
            torch.arange(8, dtype=torch.int64)[::2],
            torch.ones(4, dtype=torch.float32),
            torch.tensor([], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            torch.empty(8, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            2,
            2,
        )


def test_cpu_selection_native_rejects_non_contiguous_output():
    with pytest.raises(RuntimeError, match="contiguous"):
        torch.ops._C.swapatt_cpu_select_retention(
            torch.tensor([10, 20], dtype=torch.int64),
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            torch.tensor([], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
            torch.arange(8, dtype=torch.int64)[::2],
            torch.empty(4, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            2,
            2,
        )


def test_cpu_selection_native_rejects_undersized_evicted_output():
    evicted_under = torch.empty(16, dtype=torch.int64)[:4]
    with pytest.raises(RuntimeError, match="output capacity"):
        torch.ops._C.swapatt_cpu_select_retention(
            torch.tensor([10, 20, 30, 40, 50], dtype=torch.int64),
            torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32),
            torch.tensor([], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
            torch.empty(1, dtype=torch.int64),
            torch.empty(1, dtype=torch.int64),
            evicted_under,
            torch.empty(4, dtype=torch.int64),
            0,
            0,
        )


def test_cpu_selection_native_rejects_undersized_counts_output():
    counts_under = torch.empty(16, dtype=torch.int64)[:2]
    with pytest.raises(RuntimeError, match="output capacity"):
        torch.ops._C.swapatt_cpu_select_retention(
            torch.tensor([10, 20, 30], dtype=torch.int64),
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
            torch.tensor([], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
            torch.empty(2, dtype=torch.int64),
            torch.empty(2, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            counts_under,
            2,
            2,
        )


def test_cpu_selection_rejects_duplicate_sink_positions():
    # Oracle semantics: sink positions are a set, so duplicates are
    # structurally impossible there; the wrapper rejects them clearly.
    assert _reference_selection(
        [10, 20, 30], [1.0, 2.0, 3.0], {10}, set(), 2, 2
    ) == _reference_selection([10, 20, 30], [1.0, 2.0, 3.0], {10}, set(), 2, 2)
    buffers = RetentionSelectionBuffers.make(torch.device("cpu"), 2, 2, capacity=8)
    buffers.scores[:3].copy_(torch.tensor([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="duplicate sink positions"):
        cpu_select_retention_into(
            buffers,
            torch.tensor([10, 20, 30], dtype=torch.int64),
            torch.tensor([10, 10], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
        )


def test_cpu_selection_native_rejects_duplicate_sink_positions():
    with pytest.raises(RuntimeError, match="duplicate sink positions"):
        torch.ops._C.swapatt_cpu_select_retention(
            torch.tensor([10, 20, 30], dtype=torch.int64),
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
            torch.tensor([10, 10], dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            torch.empty(8, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
            2,
            2,
        )


@_CUDA
@pytest.mark.parametrize("seed", range(40))
def test_cuda_selection_matches_reference(seed):
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_select_retention_into,
    )

    n, positions, scores, sinks, l3 = _random_case(seed)
    l2_budget, l3_budget = 16, 32
    buffers = RetentionSelectionBuffers.make(
        torch.device("cuda"), l2_budget, l3_budget, capacity=256
    )
    buffers.scores[:n].copy_(torch.tensor(scores, dtype=torch.float32, device="cuda"))
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    cuda_select_retention_into(
        buffers,
        torch.tensor(positions, dtype=torch.int64, device="cuda"),
        torch.tensor(sorted(sinks), dtype=torch.int64, device="cuda"),
        torch.tensor(sorted(l3), dtype=torch.int64, device="cuda"),
        status,
    )
    got = read_selection(buffers)
    want = _reference_selection(positions, scores, sinks, l3, l2_budget, l3_budget)
    assert got == want


@_CUDA
@pytest.mark.parametrize("seed", range(40))
def test_cuda_selection_matches_cpu_bits(seed):
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_select_retention_into,
    )

    n, positions, scores, sinks, l3 = _random_case(seed)
    l2_budget, l3_budget = 16, 32
    cpu_buffers = RetentionSelectionBuffers.make(
        torch.device("cpu"), l2_budget, l3_budget, capacity=256
    )
    cpu_buffers.scores[:n].copy_(torch.tensor(scores, dtype=torch.float32))
    cpu_select_retention_into(
        cpu_buffers,
        torch.tensor(positions, dtype=torch.int64),
        torch.tensor(sorted(sinks), dtype=torch.int64),
        torch.tensor(sorted(l3), dtype=torch.int64),
    )
    gpu_buffers = RetentionSelectionBuffers.make(
        torch.device("cuda"), l2_budget, l3_budget, capacity=256
    )
    gpu_buffers.scores[:n].copy_(
        torch.tensor(scores, dtype=torch.float32, device="cuda")
    )
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    cuda_select_retention_into(
        gpu_buffers,
        torch.tensor(positions, dtype=torch.int64, device="cuda"),
        torch.tensor(sorted(sinks), dtype=torch.int64, device="cuda"),
        torch.tensor(sorted(l3), dtype=torch.int64, device="cuda"),
        status,
    )
    assert read_selection(cpu_buffers) == read_selection(gpu_buffers)


@_CUDA
def test_cuda_selection_rejects_non_finite_score_via_status():
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_select_retention_into,
    )

    buffers = RetentionSelectionBuffers.make(torch.device("cuda"), 2, 2, capacity=8)
    buffers.scores[0] = float("nan")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        cuda_select_retention_into(
            buffers,
            torch.tensor([10], dtype=torch.int64, device="cuda"),
            torch.tensor([], dtype=torch.int64, device="cuda"),
            torch.tensor([], dtype=torch.int64, device="cuda"),
            status,
        )


@_CUDA
def test_cuda_selection_can_defer_caller_owned_status_check():
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        _check_status,
        cuda_select_retention_into,
    )

    buffers = RetentionSelectionBuffers.make(torch.device("cuda"), 2, 2, capacity=8)
    buffers.scores[0] = float("nan")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    cuda_select_retention_into(
        buffers,
        torch.tensor([10], dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
        status,
        check_status=False,
    )
    torch.cuda.current_stream().synchronize()
    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        _check_status(status, "cuda_select_retention_into")


def _cuda_native_rank_case(n, big=64):
    """Safe tensors for direct native rejection tests.

    ``candidate_positions``/``candidate_scores`` are size-``n`` views over
    larger allocations, and ``rank_scratch`` is a size-``n`` view whose
    underlying storage tail repeats ``0..n-1``. A pre-validation kernel that
    (incorrectly) scans ranks for a missing value therefore terminates
    deterministically inside the allocations instead of faulting, while
    ``rank_scratch[0]`` stays a sentinel when validation rejects before the
    rank scan.
    """
    storage_pos = torch.full((big,), 1000, dtype=torch.int64, device="cuda")
    storage_sco = torch.full((big,), 0.5, dtype=torch.float32, device="cuda")
    rank_storage = torch.cat(
        [
            torch.full((n,), n + 100, dtype=torch.int64, device="cuda"),
            torch.arange(big - n, dtype=torch.int64, device="cuda") % n,
        ]
    )
    return (
        storage_pos[:n],
        storage_sco[:n],
        rank_storage[:n],
        rank_storage,
        n,
    )


def _assert_native_status(status, rank_scratch, rank_storage, code):
    torch.cuda.current_stream().synchronize()
    assert status.item() == code
    # Validation must reject before any rank scan writes rank_scratch.
    assert rank_scratch[0].item() == rank_storage[0].item()


@_CUDA
def test_cuda_selection_native_rejects_duplicate_candidates():
    candidate_positions, candidate_scores, rank_scratch, rank_storage, n = (
        _cuda_native_rank_case(3)
    )
    candidate_positions[:3].copy_(torch.tensor([10, 10, 20], device="cuda"))
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.ops._C.swapatt_cuda_select_retention(
        candidate_positions,
        candidate_scores,
        torch.tensor([], dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
        rank_scratch,
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(n, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        status,
        4,
        4,
    )
    _assert_native_status(status, rank_scratch, rank_storage, 3)


@_CUDA
def test_cuda_selection_native_rejects_duplicate_sink_positions():
    candidate_positions, candidate_scores, rank_scratch, rank_storage, n = (
        _cuda_native_rank_case(3)
    )
    candidate_positions[:3].copy_(torch.tensor([10, 20, 30], device="cuda"))
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.ops._C.swapatt_cuda_select_retention(
        candidate_positions,
        candidate_scores,
        torch.tensor([10, 10], dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
        rank_scratch,
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(n, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        status,
        4,
        4,
    )
    _assert_native_status(status, rank_scratch, rank_storage, 5)


@_CUDA
def test_cuda_selection_native_rejects_negative_sink_position():
    candidate_positions, candidate_scores, rank_scratch, rank_storage, n = (
        _cuda_native_rank_case(3)
    )
    candidate_positions[:3].copy_(torch.tensor([10, 20, 30], device="cuda"))
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.ops._C.swapatt_cuda_select_retention(
        candidate_positions,
        candidate_scores,
        torch.tensor([-5], dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
        rank_scratch,
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(n, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        status,
        4,
        4,
    )
    _assert_native_status(status, rank_scratch, rank_storage, 4)


@_CUDA
def test_cuda_selection_native_rejects_negative_current_l3_position():
    candidate_positions, candidate_scores, rank_scratch, rank_storage, n = (
        _cuda_native_rank_case(2)
    )
    candidate_positions[:2].copy_(torch.tensor([10, 20], device="cuda"))
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.ops._C.swapatt_cuda_select_retention(
        candidate_positions,
        candidate_scores,
        torch.tensor([], dtype=torch.int64, device="cuda"),
        torch.tensor([-1], dtype=torch.int64, device="cuda"),
        rank_scratch,
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(n, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        status,
        4,
        4,
    )
    _assert_native_status(status, rank_scratch, rank_storage, 6)


@_CUDA
def test_cuda_selection_native_rejects_sink_not_among_candidates():
    candidate_positions, candidate_scores, rank_scratch, rank_storage, n = (
        _cuda_native_rank_case(2)
    )
    candidate_positions[:2].copy_(torch.tensor([10, 20], device="cuda"))
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.ops._C.swapatt_cuda_select_retention(
        candidate_positions,
        candidate_scores,
        torch.tensor([30], dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
        rank_scratch,
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(n, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        status,
        4,
        4,
    )
    _assert_native_status(status, rank_scratch, rank_storage, 7)


@_CUDA
def test_cuda_selection_rejects_duplicate_candidates_via_status():
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_select_retention_into,
    )

    buffers = RetentionSelectionBuffers.make(torch.device("cuda"), 2, 2, capacity=8)
    buffers.scores[:3].copy_(
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="cuda")
    )
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="non-finite or invalid"):
        cuda_select_retention_into(
            buffers,
            torch.tensor([10, 10, 20], dtype=torch.int64, device="cuda"),
            torch.tensor([], dtype=torch.int64, device="cuda"),
            torch.tensor([], dtype=torch.int64, device="cuda"),
            status,
        )


@_CUDA
def test_cuda_selection_status_is_first_nonzero_and_deterministic():
    candidate_positions, candidate_scores, rank_scratch, rank_storage, n = (
        _cuda_native_rank_case(3)
    )
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    # Non-finite score wins over duplicate candidates in validation order.
    candidate_positions[:3].copy_(torch.tensor([10, 10, 20], device="cuda"))
    candidate_scores[0] = float("nan")
    torch.ops._C.swapatt_cuda_select_retention(
        candidate_positions,
        candidate_scores,
        torch.tensor([], dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
        rank_scratch,
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(n, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        status,
        4,
        4,
    )
    torch.cuda.current_stream().synchronize()
    assert status.item() == 1
    # A later kernel must not overwrite an already-set status.
    candidate_scores[0] = 0.5
    torch.ops._C.swapatt_cuda_select_retention(
        candidate_positions,
        candidate_scores,
        torch.tensor([], dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
        rank_scratch,
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        torch.empty(n, dtype=torch.int64, device="cuda"),
        torch.empty(4, dtype=torch.int64, device="cuda"),
        status,
        4,
        4,
    )
    torch.cuda.current_stream().synchronize()
    assert status.item() == 1
    assert rank_scratch[0].item() == rank_storage[0].item()


@_CUDA
def test_cuda_selection_exact_tie_matches_cpu_and_reference():
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cuda_select_retention_into,
    )

    positions = [10, 20, 30, 40]
    scores = [1.0, 1.0, 1.0, 1.0]
    l2_budget, l3_budget = 2, 2
    cpu_buffers = RetentionSelectionBuffers.make(
        torch.device("cpu"), l2_budget, l3_budget, capacity=8
    )
    cpu_buffers.scores[:4].copy_(torch.tensor(scores, dtype=torch.float32))
    cpu_select_retention_into(
        cpu_buffers,
        torch.tensor(positions, dtype=torch.int64),
        torch.tensor([], dtype=torch.int64),
        torch.tensor([], dtype=torch.int64),
    )
    gpu_buffers = RetentionSelectionBuffers.make(
        torch.device("cuda"), l2_budget, l3_budget, capacity=8
    )
    gpu_buffers.scores[:4].copy_(
        torch.tensor(scores, dtype=torch.float32, device="cuda")
    )
    cuda_select_retention_into(
        gpu_buffers,
        torch.tensor(positions, dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
        torch.tensor([], dtype=torch.int64, device="cuda"),
    )
    want = _reference_selection(positions, scores, set(), set(), 2, 2)
    assert want.l2_positions == (10, 20)
    assert want.l3_positions == (30, 40)
    assert not want.trigger
    assert read_selection(cpu_buffers) == want
    assert read_selection(gpu_buffers) == want


def test_accept_batch_matches_singles_bits():
    """Accept-batch scorer equals A serial singles, bit-exact."""
    g = torch.Generator().manual_seed(20260910)
    n_accept, rows = 3, 96
    queries = torch.randn(n_accept, 16, 128, generator=g).half()
    keys = torch.randn(rows, 8, 128, generator=g).half()
    want = torch.empty(n_accept, rows, dtype=torch.float32)
    for a in range(n_accept):
        cpu_retention_scores_into(
            want[a], queries[a], keys, IndexedKeySpan(0, rows), _SCALE, 2
        )
    got = torch.empty(n_accept, rows, dtype=torch.float32)
    torch.ops._C.swapatt_cpu_retention_scores_accept_batch(
        queries, keys, got, rows, _SCALE, 2
    )
    assert torch.equal(got, want)


def test_fast_select_matches_full_selection_bits():
    """Fast (no-validate) select equals the full op, bit-exact."""
    from vllm.v1.attention.backends.swap_attn.retention_scores import (
        cpu_select_retention_fast_into,
    )

    g = torch.Generator().manual_seed(4242)
    n = 769
    positions = torch.randperm(3000, generator=g)[:n].tolist()
    scores = torch.randn(n, generator=g).tolist()
    sinks = sorted(random.Random(7).sample(positions, 4))
    l3 = sorted(random.Random(11).sample(positions, 256))
    bufs = RetentionSelectionBuffers.make(torch.device("cpu"), 256, 512, capacity=800)
    bufs.scores[:n].copy_(torch.tensor(scores, dtype=torch.float32))
    cp = torch.tensor(positions, dtype=torch.int64)
    sk = torch.tensor(sinks, dtype=torch.int64)
    c3 = torch.tensor(l3, dtype=torch.int64)
    cpu_select_retention_into(bufs, cp, sk, c3)
    want = read_selection(bufs)
    bufs2 = RetentionSelectionBuffers.make(torch.device("cpu"), 256, 512, capacity=800)
    bufs2.scores[:n].copy_(torch.tensor(scores, dtype=torch.float32))
    cpu_select_retention_fast_into(bufs2, cp, sk, c3)
    assert read_selection(bufs2) == want
