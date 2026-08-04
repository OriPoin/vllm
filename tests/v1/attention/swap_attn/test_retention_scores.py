# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the deterministic native retention score producers and
stable selections.

CPU and CUDA producers must emit bit-identical FP32 scores for the
supported Qwen 16/8/128 FP16 GQA shapes (design Section 8.1), and both
selections must match the pure-Python reference exactly. Every parity
assertion uses exact bit equality, never allclose.
"""

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.retention import (
    CandidateRef,
    CandidateSource,
    IndexedKeySpan,
)
from vllm.v1.attention.backends.swap_attn.retention_scores import (
    cpu_retention_scores_into,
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
    cpu_retention_scores_into(
        scores, query, keys, IndexedKeySpan(0, rows), _SCALE, 2
    )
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
        cpu_retention_scores_into(
            scores, query, keys, IndexedKeySpan(0, 4), _SCALE, 2
        )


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
        refs[0] < refs[1]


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

    large = torch.full(
        (1, 8, 128), torch.finfo(torch.float16).max, dtype=torch.float16
    )
    query.fill_(torch.finfo(torch.float16).max)
    with pytest.raises(RuntimeError, match="non-finite retention score"):
        native(query, large, scores, 0, 1, 1e30, 2)


def test_cpu_scores_validate_shapes():
    g = torch.Generator().manual_seed(3)
    query = torch.randn(16, 128, generator=g).half()
    keys = torch.randn(4, 8, 128, generator=g).half()
    with pytest.raises(ValueError, match="16, 128"):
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
