# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention CPU L3 policy (pure deterministic CPU)."""

from contextlib import contextmanager

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.cpu_l3 import (
    CpuL3Batch,
    CpuL3PolicyResult,
    CpuL3Scratch,
    CpuL3State,
    allocate_cpu_l3_scratch,
    apply_cpu_l3_policy,
    score_keys_cpu,
    stable_select_cpu,
)


# ---------------------------------------------------------------------------
# Step 1: Independent GQA scoring oracle test
# ---------------------------------------------------------------------------


def _independent_score(query, keys, groups, scale):
    values = []
    for token in range(keys.shape[0]):
        per_head = []
        for q_head in range(query.shape[0]):
            kv_head = q_head // groups
            per_head.append(
                torch.dot(query[q_head].float(), keys[token, kv_head].float())
                * scale
            )
        values.append(torch.stack(per_head).mean())
    return torch.stack(values)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_score_keys_cpu_matches_independent_gqa_oracle(dtype):
    generator = torch.Generator().manual_seed(7)
    query = torch.randn(16, 128, generator=generator, dtype=dtype)
    keys = torch.randn(11, 8, 128, generator=generator, dtype=dtype)
    out = torch.empty(11, dtype=torch.float32)
    key_head_fp32 = torch.empty(11, 128, dtype=torch.float32)
    query_head_fp32 = torch.empty(128, dtype=torch.float32)
    head_scores = torch.empty(11, dtype=torch.float32)

    actual = score_keys_cpu(
        query,
        keys,
        2,
        128**-0.5,
        out,
        key_head_fp32,
        query_head_fp32,
        head_scores,
    )
    expected = _independent_score(query, keys, 2, 128**-0.5)

    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Step 2: Stable selection tests
# ---------------------------------------------------------------------------


def test_stable_select_preserves_sinks_and_breaks_ties_by_sequence():
    scores = torch.tensor([0.0, 9.0, 4.0, 4.0, 4.0])
    sequences = torch.tensor([0, 1, 30, 10, 20])
    sink_mask = torch.tensor([True, True, False, False, False])
    out = torch.empty(5, dtype=torch.int64)

    keep = stable_select_cpu(scores, sequences, sink_mask, 4, out)

    assert keep.tolist() == [0, 1, 3, 4]


def test_stable_select_rejects_nonfinite_scores():
    out = torch.empty(2, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="non-finite CPU L3 score"):
        stable_select_cpu(
            torch.tensor([0.0, float("nan")]),
            torch.tensor([0, 1]),
            torch.zeros(2, dtype=torch.bool),
            1,
            out,
        )


# ---------------------------------------------------------------------------
# Step 3: Tier-policy tests
# ---------------------------------------------------------------------------

_L2_BUDGET = 4
_L3_BUDGET = 6
_HKV = 2
_HQ = 4
_D = 8
_PENDING = 11
_SINK = 2


def _make_policy_case(
    candidate_sequences: list[int] | None = None,
    candidate_strength: float = 3.0,
    l3_strength: float = 2.0,
) -> tuple[CpuL3State, CpuL3Batch, CpuL3Scratch]:
    if candidate_sequences is None:
        candidate_sequences = [20]

    ones = torch.ones
    state = CpuL3State(
        l2_k=torch.zeros(_L2_BUDGET, _HKV, _D),
        l2_v=torch.zeros(_L2_BUDGET, _HKV, _D),
        l2_seq=torch.tensor([0, 1, 10, 11], dtype=torch.int64),
        l2_sink=torch.tensor([True, True, False, False]),
        l3_k=torch.zeros(_L3_BUDGET, _HKV, _D),
        l3_v=torch.zeros(_L3_BUDGET, _HKV, _D),
        l3_seq=torch.zeros(_L3_BUDGET, dtype=torch.int64),
        l2_fill=4,
        l3_fill=2,
    )

    state.l2_k[0] = ones(_HKV, _D) * 1.0
    state.l2_v[0] = ones(_HKV, _D) * 1.0
    state.l2_k[1] = ones(_HKV, _D) * 1.0
    state.l2_v[1] = ones(_HKV, _D) * 1.0
    state.l2_k[2] = ones(_HKV, _D) * 2.0
    state.l2_v[2] = ones(_HKV, _D) * 2.0
    state.l2_k[3] = ones(_HKV, _D) * 2.0
    state.l2_v[3] = ones(_HKV, _D) * 2.0

    state.l3_k[0] = ones(_HKV, _D) * l3_strength
    state.l3_v[0] = ones(_HKV, _D) * l3_strength
    state.l3_seq[0] = 100
    state.l3_k[1] = ones(_HKV, _D) * (l3_strength - 1.0)
    state.l3_v[1] = ones(_HKV, _D) * (l3_strength - 1.0)
    state.l3_seq[1] = 101

    batch = CpuL3Batch(
        query=torch.ones(_HQ, _D),
        candidate_k=torch.zeros(_PENDING, _HKV, _D),
        candidate_v=torch.zeros(_PENDING, _HKV, _D),
        candidate_seq=torch.zeros(_PENDING, dtype=torch.int64),
        candidate_head=0,
        candidate_fill=len(candidate_sequences),
    )

    for i, seq in enumerate(candidate_sequences):
        batch.candidate_k[i] = ones(_HKV, _D) * candidate_strength
        batch.candidate_v[i] = ones(_HKV, _D) * candidate_strength
        batch.candidate_seq[i] = seq

    scratch = allocate_cpu_l3_scratch(
        l2_budget=_L2_BUDGET,
        l3_budget=_L3_BUDGET,
        pending_capacity=_PENDING,
        kv_heads=_HKV,
        head_dim=_D,
        dtype=torch.float32,
        pin_memory=False,
    )

    return state, batch, scratch


def test_policy_ingests_every_candidate_once():
    state, batch, scratch = _make_policy_case(
        candidate_sequences=[20, 21, 22], candidate_strength=15.0
    )
    result = apply_cpu_l3_policy(state, batch, scratch, 2, 8**-0.5, 2)
    live = torch.cat((state.l2_seq[: state.l2_fill], state.l3_seq[: state.l3_fill]))
    assert set([20, 21, 22]).issubset(set(live.tolist()))
    assert result.consumed_through_sequence == 22


def test_policy_preserves_sink_tokens():
    state, batch, scratch = _make_policy_case(candidate_sequences=[20, 21])
    sink_sequences = state.l2_seq[:2].clone()
    apply_cpu_l3_policy(state, batch, scratch, 2, 8**-0.5, 2)
    assert state.l2_seq[:2].tolist() == sink_sequences.tolist()


def test_policy_promotes_stronger_l3_and_reports_trigger():
    state, batch, scratch = _make_policy_case(l3_strength=20.0)
    result = apply_cpu_l3_policy(state, batch, scratch, 2, 8**-0.5, 2)
    assert result.triggered
    assert 100 in state.l2_seq[: state.l2_fill].tolist()


def test_policy_does_not_trigger_for_weaker_l3():
    state, batch, scratch = _make_policy_case(l3_strength=-20.0)
    result = apply_cpu_l3_policy(state, batch, scratch, 2, 8**-0.5, 2)
    assert result.committed
    assert not result.triggered


@pytest.mark.parametrize("l2_fill,l3_fill", [(0, 0), (2, 0), (2, 3)])
def test_policy_handles_empty_and_partially_filled_tiers(l2_fill, l3_fill):
    state, batch, scratch = _make_policy_case(candidate_sequences=[20])
    state.l2_fill = l2_fill
    state.l3_fill = l3_fill
    result = apply_cpu_l3_policy(state, batch, scratch, 2, 8**-0.5, 2)
    assert result.committed
    assert state.l2_fill <= 4
    assert state.l3_fill <= 6


def test_policy_keeps_tiers_bounded():
    state, batch, scratch = _make_policy_case(candidate_sequences=list(range(20, 30)))
    apply_cpu_l3_policy(state, batch, scratch, 2, 8**-0.5, 2)
    assert state.l2_fill <= 4
    assert state.l3_fill <= 6


def test_policy_rejects_nonfinite_value_before_commit():
    state, batch, scratch = _make_policy_case(candidate_sequences=[20])
    batch.candidate_v[batch.candidate_head, 0, 0] = float("inf")
    with pytest.raises(RuntimeError, match="non-finite CPU L3 tier value"):
        apply_cpu_l3_policy(state, batch, scratch, 2, 8**-0.5, 2)
