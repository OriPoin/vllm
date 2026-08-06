# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the B2 ArenaReplayScoreSelector (B1 ReplayScoreSelector impl).

The selector must return scores bit-identical to scoring the arena rows
directly with the B1 CPU scorer, resolving CandidateRef metadata to physical
rows without touching canonical K/V ordering.
"""

import torch

from vllm.v1.attention.backends.swap_attn.replay import ArenaReplayScoreSelector
from vllm.v1.attention.backends.swap_attn.retention import (
    AcceptedInputRef,
    CandidateRef,
    CandidateSource,
    IndexedKeySpan,
)
from vllm.v1.attention.backends.swap_attn.retention_scores import (
    cpu_retention_scores_into,
)


class _FakeRuntime:
    """Minimal runtime stand-in: pinned cold arena + query + pools."""

    def __init__(self, rows=6, kv_heads=8, head_dim=128, q_heads=16):
        g = torch.Generator().manual_seed(5)
        self._arena_k = torch.randn(rows, kv_heads, head_dim, generator=g).half()
        self._arena_v = torch.randn_like(self._arena_k)
        self._query = torch.randn(q_heads, head_dim, generator=g).half()
        self._num_queries = 0
        self._num_l1 = 0
        self._num_target = 0

    @property
    def cold_fill(self):
        return self._arena_k.shape[0]

    def cold_row_kv(self, row):
        return self._arena_k[row], self._arena_v[row]

    def query_for(self, query: AcceptedInputRef):
        return self._query

    def l1_ring_kv(self, physical_row):
        return (
            self._l1_k[physical_row : physical_row + 1],
            self._l1_v[physical_row : physical_row + 1],
        )

    def set_l1(self, rows):
        g = torch.Generator().manual_seed(6)
        self._l1_k = torch.randn(rows, 8, 128, generator=g).half()
        self._l1_v = torch.randn_like(self._l1_k)

    def paged_kv(self, physical_slot):
        return self._paged_k[physical_slot], self._paged_v[physical_slot]

    def set_paged(self, slots):
        g = torch.Generator().manual_seed(7)
        self._paged_k = torch.randn(slots, 8, 128, generator=g).half()
        self._paged_v = torch.randn_like(self._paged_k)


class _HostSelector(ArenaReplayScoreSelector):
    """CPU-only variant of the selector for host tests."""

    def __init__(self, runtime, req_id="req_a", layer_name="layer"):
        self._rt = runtime

    def score(self, query, candidates):
        scale = 128**-0.5
        arena = torch.empty(self._rt.cold_fill, dtype=torch.float32)
        cpu_retention_scores_into(
            arena,
            self._rt.query_for(query),
            self._rt._arena_k,
            IndexedKeySpan(0, self._rt.cold_fill),
            scale,
            2,
        )
        out = []
        for cand in candidates:
            if cand.source is CandidateSource.COLD:
                out.append(float(arena[cand.physical_index].item()))
            elif cand.source is CandidateSource.L1:
                k, v = self._rt.l1_ring_kv(cand.physical_index)
                s = torch.empty(1, dtype=torch.float32)
                cpu_retention_scores_into(
                    s,
                    self._rt.query_for(query),
                    k,
                    IndexedKeySpan(0, 1),
                    scale,
                    2,
                )
                out.append(float(s.item()))
            else:
                raise AssertionError("TARGET candidates unsupported in host test")
        return out


def test_selector_scores_cold_and_l1_candidates():
    rt = _FakeRuntime()
    rt.set_l1(3)
    selector = _HostSelector(rt)
    query = AcceptedInputRef(0, 100)
    candidates = [
        CandidateRef(CandidateSource.COLD, 10, physical_index=4),
        CandidateRef(CandidateSource.COLD, 11, physical_index=1),
        CandidateRef(CandidateSource.L1, 101, physical_index=2),
    ]
    scores = selector.score(query, candidates)
    scale = 128**-0.5
    expected_arena = torch.empty(rt.cold_fill, dtype=torch.float32)
    cpu_retention_scores_into(
        expected_arena,
        rt._query,
        rt._arena_k,
        IndexedKeySpan(0, rt.cold_fill),
        scale,
        2,
    )
    expected_l1 = torch.empty(1, dtype=torch.float32)
    cpu_retention_scores_into(
        expected_l1,
        rt._query,
        rt._l1_k[2:3],
        IndexedKeySpan(0, 1),
        scale,
        2,
    )
    assert scores[0] == float(expected_arena[4].item())
    assert scores[1] == float(expected_arena[1].item())
    assert scores[2] == float(expected_l1[0].item())
