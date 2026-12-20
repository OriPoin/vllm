# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""B2's ReplayScoreSelector: physical key access for the B1 replay core.

The selector resolves B1 ``CandidateRef`` metadata to physical KV: COLD rows
live in the fixed cold arena, L1 rows in the circular L1 ring, and TARGET
rows in scheduler-owned paged slots. It never moves or reorders canonical
K/V and never allocates result tensors during decode.
"""

from collections.abc import Sequence

from vllm.v1.attention.backends.swap_attn.retention import (
    AcceptedInputRef,
    CandidateRef,
    StableSelection,
)


class ArenaReplayScoreSelector:
    """Scores one accepted query against current cold/L1/TARGET candidates.

    One arena-span score call plus at most one L1 and one TARGET one-row call
    per ``score()`` invocation; the runtime resolves the stable retention
    selection into the preallocated selection buffers it owns.
    """

    def __init__(self, runtime, req_id: str, layer_name: str):
        self._runtime = runtime
        self._req_id = req_id
        self._layer_name = layer_name
        self._direct = None

    def bind(self, record, span, journal, layer_idx: int, slot: int) -> None:
        """Pin validated per-plan context for direct scoring (see
        ``SwapAttentionRuntime.score_replay_candidates_direct``)."""
        self._direct = (record, span, journal, layer_idx, slot)

    def score(
        self,
        query: AcceptedInputRef,
        candidates: Sequence[CandidateRef],
        current_l3_positions: frozenset[int],
    ) -> StableSelection:
        runtime = self._runtime
        if self._direct is not None:
            record, span, journal, layer_idx, slot = self._direct
            return runtime.score_replay_candidates_direct(
                record,
                span,
                journal,
                layer_idx,
                slot,
                query,
                list(candidates),
                current_l3_positions,
            )
        return runtime.score_replay_candidates(
            self._req_id,
            self._layer_name,
            query,
            list(candidates),
            current_l3_positions,
        )
