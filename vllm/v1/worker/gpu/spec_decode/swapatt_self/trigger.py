# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft-time promotion trigger scoring (2026-08-03 spec Sections 8 and 11).

Wraps the B1 deterministic retention scorer and stable selection. Runs on
the model compute stream after the post-RoPE query is available; writes one
layer-local trigger bit and a status record. Never builds or applies a tier
move plan, and never mutates canonical tiers.
"""

from typing import Any

import numpy as np
import torch

from vllm.v1.attention.backends.swap_attn.retention import (
    IndexedKeySpan,
)
from vllm.v1.attention.backends.swap_attn.retention_scores import (
    cpu_retention_scores_into,
    cpu_select_retention_into,
    cuda_retention_scores_into,
    cuda_select_retention_into,
    read_selection_trigger,
)
from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime


class DraftTriggerScorer:
    """Per-layer promotion trigger producer; never mutates canonical tiers."""

    def score_and_trigger_sync(
        self,
        runtime: SwapAttentionRuntime,
        req_id: str,
        layer_name: str,
        query: torch.Tensor,
    ) -> int:
        """Synchronous CPU oracle used only by the model-free unit tests."""
        state: Any = runtime.require_layer_state(req_id, layer_name)
        l2_seq = state.l2_seq[: int(state.l2_fill)]
        l3_seq = state.l3_seq[: int(state.l3_fill)]
        sink_seq = state.sink_seq[: int(state.sink_fill)]
        candidate_positions = torch.from_numpy(np.concatenate([l2_seq, l3_seq])).to(
            query.device
        )
        n = candidate_positions.numel()
        if n == 0:
            # Empty partition: no rows to promote, never a trigger.
            return 0

        # B1 P1: deterministic row scores over the frozen cold key arena.
        keys = runtime.cold_keys(req_id, layer_name)  # [num_rows, 8, 128] FP16
        span = IndexedKeySpan(0, n)
        buffers = runtime.retention_buffers(req_id, layer_name)  # B2-owned
        scale = runtime.attention_scale()
        scores = buffers.scores[:n]
        cpu_retention_scores_into(scores, query, keys, span, scale)

        # B1 P2/P3: stable selection and trigger comparison.
        sink_positions = torch.from_numpy(sink_seq).to(query.device)
        current_l3 = torch.from_numpy(l3_seq).to(query.device)
        cpu_select_retention_into(
            buffers, candidate_positions, sink_positions, current_l3
        )
        return int(read_selection_trigger(buffers))

    def enqueue_layer(
        self,
        runtime: SwapAttentionRuntime,
        req_id: str,
        layer_name: str,
        query: torch.Tensor,
    ) -> None:
        """Enqueue P1/P2/P3 on the current compute stream with no host read."""
        if query.device.type != "cuda":
            raise RuntimeError("gpu_async trigger requires a CUDA query")
        workspace = runtime.draft_trigger_workspace(req_id, layer_name)
        physical_count = int(workspace.cold_keys.shape[0])
        cuda_retention_scores_into(
            workspace.physical_scores,
            query,
            workspace.cold_keys,
            IndexedKeySpan(0, physical_count),
            workspace.scale,
            status=workspace.score_status,
            check_status=False,
        )
        n = workspace.candidate_count
        torch.index_select(
            workspace.physical_scores,
            0,
            workspace.candidate_rows[:n],
            out=workspace.selection.scores[:n],
        )
        cuda_select_retention_into(
            workspace.selection,
            workspace.candidate_positions[:n],
            workspace.sink_positions[: workspace.sink_count],
            workspace.current_l3_positions[: workspace.l3_count],
            status=workspace.selection_status,
            check_status=False,
        )
        workspace.trigger.copy_(workspace.selection.counts[3:4])


def resolve_token_boundary(
    active_req_ids: list[str],
    trigger_bits: np.ndarray,  # [num_active_reqs] int64, OR-reduced on GPU
    k: int,
    step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decide ragged proposal lengths at the token boundary.

    Returns (lengths, first_trigger_steps) over the packed active space.
    Requests with a trigger stop at ``step`` (VERIFY_PROMOTION); requests at
    step == k with no trigger stop at k (VERIFY_LIMIT); earlier steps keep
    length 0 (CONTINUE).
    """
    lengths = np.zeros(len(active_req_ids), dtype=np.int32)
    first_triggers = np.zeros(len(active_req_ids), dtype=np.int32)
    for i, bit in enumerate(trigger_bits):
        if bit:
            lengths[i] = step
            first_triggers[i] = step
        elif step == k:
            lengths[i] = step
    return lengths, first_triggers
