# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention exact synchronous target attention implementation.

Task 6 replaces the legacy dense-attention compact decode with an exact
split-target path: canonical L1/L2/L3 tiers plus the current paged block are
turned into disjoint partial states, merged through the target workspace, and
cast once into the FP16 output. Sync backends bootstrap from paged history
with score-driven retention (design Section 11.3) and commit every decode
token through one per-token transaction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import torch

from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.attention.backends.swap_attn.transaction import (
    OverlayState,
    SlotOverlay,
    SpecRound,
)
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionImpl,
    TritonAttentionMetadata,
)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.swap_attn.partial_attention import KvSpan
    from vllm.v1.attention.backends.swap_attn.runtime import (
        SwapAttentionBatchContext,
        SwapAttentionLayerState,
        SwapAttentionRuntime,
    )


def _span_with_fill(span: KvSpan, fill: int) -> KvSpan:
    """Bind the current logical fill to a precreated span without mutating it.

    Indexed arena spans take their live descriptor as ``indices[:fill]`` so
    the CUDA producer sees ``indices.numel() == fill``; dense spans (the CPU
    L2 replica) only need the fill. The precreated state spans keep fill 0.
    """
    from vllm.v1.attention.backends.swap_attn.partial_attention import KvSpan

    if span.indices is not None:
        return KvSpan(
            span.keys,
            span.values,
            fill,
            span.start,
            indices=span.indices[:fill],
        )
    return KvSpan(span.keys, span.values, fill, span.start)


class _SwapAttentionLayer(Protocol):
    """Minimal layer surface consumed by the swapatt target path.

    ``AttentionLayer`` is an interface protocol without ``layer_name``, but
    every layer the swapatt backend is configured for carries it (see
    ``backend.py`` resolution). This protocol documents that access so mypy
    accepts it without weakening the surrounding types.
    """

    layer_name: str


class SwapAttentionImpl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from vllm.config import get_current_vllm_config
        from vllm.v1.attention.backends.swap_attn.config import (
            SwapAttentionConfig,
        )

        vllm_config = get_current_vllm_config()
        self._swapatt_config = SwapAttentionConfig.from_vllm_config(vllm_config)
        self._num_hidden_layers = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )

    def _is_configured_active_layer(self, layer_name: str) -> bool:
        config = getattr(self, "_swapatt_config", None)
        if config is None:
            return layer_name is not None
        if config.policy == "passthrough":
            return False
        from vllm.v1.attention.backends.swap_attn.config import (
            parse_qwen_layer_index,
        )

        num_layers = getattr(self, "_num_hidden_layers", None)
        if num_layers is None:
            return layer_name is not None

        layer_idx = parse_qwen_layer_index(layer_name)
        return layer_idx is not None and config.is_active_layer(layer_idx, num_layers)

    # ------------------------------------------------------------------
    # Exact split target attention
    # ------------------------------------------------------------------

    def _target_partial_attention(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query_block: torch.Tensor,
        key_block: torch.Tensor,
        value_block: torch.Tensor,
        output_block: torch.Tensor,
        *,
        include_cold: bool = True,
        round_identity: SpecRound | None = None,
        abs_start: int = 0,
    ) -> None:
        from vllm.v1.attention.backends.swap_attn.partial_attention import (
            KvSpan,
            cuda_partial_attention_into,
            empty_partial_state_,
            merge_target_states_into,
        )

        num_kv_groups = self.num_heads // self.num_kv_heads
        states = runtime.acquire_target_states(query_block.shape[0])
        try:
            assert state.l1_span is not None
            assert state.l2_span is not None
            partial_pair: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
            merge_pair: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
            if runtime.metrics_enabled and runtime._target_partial_event_pairs:
                slot, _generation = runtime._req_id_to_slot[req_id]
                li = runtime._layer_idx[layer_name]
                partial_pair = runtime._target_partial_event_pairs[li][slot]
                merge_pair = runtime._target_merge_event_pairs[li][slot]
                partial_pair[0].record(torch.cuda.current_stream())
            l2_fill = (
                runtime.get_l2_fill(req_id, layer_name) if runtime.config.uses_l2 else 0
            )
            l1_span = KvSpan(
                state.l1_span.keys,
                state.l1_span.values,
                runtime.get_l1_fill(req_id, layer_name),
                runtime.get_l1_start(req_id, layer_name),
            )
            l2_span = _span_with_fill(state.l2_span, l2_fill)
            if l2_span.fill + l1_span.fill == 0:
                empty_partial_state_(states.hot)
            else:
                cuda_partial_attention_into(
                    query_block,
                    l2_span,
                    l1_span,
                    states.hot,
                    num_kv_groups,
                    self.scale,
                    runtime.target_workspace.max_kv_rows,
                    causal=False,
                )

            assert state.block_span is not None
            state.block_span.keys = key_block
            state.block_span.values = value_block
            state.block_span.fill = key_block.shape[0]
            state.block_span.start = 0
            cuda_partial_attention_into(
                query_block,
                state.block_span,
                None,
                states.block,
                num_kv_groups,
                self.scale,
                runtime.target_workspace.max_kv_rows,
                causal=True,
            )

            if not include_cold:
                empty_partial_state_(states.cold)
            else:
                l3_fill = (
                    runtime.get_l3_fill(req_id, layer_name)
                    if runtime.config.uses_l3
                    else 0
                )
                if runtime.config.l3_backend == "cpu_async":
                    runtime.record_target_query_ready()
                    runtime.compute_cpu_l3_partial_async(
                        round_identity,
                        req_id,
                        layer_name,
                        query_block,
                        position_start=abs_start,
                        destination=states.cold,
                    )
                    torch.cuda.current_stream().wait_event(
                        runtime.target_result_h2d_event
                    )
                    runtime.wait_target_result_h2d()
                elif l3_fill == 0:
                    empty_partial_state_(states.cold)
                elif runtime.config.uses_cpu_l3:
                    runtime.compute_cpu_l3_partial_into(
                        req_id, layer_name, query_block, states.cold
                    )
                else:
                    assert state.l3_span is not None
                    cuda_partial_attention_into(
                        query_block,
                        _span_with_fill(state.l3_span, l3_fill),
                        None,
                        states.cold,
                        num_kv_groups,
                        self.scale,
                        runtime.target_workspace.max_kv_rows,
                        causal=False,
                    )

            if partial_pair is not None:
                partial_pair[1].record(torch.cuda.current_stream())
            if merge_pair is not None:
                merge_pair[0].record(torch.cuda.current_stream())
            merge_target_states_into(output_block, states)
            if merge_pair is not None:
                merge_pair[1].record(torch.cuda.current_stream())
        finally:
            runtime.release_target_states()

    def _draft_attention(
        self,
        runtime: SwapAttentionRuntime,
        layer_name: str,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        swapatt_ctx: SwapAttentionBatchContext,
    ) -> torch.Tensor:
        # One row per active request: hot L1+L2 plus the causal provisional
        # row for the current draft input. CPU L3 backends execute L2 through
        # the dense GPU L2 replica; GPU L3 backends execute the same L2 view
        # through the indexed arena span. The draft never reads L3 for value
        # aggregation (spec Section 6.5), so every backend sees the same
        # L1+L2 history and produces identical draft tokens. Draft writes
        # are provisional and never committed to the tiers (tier commit is
        # exclusively the target branch's job).
        runtime.increment_counter("draft_l3_read_rows", 0)
        req_ids = swapatt_ctx.req_ids
        q_start_np = swapatt_ctx.query_start_loc_np
        num_scheduled = swapatt_ctx.num_scheduled_tokens
        for i, req_id in enumerate(req_ids):
            state = runtime.require_layer_state(req_id, layer_name)
            q_start = int(q_start_np[i])
            q_end = q_start + int(num_scheduled[i])
            self._target_partial_attention(
                runtime,
                state,
                req_id,
                layer_name,
                query[q_start:q_end].contiguous(),
                key[q_start:q_end].contiguous(),
                value[q_start:q_end].contiguous(),
                output[q_start:q_end],
                include_cold=False,
            )
        # GPU promotion-trigger scoring (Task 6): one layer-local trigger bit
        # per request from the post-RoPE query row of the current draft token.
        # Runs on the compute stream with no host read; the speculator
        # resolves both statuses at the token boundary after the forward.
        # The draft forward feeds the full causal prefix (s rows at step s,
        # current row last, spec Section 10.1), so the trigger row is the
        # last row of the request's query span (Task 7 handoff). The guard
        # keeps cpu_async off this path: D's host pipeline is the only CPU
        # trigger producer.
        if runtime.config.l3_backend != "cpu_async":
            scorer = runtime.draft_trigger_scorer()
            promotion_pairs = runtime._promotion_score_event_pairs
            for i, req_id in enumerate(req_ids):
                step_index = int(num_scheduled[i]) - 1
                pair = None
                if runtime.metrics_enabled and promotion_pairs:
                    slot, _generation = runtime._req_id_to_slot[req_id]
                    li = runtime._layer_idx[layer_name]
                    pair = promotion_pairs[li][slot][step_index]
                    pair[0].record(torch.cuda.current_stream())
                scorer.enqueue_layer(
                    runtime,
                    req_id,
                    layer_name,
                    query[int(q_start_np[i]) + int(num_scheduled[i]) - 1],
                )
                if pair is not None:
                    pair[1].record(torch.cuda.current_stream())
        return output

    def _draft_score_hooks(
        self,
        runtime: SwapAttentionRuntime,
        layer_name: str,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor,
        swapatt_ctx,
    ) -> torch.Tensor:
        """Run one active layer's cpu_async draft score hooks.

        Call order is fixed: query-ready event, batched one-row D2H enqueue,
        C's draft attention (L1+L2 hot plus provisional block-causal with an
        empty cold range), then nonblocking CPU score dispatch. Inactive
        layers skip every hook and run C's draft attention directly.
        """
        if not self._is_configured_active_layer(layer_name):
            return self._draft_attention(
                runtime,
                layer_name,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                swapatt_ctx,
            )
        req_ids = tuple(swapatt_ctx.req_ids)
        runtime.record_query_ready(layer_name)
        runtime.enqueue_draft_score_transfers(
            layer_name,
            query,
            req_ids,
            swapatt_ctx.query_start_loc_np,
            swapatt_ctx.num_scheduled_tokens,
        )
        result = self._draft_attention(
            runtime,
            layer_name,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            swapatt_ctx,
        )
        runtime.dispatch_draft_score_jobs(layer_name)
        return result

    def _bootstrap_sync_exact_coverage(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        num_history: int,
        block_size: int,
    ) -> None:
        """Bootstrap tier coverage from paged prompt history (Section 11.3).

        Scores the paged history through the ordered tail-query window and
        selects with the reference ``select_retention``. Exact coverage holds
        through B = l1+l2+l3 with no EVICTED disposition; beyond B the
        configured sinks stay protected and the lowest-scoring non-sinks are
        permanently evicted. Every retained K/V row is copied exactly once
        from the paged cache.
        """
        plan = runtime.build_bootstrap_plan(
            req_id,
            layer_name,
            kv_cache,
            block_table,
            num_history,
            block_size,
        )
        plan.validate()
        runtime.apply_bootstrap_plan(plan, kv_cache, block_table, block_size)

    def _commit_sync_input_to_tiers(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query_row: torch.Tensor,
        key_row: torch.Tensor,
        value_row: torch.Tensor,
        token_sequence: int,
    ) -> None:
        """Commit one decode token through the per-token transaction.

        The journal records the post-RoPE query row (q_heads wide); the
        key/value activation rows are written into L1 through
        ``apply_tier_writes``' ``source_rows``.
        """
        slot, generation = runtime._req_id_to_slot[req_id]
        round_id = runtime.freeze_round(slot, generation, req_id=req_id)
        runtime.set_proposal_length(req_id, 0)
        runtime.record_target_query_journal(
            round_id,
            req_id,
            layer_name,
            query_row.unsqueeze(0),
            token_sequence,
        )
        plan = runtime.build_tier_commit_plan(round_id, req_id, layer_name)
        runtime.mark_target_postprocess_done(round_id)
        runtime.apply_tier_writes(
            plan, source_rows={token_sequence: (key_row, value_row)}
        )
        runtime.publish_l2_replica(plan)
        runtime.commit_barrier(round_id)

    def _compact_decode(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query_block: torch.Tensor,
        key_block: torch.Tensor,
        value_block: torch.Tensor,
        output_block: torch.Tensor,
        token_sequence: int = -1,
    ) -> None:
        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionPhase,
        )

        layer_config = runtime._config
        phase = state.phase
        if phase != SwapAttentionPhase.READY and phase != SwapAttentionPhase.COMPRESSED:
            raise RuntimeError(
                f"SwapAttention: _compact_decode requires READY or COMPRESSED, "
                f"got {phase} for req_id={req_id} layer={layer_name} "
                f"policy={layer_config.policy}"
            )

        self._target_partial_attention(
            runtime,
            state,
            req_id,
            layer_name,
            query_block,
            key_block,
            value_block,
            output_block,
        )
        self._commit_sync_input_to_tiers(
            runtime,
            state,
            req_id,
            layer_name,
            query_block[0],
            key_block[0],
            value_block[0],
            token_sequence,
        )

    def _direct_decode_span(
        self,
        runtime: SwapAttentionRuntime,
        state: SwapAttentionLayerState,
        req_id: str,
        layer_name: str,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        q_start_np: np.ndarray,
        i: int,
        num_computed: np.ndarray,
    ) -> None:
        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionPhase,
        )

        phase = state.phase
        decode_start = int(q_start_np[i])
        decode_q = query[decode_start]
        decode_k = key[decode_start]
        decode_v = value[decode_start]

        if phase == SwapAttentionPhase.READY:
            num_history = int(num_computed[i])
            if num_history > 0:
                runtime.increment_counter("bootstrap_layer_calls")
                block_table = attn_metadata.block_table[i]
                block_size = kv_cache.shape[2]
                self._bootstrap_sync_exact_coverage(
                    runtime,
                    state,
                    req_id,
                    layer_name,
                    kv_cache,
                    block_table,
                    num_history,
                    block_size,
                )

        runtime.increment_counter("compact_decode_layer_calls")
        self._compact_decode(
            runtime,
            state,
            req_id,
            layer_name,
            decode_q.unsqueeze(0),
            decode_k.unsqueeze(0),
            decode_v.unsqueeze(0),
            output[decode_start : decode_start + 1],
            token_sequence=int(num_computed[i]),
        )

        if phase == SwapAttentionPhase.READY:
            runtime.mark_layer_compressed(req_id, layer_name)

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if not is_forward_context_available():
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        ctx = get_forward_context()
        swapatt_ctx = ctx.additional_kwargs.get("swapatt")
        if swapatt_ctx is None:
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
        # Immutable per-forward draft/target mode. The model runner always
        # sets "target"; the speculator's draft forwards set "draft".
        swapatt_mode = ctx.additional_kwargs.get("swapatt_mode", "target")
        assert swapatt_mode in ("draft", "target"), (
            "swapatt forward requires an immutable draft/target mode"
        )

        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionPhase,
        )

        runtime = swapatt_ctx.runtime
        req_ids = swapatt_ctx.req_ids
        num_scheduled = swapatt_ctx.num_scheduled_tokens
        num_computed = swapatt_ctx.num_computed_tokens
        q_start_np = swapatt_ctx.query_start_loc_np

        layer_name = cast(_SwapAttentionLayer, layer).layer_name
        if not self._is_configured_active_layer(layer_name):
            runtime.increment_counter("native_full_attn_layer_calls", len(req_ids))
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        if swapatt_mode == "draft":
            # Draft attention reads canonical L1+L2 (indexed L2 execution view /
            # cold-arena rows) plus the causal provisional rows of the current
            # round. L3 values are never read for aggregation (2026-08-03 spec
            # Section 6.5).
            runtime.increment_counter("draft_attn_layer_calls", len(req_ids))
            if runtime.config.l3_backend == "cpu_async":
                return self._draft_score_hooks(
                    runtime,
                    layer_name,
                    query,
                    key,
                    value,
                    kv_cache,
                    attn_metadata,
                    output,
                    swapatt_ctx,
                )
            return self._draft_attention(
                runtime,
                layer_name,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                swapatt_ctx,
            )

        direct_spans: list[int] = []
        all_direct = True
        for i, req_id in enumerate(req_ids):
            if swapatt_ctx.is_prefilling[i]:
                all_direct = False
                continue
            if int(num_scheduled[i]) != 1:
                all_direct = False
                continue
            state = runtime.require_layer_state(req_id, layer_name)
            phase = state.phase
            if (
                phase != SwapAttentionPhase.READY
                and phase != SwapAttentionPhase.COMPRESSED
            ):
                all_direct = False
                continue
            direct_spans.append(i)

        if all_direct:
            result = output
            runtime.increment_counter("target_split_attn_layer_calls", len(req_ids))
        else:
            result = super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
            runtime.increment_counter("native_full_attn_layer_calls", len(req_ids))
            if direct_spans:
                runtime.increment_counter(
                    "target_split_attn_layer_calls", len(direct_spans)
                )

        for i, req_id in enumerate(req_ids):
            if not swapatt_ctx.is_prefilling[i]:
                continue
            state = runtime.require_layer_state(req_id, layer_name)
            q_start = int(q_start_np[i])
            q_end = q_start + int(num_scheduled[i])
            runtime.capture_bootstrap_query_tail(
                req_id, layer_name, query[q_start:q_end]
            )
            if (
                int(num_computed[i]) + int(num_scheduled[i])
                >= int(swapatt_ctx.prefill_lens[i])
                and state.phase == SwapAttentionPhase.PREFILLING
            ):
                runtime.mark_layer_ready(req_id, layer_name)

        frozen_rounds = ctx.additional_kwargs.get("swapatt_rounds") or {}
        for i in direct_spans:
            req_id = req_ids[i]
            state = runtime.require_layer_state(req_id, layer_name)
            if req_id in frozen_rounds:
                # Async flow: the runner's reordered commit owns this
                # request's live frozen round; the sync per-token commit
                # would conflict with it. Only the exact split target
                # attention runs here.
                q_start = int(q_start_np[i])
                q_end = q_start + int(num_scheduled[i])
                self._target_partial_attention(
                    runtime,
                    state,
                    req_id,
                    layer_name,
                    query[q_start:q_end].contiguous(),
                    key[q_start:q_end].contiguous(),
                    value[q_start:q_end].contiguous(),
                    output[q_start:q_end],
                    round_identity=frozen_rounds.get(req_id),
                    abs_start=int(num_computed[i]),
                )
                continue
            self._direct_decode_span(
                runtime,
                state,
                req_id,
                layer_name,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                q_start_np,
                i,
                num_computed,
            )

        # Frozen SpecRound identities and the layer->kv-cache-group binding
        # arrive through the forward context (Task 7 prepare_target_rounds;
        # Task 8 swapatt_cache_groups); cpu_async needs the round to journal
        # the pinned lease query into the B2 accepted-query journal.
        target_rounds = ctx.additional_kwargs.get("swapatt_rounds") or {}
        for i, req_id in enumerate(req_ids):
            if swapatt_ctx.is_prefilling[i] or i in direct_spans:
                continue
            state = runtime.require_layer_state(req_id, layer_name)
            q_start = int(q_start_np[i])
            q_end = q_start + int(num_scheduled[i])
            round_identity = target_rounds.get(req_id)
            if round_identity is None and runtime.config.l3_backend == "cpu_async":
                # The strict cpu_async barrier owns a frozen round for every
                # non-prefill target row; a missing round is a runner
                # invariant violation and must fail closed instead of
                # leaving the target rows unwritten.
                raise RuntimeError(
                    "SwapAttention: cpu_async target row without a frozen "
                    f"round (req_id={req_id}, layer={layer_name})"
                )
            self._target_partial_attention(
                runtime,
                state,
                req_id,
                layer_name,
                query[q_start:q_end].contiguous(),
                key[q_start:q_end].contiguous(),
                value[q_start:q_end].contiguous(),
                output[q_start:q_end],
                round_identity=round_identity,
                abs_start=int(num_computed[i]),
            )

        # B2 P7: record every active-layer target query row and publish the
        # per-row overlay transition (DRAFT -> TARGET for already-drafted
        # positions, RESERVED -> TARGET for the final proposed row) before
        # the query activation expires (2026-08-03 spec Section 14 / B2 item
        # 3). Requests without a round (sync backends, prefills) are skipped.
        if target_rounds:
            cache_groups = ctx.additional_kwargs.get("swapatt_cache_groups") or {}
            for i, req_id in enumerate(req_ids):
                if swapatt_ctx.is_prefilling[i]:
                    continue
                round_identity = target_rounds.get(req_id)
                if round_identity is None:
                    continue
                q_start = int(q_start_np[i])
                rows = int(num_scheduled[i])
                if not 1 <= rows <= runtime.max_target_rows:
                    raise RuntimeError(
                        f"SwapAttention: target rows {rows} outside "
                        f"[1, {runtime.max_target_rows}] for req_id={req_id} "
                        f"layer={layer_name}"
                    )
                cache_group = cache_groups.get(layer_name)
                if cache_group is None:
                    raise RuntimeError(
                        f"SwapAttention: no cache group bound for layer {layer_name}"
                    )
                start_position = int(num_computed[i])
                slots = attn_metadata.slot_mapping[q_start : q_start + rows]
                runtime.record_target_query_journal(
                    round_identity,
                    req_id,
                    layer_name,
                    query_block=query[q_start : q_start + rows],
                    position_start=start_position,
                )
                for r in range(rows):
                    runtime.set_overlay(
                        SlotOverlay(
                            request_slot=round_identity.request_slot,
                            request_generation=round_identity.request_generation,
                            round_id=round_identity.round_id,
                            cache_group=cache_group,
                            layer_name=layer_name,
                            absolute_position=start_position + r,
                            physical_slot=int(slots[r]),
                            state=OverlayState.TARGET,
                        )
                    )

        return result

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
