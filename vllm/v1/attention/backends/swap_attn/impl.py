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

import os
import time
import time as _time
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import torch

from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.attention.backends.swap_attn._perf_debug import (
    ENABLED as _TIME_DEBUG,
)
from vllm.v1.attention.backends.swap_attn._perf_debug import (
    bump as _boot_count,
)
from vllm.v1.attention.backends.swap_attn._perf_debug import (
    accumulate as _accumulate,
)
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

    def _cpu_async_batched(self, runtime: SwapAttentionRuntime) -> bool:
        """Whether the batched cpu_async dispatch owns this layer's target rows.

        Gated on a runtime capability probe, so the grouped path is opted into
        only where the workspace, pool, and streams all support it. Otherwise
        the per-request path stays in charge, unchanged.
        """
        import os as _os
        if _os.environ.get("SWAPATT_DISABLE_BATCH_DISPATCH") == "1":
            return False
        return (
            runtime.config.l3_backend == "cpu_async"
            and runtime.target_batch_supported()
        )

    def _target_partial_batched_layer(
        self,
        runtime: SwapAttentionRuntime,
        layer_name: str,
        requests: list[tuple[str, int, int, int]],
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        round_ids: dict,
    ) -> None:
        """Serve one layer's cpu_async target rows with layer-wide dispatch.

        Per-request arithmetic is untouched: each request keeps its own row
        count, spans, partial states, retention permutation, and merge. Only the
        dispatch boundary moves from per-request to per-layer, so a layer pays
        one bulk query D2H, one CPU generation, and one result H2D event instead
        of one of each per request.

        ``requests`` holds ``(req_id, q_start, rows, position_start)``. Every
        request must carry a frozen round; the caller enforces that before
        choosing this path.
        """
        from vllm.v1.attention.backends.swap_attn.partial_attention import (
            KvSpan,
            cuda_partial_attention_into,
            empty_partial_state_,
            merge_target_states_into,
        )

        num_kv_groups = self.num_heads // self.num_kv_heads
        _bt_total = _time.perf_counter_ns() if _TIME_DEBUG else 0
        acquired: list = []
        finished = False
        try:
            # One q_ready record for the layer, exactly as the per-request path
            # records one before its own D2H: the transfer stream must not read
            # a query row before the compute stream has produced it. Recording
            # once is sufficient because every row slice of this layer comes
            # from the same tensor, produced upstream of this forward; the rows
            # are already-laid-out views, so no copy is enqueued in between.
            runtime.record_target_query_ready()
            # Phase 1 (per request): the layer's independent GPU partials, then
            # stage this request's query D2H and CPU work for the layer batch.
            _bt1 = _time.perf_counter_ns() if _TIME_DEBUG else 0
            for req_id, q_start, rows, position_start in requests:
                if _TIME_DEBUG:
                    _bt_req = _time.perf_counter_ns()
                q_end = q_start + rows
                state = runtime.require_layer_state(req_id, layer_name)
                slot, _generation = runtime.slot_of(req_id)
                mirror = runtime.tier_mirror(layer_name, slot)
                states = runtime.acquire_target_states(rows, slot)
                # Per-(layer, slot) CUDA timing pairs, exactly as the
                # per-request path records them: the commit reader resolves
                # every live slot of every active layer, so each request's
                # pair must be recorded on this path too.
                pair: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
                merge_pair: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
                if runtime.metrics_enabled and runtime._target_partial_event_pairs:
                    li_e = runtime._layer_idx[layer_name]
                    pair = runtime._target_partial_event_pairs[li_e][slot]
                    merge_pair = runtime._target_merge_event_pairs[li_e][slot]
                    pair[0].record(torch.cuda.current_stream())
                assert state.l1_span is not None
                assert state.l2_span is not None
                assert state.block_span is not None
                l1_span = KvSpan(
                    state.l1_span.keys,
                    state.l1_span.values,
                    mirror.l1_fill,
                    mirror.l1_start,
                )
                l2_span = _span_with_fill(
                    state.l2_span,
                    mirror.l2_fill if runtime.config.uses_l2 else 0,
                )
                query_block = query[q_start:q_end].contiguous()
                key_block = key[q_start:q_end].contiguous()
                value_block = value[q_start:q_end].contiguous()
                output_block = output[q_start:q_end]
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
                state.block_span.keys = key_block
                state.block_span.values = value_block
                state.block_span.fill = rows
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
                # Stage every request, empty L3 included: the single-request
                # path also journals the query and transfers the fixed empty
                # sentinel when L3 holds nothing, and only the CPU dispatch is
                # skipped. stage_target_partial_request owns that branch on the
                # lease state, so the sentinel lands where the flush copies from.
                runtime.stage_target_partial_request(
                    round_ids[req_id],
                    req_id,
                    layer_name,
                    query_block,
                    position_start=position_start,
                    slot=slot,
                )
                if pair is not None:
                    pair[1].record(torch.cuda.current_stream())
                acquired.append((states, output_block, merge_pair))
                if _TIME_DEBUG:
                    _accumulate("bt_stage", _time.perf_counter_ns() - _bt_req)
            if _TIME_DEBUG:
                _bt2 = _time.perf_counter_ns()
                _accumulate("bt_phase1", _bt2 - _bt1)
            # Phase 2 (per layer): one query D2H, one CPU generation, one
            # result H2D event covering every staged request.
            runtime.watch_target_batch([entry[0].cold for entry in acquired])
            runtime.flush_target_batch()
            # The compute stream reads the staged result in phase 3, so it must
            # observe the result H2D before the merge consumes it.
            torch.cuda.current_stream().wait_event(
                runtime.target_result_h2d_event
            )
            runtime.join_target_batch()
            finished = True
            if _TIME_DEBUG:
                _bt3 = _time.perf_counter_ns()
                _accumulate("bt_phase2", _bt3 - _bt2)
            # Phase 3 (per request): merge the three states into the output.
            for states, output_block, merge_pair in acquired:
                if merge_pair is not None:
                    merge_pair[0].record(torch.cuda.current_stream())
                merge_target_states_into(output_block, states)
                if merge_pair is not None:
                    merge_pair[1].record(torch.cuda.current_stream())
            if _TIME_DEBUG:
                _bt4 = _time.perf_counter_ns()
                _accumulate("bt_phase3", _bt4 - _bt3)
                _accumulate("bt_total", _bt4 - _bt_total)
        finally:
            if not finished:
                # Abandoning before the batch was discarded leaves the staged
                # leases held; publishing it already handed them to the pool.
                runtime.discard_target_batch()
            for req_id, _q_start, _rows, _position in requests:
                slot, _generation = runtime.slot_of(req_id)
                runtime.release_target_states(slot)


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
        _t_total = _time.perf_counter_ns() if _TIME_DEBUG else 0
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
            li_m = runtime._layer_idx[layer_name]
            slot_m, _ = runtime._req_id_to_slot[req_id]
            mirror = runtime._tier_mirrors[li_m][slot_m]
            l2_fill = mirror.l2_fill if runtime.config.uses_l2 else 0
            l1_span = KvSpan(
                state.l1_span.keys,
                state.l1_span.values,
                mirror.l1_fill,
                mirror.l1_start,
            )
            l2_span = _span_with_fill(state.l2_span, l2_fill)
            # cpu_async: publish the CPU cold range before the layer's hot and
            # block partial attention so the worker shards overlap that
            # independent GPU work; the join happens after the block partial.
            cpu_async_pending = (
                include_cold
                and runtime.config.uses_l3
                and runtime.config.l3_backend == "cpu_async"
            )
            if l2_span.fill + l1_span.fill == 0:
                empty_partial_state_(states.hot)
            else:
                if _TIME_DEBUG:
                    _tp = _time.perf_counter_ns()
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
                if _TIME_DEBUG:
                    _accumulate("tg_hot", _time.perf_counter_ns() - _tp)
            assert state.block_span is not None
            state.block_span.keys = key_block
            state.block_span.values = value_block
            state.block_span.fill = key_block.shape[0]
            state.block_span.start = 0
            if _TIME_DEBUG:
                _tb = _time.perf_counter_ns()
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
            if _TIME_DEBUG:
                _accumulate("tg_block", _time.perf_counter_ns() - _tb)
            if not include_cold:
                empty_partial_state_(states.cold)
            elif cpu_async_pending:
                # Submit AFTER the two GPU partials above are queued. The submit
                # begins with a blocking D2H of the query block onto the
                # transfer stream; issuing it here lets that wait run while the
                # just-queued hot/block partial kernels keep the GPU busy.
                # Submitting first (the previous order) stalled the host with an
                # empty GPU queue -- measured as 34% GPU idle at 16k and
                # 11.4 ms/layer inside that blocking copy, against 97% GPU
                # utilization for the baseline. The query block is read-only
                # here and the CPU result is consumed only by the join below,
                # so the reorder changes no data dependency.
                _t0 = _time.perf_counter_ns()
                runtime.record_target_query_ready()
                runtime.compute_cpu_l3_partial_async(
                    round_identity,
                    req_id,
                    layer_name,
                    query_block,
                    position_start=abs_start,
                    destination=states.cold,
                )
                if _TIME_DEBUG:
                    _accumulate("cpu_submit", _time.perf_counter_ns() - _t0)
                _t1 = _time.perf_counter_ns()
                if _TIME_DEBUG:
                    _tj = _time.perf_counter_ns()
                runtime.join_cpu_l3_partial_async(states.cold)
                if _TIME_DEBUG:
                    _accumulate("tg_join", _time.perf_counter_ns() - _tj)
                    _tj2 = _time.perf_counter_ns()
                torch.cuda.current_stream().wait_event(
                    runtime.target_result_h2d_event
                )
                runtime.wait_target_result_h2d()
                if _TIME_DEBUG:
                    _accumulate("tg_h2dwait", _time.perf_counter_ns() - _tj2)
                if _TIME_DEBUG:
                    _accumulate("cpu_join", _time.perf_counter_ns() - _t1)
            else:
                l3_fill = (
                    mirror.l3_fill
                    if runtime.config.uses_l3
                    else 0
                )
                if l3_fill == 0:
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
            _t2 = _time.perf_counter_ns()
            merge_target_states_into(output_block, states)
            if _TIME_DEBUG:
                _accumulate("merge", _time.perf_counter_ns() - _t2)
            if merge_pair is not None:
                merge_pair[1].record(torch.cuda.current_stream())
            if _TIME_DEBUG:
                _now = _time.perf_counter_ns()
                _accumulate("target_total", _now - _t_total)
                _accumulate("__total__", _now - _t_total)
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
        if not self._draft_attention_rows(
            runtime, layer_name, query, key, value, output, swapatt_ctx
        ):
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

    def _draft_attention_rows(
        self,
        runtime: SwapAttentionRuntime,
        layer_name: str,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        swapatt_ctx: SwapAttentionBatchContext,
    ) -> bool:
        """Run a whole draft step's hot+block partial attention in two launches.

        Every (request, draft step) row of this layer shares one launch, so the
        draft pays per-layer dispatch instead of per-request dispatch -- the
        cost that keeps aggregate decode throughput from scaling with
        concurrency. Rows are independent in the kernel, so each row's
        arithmetic, and therefore every emitted draft token, is bit-identical
        to the per-request producer. Returns False having done nothing when the
        batched producer does not apply, leaving the caller the per-request
        path.
        """
        if not runtime.draft_rows_batched_ok():
            runtime.increment_counter("draft_rows_skip_config", 1)
            return False
        req_ids = swapatt_ctx.req_ids
        num_scheduled = swapatt_ctx.num_scheduled_tokens
        q_start_np = swapatt_ctx.query_start_loc_np
        count = len(req_ids)
        if not count or any(int(n) < 1 for n in num_scheduled[:count]):
            runtime.increment_counter("draft_rows_skip_schedule", 1)
            return False
        # The per-row kernel addresses Q/K/V by physical row offset, so the
        # batch must be row-major. The per-request producer pays a
        # `.contiguous()` copy per request; here it is one copy per layer
        # covering every request, which is what makes the batched producer
        # cheaper than the calls it replaces.
        q_rows = query if query.is_contiguous() else query.contiguous()
        k_rows = key if key.is_contiguous() else key.contiguous()
        v_rows = value if value.is_contiguous() else value.contiguous()
        layer_idx = runtime._layer_idx[layer_name]
        built = runtime.build_draft_row_layout(
            layer_idx, req_ids, q_start_np, num_scheduled
        )
        if built is None:
            runtime.increment_counter("draft_rows_skip_empty_hot", 1)
            return False
        rows, widest_hot_fill = built
        workspace = runtime._draft_workspace
        widest_block_fill = max(int(n) for n in num_scheduled[:count])
        if rows > workspace.max_target_rows:
            runtime.increment_counter("draft_rows_skip_width", 1)
            return False

        from vllm.v1.attention.backends.swap_attn.partial_attention import (
            BatchedSpan,
            cuda_partial_attention_rows_into,
            merge_rows_into,
        )

        layout = runtime._draft_layout
        head_dim = runtime._head_dim
        kv_heads = runtime._kv_heads
        groups = self.num_heads // self.num_kv_heads
        max_kv_rows = workspace.max_kv_rows
        pools = runtime._pools
        if max(widest_hot_fill, widest_block_fill) > max_kv_rows:
            runtime.increment_counter("draft_rows_skip_depth", 1)
            return False

        def slab(pool: torch.Tensor) -> torch.Tensor:
            return pool[layer_idx].view(-1, kv_heads, head_dim)

        states = workspace.states(rows)
        try:
            # Hot range: span 0 is the dense L2 replica, span 1 the L1 ring.
            # Plane 1 holds the all-zero ring start L2 always has; plane 9
            # disables causality, so this row set is fully non-causal exactly
            # like the per-request call.
            cuda_partial_attention_rows_into(
                q_rows,
                BatchedSpan(
                    slab(pools["l2_replica_k"]),
                    slab(pools["l2_replica_v"]),
                    runtime._config.l2_budget,
                    layout[0, :rows],
                    layout[1, :rows],
                    layout[2, :rows],
                ),
                BatchedSpan(
                    slab(pools["l1_k"]),
                    slab(pools["l1_v"]),
                    runtime._config.l1_budget,
                    layout[3, :rows],
                    layout[4, :rows],
                    layout[5, :rows],
                ),
                states.hot,
                groups,
                self.scale,
                max_kv_rows,
                widest_hot_fill,
                causal_limit=layout[9, :rows],
            )
            # Provisional block: the draft rows are their own K/V, so a row's
            # block is its request's `count`-row window starting at its first
            # draft row. Causality is row-local (plane 6), which is what makes
            # the last row of each request see the whole block -- the row the
            # speculator actually reads.
            cuda_partial_attention_rows_into(
                q_rows,
                BatchedSpan(
                    k_rows,
                    v_rows,
                    max_kv_rows,
                    layout[7, :rows],
                    layout[1, :rows],
                    layout[8, :rows],
                ),
                None,
                states.block,
                groups,
                self.scale,
                max_kv_rows,
                widest_block_fill,
                causal_limit=layout[6, :rows],
            )
            merge_rows_into(output, states)
        finally:
            workspace.release()
        runtime.increment_counter("draft_rows_batched", 1)
        return True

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
        if os.environ.get("SWAPATT_DRAFT_SCORE_OFF") == "1":
            # The promotion trigger only bounds how many draft tokens are
            # proposed; target verification independently decides acceptance,
            # so token identity is unaffected. With the trigger bypassed
            # (SWAPATT_TRIGGER_MAXLEN) its per-layer retention scoring feeds
            # no decision, and the whole score pipeline (query D2H, CPU score
            # jobs, token barrier) can be skipped: only the output-producing
            # draft attention runs.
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
        _boot_count("bs_call")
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
        _boot_count("bs_applied")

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
            _boot_count("marked_compressed")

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

        has_prefill = any(bool(v) for v in swapatt_ctx.is_prefilling)
        if all_direct:
            result = output
            runtime.increment_counter("target_split_attn_layer_calls", len(req_ids))
        elif has_prefill:
            # A prefill row's output is the native attention over its own
            # prompt and is never rewritten below, so the native kernel has
            # to run for the batch. Non-prefill rows sharing the batch are
            # overwritten by the split path and only pay this cost as part of
            # a mixed step.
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
        else:
            # Pure-decode batch: every row is rewritten by the exact split
            # path (_target_partial_attention / _compact_decode), whose merge
            # ends in output.copy_(states.final.output). The native
            # full-context attention over the whole paged KV therefore
            # computes nothing any consumer reads, so skipping it removes an
            # O(context) kernel launch per active layer per round (24 at 16k)
            # plus the compute-stream backlog it puts ahead of the per-layer
            # L3 rendezvous. K/V reach the paged cache through
            # do_kv_cache_update, a separate call from forward(), so the
            # cache state is unaffected.
            result = output
            runtime.increment_counter(
                "native_full_attn_skipped_layer_calls", len(req_ids)
            )
            runtime.increment_counter("target_split_attn_layer_calls", len(req_ids))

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
        # Batched dispatch is scoped to the pure-decode step, exactly as the
        # design specifies: a step that also carries prefill rows keeps the
        # per-request path, because the prefill row's native attention and the
        # target rows then share one launch whose ordering the per-request
        # path already handles.
        cpu_async_batched = self._cpu_async_batched(runtime) and not has_prefill
        batched_ids: set[str] = set()
        if cpu_async_batched:
            # Serve this layer's target rows in one batch. The batched set is
            # exactly the rows the per-request path would send through
            # _target_partial_attention: every non-prefill, non-direct row
            # (each of which must carry a frozen round under cpu_async) plus
            # the direct spans that carry one. Direct spans without a round
            # keep their _direct_decode_span path.
            batched: list[tuple[str, int, int, int]] = []
            for i, req_id in enumerate(req_ids):
                if swapatt_ctx.is_prefilling[i] or i in direct_spans:
                    continue
                if frozen_rounds.get(req_id) is None:
                    raise RuntimeError(
                        "SwapAttention: cpu_async target row without a frozen "
                        f"round (req_id={req_id}, layer={layer_name})"
                    )
                batched.append(
                    (
                        req_id,
                        int(q_start_np[i]),
                        int(num_scheduled[i]),
                        int(num_computed[i]),
                    )
                )
            for i in direct_spans:
                req_id = req_ids[i]
                if req_id not in frozen_rounds:
                    continue
                batched.append(
                    (
                        req_id,
                        int(q_start_np[i]),
                        int(num_scheduled[i]),
                        int(num_computed[i]),
                    )
                )
            if len(batched) > 1:
                # One request needs no grouping: the per-request path already
                # dispatches once and costs the same, so leave it in charge.
                self._target_partial_batched_layer(
                    runtime,
                    layer_name,
                    batched,
                    query,
                    key,
                    value,
                    output,
                    frozen_rounds,
                )
                batched_ids = {entry[0] for entry in batched}

        target_rounds = frozen_rounds
        for i, req_id in enumerate(req_ids):
            if swapatt_ctx.is_prefilling[i] or i in direct_spans:
                continue
            if req_id in batched_ids:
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

        # Direct single-row decode spans: the exact split target attention runs
        # here, as it does for the other non-prefill rows above.
        #
        # Under cpu_async every decode request carries a frozen round (the
        # runner opened it in prepare_target_rounds), so the per-request
        # _target_partial_attention form is the one to use -- it is the path
        # that reads the host cold tier. Only a round-less span (sync
        # backends) falls through to the synchronous _direct_decode_span.
        for i in direct_spans:
            req_id = req_ids[i]
            if req_id in batched_ids:
                # The layer-wide batch above already served this span.
                continue
            state = runtime.require_layer_state(req_id, layer_name)
            if req_id in frozen_rounds:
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

        # B2 P7: record every active-layer target query row and publish the
        # per-row overlay transition (DRAFT -> TARGET for already-drafted
        # positions, RESERVED -> TARGET for the final proposed row) before
        # the query activation expires (2026-08-03 spec Section 14 / B2 item
        # 3). Requests without a round (sync backends, prefills) are skipped.
        # A request served by the layer-wide batch above already had its
        # accepted-query journal written by the batch flush, so only the
        # overlay transition is left for it here.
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
                if req_id not in batched_ids:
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
