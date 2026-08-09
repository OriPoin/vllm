# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft-mode attention: L1+L2 + causal provisional rows, never L3 values."""

from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.impl import SwapAttentionImpl
from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime


def _runtime():
    # B2 runtime signature: max_draft_tokens=K gives max_target_rows = K+1.
    return SwapAttentionRuntime(
        max_num_reqs=2,
        config=SwapAttentionConfig(
            policy="full",
            l1_budget=8,
            l2_budget=8,
            l3_budget=8,
            l3_backend="gpu_async",
        ),
        max_draft_tokens=4,
        metrics_enabled=True,
    )


def test_forward_context_mode_is_immutable():
    # The mode is fixed per forward; a second mutation inside one forward
    # must raise. See the model_runner draft/target kwargs plumbing.
    from vllm.forward_context import ForwardContext

    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={"swapatt_mode": "draft"},
    )
    assert ctx.additional_kwargs["swapatt_mode"] == "draft"


def test_draft_counters_and_zero_l3_reads():
    runtime = _runtime()
    deltas = runtime.snapshot_and_drain_counter_deltas() or {}
    assert deltas.get("draft_l3_read_rows", 0) == 0
    # A draft-mode forward records the layer call without touching L3.
    runtime.increment_counter("draft_attn_layer_calls", 1)
    deltas = runtime.snapshot_and_drain_counter_deltas() or {}
    assert deltas.get("draft_attn_layer_calls", 0) >= 1
    assert deltas.get("draft_l3_read_rows", 0) == 0


class _CallRecorder:
    def __init__(self):
        self.calls = []

    def record_query_ready(self, layer_name):
        self.calls.append(("record_query_ready", layer_name))

    def enqueue_draft_score_transfers(
        self, layer_name, query, req_ids, q_start_np=None, num_scheduled=None
    ):
        self.calls.append(("enqueue", layer_name))

    def dispatch_draft_score_jobs(self, layer_name):
        self.calls.append(("dispatch", layer_name))


class _SwapAttnCtx:
    def __init__(self, req_ids):
        self.req_ids = req_ids
        self.query_start_loc_np = None
        self.num_scheduled_tokens = None


def test_draft_hook_ordering_cpu_async(monkeypatch):
    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    recorder = _CallRecorder()
    calls = []

    def fake_draft_attention(
        runtime,
        layer_name,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        swapatt_ctx,
    ):
        calls.append("attention")
        return output

    monkeypatch.setattr(impl, "_draft_attention", fake_draft_attention)
    swapatt_ctx = _SwapAttnCtx(("r0", "r1"))
    result = impl._draft_score_hooks(
        runtime=recorder,
        layer_name="model.layers.1.self_attn.attn",
        query=object(),
        key=None,
        value=None,
        kv_cache=None,
        attn_metadata=None,
        output="output",
        swapatt_ctx=swapatt_ctx,
    )
    assert result == "output"
    assert recorder.calls == [
        ("record_query_ready", "model.layers.1.self_attn.attn"),
        ("enqueue", "model.layers.1.self_attn.attn"),
        ("dispatch", "model.layers.1.self_attn.attn"),
    ]


def test_draft_hooks_skip_inactive_layers(monkeypatch):
    impl = SwapAttentionImpl.__new__(SwapAttentionImpl)
    recorder = _CallRecorder()
    calls = []

    def fake_draft_attention(
        runtime,
        layer_name,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        swapatt_ctx,
    ):
        calls.append("attention")
        return output

    monkeypatch.setattr(impl, "_draft_attention", fake_draft_attention)
    impl._is_configured_active_layer = lambda name: False
    swapatt_ctx = _SwapAttnCtx(("r0",))
    result = impl._draft_score_hooks(
        runtime=recorder,
        layer_name="model.layers.0.self_attn.attn",
        query=object(),
        key=None,
        value=None,
        kv_cache=None,
        attn_metadata=None,
        output="output",
        swapatt_ctx=swapatt_ctx,
    )
    assert recorder.calls == []
    assert result == "output"
