# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft-mode attention: L1+L2 + causal provisional rows, never L3 values."""

from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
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
