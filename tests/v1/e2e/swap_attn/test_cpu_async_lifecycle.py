# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""cpu_async lifecycle E2E gate: the 18 scenarios (parent design §17.4).

Each scenario runs a real Qwen3 generation on the ``cpu_async`` backend
with the scenario's profile from ``helpers.LIFECYCLE_SCENARIO_PROFILES``
and must complete with zero live runtime resources afterwards.
"""

import pytest

from tests.v1.e2e.swap_attn.helpers import run_lifecycle_scenario

SCENARIOS = [
    "exact_coverage_sync_parity",
    "exact_coverage_async_parity_no_custom_kv",
    "final_prefill_before_first_propose_all_drafts_accepted",
    "first_draft_rejection",
    "partial_prefix_acceptance",
    "all_drafts_accepted_bonus_output",
    "repeated_speculative_rounds",
    "chunked_final_prefill_bootstrap_16k",
    "mixed_prefill_decode_batch",
    "sixteen_concurrent_requests",
    "request_finish_at_round_boundary",
    "step_abort_rollback",
    "forced_preemption_and_rebuild",
    "remove_and_slot_reuse_queued_cpu_task",
    "remove_and_slot_reuse_completed_late_publication",
    # Renamed from parent-design "injected CPU worker exception and
    # timeout": an injected fault fails the engine closed, so the E2E leg
    # runs the healthy path and the fault-injection evidence is unit-level
    # (test_cpu_partial_attention.py / test_cpu_async_draft.py).
    "cpu_worker_fault_fail_closed",
    "compressed_streaming_continuation_cache_group_isolation",
    "exact_1024_token_decode_stress_clean_shutdown",
]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_lifecycle_scenario(scenario):
    result = run_lifecycle_scenario(scenario)
    assert result["ok"], scenario
    snap = result["snapshot"]
    assert snap is not None, scenario
    live = snap["live_counts"]
    assert live["score_tasks"] == 0, scenario
    assert live["partial_tasks"] == 0, scenario
    for key in (
        "rounds",
        "journals",
        "target_plans",
        "tier_plans",
        "overlays",
        "publications",
        "leases",
    ):
        assert live[key] == 0, key
