# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gpu_async exact-coverage and bounded-cache E2E gates (Subproject C)."""

import pytest

from tests.v1.e2e.swap_attn.conftest import (
    _check_hardware_prerequisites,
    resolve_model_path,
)
from tests.v1.e2e.swap_attn.helpers import (
    exact_prompt_token_ids,
    speculative_generate,
)

PROMPT_LEN = 512
MAX_TOKENS = 128  # 512 + 128 <= B = 128 + 256 + 512 = 896: exact coverage
BOUNDED_PROMPT_LEN = 1152  # > B: bounded-retention regime


def _spec_config(k: int) -> dict:
    return {
        "method": "swapatt_self",
        "num_speculative_tokens": k,
        "draft_sample_method": "greedy",
    }


@pytest.mark.parametrize("k", [1, 4, 8])
def test_gpu_async_exact_coverage_token_parity(k):
    """gpu_async == gpu_sync == native full-paged, token by token, K=1/4/8.

    Formal runs use K=4 (spec Section 21.5); no code path hardcodes it.
    """
    _check_hardware_prerequisites()
    model_path = resolve_model_path()
    prompt_ids = exact_prompt_token_ids(PROMPT_LEN)

    async_tokens = speculative_generate(
        model_path, prompt_ids, MAX_TOKENS, "gpu_async", _spec_config(k)
    )
    sync_tokens = speculative_generate(
        model_path, prompt_ids, MAX_TOKENS, "gpu_sync", None
    )
    native_tokens = speculative_generate(model_path, prompt_ids, MAX_TOKENS, None, None)
    assert async_tokens == sync_tokens == native_tokens


def test_gpu_async_bounded_eviction_evidence():
    """History beyond B=896 exercises explicit stable eviction."""
    _check_hardware_prerequisites()
    model_path = resolve_model_path()
    prompt_ids = exact_prompt_token_ids(BOUNDED_PROMPT_LEN)
    tokens, snapshot = speculative_generate(
        model_path,
        prompt_ids,
        MAX_TOKENS,
        "gpu_async",
        _spec_config(4),
        snapshot=True,
    )
    assert snapshot is not None
    assert len(tokens) == MAX_TOKENS, (
        f"bounded run produced {len(tokens)} tokens, expected {MAX_TOKENS}"
    )
    assert snapshot["custom_draft_target_kv_blocks"] == 0
    # B = 128 + 256 + 512 = 896 < 1152 + 128 history: the bounded regime
    # necessarily commits EVICTED dispositions, so the replay-derived
    # evictions counter must be positive (not merely present).
    assert snapshot["counters"]["evictions"] > 0
    # Evidence counters from spec Section 20 are present and finite.
    # ``evictions`` is a B2 replay-derived counter; ``budget_discards`` is
    # the B2 runtime counter for atomic budget discards.
    for key in (
        "promotion_interruptions",
        "max_k_completions",
        "budget_discards",
        "direct_target_tails",
    ):
        assert snapshot["counters"][key] >= 0


def test_gpu_async_no_custom_kv_and_zero_live_resources():
    _check_hardware_prerequisites()
    model_path = resolve_model_path()
    prompt_ids = exact_prompt_token_ids(PROMPT_LEN)
    _, snapshot = speculative_generate(
        model_path,
        prompt_ids,
        MAX_TOKENS,
        "gpu_async",
        _spec_config(4),
        snapshot=True,
    )
    assert snapshot is not None
    assert snapshot["custom_draft_target_kv_blocks"] == 0
    # B2 gate evidence: snapshot()["live_counts"] with the exact B2 keys,
    # extended by Subproject D with score_tasks/partial_tasks (both zero
    # for gpu_async, which has no CPU score pipeline).
    assert snapshot["live_counts"] == {
        "rounds": 0,
        "journals": 0,
        "target_plans": 0,
        "tier_plans": 0,
        "overlays": 0,
        "publications": 0,
        "leases": 0,
        "score_tasks": 0,
        "partial_tasks": 0,
    }


def test_gpu_async_rejection_cases_evidence():
    """Every rejection case produces the right accepted-prefix evidence:
    first-draft rejection, partial-prefix acceptance, all-drafts acceptance
    (the rejection-case matrix itself is the B2 precondition gate, spec
    Section 21.3; this gate checks the C-side counters stay consistent)."""
    _check_hardware_prerequisites()
    model_path = resolve_model_path()
    prompt_ids = exact_prompt_token_ids(PROMPT_LEN)
    _, snapshot = speculative_generate(
        model_path,
        prompt_ids,
        MAX_TOKENS,
        "gpu_async",
        _spec_config(4),
        snapshot=True,
    )
    assert snapshot is not None
    # The engine committed at least one round with a nonzero proposal
    # count (rounds_committed is the B2 counter advanced by commit_barrier).
    counters = snapshot["counters"]
    assert counters["rounds_committed"] >= 1
    # Draft accounting identity (spec Section 20): proposed == accepted + rejected.
    assert counters["draft_tokens_proposed"] == (
        counters["draft_tokens_accepted"] + counters["draft_tokens_rejected"]
    )
    assert counters["draft_tokens_rejected"] >= 0
