# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""cpu_async vs gpu_async pairwise parity gates (Subproject D).

Every gate runs the same exact-coverage profile (512 prompt + 128 outputs,
below B = 128 + 256 + 512 = 896) on both async backends and requires
bit-identical evidence: token IDs, per-round proposal lengths and
first-trigger steps, score-bit/trigger-bit/disposition SHA256 digests, and
zero complete-L3 transfer on the CPU side.
"""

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
MAX_TOKENS = 128


def _spec_config(k: int) -> dict:
    return {
        "method": "swapatt_self",
        "num_speculative_tokens": k,
        "draft_sample_method": "greedy",
    }


def _generate(backend: str, k: int, trace: bool = False):
    _check_hardware_prerequisites()
    model_path = resolve_model_path()
    prompt_ids = exact_prompt_token_ids(PROMPT_LEN)
    return speculative_generate(
        model_path,
        prompt_ids,
        MAX_TOKENS,
        backend,
        _spec_config(k),
        trace=trace,
    )


# The engine warmup batch occupies an earlier request generation; the
# request's own rounds are the highest generation in the trace.
def _request_rows(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    max_generation = max(int(row["request_generation"]) for row in rows)
    return [row for row in rows if int(row["request_generation"]) == max_generation]


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_pairwise_tokens_and_lengths_match(k):
    cpu = _generate("cpu_async", k, trace=True)
    gpu = _generate("gpu_async", k, trace=True)
    assert cpu["token_ids"] == gpu["token_ids"]
    assert cpu["proposal_lengths"] == gpu["proposal_lengths"]
    assert cpu["first_trigger_steps"] == gpu["first_trigger_steps"]


def test_pairwise_score_bit_digests_match():
    cpu = _generate("cpu_async", 4, trace=True)
    gpu = _generate("gpu_async", 4, trace=True)
    # The worker snapshot carries the committed round-trace rows. The
    # request slot is assigned by the scheduler and may differ between
    # engine instances, so rounds are keyed by (generation, round_id).
    key_fields = ("request_generation", "round_id")
    compare_fields = (
        "num_speculative_tokens",
        "draft_steps",
        "proposal_length",
        "first_trigger_step",
        "num_rejected",
        "accepted_count",
        "score_bits_sha256",
        "layer_trigger_bits_sha256",
        "tier_disposition_sha256",
        "emitted_token_ids",
    )
    cpu_by_round = {
        tuple(row[field] for field in key_fields): row
        for row in _request_rows(cpu["trace"])
    }
    gpu_by_round = {
        tuple(row[field] for field in key_fields): row
        for row in _request_rows(gpu["trace"])
    }
    assert cpu_by_round.keys() == gpu_by_round.keys()
    for key in cpu_by_round:
        for field in compare_fields:
            assert cpu_by_round[key][field] == gpu_by_round[key][field]


def test_zero_complete_l3_transfer():
    result = _generate("cpu_async", 4, trace=True)
    snap = result["snapshot"]
    assert snap is not None
    assert snap["counters"]["complete_l3_h2d_bytes"] == 0
    assert snap["counters"]["complete_l3_d2h_bytes"] == 0
