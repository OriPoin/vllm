# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler K lookahead and atomic budget discard for swapatt_self."""

import pytest

from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


def _confirm_initial_step(scheduler, requests):
    """Advance past the first schedule: feed its output back so the sampled
    token is appended (num_computed_tokens is advanced inside schedule())."""
    req_ids = [r.request_id for r in requests]
    req_to_index = {r.request_id: i for i, r in enumerate(requests)}
    scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index=req_to_index,
            sampled_token_ids=[[0] for _ in requests],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def _simulate_decode_step(scheduler, requests, spec_token_lists):
    """Run one schedule + output-advance + proposal-feed cycle."""
    req_ids = [r.request_id for r in requests]
    req_to_index = {r.request_id: i for i, r in enumerate(requests)}
    model_runner_output = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index=req_to_index,
        sampled_token_ids=[[0] for _ in requests],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    output = scheduler.schedule()
    scheduler.update_from_output(output, model_runner_output)
    scheduler.update_draft_token_ids(DraftTokenIds(req_ids, spec_token_lists))
    output = scheduler.schedule()
    # Feed the spec frame back so the computed-token accounting stays
    # consistent for the next cycle: schedule() advances num_computed_tokens
    # for every scheduled row, and only update_from_output adjusts for the
    # unconfirmed draft rows (all rejected here).
    scheduler.update_from_output(output, model_runner_output)
    return output


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_lookahead_slots_equal_k(k):
    scheduler = create_scheduler(
        num_speculative_tokens=k,
        speculative_method="swapatt_self",
    )
    assert scheduler.num_lookahead_tokens == k


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_ragged_d_plus_one_target_rows(k):
    scheduler = create_scheduler(
        num_speculative_tokens=k,
        max_num_seqs=8,
        speculative_method="swapatt_self",
    )
    requests = create_requests(num_requests=1, num_tokens=1)
    scheduler.add_request(requests[0])
    _confirm_initial_step(scheduler, requests)  # initial decode step, 1 row
    # Simulate a ragged proposal of length d (1 <= d <= k) from the worker.
    for d in {1: (1,), 2: (1, 2), 4: (2, 4), 8: (4, 8)}[k]:
        output = _simulate_decode_step(scheduler, requests, [list(range(100, 100 + d))])
        # d+1 target rows: mandatory current input plus d proposed inputs.
        assert output.num_scheduled_tokens[requests[0].request_id] == d + 1
        assert output.scheduled_spec_decode_tokens[requests[0].request_id] == (
            list(range(100, 100 + d))
        )
        assert requests[0].request_id not in output.discarded_spec_proposals


def test_atomic_budget_discard_emits_evidence():
    # max_num_batched_tokens=11: the first request takes its full 9 rows
    # (1+8), leaving a budget of 2 that cannot fit the second request's
    # d+1 = 4 rows, so the second proposal is discarded atomically.
    scheduler = create_scheduler(
        num_speculative_tokens=8,
        max_num_seqs=2,
        max_num_batched_tokens=11,
        speculative_method="swapatt_self",
    )
    requests = create_requests(num_requests=2, num_tokens=1)
    for request in requests:
        scheduler.add_request(request)
    _confirm_initial_step(scheduler, requests)  # both requests' initial decode steps
    # First request claims a full K=8 proposal; second a short d=3 proposal.
    output = _simulate_decode_step(
        scheduler,
        requests,
        [list(range(100, 108)), list(range(200, 203))],
    )
    assert output.discarded_spec_proposals == {requests[1].request_id: 3}
    # Discarded request schedules only its mandatory direct-target row.
    assert output.num_scheduled_tokens[requests[1].request_id] == 1
    assert requests[1].request_id not in output.scheduled_spec_decode_tokens
    # The surviving request keeps its full d+1 rows.
    assert output.num_scheduled_tokens[requests[0].request_id] == 9
    # The discarded request's spec_token_ids stay cleared.
    assert requests[1].spec_token_ids == []


def test_no_truncation_for_swapatt_self():
    scheduler = create_scheduler(
        num_speculative_tokens=4,
        max_num_seqs=1,
        max_num_batched_tokens=2,
        speculative_method="swapatt_self",
    )
    requests = create_requests(num_requests=1, num_tokens=1)
    scheduler.add_request(requests[0])
    _confirm_initial_step(scheduler, requests)
    output = _simulate_decode_step(scheduler, requests, [list(range(100, 104))])
    # 1+4 rows cannot fit in the budget of 2: atomic discard, never a silent
    # truncation into a different proposal length.
    assert output.discarded_spec_proposals == {requests[0].request_id: 4}
    assert output.num_scheduled_tokens[requests[0].request_id] == 1
