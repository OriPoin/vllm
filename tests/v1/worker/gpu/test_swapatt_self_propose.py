# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttentionSelfSpeculator ragged propose loop tests.

Minimal corrections to the task brief (documented in the Task 7 report):
- The brief's ``_make_speculator`` stub omits the per-request round metadata
  dicts that the brief's own tests exercise via ``_start_proposal_round`` and
  ``complete_round``; the stub mirrors the module's per-round state here.
- ``_input_batch`` additionally carries ``is_prefilling_np`` because
  ``prepare_target_rounds`` consults it.
"""

import types
from unittest import mock

import numpy as np
import pytest
import torch

from vllm.config import (
    AttentionConfig,
    ModelConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime
from vllm.v1.attention.backends.swap_attn.transaction import SpecRound
from vllm.v1.worker.gpu import model_runner as mrv2
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.swapatt_self.speculator import (
    SwapAttentionSelfSpeculator,
)


def _make_speculator(k: int) -> SwapAttentionSelfSpeculator:
    spec = SwapAttentionSelfSpeculator.__new__(SwapAttentionSelfSpeculator)
    spec.num_speculative_steps = k
    spec.max_num_reqs = 16
    spec.device = torch.device("cpu")
    spec.draft_tokens = torch.zeros(16, k, dtype=torch.int64)
    spec.draft_token_lengths = np.zeros(16, dtype=np.int32)
    spec._proposal_lengths = np.zeros(16, dtype=np.int32)
    spec._active_mask = np.zeros(16, dtype=np.bool_)
    spec._compact_idx = np.zeros(16, dtype=np.int32)
    spec._rounds = {}
    spec._round_draft_start = {}
    spec._round_batch_index = {}
    spec._round_request_state_index = {}
    spec._round_proposal_length = {}
    spec._draft_slot_by_layer_position = {}
    spec._next_input_position = {}
    spec._first_trigger_step = np.zeros(16, dtype=np.int32)
    spec._trigger_bits_per_step = {}
    return spec


def _input_batch(req_ids):
    return types.SimpleNamespace(
        req_ids=req_ids,
        is_prefilling_np=np.zeros(len(req_ids), dtype=bool),
    )


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_max_k_verify_without_promotion(k):
    spec = _make_speculator(k)
    spec._trigger_bits_per_step = {step: [0] * 4 for step in range(1, k + 1)}
    lengths, _ = spec._run_propose_steps(4, k)
    assert lengths.tolist() == [k] * 4


def test_first_step_promotion_triggers_length_one():
    spec = _make_speculator(4)
    spec._trigger_bits_per_step = {
        1: [1, 0, 0, 0],
        2: [0] * 4,
        3: [0] * 4,
        4: [0] * 4,
    }
    lengths, _ = spec._run_propose_steps(4, 4)
    assert lengths.tolist() == [1, 4, 4, 4]


@pytest.mark.parametrize("k", [2, 4, 8])
def test_middle_step_promotion_triggers(k):
    mid = k // 2
    spec = _make_speculator(k)
    spec._trigger_bits_per_step = {
        step: ([0] * 4 if step < mid else [1, 0, 0, 0]) for step in range(1, k + 1)
    }
    lengths, _ = spec._run_propose_steps(4, k)
    assert lengths[0] == mid
    assert lengths[1:].tolist() == [k, k, k]


@pytest.mark.parametrize("k", [4, 8])
def test_mixed_ragged_lengths_1_3_k(k):
    spec = _make_speculator(k)
    # Request 0 triggers at step 1; request 1 at step 3; request 2 never.
    spec._trigger_bits_per_step = {
        1: [1, 0, 0, 0, 0],
        2: [0] * 5,
        3: [0, 1, 0, 0, 0],
        **{step: [0] * 5 for step in range(4, k + 1)},
    }
    lengths, _ = spec._run_propose_steps(5, k)
    assert lengths.tolist() == [1, 3, k, k, k]


def test_triggering_proposal_token_retained():
    spec = _make_speculator(4)
    spec._trigger_bits_per_step = {
        1: [1, 0],
        2: [0, 0],
        3: [0, 0],
        4: [0, 0],
    }
    lengths, tokens = spec._run_propose_steps(2, 4)
    assert lengths[0] == 1
    # The proposal token produced at the triggering step is retained.
    assert int(tokens[0, 0]) == spec._stub_proposal_token(0, 1)


def test_active_set_compaction_stops_triggered_requests():
    spec = _make_speculator(4)
    active_after_1 = spec._compact_active(
        np.array([True, True, True]), np.array([1, 0, 0])
    )
    assert active_after_1.tolist() == [False, True, True]
    active_after_2 = spec._compact_active(active_after_1, np.array([0, 0, 1]))
    assert active_after_2.tolist() == [False, True, False]


def test_boundary_byte_counter_uses_actual_trigger_status_view():
    spec = _make_speculator(4)
    spec.swapatt_runtime = mock.Mock()
    copied_view = torch.zeros(3, 2, dtype=torch.int64)
    spec._record_trigger_status_copy(copied_view)
    spec.swapatt_runtime.increment_counter.assert_any_call(
        "draft_trigger_status_d2h_bytes", 3 * 2 * 8
    )


def test_inactive_suffix_slots_remain_reserved():
    # Only the first d entries per request publish; suffix slots stay
    # RESERVED (B2 overlay semantics are asserted at the runtime level).
    spec = _make_speculator(8)
    spec._trigger_bits_per_step = {
        1: [1, 0],
        **{step: [0, 0] for step in range(2, 9)},
    }
    lengths, _ = spec._run_propose_steps(2, 8)
    assert lengths.tolist() == [1, 8]


def test_round_is_frozen_at_propose_and_reused_by_target():
    spec = _make_speculator(4)
    spec.swapatt_runtime = mock.Mock()
    spec.swapatt_runtime.request_snapshot.return_value = {
        "request_slot": 2,
        "request_generation": 9,
    }
    round_identity = SpecRound(2, 9, 12)
    spec.swapatt_runtime.freeze_round.return_value = round_identity
    opened = spec._start_proposal_round(
        "req_0", batch_index=0, request_state_index=5, p=100
    )
    assert opened is round_identity
    target_rounds = spec.prepare_target_rounds(_input_batch(["req_0"]))
    assert target_rounds == {"req_0": round_identity}
    spec.swapatt_runtime.freeze_round.assert_called_once()


def test_direct_target_opens_d_zero_round_once():
    spec = _make_speculator(4)
    spec.swapatt_runtime = mock.Mock()
    spec.swapatt_runtime.request_snapshot.return_value = {
        "request_slot": 3,
        "request_generation": 7,
    }
    direct = SpecRound(3, 7, 20)
    spec.swapatt_runtime.freeze_round.return_value = direct
    rounds = spec.prepare_target_rounds(_input_batch(["tail"]))
    assert rounds == {"tail": direct}
    spec.swapatt_runtime.set_proposal_length.assert_called_once_with("tail", 0)


def test_complete_round_removes_only_matching_identity():
    spec = _make_speculator(4)
    current = SpecRound(1, 4, 8)
    spec._rounds["req_0"] = current
    with pytest.raises(RuntimeError, match="round identity"):
        spec.complete_round("req_0", SpecRound(1, 4, 9))
    spec.complete_round("req_0", current)
    assert "req_0" not in spec._rounds


def _make_profile_runner():
    """Minimal GPUModelRunner exercising the dummy/profile execute_model path."""
    speculative_config = SpeculativeConfig(
        method="swapatt_self",
        num_speculative_tokens=4,
        draft_sample_method="greedy",
    )
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model="facebook/opt-125m",
            runner="generate",
            tokenizer="facebook/opt-125m",
            trust_remote_code=True,
            dtype="float16",
            seed=42,
            max_model_len=2048,
        ),
        speculative_config=speculative_config,
        attention_config=AttentionConfig(
            swap_policy="full", swap_l3_backend="gpu_async"
        ),
    )
    runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    runner.device = torch.device("cpu")
    runner.dtype = torch.float16
    runner.vllm_config = vllm_config
    runner.speculative_config = vllm_config.speculative_config
    runner.speculator = SwapAttentionSelfSpeculator(vllm_config, torch.device("cpu"))
    runner.swapatt_runtime = SwapAttentionRuntime(
        8, SwapAttentionConfig.from_vllm_config(vllm_config)
    )
    runner.speculator.swapatt_runtime = runner.swapatt_runtime
    runner.input_buffers = InputBuffers(8, 16, torch.device("cpu"))
    runner.cudagraph_manager = None
    runner.dp_size = 1
    runner.dp_rank = 0
    runner.is_encoder_decoder = False
    runner.lora_config = None
    runner.kv_connector = mock.Mock()
    runner.req_states = mock.Mock()
    runner.model_state = types.SimpleNamespace(prepare_inputs=lambda *a, **k: {})
    runner.supports_mm_inputs = False
    runner.is_first_pp_rank = True
    runner.eplb = mock.Mock()
    runner.model_config = mock.Mock()
    runner.is_last_pp_rank = True
    runner.use_aux_hidden_state_outputs = False
    runner.model = mock.Mock(return_value=torch.zeros(4, 4))
    return runner


def test_profile_dummy_run_skips_target_round_preparation():
    # profile_run -> _dummy_run(is_profile=True) -> execute_model(dummy_run=True)
    # feeds a dummy InputBatch whose fake req_ids carry no SwapAttention
    # runtime state; target round preparation must not run for dummy runs.
    runner = _make_profile_runner()
    scheduler_output = types.SimpleNamespace(
        num_scheduled_tokens={"_dummy_req_0": 4},
        total_num_scheduled_tokens=4,
        finished_req_ids=set(),
    )
    runner.execute_model(
        scheduler_output,
        dummy_run=True,
        skip_attn_for_dummy_run=True,
        is_profile=True,
    )
    assert runner._swapatt_rounds == {}


def test_eligibility_requires_only_draft_positions():
    # The scheduler lookahead guarantees blocks only for the K draft input
    # positions p..p+K-1; the target-only slot at p+K may still be
    # unallocated at propose time and must not gate eligibility.
    spec = _make_speculator(4)
    spec.max_model_len = 1024
    spec.swapatt_layer_to_cache_group = {"L0": 0}
    grid = np.full((1, 16, 5), -1, dtype=np.int64)
    grid[0, 0, :4] = [400, 401, 402, 403]
    spec._lookahead_slots_host = grid
    assert spec._request_can_draft(
        "req_0", batch_index=0, p=10, request_max_seq_len=100
    )
    grid[0, 0, 2] = -1
    assert not spec._request_can_draft(
        "req_0", batch_index=0, p=10, request_max_seq_len=100
    )


def test_eligibility_output_headroom():
    spec = _make_speculator(4)
    spec.max_model_len = 1024
    spec.swapatt_layer_to_cache_group = {"L0": 0}
    grid = np.zeros((1, 16, 5), dtype=np.int64)
    spec._lookahead_slots_host = grid
    assert spec._request_can_draft("req_0", 0, 10, 100)
    assert not spec._request_can_draft("req_0", 0, 96, 100)
    assert not spec._request_can_draft("req_0", 0, 10, 13)


def test_cpu_async_boundary_uses_runtime_barrier(monkeypatch):

    spec = _make_speculator(4)  # existing C fixture helper

    class _FakeRuntime:
        config = type("C", (), {"l3_backend": "cpu_async"})()

        def begin_draft_step(self, *, step, rounds):
            self.begun = (step, dict(rounds))

        def wait_draft_token_barrier(self, timeout=60.0):
            return {"r0": False, "r1": True, "r2": False, "r3": False}

    from vllm.v1.attention.backends.swap_attn.transaction import SpecRound

    spec._swapatt_runtime = _FakeRuntime()
    spec._rounds.update(
        {
            req_id: SpecRound(i, 0, 1)
            for i, req_id in enumerate(("r0", "r1", "r2", "r3"))
        }
    )
    bits = spec._cpu_async_token_boundary_bits(("r0", "r1", "r2", "r3"))
    assert bits.tolist() == [0, 1, 0, 0]


def test_cpu_async_step_reuses_c_frozen_rounds(monkeypatch):
    from vllm.v1.attention.backends.swap_attn.transaction import SpecRound

    spec = _make_speculator(4)
    runtime = mock.Mock()
    runtime.config.l3_backend = "cpu_async"
    spec._swapatt_runtime = runtime
    rounds = {req_id: SpecRound(i, 0, i + 1) for i, req_id in enumerate(("r0", "r1"))}
    spec._rounds.update(rounds)
    spec._begin_cpu_async_step(("r0", "r1"), step=2)
    runtime.begin_draft_step.assert_called_once_with(step=2, rounds=rounds)
    runtime.freeze_round.assert_not_called()


def test_cpu_async_barrier_failure_clears_matching_c_rounds(monkeypatch):
    from vllm.v1.attention.backends.swap_attn.transaction import SpecRound

    spec = _make_speculator(4)
    runtime = mock.Mock()
    runtime.config.l3_backend = "cpu_async"
    runtime.wait_draft_token_barrier.side_effect = RuntimeError("score failed")
    spec._swapatt_runtime = runtime
    rounds = {"r0": SpecRound(0, 0, 1), "r1": SpecRound(1, 0, 1)}
    spec._rounds.update(rounds)
    with pytest.raises(RuntimeError, match="score failed"):
        spec._cpu_async_token_boundary_bits(("r0", "r1"))
    assert "r0" not in spec._rounds and "r1" not in spec._rounds
