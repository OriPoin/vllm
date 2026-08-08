# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU promotion-trigger scoring for draft tokens (Task 6)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.attention.backends.swap_attn.retention_scores import (
    RetentionSelectionBuffers,
)
from vllm.v1.worker.gpu.spec_decode.swapatt_self.trigger import (
    DraftTriggerScorer,
    resolve_token_boundary,
)

Q_HEADS = 16
KV_HEADS = 8
HEAD_DIM = 128
SCALE = 1.0 / math.sqrt(HEAD_DIM)


class _StubLayerState:
    def __init__(self, l2_seq, l3_seq, sink_seq, l2_budget, l3_budget):
        self.l2_seq = np.array(l2_seq, dtype=np.int64)
        self.l3_seq = np.array(l3_seq, dtype=np.int64)
        self.sink_seq = np.array(sink_seq, dtype=np.int64)
        self.l2_fill = len(l2_seq)
        self.l3_fill = len(l3_seq)
        self.sink_fill = len(sink_seq)
        self.l2_budget = l2_budget
        self.l3_budget = l3_budget


class _StubRuntime:
    """Minimal B2 layer-state and cold-key view the trigger scorer consumes.

    ``cold_keys`` returns the frozen partition's L2+L3 key rows in seq
    order; row keys are boosted by ``hot_row`` (a row id) so the score
    ordering is deterministic.
    """

    def __init__(self, state, hot_row=None):
        self._state = state
        self._workspace: SimpleNamespace | None = None
        rows = list(state.l2_seq) + list(state.l3_seq)
        keys = torch.zeros(len(rows), KV_HEADS, HEAD_DIM, dtype=torch.float16)
        if hot_row is not None:
            keys[rows.index(hot_row), 0, 0] = 2.0
        self._keys = keys

    def require_layer_state(self, req_id, layer_name):
        return self._state

    def cold_keys(self, req_id, layer_name):
        return self._keys

    def retention_buffers(self, req_id, layer_name):
        # B1 buffers require capacity >= l2_budget + l3_budget; the stub's
        # row count can be below that, so cover the budgets.
        return RetentionSelectionBuffers.make(
            self._keys.device,
            self._state.l2_budget,
            self._state.l3_budget,
            capacity=max(
                self._keys.shape[0],
                self._state.l2_budget + self._state.l3_budget,
            ),
        )

    def attention_scale(self):
        return SCALE

    @classmethod
    def cuda(cls, state, hot_row=None):
        runtime = cls(state, hot_row)
        runtime._keys = runtime._keys.cuda()
        positions = torch.tensor(
            list(state.l2_seq) + list(state.l3_seq),
            dtype=torch.int64,
            device="cuda",
        )
        runtime._workspace = SimpleNamespace(
            cold_keys=runtime._keys,
            physical_scores=torch.empty(
                len(positions), dtype=torch.float32, device="cuda"
            ),
            candidate_rows=torch.arange(
                len(positions), dtype=torch.int64, device="cuda"
            ),
            candidate_positions=positions,
            sink_positions=torch.tensor(
                state.sink_seq, dtype=torch.int64, device="cuda"
            ),
            current_l3_positions=torch.tensor(
                state.l3_seq, dtype=torch.int64, device="cuda"
            ),
            candidate_count=len(positions),
            sink_count=len(state.sink_seq),
            l3_count=len(state.l3_seq),
            selection=RetentionSelectionBuffers.make(
                torch.device("cuda"),
                state.l2_budget,
                state.l3_budget,
                capacity=max(len(positions), state.l2_budget + state.l3_budget),
            ),
            score_status=torch.zeros(1, dtype=torch.int32, device="cuda"),
            selection_status=torch.zeros(1, dtype=torch.int32, device="cuda"),
            trigger=torch.zeros(1, dtype=torch.int64, device="cuda"),
            scale=SCALE,
        )
        return runtime

    def draft_trigger_workspace(self, req_id, layer_name):
        assert self._workspace is not None
        return self._workspace

    def resolve_stub_boundary(self):
        torch.cuda.current_stream().synchronize()
        assert self._workspace is not None
        status = max(
            int(self._workspace.score_status.item()),
            int(self._workspace.selection_status.item()),
        )
        return int(self._workspace.trigger.item()), status


def _query(seed_value=1.0):
    query = torch.zeros(Q_HEADS, HEAD_DIM, dtype=torch.float16)
    query[0, 0] = seed_value
    return query


def test_trigger_when_l3_row_enters_l2():
    # Row 4 (L3) scores highest and displaces row 3 from L2 -> trigger 1.
    state = _StubLayerState([2, 3], [4, 5], [], 2, 4)
    runtime = _StubRuntime(state, hot_row=4)
    bit = DraftTriggerScorer().score_and_trigger_sync(
        runtime, "req_0", "layer_0", _query()
    )
    assert bit == 1


def test_no_trigger_when_l3_rows_already_in_l2():
    # Rows 2..5 already sit in L2; selecting them changes nothing.
    state = _StubLayerState([2, 3, 4, 5], [6, 7], [], 4, 4)
    runtime = _StubRuntime(state, hot_row=4)
    bit = DraftTriggerScorer().score_and_trigger_sync(
        runtime, "req_0", "layer_0", _query()
    )
    assert bit == 0


def test_physical_reorder_does_not_trigger():
    # Same selected set {2,3} under a different physical row order.
    state = _StubLayerState([3, 2], [4, 5], [], 2, 4)
    runtime = _StubRuntime(state, hot_row=None)
    bit = DraftTriggerScorer().score_and_trigger_sync(
        runtime, "req_0", "layer_0", _query()
    )
    assert bit == 0


def test_sink_rows_do_not_participate_in_trigger():
    # Row 2 is a sink (kept in L2); row 4 (L3) cannot displace it but can
    # displace row 3, and a current L3 row entering L2 still triggers.
    state = _StubLayerState([2, 3], [4, 5], [2], 2, 4)
    runtime = _StubRuntime(state, hot_row=4)
    bit = DraftTriggerScorer().score_and_trigger_sync(
        runtime, "req_0", "layer_0", _query()
    )
    assert bit == 1


def test_non_finite_query_is_abort_not_no_trigger():
    state = _StubLayerState([2, 3], [4, 5], [], 2, 4)
    runtime = _StubRuntime(state, hot_row=4)
    query = _query()
    query[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="finite"):
        DraftTriggerScorer().score_and_trigger_sync(runtime, "req_0", "layer_0", query)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_enqueue_defers_status_and_host_reads(monkeypatch):
    state = _StubLayerState([2, 3], [4, 5], [], 2, 4)
    runtime = _StubRuntime.cuda(state, hot_row=4)
    score_calls = []
    select_calls = []

    import vllm.v1.worker.gpu.spec_decode.swapatt_self.trigger as trigger_mod

    real_score = trigger_mod.cuda_retention_scores_into
    real_select = trigger_mod.cuda_select_retention_into

    def score(*args, **kwargs):
        score_calls.append(kwargs)
        return real_score(*args, **kwargs)

    def select(*args, **kwargs):
        select_calls.append(kwargs)
        return real_select(*args, **kwargs)

    monkeypatch.setattr(trigger_mod, "cuda_retention_scores_into", score)
    monkeypatch.setattr(trigger_mod, "cuda_select_retention_into", select)
    DraftTriggerScorer().enqueue_layer(runtime, "req_0", "layer_0", _query().cuda())
    assert score_calls[0]["check_status"] is False
    assert select_calls[0]["check_status"] is False
    trigger, status = runtime.resolve_stub_boundary()
    assert (trigger, status) == (1, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_non_finite_aborts_at_boundary_not_mid_layer():
    state = _StubLayerState([2, 3], [4, 5], [], 2, 4)
    runtime = _StubRuntime.cuda(state, hot_row=4)
    query = _query().cuda()
    query[0, 0] = float("nan")
    # Enqueue itself performs no host read and therefore does not raise.
    DraftTriggerScorer().enqueue_layer(runtime, "req_0", "layer_0", query)
    trigger, status = runtime.resolve_stub_boundary()
    assert status != 0


def test_resolve_token_boundary_or_reduces_layers():
    trigger_bits = np.array([1, 0, 1], dtype=np.int64)
    lengths, first_triggers = resolve_token_boundary(
        active_req_ids=["a", "b", "c"],
        trigger_bits=trigger_bits,
        k=4,
        step=2,
    )
    assert lengths.tolist() == [2, 0, 2]
    assert first_triggers.tolist() == [2, 0, 2]


def test_resolve_token_boundary_limit_at_k():
    trigger_bits = np.zeros(3, dtype=np.int64)
    lengths, _ = resolve_token_boundary(
        active_req_ids=["a", "b", "c"], trigger_bits=trigger_bits, k=4, step=4
    )
    assert lengths.tolist() == [4, 4, 4]


def test_resolve_token_boundary_continue_before_k():
    trigger_bits = np.zeros(3, dtype=np.int64)
    lengths, _ = resolve_token_boundary(
        active_req_ids=["a", "b", "c"], trigger_bits=trigger_bits, k=4, step=2
    )
    assert lengths.tolist() == [0, 0, 0]
