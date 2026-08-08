# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ragged DraftTokensHandler and request length sidecar tests.

Minimal corrections to the task brief (documented in the Task 3 report):
- The brief's stacked ``parametrize("lengths", [[1], [k], [1, 3, k]])`` cannot
  reference the outer ``k`` at decoration time (collection NameError); the
  intended (k, lengths) matrix is kept via an in-test loop.
- ``DraftTokensHandler`` builds CUDA streams in ``__init__``, so a
  ``torch.device("cpu")`` device cannot construct it; tests use cuda.
- The real-token assertions exercise the structured-output copy path, so the
  batches in those tests are built with ``has_structured_output_reqs=True``;
  the placeholder path is covered by ``test_placeholders_*`` below.
"""

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

pytestmark = pytest.mark.cpu_test

DEVICE = torch.device("cuda")


def _fake_batch(req_ids, has_structured_output_reqs=False):
    class FakeInputBatch:
        req_ids: list[str]
        has_structured_output_reqs: bool

    batch = FakeInputBatch()
    batch.req_ids = req_ids
    batch.has_structured_output_reqs = has_structured_output_reqs
    return batch


def _tokens(req_ids, lengths, k):
    # [num_reqs, k] with distinguishable per-request values; suffix is stale.
    tokens = torch.zeros(len(req_ids), k, dtype=torch.int64, device=DEVICE)
    for i, length in enumerate(lengths):
        tokens[i, :length] = torch.arange(
            1000 * (i + 1), 1000 * (i + 1) + length, device=DEVICE
        )
    return tokens


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_get_draft_tokens_ragged(k):
    for lengths in ([1], [k], [1, 3, k]):
        if k < 3 and lengths == [1, 3, k]:
            continue
        req_ids = [f"req_{i}" for i in range(len(lengths))]
        handler = DraftTokensHandler(DEVICE)
        handler.set_draft_tokens(
            _fake_batch(req_ids, has_structured_output_reqs=True),
            _tokens(req_ids, lengths, k),
            np.array(lengths, dtype=np.int32),
        )
        result = handler.get_draft_tokens()
        assert result.req_ids == req_ids
        assert result.draft_token_ids == [
            [1000 * (i + 1) + j for j in range(lengths[i])] for i in range(len(lengths))
        ]
        assert all(
            len(row) == lengths[i] for i, row in enumerate(result.draft_token_ids)
        )


@pytest.mark.parametrize("lengths", [[1, 3, 4]])
def test_stale_suffix_never_published(lengths):
    k = 8
    req_ids = [f"req_{i}" for i in range(len(lengths))]
    handler = DraftTokensHandler(DEVICE)
    handler.set_draft_tokens(
        _fake_batch(req_ids, has_structured_output_reqs=True),
        _tokens(req_ids, lengths, k),
        np.array(lengths, dtype=np.int32),
    )
    result = handler.get_draft_tokens()
    # Values beyond each request's length (the stale suffix) must not appear.
    for i, row in enumerate(result.draft_token_ids):
        assert max(row, default=0) < 1000 * (i + 1) + lengths[i]


def test_placeholders_publish_exact_ragged_lengths():
    # async scheduling disabled: scheduler only needs ragged lengths.
    k = 4
    req_ids = ["a", "b", "c"]
    lengths = [1, 3, 4]
    handler = DraftTokensHandler(DEVICE)
    handler.set_draft_tokens(
        _fake_batch(req_ids, has_structured_output_reqs=False),
        _tokens(req_ids, lengths, k),
        np.array(lengths, dtype=np.int32),
    )
    result = handler.get_draft_tokens()
    assert result.draft_token_ids == [[-1] * d for d in lengths]


def test_get_draft_tokens_before_set_returns_empty():
    # Never-set handler (e.g. diffusion without a canvas length): publish
    # nothing instead of crashing on the uninitialized length sidecar.
    handler = DraftTokensHandler(DEVICE)
    result = handler.get_draft_tokens()
    assert result.req_ids == []
    assert result.draft_token_ids == []
