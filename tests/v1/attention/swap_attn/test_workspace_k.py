# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic-K workspace tests: O(K) flat storage and K+1 target rows.

The async design (Section 17) forbids O(K^2) partial-state storage and any
fixed source row limit. Workspace bytes must grow linearly in K, and every
valid row count 1..K+1 must lease prebuilt views over the shared flat
storage. The CPU pool applies the same flat-LSE rule to its transfer lease.
"""

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.partial_attention import (
    allocate_target_attention_workspace,
)

_Q, _KV, _D = 16, 8, 128


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_workspace_storage_is_linear_in_k(k):
    max_rows = k + 1
    ws = allocate_target_attention_workspace(
        max_rows,
        max_rows + 2,
        _Q,
        _D,
        torch.device("cpu"),
        num_kv_groups=_Q // _KV,
    )
    seen: set[int] = set()
    total = 0
    for rows in range(1, max_rows + 1):
        states = ws._states[(0, rows)]
        for state in (
            states.hot,
            states.block,
            states.cold,
            states.gpu_union,
            states.final,
        ):
            for tensor in (state.output, state.lse, state.status):
                key = tensor.untyped_storage().data_ptr()
                if key not in seen:
                    seen.add(key)
                    total += tensor.untyped_storage().nbytes()
    # Storage must be flat: every row count shares the same five buffers.
    assert len(seen) == 15  # 5 output + 5 lse + 5 status
    assert total == 5 * (max_rows * _Q * _D * 4 + _Q * max_rows * 4 + 4)


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_every_row_count_leases_correct_views(k):
    max_rows = k + 1
    ws = allocate_target_attention_workspace(
        max_rows,
        max_rows + 2,
        _Q,
        _D,
        torch.device("cpu"),
        num_kv_groups=_Q // _KV,
    )
    for rows in (1, 2, max_rows):
        states = ws.states(rows)
        assert states.hot.output.shape == (rows, _Q, _D)
        assert states.hot.lse.shape == (_Q, rows)
        assert states.hot.lse.is_contiguous()
        assert states.block.output.shape == (rows, _Q, _D)
        assert states.cold.output.shape == (rows, _Q, _D)
        assert states.gpu_union.output.shape == (rows, _Q, _D)
        assert states.final.output.shape == (rows, _Q, _D)
        ws.release()
    ws.states(1)
    with pytest.raises(RuntimeError, match="already leased"):
        ws.states(1)


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_sync_default_sizes_one_target_row(k):
    # max_draft_tokens=0 (sync) must resolve max_target_rows=1.
    from vllm.v1.attention.backends.swap_attn.runtime import (
        _transfer_lease_bytes_for,
        _workspace_bytes_for,
    )

    q, d = 16, 128
    assert _workspace_bytes_for(1, q, d) == 5 * (q * d * 4 + q * 4 + 4)
    assert _transfer_lease_bytes_for(1, q, d) == (
        1 * q * d * 2 + 1 * q * d * 4 + 4 + q * 1 * 4
    )
