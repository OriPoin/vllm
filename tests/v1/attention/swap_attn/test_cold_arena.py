# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-arena storage migration tests.

Canonical L2+L3 share one fixed physical arena; only metadata
(cold_tier/cold_valid/cold_seq/cold_pos/cold_sink) and the l2_scan/l3_scan
index descriptors assign logical membership. The dense GPU L2 replica is
execution-only and exists only for CPU backends.
"""

import pytest
import torch

from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime


def _make_runtime(backend, max_draft_tokens=0, **overrides) -> SwapAttentionRuntime:
    kwargs = {"policy": "full", "l1_budget": 4, "l2_budget": 8, "l3_budget": 12}
    kwargs.update(overrides)
    config = SwapAttentionConfig(l3_backend=backend, **kwargs)
    config.validate()
    return SwapAttentionRuntime(
        2, config, max_draft_tokens=max_draft_tokens, metrics_enabled=True
    )


def _initialize(runtime, device):
    from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
        CpuTopology,
    )

    topology = None
    if runtime.config.uses_cpu_l3:
        topology = CpuTopology(1, 1, (0,), None, None, False, (), "none")
    contract = type(
        "Contract",
        (),
        {
            "model_path": "Model/Qwen3-0.6B",
            "config_sha256": "x",
            "resolved_config": {"num_hidden_layers": 28},
            "projection_shapes": {},
        },
    )
    runtime.initialize_pool(
        contract=contract,
        active_layers=["model.layers.4.self_attn.attn"],
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        device=device,
        cpu_topology=topology,
    )


@pytest.mark.parametrize("backend", ["gpu_sync", "cpu_sync"])
def test_cold_arena_pool_shapes(backend):
    if backend == "cpu_sync" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    runtime = _make_runtime(backend)
    _initialize(runtime, torch.device("cuda"))
    pools = runtime._pools
    assert "l2_k" not in pools and "l3_k" not in pools
    assert "l2_seq" not in pools and "l3_seq" not in pools
    assert "cpu_l2_k" not in pools
    cold = pools["cold_k"].shape
    assert cold == (1, 2, 20, 8, 128)
    assert pools["cold_seq"].shape == (1, 2, 20)
    assert pools["cold_pos"].shape == (1, 2, 20)
    assert pools["cold_tier"].shape == (1, 2, 20)
    assert pools["cold_valid"].shape == (1, 2, 20)
    assert pools["cold_sink"].shape == (1, 2, 20)
    assert pools["l2_scan"].shape == (1, 2, 8)
    assert pools["l3_scan"].shape == (1, 2, 12)
    if backend == "cpu_sync":
        assert pools["cold_k"].is_pinned()
        assert pools["l2_replica_k"].shape == (1, 2, 8, 8, 128)
        assert pools["l2_replica_k"].device.type == "cuda"
    else:
        assert pools["cold_k"].device.type == "cuda"
        assert "l2_replica_k" not in pools
    runtime.close()


def test_cold_arena_spans_are_indexed():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    runtime = _make_runtime("gpu_sync")
    _initialize(runtime, torch.device("cuda"))
    runtime.add_request("req_a")
    state = runtime.get_layer_state("req_a", "model.layers.4.self_attn.attn")
    assert state.l2_span.indices is not None
    assert state.l2_span.keys.shape == (20, 8, 128)
    assert state.l3_span.indices is not None
    assert state.l3_span.keys.shape == (20, 8, 128)
    assert state.l3_span.start == 8
    runtime.remove_request("req_a")
    runtime.close()


def test_remove_request_clears_cold_metadata():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    runtime = _make_runtime("gpu_sync")
    _initialize(runtime, torch.device("cuda"))
    runtime.add_request("req_a")
    li = runtime._layer_idx["model.layers.4.self_attn.attn"]
    slot, _ = runtime._req_id_to_slot["req_a"]
    pools = runtime._pools
    pools["cold_valid"][li, slot, 3] = True
    pools["cold_tier"][li, slot, 3] = 1
    pools["cold_seq"][li, slot, 3] = 42
    pools["cold_pos"][li, slot, 3] = 42
    pools["l2_scan"][li, slot, 1] = 3
    runtime.remove_request("req_a")
    assert not bool(pools["cold_valid"][li, slot, 3].item())
    assert int(pools["cold_seq"][li, slot, 3].item()) == 0
    assert int(pools["l2_scan"][li, slot, 1].item()) == 0
    runtime.close()
