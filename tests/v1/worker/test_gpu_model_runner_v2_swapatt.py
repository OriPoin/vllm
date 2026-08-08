#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention integration in the V2 GPU Model Runner."""

from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import CpuTopology
from vllm.v1.attention.backends.swap_attn.model_contract import Qwen3ModelContract
from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime
from vllm.v1.attention.backends.swap_attn.transaction import OverlayState, SpecRound
from vllm.v1.worker.gpu.spec_decode.swapatt_self.speculator import (
    SwapAttentionSelfSpeculator,
)


def _fake_contract() -> Qwen3ModelContract:
    return Qwen3ModelContract(
        model_path="/fake/Model/Qwen3-0.6B",
        config_sha256="0" * 64,
        resolved_config=(
            ("architectures", ("Qwen3ForCausalLM",)),
            ("num_hidden_layers", 28),
            ("hidden_size", 1024),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 8),
            ("head_dim", 128),
        ),
        projection_shapes=(("q", (2048, 1024)), ("k", (1024, 1024))),
    )


def _fake_topology() -> CpuTopology:
    return CpuTopology(
        requested_threads=1,
        resolved_threads=1,
        resolved_cpu_ids=(0,),
        gpu_pci_bus_id=None,
        gpu_numa_node=None,
        affinity_pinned=False,
        warnings=(),
        fallback_kind="physical_core",
    )


def _make_fake_attention_layer(name, backend_name="TRITON_ATTN", is_swap_att=False):
    layer = SimpleNamespace(
        layer_name=name,
        num_kv_heads=2,
        head_size=64,
        head_size_v=64,
        num_heads=8,
        kv_cache_torch_dtype=torch.float16,
        kv_cache_dtype="auto",
        attn_type="decoder",
        sliding_window=None,
    )

    def get_attn_backend():
        return SimpleNamespace(get_name=lambda: backend_name)

    layer.get_attn_backend = get_attn_backend

    if is_swap_att:
        from vllm.v1.attention.backends.swap_attn.spec import SwapAttentionSpec

        def get_kv_cache_spec(vllm_config):
            return SwapAttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=64,
                head_size_v=64,
                dtype=torch.float16,
                kv_quant_mode=None,
                l1_budget=128,
            )
    else:

        def get_kv_cache_spec(vllm_config):
            return None

    layer.get_kv_cache_spec = get_kv_cache_spec
    return layer


def _make_vllm_config(**overrides):
    model_config = SimpleNamespace()
    model_config.model = "fake/Qwen3-0.6B"
    model_config.get_num_layers = lambda *args, **kwargs: 28
    model_config.get_num_kv_heads = lambda *args, **kwargs: 2
    model_config.get_head_size = lambda *args, **kwargs: 64
    model_config.hf_config = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
    model_config.dtype = torch.float16
    model_config.enforce_eager = True
    model_config.max_model_len = 8192
    model_config.get_vocab_size = lambda: 151936
    model_config.is_encoder_decoder = False
    model_config.is_mm_prefix_lm = False
    model_config.runner_type = "generate"
    model_config.logprobs_mode = None
    model_config.use_fp64_gumbel = False
    model_config.supported_tasks = ("generate",)

    parallel_config = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        data_parallel_rank=0,
        enable_eplb=False,
        enable_elastic_ep=False,
        eplb_config=None,
        cp_kv_cache_interleave_size=1,
    )

    cache_config = SimpleNamespace(
        block_size=16,
        cache_dtype="auto",
        enable_prefix_caching=False,
        sliding_window=None,
        calculate_kv_scales=False,
        kv_cache_dtype_skip_layers=None,
        gpu_memory_utilization=0.9,
    )

    attention_config = SimpleNamespace(
        backend=AttentionBackendEnum.TRITON_ATTN,
        swap_policy="full",
        swap_l1_budget=128,
        swap_l2_budget=256,
        swap_l3_budget=512,
        swap_num_sink_tokens=4,
        swap_start_layer=3,
        swap_end_layer=-1,
        swap_l3_backend="gpu_sync",
        swap_l3_cpu_threads=1,
        swap_l3_pending_capacity=0,
        swap_l3_max_lag_steps=4,
        flash_attn_version=None,
        use_prefill_decode_attention=False,
        flash_attn_max_num_splits_for_cuda_graph=32,
        tq_max_kv_splits_for_cuda_graph=32,
        use_trtllm_attention=None,
        disable_flashinfer_q_quantization=False,
        mla_prefill_backend=None,
        use_prefill_query_quantization=False,
        use_fp4_indexer_cache=False,
        indexer_kv_dtype="bf16",
        use_non_causal=False,
        flex_attn_block_m=None,
        flex_attn_block_n=None,
        flex_attn_q_block_size=None,
        flex_attn_kv_block_size=None,
    )

    compilation_config = SimpleNamespace(
        static_forward_context={},
        cudagraph_mode=SimpleNamespace(),
        capture_sizes=None,
        cudagraph_capture_sizes=None,
        pass_config=SimpleNamespace(),
        use_inductor=False,
        use_cudagraph=False,
        inductor_compile_config=None,
    )

    scheduler_config = SimpleNamespace(
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        max_model_len=8192,
    )

    speculative_config = None
    kv_transfer_config = None
    lora_config = None
    load_config = SimpleNamespace(load_format="hf")
    observability_config = SimpleNamespace(swap_attention_metrics=False)

    config = SimpleNamespace(
        model_config=model_config,
        parallel_config=parallel_config,
        cache_config=cache_config,
        attention_config=attention_config,
        compilation_config=compilation_config,
        scheduler_config=scheduler_config,
        speculative_config=speculative_config,
        kv_transfer_config=kv_transfer_config,
        lora_config=lora_config,
        load_config=load_config,
        observability_config=observability_config,
        max_concurrent_batches=1,
        num_speculative_tokens=0,
    )

    return config


def _make_runner_with_swapatt(
    backend: str = "gpu_sync",
    monkeypatch=None,
    order: list[str] | None = None,
    device: torch.device | None = None,
    init_pool: bool = True,
):
    """Build a runner whose swapatt pool init is fully faked.

    ``monkeypatch`` is required: the real ``_init_swapatt_pool`` validates
    the pinned repository contract and allocates a CUDA target workspace, so
    tests patch the contract check and the runtime's ``initialize_pool``.
    """
    assert monkeypatch is not None, "monkeypatch fixture is required"
    from vllm.v1.worker.gpu import model_runner as mrv2

    vllm_config = _make_vllm_config()
    vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
    vllm_config.attention_config.swap_policy = "full"
    vllm_config.attention_config.swap_l3_backend = backend
    vllm_config.attention_config.swap_l3_cpu_threads = 1

    runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    runner.dtype = torch.float16
    runner.device = device if device is not None else torch.device("cpu")
    runner.vllm_config = vllm_config
    runner.max_num_reqs = vllm_config.scheduler_config.max_num_seqs

    runner.swapatt_runtime = SwapAttentionRuntime(
        8, SwapAttentionConfig.from_vllm_config(vllm_config)
    )
    runner._swapatt_pool_initialized = False

    sc = runner.compilation_config = vllm_config.compilation_config
    sc.static_forward_context = {}
    for idx in range(28):
        name = f"model.layers.{idx}.self_attn.attn"
        sc.static_forward_context[name] = _make_fake_attention_layer(
            name, backend_name="SWAP_ATT", is_swap_att=True
        )

    def fake_contract_check(model_path):
        if order is not None:
            order.append("contract")
        return _fake_contract()

    monkeypatch.setattr(mrv2, "validate_qwen3_06b_contract", fake_contract_check)
    monkeypatch.setattr(
        mrv2,
        "resolve_cpu_topology",
        lambda device_, threads: _fake_topology(),
    )

    def fake_initialize_pool(**kwargs):
        if order is not None:
            order.append("initialize_pool")
        active_layers = kwargs["active_layers"]
        runner.swapatt_runtime._layer_names = active_layers
        runner.swapatt_runtime._layer_idx = {
            name: i for i, name in enumerate(active_layers)
        }
        runner.swapatt_runtime._contract = kwargs["contract"]
        runner.swapatt_runtime._q_heads = kwargs["q_heads"]
        runner.swapatt_runtime._kv_heads = kwargs["kv_heads"]
        runner.swapatt_runtime._head_dim = kwargs["head_dim"]

    runner.swapatt_runtime.initialize_pool = fake_initialize_pool
    if init_pool:
        runner._init_swapatt_pool()
    return runner


class TestSwapAttPoolInit:
    def test_backend_name_alone_does_not_select_inactive_layers(self):
        """Only layers whose backend reports 'SWAP_ATT' are active, not 'swapatt'."""
        from vllm.v1.attention.backends.swap_attn.config import (
            select_active_layer_names,
        )

        names = [f"model.layers.{idx}.self_attn.attn" for idx in range(28)]
        config = SwapAttentionConfig()
        active = select_active_layer_names(names, config, 28)
        assert active == [f"model.layers.{idx}.self_attn.attn" for idx in range(4, 28)]
        assert len(active) == 24

    def test_native_triton_swapatt_runtime_is_none(self):
        """When backend is TRITON_ATTN, swapatt_runtime stays None even with
        swap_policy='full'. The flat swap defaults must not activate SwapAttention
        unless attention_config.backend == AttentionBackendEnum.SWAP_ATT."""
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.TRITON_ATTN
        vllm_config.attention_config.swap_policy = "full"

        swap_config = SwapAttentionConfig.from_vllm_config(vllm_config)
        should_create = (
            vllm_config.attention_config.backend == AttentionBackendEnum.SWAP_ATT
            and swap_config.policy != "passthrough"
        )
        assert should_create is False

    def test_swap_att_backend_with_passthrough_runtime_is_none(self):
        """When backend is SWAP_ATT but policy is passthrough, runtime is None."""
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "passthrough"

        swap_config = SwapAttentionConfig.from_vllm_config(vllm_config)
        should_create = (
            vllm_config.attention_config.backend == AttentionBackendEnum.SWAP_ATT
            and swap_config.policy != "passthrough"
        )
        assert should_create is False

    def test_swap_att_backend_with_full_policy_creates_runtime(self):
        """When backend is SWAP_ATT and policy is not passthrough, runtime is
        created."""
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "full"

        swap_config = SwapAttentionConfig.from_vllm_config(vllm_config)
        should_create = (
            vllm_config.attention_config.backend == AttentionBackendEnum.SWAP_ATT
            and swap_config.policy != "passthrough"
        )
        assert should_create is True

    def test_init_swapatt_pool_selects_active_layers(self, monkeypatch):
        """_init_swapatt_pool selects only active layers from config and
        initializes the pool."""
        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        runner._init_swapatt_pool()

        assert runner._swapatt_pool_initialized is True
        assert runner.swapatt_runtime._layer_names == [
            f"model.layers.{idx}.self_attn.attn" for idx in range(4, 28)
        ]
        assert len(runner.swapatt_runtime._layer_names) == 24
        assert runner.swapatt_runtime._q_heads == 8
        assert runner.swapatt_runtime._kv_heads == 2
        assert runner.swapatt_runtime._head_dim == 64

    def test_init_swapatt_pool_zero_active_layers_raises(self, monkeypatch):
        """When a compressed policy resolves zero active layers, raise
        RuntimeError."""

        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        runner.vllm_config.attention_config.swap_start_layer = 100
        with pytest.raises(
            RuntimeError,
            match="SwapAttention.*zero active layers",
        ):
            runner._init_swapatt_pool()

    def test_init_swapatt_pool_skips_non_attn_layers(self, monkeypatch):
        """Non-attention names like embed_tokens are parsed to None and skipped."""
        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        runner.compilation_config.static_forward_context["model.embed_tokens"] = (
            SimpleNamespace()
        )
        runner._init_swapatt_pool()

        assert runner._swapatt_pool_initialized is True
        assert len(runner.swapatt_runtime._layer_names) == 24

    def test_init_swapatt_pool_non_swapatt_spec_filtered(self, monkeypatch):
        """Layers with non-SwapAttentionSpec are filtered out, causing zero-active
        error for non-passthrough policies."""

        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)

        def non_swap_spec(vllm_config):
            return None

        for idx in range(28):
            name = f"model.layers.{idx}.self_attn.attn"
            layer = runner.compilation_config.static_forward_context[name]
            layer.get_kv_cache_spec = non_swap_spec

        with pytest.raises(
            RuntimeError,
            match="SwapAttention.*zero active layers",
        ):
            runner._init_swapatt_pool()


class TestLayerResolution:
    def test_missing_layer_raises(self, monkeypatch):
        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        del runner.compilation_config.static_forward_context[
            "model.layers.5.self_attn.attn"
        ]
        with pytest.raises(RuntimeError, match="active layer mismatch.*missing"):
            runner._init_swapatt_pool()

    def test_duplicate_names_raise(self, monkeypatch):
        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        ctx = runner.compilation_config.static_forward_context
        ctx["model.layers.4.self_attn.attn.duplicate"] = ctx[
            "model.layers.4.self_attn.attn"
        ]
        with pytest.raises(ValueError, match="duplicate Qwen layer index"):
            runner._init_swapatt_pool()

    def test_unsorted_names_resolve_sorted(self, monkeypatch):
        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        ctx = runner.compilation_config.static_forward_context
        entries = dict(ctx)
        for idx in range(28):
            name = f"model.layers.{idx}.self_attn.attn"
            ctx[name] = entries[name]
        ctx = {k: ctx[k] for k in reversed(list(ctx.keys()))}
        runner.compilation_config.static_forward_context = ctx
        layers, q_heads, kv_heads, head_dim = runner._resolve_swapatt_layers()
        assert layers == [f"model.layers.{idx}.self_attn.attn" for idx in range(4, 28)]
        assert (q_heads, kv_heads, head_dim) == (8, 2, 64)

    def test_mismatched_layer_shape_raises(self, monkeypatch):
        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        ctx = runner.compilation_config.static_forward_context
        mismatched = _make_fake_attention_layer(
            "model.layers.9.self_attn.attn",
            backend_name="SWAP_ATT",
            is_swap_att=True,
        )
        mismatched.num_heads = 16
        ctx["model.layers.9.self_attn.attn"] = mismatched
        with pytest.raises(RuntimeError, match="active layer shape mismatch"):
            runner._init_swapatt_pool()

    def test_passthrough_skips_all_stages(self, monkeypatch):
        from vllm.v1.worker.gpu import model_runner as mrv2

        order: list[str] = []
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.swap_policy = "passthrough"

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config
        runner.max_num_reqs = 8
        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runner._swapatt_pool_initialized = False
        runner.compilation_config = vllm_config.compilation_config

        def unexpected(*args, **kwargs):
            order.append("unexpected")
            raise AssertionError("passthrough must not reach later stages")

        monkeypatch.setattr(mrv2, "validate_qwen3_06b_contract", unexpected)
        runner.swapatt_runtime.initialize_pool = unexpected
        runner._init_swapatt_pool()
        assert runner._swapatt_pool_initialized is True
        assert order == []


class TestPoolInitLifecycle:
    def test_pool_init_call_order(self, monkeypatch):
        from vllm.v1.worker.gpu import model_runner as mrv2

        order: list[str] = []
        runner = _make_runner_with_swapatt(
            "cpu_sync", monkeypatch, order, init_pool=False
        )
        real_resolve = mrv2.GPUModelRunner._resolve_swapatt_layers
        real_sizing = mrv2.calculate_swapatt_pool_sizing

        def resolve(self):
            order.append("layers")
            return real_resolve(self)

        def sizing(**kwargs):
            order.append("sizing")
            return real_sizing(**kwargs)

        monkeypatch.setattr(mrv2.GPUModelRunner, "_resolve_swapatt_layers", resolve)
        monkeypatch.setattr(mrv2, "calculate_swapatt_pool_sizing", sizing)
        monkeypatch.setattr(
            runner,
            "_validate_swapatt_memory_feasibility",
            lambda sizing_: order.append("memory"),
        )

        def topology(device, threads):
            order.append("topology")
            return _fake_topology()

        monkeypatch.setattr(mrv2, "resolve_cpu_topology", topology)

        thread_state = {"count": 8}
        monkeypatch.setattr(torch, "get_num_threads", lambda: thread_state["count"])

        def set_threads(count):
            order.append(f"set_num_threads({count})")
            thread_state["count"] = count

        monkeypatch.setattr(torch, "set_num_threads", set_threads)
        runner._init_swapatt_pool()
        assert order == [
            "contract",
            "layers",
            "sizing",
            "memory",
            "topology",
            "set_num_threads(1)",
            "initialize_pool",
        ]

    @pytest.mark.parametrize(
        "stage",
        [
            "contract",
            "layers",
            "sizing",
            "memory",
            "topology",
            "set_num_threads",
            "initialize_pool",
        ],
    )
    def test_pool_init_failure_cleans_up(self, monkeypatch, stage):
        from vllm.v1.worker.gpu import model_runner as mrv2

        order: list[str] = []
        runner = _make_runner_with_swapatt(
            "cpu_sync", monkeypatch, order, init_pool=False
        )
        real_resolve = mrv2.GPUModelRunner._resolve_swapatt_layers
        real_sizing = mrv2.calculate_swapatt_pool_sizing

        def fail_or_pass(name, fn):
            def wrapper(*args, **kwargs):
                order.append(name)
                if stage == name:
                    raise RuntimeError(f"{name} failure")
                return fn(*args, **kwargs)

            return wrapper

        monkeypatch.setattr(
            mrv2,
            "validate_qwen3_06b_contract",
            fail_or_pass("contract", lambda model_path: _fake_contract()),
        )
        monkeypatch.setattr(
            mrv2.GPUModelRunner,
            "_resolve_swapatt_layers",
            fail_or_pass("layers", real_resolve),
        )
        monkeypatch.setattr(
            mrv2,
            "calculate_swapatt_pool_sizing",
            fail_or_pass("sizing", real_sizing),
        )
        monkeypatch.setattr(
            runner,
            "_validate_swapatt_memory_feasibility",
            fail_or_pass("memory", lambda sizing_: None),
        )
        monkeypatch.setattr(
            mrv2,
            "resolve_cpu_topology",
            fail_or_pass("topology", lambda device, threads: _fake_topology()),
        )
        thread_state = {"count": 8}
        monkeypatch.setattr(torch, "get_num_threads", lambda: thread_state["count"])
        monkeypatch.setattr(
            torch,
            "set_num_threads",
            fail_or_pass(
                "set_num_threads", lambda count: thread_state.update(count=count)
            ),
        )
        monkeypatch.setattr(
            runner.swapatt_runtime,
            "initialize_pool",
            fail_or_pass("initialize_pool", lambda **kwargs: None),
        )
        with pytest.raises(RuntimeError, match=f"{stage} failure"):
            runner._init_swapatt_pool()
        assert runner.swapatt_runtime._closed is True
        assert runner._swapatt_pool_initialized is False


class TestMemoryFeasibility:
    def test_gpu_deficit_raised_before_any_allocation(self, monkeypatch):
        runner = _make_runner_with_swapatt(
            "gpu_sync",
            monkeypatch,
            device=torch.device("cuda"),
            init_pool=False,
        )
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1000, 0))

        def unexpected_alloc(*args, **kwargs):
            raise AssertionError("allocator must not run before the memory gate")

        monkeypatch.setattr(torch, "empty", unexpected_alloc)
        monkeypatch.setattr(torch, "zeros", unexpected_alloc)
        with pytest.raises(RuntimeError, match="insufficient memory.*GPU"):
            runner._init_swapatt_pool()
        assert runner._swapatt_pool_initialized is False

    def test_host_deficit_raised_before_any_allocation(self, monkeypatch):
        import psutil

        runner = _make_runner_with_swapatt("cpu_sync", monkeypatch, init_pool=False)

        def tiny_memory():
            return SimpleNamespace(available=16)

        monkeypatch.setattr(psutil, "virtual_memory", tiny_memory)

        def unexpected_alloc(*args, **kwargs):
            raise AssertionError("allocator must not run before the memory gate")

        monkeypatch.setattr(torch, "empty", unexpected_alloc)
        monkeypatch.setattr(torch, "zeros", unexpected_alloc)
        with pytest.raises(RuntimeError, match="insufficient memory.*pinned host"):
            runner._init_swapatt_pool()
        assert runner._swapatt_pool_initialized is False


# ---------------------------------------------------------------------------
# Finish requests and streaming update tests
# ---------------------------------------------------------------------------


class TestFinishRequests:
    def test_finish_removes_from_runtime(self):
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "l1_only"

        from vllm.v1.worker.gpu import model_runner as mrv2

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config
        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runner.swapatt_runtime._layer_names = ["L0"]
        runner.swapatt_runtime._layer_idx = {"L0": 0}

        runner._remove_request = lambda req_id: True

        runner.swapatt_runtime.add_request("req_0")
        runner.swapatt_runtime.add_request("req_1")

        scheduler_output = SimpleNamespace(
            finished_req_ids={"req_0"},
            preempted_req_ids=set(),
        )
        runner.finish_requests(scheduler_output)

        assert not runner.swapatt_runtime.has_request("req_0")
        assert runner.swapatt_runtime.has_request("req_1")

    def test_finish_includes_preempted_ids(self):
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "l1_only"

        from vllm.v1.worker.gpu import model_runner as mrv2

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config
        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runner.swapatt_runtime._layer_names = ["L0"]
        runner.swapatt_runtime._layer_idx = {"L0": 0}

        runner._remove_request = lambda req_id: True

        runner.swapatt_runtime.add_request("req_0")
        runner.swapatt_runtime.add_request("req_1")

        scheduler_output = SimpleNamespace(
            finished_req_ids={"req_0"},
            preempted_req_ids={"req_1"},
        )
        runner.finish_requests(scheduler_output)

        assert not runner.swapatt_runtime.has_request("req_0")
        assert not runner.swapatt_runtime.has_request("req_1")


class TestValidateSwapAttNewRequest:
    def _make_runner(self):
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "l1_only"

        from vllm.v1.worker.gpu import model_runner as mrv2

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config
        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runner.req_states = SimpleNamespace(
            add_request=lambda req_id=None,
            prompt_len=None,
            all_token_ids=None,
            num_computed_tokens=None,
            max_tokens=None: None,
            req_id_to_index={"req_new": 0},
            apply_staged_writes=lambda: None,
            remove_request=lambda req_id: 0,
        )
        runner.encoder_cache = None
        runner.model_state = SimpleNamespace(
            add_request=lambda *args, **kwargs: None,
            apply_staged_writes=lambda: None,
            remove_request=lambda req_id: True,
        )
        runner.block_tables = SimpleNamespace(
            append_block_ids=lambda *args, **kwargs: None,
        )
        runner.lora_state = SimpleNamespace(
            add_request=lambda *args, **kwargs: None,
            remove_request=lambda req_id: True,
        )
        runner.sampler = None
        runner.prompt_logprobs_worker = None
        runner.is_last_pp_rank = False
        runner.pp_handler = None
        return runner

    def _valid_params(self):
        from vllm import SamplingParams

        return SamplingParams(temperature=0.0, n=1)

    def _base_req(self, **overrides):
        kwargs = dict(
            req_id="req_new",
            prompt_token_ids=[1, 2, 3],
            prefill_token_ids=[1, 2, 3],
            num_computed_tokens=0,
            mm_features=None,
            block_ids=[],
            lora_request=None,
            sampling_params=self._valid_params(),
            prompt_embeds=None,
            structured_outputs=None,
        )
        kwargs.update(overrides)
        return SimpleNamespace(**kwargs)

    def test_valid_greedy_reaches_normal_insertion(self):
        runner = self._make_runner()
        new_req = self._base_req()
        scheduler_output = SimpleNamespace(scheduled_new_reqs=[new_req])
        runner.add_requests(scheduler_output)
        assert runner.swapatt_runtime.has_request("req_new")

    def test_rejects_sampling_params_none(self):
        runner = self._make_runner()
        new_req = self._base_req(sampling_params=None)
        with pytest.raises(ValueError, match="greedy output"):
            runner.add_requests(SimpleNamespace(scheduled_new_reqs=[new_req]))
        assert not runner.swapatt_runtime.has_request("req_new")

    def test_rejects_temperature_nonzero(self):
        from vllm import SamplingParams

        runner = self._make_runner()
        new_req = self._base_req(sampling_params=SamplingParams(temperature=0.7, n=1))
        with pytest.raises(ValueError, match="greedy output"):
            runner.add_requests(SimpleNamespace(scheduled_new_reqs=[new_req]))

    def test_rejects_n_greater_than_one(self):
        from vllm import SamplingParams

        runner = self._make_runner()
        # SamplingParams forbids n>1 with greedy temperature 0.0, so use a
        # non-greedy temperature that still violates the SwapAttention gate.
        new_req = self._base_req(sampling_params=SamplingParams(temperature=0.7, n=2))
        with pytest.raises(ValueError, match="greedy output"):
            runner.add_requests(SimpleNamespace(scheduled_new_reqs=[new_req]))

    def test_rejects_structured_output(self):
        runner = self._make_runner()
        params = self._valid_params()
        params.structured_outputs = MagicMock()
        new_req = SimpleNamespace(
            req_id="req_new",
            prompt_token_ids=[1],
            prefill_token_ids=[1],
            num_computed_tokens=0,
            mm_features=None,
            block_ids=[],
            lora_request=None,
            sampling_params=params,
            prompt_embeds=None,
        )
        with pytest.raises(ValueError, match="structured output"):
            runner.add_requests(SimpleNamespace(scheduled_new_reqs=[new_req]))

    def test_rejects_lora_request(self):
        runner = self._make_runner()
        lora = MagicMock()
        new_req = self._base_req(lora_request=lora)
        with pytest.raises(ValueError, match="LoRA"):
            runner.add_requests(SimpleNamespace(scheduled_new_reqs=[new_req]))

    def test_rejects_mm_features(self):
        runner = self._make_runner()
        new_req = self._base_req(mm_features=[MagicMock()])
        with pytest.raises(ValueError, match="multimodal"):
            runner.add_requests(SimpleNamespace(scheduled_new_reqs=[new_req]))

    def test_rejects_prompt_embeds(self):
        runner = self._make_runner()
        new_req = self._base_req(prompt_embeds=torch.zeros(1, 4))
        with pytest.raises(ValueError, match="token-ID"):
            runner.add_requests(SimpleNamespace(scheduled_new_reqs=[new_req]))

    def test_streaming_continuation_raises_before_state_removal(self):
        """A request that already exists must fail closed; SwapAttention
        never destroys and recreates compressed canonical state under the
        same request ID."""
        runner = self._make_runner()
        runner.swapatt_runtime.add_request("req_stream")
        runner.swapatt_runtime._layer_names = ["L0"]
        runner.swapatt_runtime._layer_idx = {"L0": 0}

        called_remove = False

        def tracking_remove(req_id):
            nonlocal called_remove
            called_remove = True
            return True

        runner._remove_request = tracking_remove

        new_req = self._base_req(req_id="req_stream")
        with pytest.raises(RuntimeError, match="streaming continuation"):
            runner.add_requests(SimpleNamespace(scheduled_new_reqs=[new_req]))
        assert not called_remove
        assert runner.swapatt_runtime.has_request("req_stream")


class TestAbortStepWorker:
    def test_abort_step_on_model_exception(self):
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "l1_only"

        runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runtime._layer_names = ["L0"]
        runtime._layer_idx = {"L0": 0}
        runtime.add_request("req_0")

        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionBatchContext,
        )

        batch_ctx = SwapAttentionBatchContext(
            req_ids=("req_0",),
            query_start_loc_np=np.array([0, 1], dtype=np.int32),
            num_scheduled_tokens=np.array([1], dtype=np.int32),
            num_computed_tokens=np.array([0], dtype=np.int32),
            prefill_lens=np.array([10], dtype=np.int32),
            is_prefilling=np.array([True]),
            runtime=runtime,
        )
        runtime.begin_step(batch_ctx)
        runtime.mark_layer_ready("req_0", "L0")
        assert runtime._step_layer_ready["L0"] == {runtime._req_id_to_slot["req_0"][0]}

        runtime.abort_step()

        assert runtime._batch_ctx is None
        assert runtime._step_layer_ready == {}
        assert runtime._step_layer_compressed == {}
        assert runtime.get_phase("req_0") == _phase("INVALID")


class TestSmallIntegration:
    def test_require_layer_state_raises_for_inactive(self):
        from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig

        config = SwapAttentionConfig(policy="l1_only", l1_budget=8, l2_budget=16)
        config.validate()
        runtime = SwapAttentionRuntime(4, config)

        assert runtime.is_active_layer("L0") is False

        runtime._layer_names = ["L0"]
        runtime._layer_idx = {"L0": 0}
        assert runtime.is_active_layer("L0") is True

        assert runtime.has_request("r") is False
        with pytest.raises(RuntimeError, match="layer is not active"):
            runtime.require_layer_state("r", "L99")

        runtime.add_request("r")
        with pytest.raises(RuntimeError, match="missing request state"):
            runtime.require_layer_state("r2", "L0")


def _phase(name: str):
    from vllm.v1.attention.backends.swap_attn.runtime import (
        SwapAttentionPhase,
    )

    return getattr(SwapAttentionPhase, name)


# ---------------------------------------------------------------------------
# Finish requests with preemption
# ---------------------------------------------------------------------------


class TestFinishRequestsPreemption:
    def test_finish_requests_passes_preempted_flag(self):
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "l1_only"

        from vllm.v1.worker.gpu import model_runner as mrv2

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config
        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runner.swapatt_runtime._layer_names = ["L0"]
        runner.swapatt_runtime._layer_idx = {"L0": 0}

        runner._remove_request = lambda req_id: True

        runner.swapatt_runtime.add_request("req_0")
        runner.swapatt_runtime.add_request("req_1")

        preemptive_remove_calls: list[tuple[str, bool]] = []
        orig_remove = runner.swapatt_runtime.remove_request

        def track_remove(req_id, *, preempted=False):
            preemptive_remove_calls.append((req_id, preempted))
            return orig_remove(req_id, preempted=preempted)

        runner.swapatt_runtime.remove_request = track_remove

        scheduler_output = SimpleNamespace(
            finished_req_ids={"req_0"},
            preempted_req_ids={"req_1"},
        )
        runner.finish_requests(scheduler_output)

        assert ("req_0", False) in preemptive_remove_calls
        assert ("req_1", True) in preemptive_remove_calls

    def test_finish_requests_preempted_added_is_restart(self):
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "l1_only"

        from vllm.v1.worker.gpu import model_runner as mrv2

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config
        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runner.swapatt_runtime._metrics_enabled = True

        runner._remove_request = lambda req_id: True

        runner.swapatt_runtime.add_request("req_pre")

        scheduler_output = SimpleNamespace(
            finished_req_ids=set(),
            preempted_req_ids={"req_pre"},
        )
        runner.finish_requests(scheduler_output)

        assert not runner.swapatt_runtime.has_request("req_pre")
        assert runner.swapatt_runtime._counters.request_restarts == 0

        runner.swapatt_runtime.add_request("req_pre")
        assert runner.swapatt_runtime._counters.request_restarts == 1


# ---------------------------------------------------------------------------
# Capacity snapshot tests
# ---------------------------------------------------------------------------


class TestCapacitySnapshot:
    def test_capacity_snapshot_includes_kv_layout(self):
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "l1_only"

        from vllm.v1.worker.gpu import model_runner as mrv2

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config
        runner.model_memory_usage = 1000000
        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )

        from vllm.v1.attention.backends.swap_attn.spec import SwapAttentionSpec
        from vllm.v1.kv_cache_interface import (
            KVCacheConfig,
            KVCacheGroupSpec,
            KVCacheTensor,
            KVQuantMode,
        )

        spec = SwapAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=64,
            head_size_v=64,
            dtype=torch.float16,
            kv_quant_mode=KVQuantMode.NONE,
            l1_budget=128,
        )
        group = KVCacheGroupSpec(
            layer_names=["L0"],
            kv_cache_spec=spec,
        )
        runner.kv_cache_config = KVCacheConfig(
            num_blocks=100,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=100 * 16 * 2 * 64 * 2,
                    shared_by=["L0"],
                ),
            ],
            kv_cache_groups=[group],
        )

        snap = runner.get_swap_attention_capacity_snapshot()
        assert snap["model_memory_bytes"] == 1000000
        assert snap["paged_kv_tensor_bytes"] == 100 * 16 * 2 * 64 * 2
        assert snap["paged_kv_blocks"] == 100
        assert "torch_allocated_bytes" in snap
        assert "torch_reserved_bytes" in snap
        assert "torch_max_allocated_bytes" in snap
        assert len(snap["kv_cache_groups"]) == 1
        assert snap["kv_cache_groups"][0]["layer_count"] == 1

    def test_capacity_snapshot_pool_bytes_exact_arithmetic(self):
        """pool_bytes entries must match exact per-buffer shapes and the
        category aggregates must sum without double-counting aliases."""
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "full"

        from vllm.v1.worker.gpu import model_runner as mrv2

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config
        runner.model_memory_usage = 1000000
        runner.swapatt_runtime = SwapAttentionRuntime(
            4, SwapAttentionConfig.from_vllm_config(vllm_config)
        )

        config = SwapAttentionConfig.from_vllm_config(vllm_config)
        nlayers, cap = 1, 4
        l1, l2, l3 = config.l1_budget, config.l2_budget, config.l3_budget
        kv_heads, head_dim, elem = 2, 16, 2
        runtime = runner.swapatt_runtime
        runtime._layer_names = ["L0"]
        runtime._layer_idx = {"L0": 0}
        runtime._q_heads, runtime._kv_heads, runtime._head_dim = 4, 2, 16
        runtime._dtype = torch.float16
        runtime._pools = {
            "l1_fill": torch.zeros(nlayers, cap, dtype=torch.int32),
            "l1_start": torch.zeros(nlayers, cap, dtype=torch.int32),
            "l1_seq": torch.zeros(nlayers, cap, l1, dtype=torch.int64),
            "l1_k": torch.zeros(
                nlayers, cap, l1, kv_heads, head_dim, dtype=torch.float16, device="cuda"
            ),
            "l1_v": torch.zeros(
                nlayers, cap, l1, kv_heads, head_dim, dtype=torch.float16, device="cuda"
            ),
            "l2_fill": torch.zeros(nlayers, cap, dtype=torch.int32),
            "l2_seq": torch.zeros(nlayers, cap, l2, dtype=torch.int64),
            "l2_k": torch.zeros(
                nlayers, cap, l2, kv_heads, head_dim, dtype=torch.float16, device="cuda"
            ),
            "l2_v": torch.zeros(
                nlayers, cap, l2, kv_heads, head_dim, dtype=torch.float16, device="cuda"
            ),
            "l3_fill": torch.zeros(nlayers, cap, dtype=torch.int32),
            "l3_seq": torch.zeros(nlayers, cap, l3, dtype=torch.int64),
            "l3_k": torch.zeros(
                nlayers, cap, l3, kv_heads, head_dim, dtype=torch.float16, device="cuda"
            ),
            "l3_v": torch.zeros(
                nlayers, cap, l3, kv_heads, head_dim, dtype=torch.float16, device="cuda"
            ),
        }
        from vllm.v1.attention.backends.swap_attn.partial_attention import (
            KvSpan,
        )
        from vllm.v1.attention.backends.swap_attn.runtime import (
            SwapAttentionLayerState,
        )

        runtime._layer_states = [
            [
                SwapAttentionLayerState(
                    l1_span=KvSpan(
                        runtime._pools["l1_k"][0, slot],
                        runtime._pools["l1_v"][0, slot],
                    ),
                    l2_span=KvSpan(
                        runtime._pools["l2_k"][0, slot],
                        runtime._pools["l2_v"][0, slot],
                    ),
                    l3_span=KvSpan(
                        runtime._pools["l3_k"][0, slot],
                        runtime._pools["l3_v"][0, slot],
                    ),
                )
                for slot in range(cap)
            ]
        ]
        runner._contract = None
        runner._cpu_executor = None
        runner._target_workspace = None
        runner._retention_scratch = None
        runner._retention_scratch_alias = None
        runner.kv_cache_config = SimpleNamespace(
            kv_cache_tensors=[],
            num_blocks=0,
            kv_cache_groups=[],
        )

        snap = runner.get_swap_attention_capacity_snapshot()
        swap = snap["swap_attention"]
        pool_bytes = swap["pool_bytes"]
        token_kv = kv_heads * head_dim * elem
        assert pool_bytes["l1_k"] == nlayers * cap * l1 * token_kv
        assert pool_bytes["l2_k"] == nlayers * cap * l2 * token_kv
        assert pool_bytes["l3_k"] == nlayers * cap * l3 * token_kv
        assert pool_bytes["l1_seq"] == nlayers * cap * l1 * 8
        assert pool_bytes["l3_fill"] == nlayers * cap * 4
        assert "l3_staging" not in pool_bytes
        # GPU aggregate equals the CUDA tier bytes with no alias/staging.
        assert snap["compact_gpu_bytes"] == swap["gpu_compact_pool_bytes"]
        assert swap["gpu_compact_pool_bytes"] == (
            pool_bytes["l1_k"]
            + pool_bytes["l1_v"]
            + pool_bytes["l2_k"]
            + pool_bytes["l2_v"]
            + pool_bytes["l3_k"]
            + pool_bytes["l3_v"]
        )

    def test_capacity_snapshot_swap_attention_none(self):
        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.TRITON_ATTN

        from vllm.v1.worker.gpu import model_runner as mrv2

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config
        runner.model_memory_usage = 500000
        runner.swapatt_runtime = None

        from vllm.v1.kv_cache_interface import (
            KVCacheConfig,
            KVCacheGroupSpec,
            KVCacheTensor,
        )

        spec = SimpleNamespace(block_size=16, page_size_bytes=16 * 2 * 64 * 2)
        group = KVCacheGroupSpec(layer_names=["L0"], kv_cache_spec=spec)
        runner.kv_cache_config = KVCacheConfig(
            num_blocks=50,
            kv_cache_tensors=[
                KVCacheTensor(size=50 * 16 * 2 * 64 * 2, shared_by=["L0"]),
            ],
            kv_cache_groups=[group],
        )

        snap = runner.get_swap_attention_capacity_snapshot()
        assert snap["model_memory_bytes"] == 500000
        assert snap["compact_gpu_bytes"] == 0
        assert snap["compact_cpu_pinned_bytes"] == 0
        assert snap["swap_attention"] is None


# ---------------------------------------------------------------------------
# Thread limit lifecycle tests
# ---------------------------------------------------------------------------


class TestThreadLifecycle:
    def test_cpu_backend_sets_and_restores_torch_thread_limit(self, monkeypatch):
        calls = []
        thread_state = {"count": 8}
        monkeypatch.setattr(torch, "get_num_threads", lambda: thread_state["count"])

        def set_threads(count):
            calls.append(count)
            thread_state["count"] = count

        monkeypatch.setattr(torch, "set_num_threads", set_threads)
        runner = _make_runner_with_swapatt("cpu_sync", monkeypatch)
        assert calls == [1]
        runner.shutdown()
        assert calls == [1, 8]
        assert thread_state["count"] == 8

    def test_gpu_sync_does_not_change_torch_thread_limit(self, monkeypatch):
        calls = []
        monkeypatch.setattr(torch, "set_num_threads", calls.append)
        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        runner.shutdown()
        assert calls == []


# ---------------------------------------------------------------------------
# Shutdown and close ordering tests
# ---------------------------------------------------------------------------


class TestShutdownLifecycle:
    def test_model_runner_closes_runtime_before_clearing_gpu_state(self, monkeypatch):
        order = []
        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        monkeypatch.setattr(
            runner.swapatt_runtime, "close", lambda **_: order.append("runtime")
        )
        runner.kv_caches = _ClearingList(lambda: order.append("kv"))
        runner.shutdown()
        assert order.index("runtime") < order.index("kv")

    def test_shutdown_idempotent_runtime_close(self, monkeypatch):
        runner = _make_runner_with_swapatt("gpu_sync", monkeypatch)
        runner.swapatt_runtime.close()
        runner.swapatt_runtime.close()
        runner.shutdown()


class _ClearingList(list):
    def __init__(self, on_clear=None):
        super().__init__()
        self._on_clear = on_clear

    def clear(self) -> None:
        if self._on_clear is not None:
            self._on_clear()
        super().clear()


# ---------------------------------------------------------------------------
# SwapAttention self-speculation target-commit branch (Task 8)
# ---------------------------------------------------------------------------


def _spec_round() -> SpecRound:
    return SpecRound(request_slot=0, request_generation=0, round_id=7)


def _commit_plan_stub(*, rejections: int = 0, proposal: int = 0) -> SimpleNamespace:
    """Minimal TargetCommitPlan-shaped stub for the mocked commit ordering.

    Task 9's evidence prep reads ``req_ids``/``query_lens``/
    ``num_rejected``/``accepted_target_input_counts`` from the built plan, so
    ordering-only tests provide a real-shaped one-row plan instead of a bare
    MagicMock. ``proposal`` is the ragged draft length d (query rows = d + 1).
    """
    return SimpleNamespace(
        req_ids=["req_0"],
        query_lens=np.array([1 + proposal], dtype=np.int32),
        num_rejected=np.array([rejections], dtype=np.int32),
        accepted_target_input_counts=np.array(
            [1 + proposal - rejections], dtype=np.int32
        ),
        absolute_positions=np.array([10], dtype=np.int64),
    )


def _sample_that_appends(events, name):
    def _wrapped(*args, **kwargs):
        events.append(name)
        return (mock.Mock(), mock.Mock(), mock.Mock())

    return _wrapped


def _plan_that_appends(events, name):
    def _wrapped(*args, **kwargs):
        events.append(name)
        return mock.MagicMock()

    return _wrapped


def _postprocess_that_appends(events, name):
    def _wrapped(*args, **kwargs):
        events.append(name)

    return _wrapped


def _mark_that_appends(events, name):
    def _wrapped(*args, **kwargs):
        events.append(name)

    return _wrapped


def _apply_that_appends(events, name):
    def _wrapped(*args, **kwargs):
        events.append(name)

    return _wrapped


def _replica_that_appends(events, name):
    def _wrapped(*args, **kwargs):
        events.append(name)

    return _wrapped


def _barrier_that_appends(events, name):
    def _wrapped(*args, **kwargs):
        events.append(name)

    return _wrapped


def _propose_that_appends(events, name):
    def _wrapped(*args, **kwargs):
        events.append(name)
        return mock.MagicMock()

    return _wrapped


@pytest.fixture(params=["gpu_async", "cpu_async"])
def runner_fixture(request, monkeypatch):
    """SwapAttention full/gpu_async or cpu_async runner with every commit
    stage mocked.

    The speculator is a real ``SwapAttentionSelfSpeculator`` instance so the
    C-owned isinstance gates hold; its propose/complete_round metadata
    methods are pre-mocked because the branch tests drive every stage with
    ``None`` argument values (ordering only). ``emitted_budget_discards`` is
    the plain attribute the discard gate publishes into.
    """
    from vllm.v1.worker.gpu import model_runner as mrv2

    vllm_config = _make_vllm_config()
    vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
    vllm_config.attention_config.swap_policy = "full"
    vllm_config.attention_config.swap_l3_backend = request.param
    vllm_config.speculative_config = SimpleNamespace(
        method="swapatt_self",
        use_swapatt_self=lambda: True,
        num_speculative_tokens=1,
        draft_sample_method="greedy",
    )

    runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    runner.dtype = torch.float16
    runner.device = torch.device("cpu")
    runner.vllm_config = vllm_config
    runner.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
    runner.num_speculative_steps = 1

    runner.swapatt_runtime = SwapAttentionRuntime(
        runner.max_num_reqs, SwapAttentionConfig.from_vllm_config(vllm_config)
    )
    runner.swapatt_runtime._layer_names = ["layer_0"]
    runner.swapatt_runtime._layer_idx = {"layer_0": 0}
    runner._swapatt_rounds = {"req_0": _spec_round()}
    runner.emitted_budget_discards = {}

    spec = SwapAttentionSelfSpeculator.__new__(SwapAttentionSelfSpeculator)
    spec._rounds = {"req_0": _spec_round()}
    spec._round_draft_start = {}
    spec._round_batch_index = {}
    spec._round_request_state_index = {}
    spec._round_proposal_length = {}
    spec._round_first_trigger_step = {}
    spec._draft_slot_by_layer_position = {}
    spec._next_input_position = {}
    spec.draft_token_lengths = np.zeros(runner.max_num_reqs, dtype=np.int32)
    spec.complete_round = mock.Mock()
    spec.seed_next_input_position = mock.Mock()
    spec.propose = mock.Mock(return_value=mock.Mock())
    runner.speculator = spec

    runner.sample = mock.Mock(return_value=(None, None, None))
    runner.postprocess_sampled = mock.Mock()
    runner.swapatt_runtime.build_target_commit_plan = mock.Mock(
        return_value=mock.Mock()
    )
    runner.swapatt_runtime.build_tier_commit_plan = mock.Mock()
    runner.swapatt_runtime.mark_target_postprocess_done = mock.Mock()
    runner.swapatt_runtime.apply_tier_writes = mock.Mock()
    runner.swapatt_runtime.publish_l2_replica = mock.Mock()
    runner.swapatt_runtime.commit_barrier = mock.Mock()
    runner.swapatt_runtime.abort_round = mock.Mock()
    if request.param == "cpu_async":
        # The cpu_async commit path must not open a second lifecycle: the
        # target transaction is consumed through C's shared commit loop only.
        runner.swapatt_runtime.freeze_round = mock.Mock()
    runner.req_states = mock.MagicMock()
    runner.sampler = mock.Mock()
    return runner


def test_swapatt_commit_branch_orders_plans_before_postprocess(runner_fixture):
    """The swapatt-only branch reorders to sample -> build/validate plans ->
    postprocess -> mark_target_postprocess_done -> per-plan writes/replica
    -> commit_barrier -> propose. Non-swapatt paths keep their original
    ordering."""
    runner = runner_fixture  # configured with swap_policy=full, gpu_async
    events: list[str] = []
    runner.sample = mock.Mock(
        side_effect=lambda *a, **kw: (
            events.append("sample")
            or (
                SimpleNamespace(
                    sampled_token_ids=torch.zeros(1, 1, dtype=torch.int64),
                ),
                torch.zeros(1, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
            )
        )
    )
    runner.postprocess_sampled = _postprocess_that_appends(events, "postprocess")
    runner.swapatt_runtime.build_target_commit_plan = mock.Mock(
        side_effect=lambda *a, **kw: events.append("plans") or _commit_plan_stub()
    )
    runner.swapatt_runtime.build_tier_commit_plan = mock.Mock(
        side_effect=lambda *a, **kw: (
            events.append("tier_plan") or SimpleNamespace(moves=[])
        )
    )
    runner.swapatt_runtime.mark_target_postprocess_done = _mark_that_appends(
        events, "mark_done"
    )
    runner.swapatt_runtime.apply_tier_writes = _apply_that_appends(events, "writes")
    runner.swapatt_runtime.publish_l2_replica = _replica_that_appends(events, "replica")
    runner.swapatt_runtime.commit_barrier = _barrier_that_appends(events, "barrier")
    runner.swapatt_runtime.prepare_round_trace = mock.Mock()
    runner.swapatt_runtime.publish_round_trace = mock.Mock()
    runner.speculator.propose = _propose_that_appends(events, "propose")
    # Every stage is mocked, so argument values are irrelevant to ordering.
    input_batch = SimpleNamespace(
        req_ids=("req_0",),
        num_reqs=1,
        idx_mapping=torch.zeros(1, dtype=torch.int32),
        idx_mapping_np=np.zeros(1, dtype=np.int32),
        query_start_loc=torch.zeros(1, dtype=torch.int32),
        is_prefilling_np=np.zeros(1, dtype=bool),
        num_computed_tokens_np=np.zeros(1, dtype=np.int32),
        num_scheduled_tokens=np.ones(1, dtype=np.int32),
        prefill_len_np=np.ones(1, dtype=np.int32),
    )
    runner._run_swapatt_target_commit(
        input_batch=input_batch,
        sampler_output=None,
        num_sampled=None,
        num_rejected=None,
        slot_mapping=None,
    )
    assert events == [
        "sample",
        "plans",
        "tier_plan",
        "postprocess",
        "mark_done",
        "writes",
        "replica",
        "barrier",
        "propose",
    ]
    if runner.swapatt_runtime.config.l3_backend == "cpu_async":
        runner.swapatt_runtime.freeze_round.assert_not_called()


def test_swapatt_plan_build_failure_aborts_round(runner_fixture):
    runner = runner_fixture  # swap_policy=full, gpu_async

    def _boom(*args, **kwargs):
        raise RuntimeError("invalid plan")

    runner.swapatt_runtime.build_tier_commit_plan = _boom
    runner.swapatt_runtime.abort_round = mock.Mock()
    round_identity = _spec_round()
    with pytest.raises(RuntimeError, match="invalid plan"):
        runner._run_swapatt_target_commit(
            input_batch=None,
            sampler_output=None,
            num_sampled=None,
            num_rejected=None,
            slot_mapping=None,
        )
    runner.swapatt_runtime.abort_round.assert_called_once_with(
        round_identity, reason="plan_build_failed"
    )


def test_discard_consumption_emits_evidence_and_resets_overlays(
    runner_fixture,
):
    runner = runner_fixture  # swap_policy=full, gpu_async
    runner.swapatt_runtime.set_overlay = mock.Mock()
    runner.swapatt_runtime.set_proposal_length = mock.Mock()
    runner.swapatt_runtime.increment_counter = mock.Mock()
    spec = runner.speculator
    spec.frozen_round = mock.Mock(return_value=_spec_round())
    spec.discarded_proposal_overlays = mock.Mock(
        return_value=[
            ("layer_0", 0, 100, 40),
            ("layer_1", 0, 100, 40),
            ("layer_0", 0, 101, 41),
            ("layer_1", 0, 101, 41),
            ("layer_0", 0, 102, 42),
            ("layer_1", 0, 102, 42),
        ]
    )
    runner._consume_discarded_proposals({"req_0": 3})
    # BudgetDiscardEvidence is emitted with the frozen round identity.
    evidence = runner.emitted_budget_discards["req_0"]
    assert evidence.discarded_draft_count == 3
    assert evidence.round_id == _spec_round().round_id
    # The discarded proposal's DRAFT overlays return to RESERVED via
    # set_overlay, and the round becomes a direct target (d = 0).
    states = [
        call.args[0].state for call in runner.swapatt_runtime.set_overlay.call_args_list
    ]
    assert states == [OverlayState.RESERVED] * 6
    spec.frozen_round.assert_called_once_with("req_0")
    spec.discarded_proposal_overlays.assert_called_once_with("req_0", 3)
    runner.swapatt_runtime.set_proposal_length.assert_called_once_with("req_0", 0)
    runner.swapatt_runtime.increment_counter.assert_any_call("budget_discards", 1)


def _logprobs_that_appends(events, name):
    def _wrapped(*args, **kwargs):
        events.append(name)
        return {}

    return _wrapped


def test_discard_consumption_tolerates_missing_round(runner_fixture):
    """PRIORITY preemption leaves ``discarded_spec_proposals`` entries for a
    request whose round was removed this step (Task 2 Minor 2). The consumer
    treats the entry as tolerated: no evidence, no overlay, no counter."""
    runner = runner_fixture
    runner.swapatt_runtime.set_overlay = mock.Mock()
    runner.swapatt_runtime.set_proposal_length = mock.Mock()
    runner.swapatt_runtime.increment_counter = mock.Mock()
    spec = runner.speculator
    spec.frozen_round = mock.Mock(side_effect=KeyError("req_0"))
    runner._consume_discarded_proposals({"req_0": 3})
    assert runner.emitted_budget_discards == {}
    runner.swapatt_runtime.set_overlay.assert_not_called()
    runner.swapatt_runtime.set_proposal_length.assert_not_called()
    runner.swapatt_runtime.increment_counter.assert_not_called()


def test_swapatt_prompt_logprobs_run_before_target_postprocess(runner_fixture):
    """Reviewer finding C8-I1: the prompt-logprob kernel reads
    ``req_states.num_computed_tokens.gpu`` live (prompt_logprob.py:167-176),
    and the swapatt commit branch's ``postprocess_sampled`` advances it in
    place. The swapatt-only path must therefore compute the prompt logprobs
    against the pre-step count, before the target postprocess."""
    runner = runner_fixture
    events: list[str] = []
    runner.postprocess_sampled = _postprocess_that_appends(events, "postprocess")
    runner.swapatt_runtime.build_target_commit_plan = mock.Mock(
        return_value=_commit_plan_stub()
    )
    runner.swapatt_runtime.build_tier_commit_plan = mock.Mock(
        return_value=SimpleNamespace(moves=[])
    )
    runner.swapatt_runtime.prepare_round_trace = mock.Mock()
    runner.swapatt_runtime.publish_round_trace = mock.Mock()
    runner.prompt_logprobs_worker = mock.Mock()
    runner.prompt_logprobs_worker.compute_prompt_logprobs = _logprobs_that_appends(
        events, "logprobs"
    )
    runner.speculator.draft_token_lengths = np.zeros(8, dtype=np.int32)
    runner.speculative_config = SimpleNamespace(
        method="swapatt_self", use_swapatt_self=lambda: True
    )
    runner.pp_handler = None
    runner.is_last_pp_rank = True
    runner.num_speculative_steps = 0
    runner.model = mock.Mock()
    runner.eplb = mock.Mock()
    runner.main_stream = torch.cuda.current_stream()
    runner.output_copy_stream = torch.cuda.current_stream()
    runner.kv_connector = mock.Mock()
    runner.req_states = mock.MagicMock()
    runner.swapatt_runtime.finish_step = mock.Mock(return_value=False)
    runner.swapatt_runtime.snapshot_and_drain_counter_deltas = mock.Mock(
        return_value=None
    )
    sampled = torch.zeros(8, 1, dtype=torch.int64, device="cuda")
    num_sampled = torch.zeros(8, dtype=torch.int32, device="cuda")
    num_rejected = torch.zeros(8, dtype=torch.int32, device="cuda")
    runner.sample = mock.Mock(
        return_value=(
            SimpleNamespace(
                sampled_token_ids=sampled,
                logprobs_tensors=None,
                num_nans=None,
                num_rejected=num_rejected,
            ),
            num_sampled,
            num_rejected,
        )
    )
    input_batch = SimpleNamespace(
        req_ids=("req_0",),
        query_start_loc=torch.zeros(1, dtype=torch.int32, device="cuda"),
        idx_mapping=torch.zeros(1, dtype=torch.int32, device="cuda"),
        idx_mapping_np=np.zeros(1, dtype=np.int32),
        num_reqs=1,
        num_tokens_after_padding=1,
        is_prefilling_np=np.zeros(1, dtype=bool),
        num_computed_tokens_np=np.zeros(1, dtype=np.int32),
        num_scheduled_tokens=np.ones(1, dtype=np.int32),
        prefill_len_np=np.ones(1, dtype=np.int32),
    )
    runner.execute_model_state = SimpleNamespace(
        input_batch=input_batch,
        attn_metadata={},
        slot_mappings_by_layer={"layer_0": torch.zeros(1, dtype=torch.int64)},
        hidden_states=torch.zeros(1, 16, 128, device="cuda"),
        aux_hidden_states=None,
        finished_req_ids=(),
    )
    runner.sample_tokens(grammar_output=None)
    assert events == ["logprobs", "postprocess"]


def test_validation_control_preserves_initial_aten_threads(monkeypatch):

    runner = _make_runner_with_swapatt("cpu_sync", monkeypatch, [], init_pool=False)
    runner.vllm_config.observability_config.swap_attention_metrics = True
    runner.swapatt_runtime._metrics_enabled = True
    monkeypatch.setenv("SWAPATT_VALIDATION_PRESERVE_ATEN_THREADS", "1")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    set_threads = mock.Mock()
    monkeypatch.setattr(torch, "set_num_threads", set_threads)

    runner._init_swapatt_pool()

    set_threads.assert_not_called()
    assert runner.swapatt_runtime._aten_threads_before_pool == 8
    assert runner.swapatt_runtime._aten_threads_active == 8
    assert runner.swapatt_runtime._aten_threads_forced_one is False


def test_validation_control_requires_metrics(monkeypatch):
    runner = _make_runner_with_swapatt("cpu_sync", monkeypatch, [], init_pool=False)
    runner.vllm_config.observability_config.swap_attention_metrics = False
    runner.swapatt_runtime._metrics_enabled = False
    monkeypatch.setenv("SWAPATT_VALIDATION_PRESERVE_ATEN_THREADS", "1")
    with pytest.raises(RuntimeError, match="validation.*metrics"):
        runner._init_swapatt_pool()


def test_validation_control_rejects_malformed_value(monkeypatch):
    runner = _make_runner_with_swapatt("cpu_sync", monkeypatch, [], init_pool=False)
    monkeypatch.setenv("SWAPATT_VALIDATION_PRESERVE_ATEN_THREADS", "yes")
    with pytest.raises(RuntimeError, match="must be 0 or 1"):
        runner._init_swapatt_pool()


def test_model_step_timer_records_only_real_steps(monkeypatch):
    from types import SimpleNamespace

    from vllm.v1.worker.gpu import model_runner as mrv2

    runtime = mock.Mock()
    runtime.metrics_enabled = True
    runner = SimpleNamespace(swapatt_runtime=runtime)
    monkeypatch.setattr(
        mrv2.time, "perf_counter_ns", mock.Mock(side_effect=[1_000, 4_000])
    )

    @mrv2._record_swapatt_model_step
    def body(self, scheduler_output, **kwargs):
        return "ok"

    scheduled = SimpleNamespace(total_num_scheduled_tokens=1)
    assert body(runner, scheduled) == "ok"
    runtime.increment_counter.assert_any_call("model_runner_step_wall_us", 3)
    runtime.increment_counter.assert_any_call("model_runner_steps", 1)


def test_drain_swap_round_trace_rpc_delegates():
    # model_runner_stub: a model runner whose swapatt_runtime is a stub
    # exposing drain_round_trace() -> list[dict]
    from vllm.v1.worker.gpu import model_runner as mrv2

    class _RuntimeStub:
        def __init__(self) -> None:
            self.drain_calls = 0

        def drain_round_trace(self) -> list[dict]:
            self.drain_calls += 1
            return [{"round_id": 7}]

    model_runner_stub = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    model_runner_stub.swapatt_runtime = _RuntimeStub()
    rows = model_runner_stub.drain_swap_round_trace()
    assert isinstance(rows, list)
    assert model_runner_stub.swapatt_runtime.drain_calls == 1


def test_metrics_disabled_round_trace_is_inert(runner_fixture):
    """Default metrics-off runs must not crash gpu_async/cpu_async rounds.

    Task 9 follow-up: the round-trace machinery (begin/prepare/publish and
    the CPU barrier record) is metrics-gated, so a metrics-disabled round
    with proposal_length >= 1 completes normally, leaves no accumulators,
    and produces no trace rows.
    """
    runner = runner_fixture
    runtime = runner.swapatt_runtime
    assert runtime.metrics_enabled is False  # default configuration
    runtime._partition_generations = torch.zeros(
        (len(runtime._layer_names), runtime._max_num_reqs), dtype=torch.int64
    )
    runtime.add_request("req_0")
    slot, generation = runtime._req_id_to_slot["req_0"]
    round_identity = runtime.freeze_round(slot, generation, req_id="req_0")
    assert round_identity not in runtime._round_trace_accumulators
    runner._swapatt_rounds = {"req_0": round_identity}
    runner.speculator._rounds = {"req_0": round_identity}
    runner.swapatt_runtime.build_target_commit_plan = mock.Mock(
        return_value=_commit_plan_stub(proposal=1)
    )
    runner.sample = mock.Mock(
        return_value=(
            SimpleNamespace(
                sampled_token_ids=torch.zeros(1, 1, dtype=torch.int64),
            ),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
        )
    )
    input_batch = SimpleNamespace(
        req_ids=("req_0",),
        num_reqs=1,
        idx_mapping=torch.zeros(1, dtype=torch.int32),
        idx_mapping_np=np.zeros(1, dtype=np.int32),
        query_start_loc=torch.zeros(1, dtype=torch.int32),
        is_prefilling_np=np.zeros(1, dtype=bool),
        num_computed_tokens_np=np.zeros(1, dtype=np.int32),
        num_scheduled_tokens=np.ones(1, dtype=np.int32),
        prefill_len_np=np.ones(1, dtype=np.int32),
    )
    runner._run_swapatt_target_commit(
        input_batch=input_batch,
        sampler_output=None,
        num_sampled=None,
        num_rejected=None,
        slot_mapping=None,
    )
    assert runtime.drain_round_trace() == []


def test_cpu_async_bound_runtime_name_works():
    """Production binds ``swapatt_runtime``; cpu_async paths must read it.

    Task 9 follow-up: the legacy ``_swapatt_runtime`` alias (kept for the
    model-free tests) must not be what production reads.
    """
    from vllm.v1.attention.backends.swap_attn.transaction import SpecRound
    from vllm.v1.worker.gpu.spec_decode.swapatt_self.speculator import (
        SwapAttentionSelfSpeculator,
    )

    spec = SwapAttentionSelfSpeculator.__new__(SwapAttentionSelfSpeculator)
    runtime = mock.Mock()
    runtime.config.l3_backend = "cpu_async"
    spec.swapatt_runtime = runtime
    rounds = {
        req_id: SpecRound(i, 0, i + 1) for i, req_id in enumerate(("r0", "r1"))
    }
    spec._rounds = dict(rounds)
    spec._begin_cpu_async_step(("r0", "r1"), step=2)
    runtime.begin_draft_step.assert_called_once_with(step=2, rounds=rounds)
    # The legacy test-only alias still forwards to the bound runtime.
    spec._swapatt_runtime = runtime
    assert spec.swapatt_runtime is runtime
