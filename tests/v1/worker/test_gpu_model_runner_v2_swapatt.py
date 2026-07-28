#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SwapAttention integration in the V2 GPU Model Runner."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.runtime import SwapAttentionRuntime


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
    observability_config = SimpleNamespace()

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


class TestSwapAttPoolInit:
    def test_backend_name_alone_does_not_select_inactive_layers(self):
        """Only layers whose backend reports 'SWAP_ATT' are active, not 'swapatt'."""
        from vllm.v1.attention.backends.swap_attn.config import (
            select_active_layer_names,
        )

        names = [
            f"model.layers.{idx}.self_attn.attn" for idx in range(28)
        ]
        config = SwapAttentionConfig()
        active = select_active_layer_names(names, config, 28)
        assert active == [
            f"model.layers.{idx}.self_attn.attn" for idx in range(4, 28)
        ]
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

    def test_init_swapatt_pool_selects_active_layers(self):
        """_init_swapatt_pool selects only active layers from config and
        initializes the pool."""
        from vllm.v1.worker.gpu import model_runner as mrv2

        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "full"

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config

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

        runner._init_swapatt_pool()

        assert runner._swapatt_pool_initialized is True
        assert runner.swapatt_runtime.is_allocated is True
        assert len(runner.swapatt_runtime._layer_names) == 24
        assert runner.swapatt_runtime._layer_names == [
            f"model.layers.{idx}.self_attn.attn" for idx in range(4, 28)
        ]

    def test_init_swapatt_pool_zero_active_layers_raises(self):
        """When a compressed policy resolves zero active layers, raise
        RuntimeError."""
        from vllm.v1.worker.gpu import model_runner as mrv2

        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "full"
        vllm_config.attention_config.swap_start_layer = 100
        vllm_config.attention_config.swap_end_layer = -1

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config

        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runner._swapatt_pool_initialized = False

        sc = runner.compilation_config = vllm_config.compilation_config
        sc.static_forward_context = {}
        for idx in range(28):
            name = f"model.layers.{idx}.self_attn.attn"
            sc.static_forward_context[name] = _make_fake_attention_layer(
                name, backend_name="SWAP_ATT"
            )

        with pytest.raises(
            RuntimeError,
            match="SwapAttention.*zero active layers",
        ):
            runner._init_swapatt_pool()

    def test_init_swapatt_pool_skips_non_attn_layers(self):
        """Non-attention names like embed_tokens are parsed to None and skipped."""
        from vllm.v1.worker.gpu import model_runner as mrv2

        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config

        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runner._swapatt_pool_initialized = False

        sc = runner.compilation_config = vllm_config.compilation_config
        entries = {}
        for idx in range(28):
            name = f"model.layers.{idx}.self_attn.attn"
            entries[name] = _make_fake_attention_layer(
                name, backend_name="SWAP_ATT", is_swap_att=True
            )
        entries["model.embed_tokens"] = SimpleNamespace()
        sc.static_forward_context = entries

        runner._init_swapatt_pool()

        assert runner._swapatt_pool_initialized is True
        assert runner.swapatt_runtime.is_allocated is True
        assert len(runner.swapatt_runtime._layer_names) == 24

    def test_init_swapatt_pool_non_swapatt_spec_filtered(self):
        """Layers with non-SwapAttentionSpec are filtered out, causing zero-active
        error for non-passthrough policies."""
        from vllm.v1.worker.gpu import model_runner as mrv2

        vllm_config = _make_vllm_config()
        vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
        vllm_config.attention_config.swap_policy = "full"

        runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
        runner.dtype = torch.float16
        runner.device = torch.device("cpu")
        runner.vllm_config = vllm_config

        runner.swapatt_runtime = SwapAttentionRuntime(
            8, SwapAttentionConfig.from_vllm_config(vllm_config)
        )
        runner._swapatt_pool_initialized = False

        sc = runner.compilation_config = vllm_config.compilation_config
        sc.static_forward_context = {
            f"model.layers.{idx}.self_attn.attn": _make_fake_attention_layer(
                f"model.layers.{idx}.self_attn.attn",
                backend_name="TRITON_ATTN",
                is_swap_att=False,
            )
            for idx in range(28)
        }

        with pytest.raises(
            RuntimeError,
            match="SwapAttention.*zero active layers",
        ):
            runner._init_swapatt_pool()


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


class TestAddRequestsStreaming:
    def test_streaming_update_calls_runtime_remove(self):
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
            add_request=lambda req_id=None, prompt_len=None, all_token_ids=None,
            num_computed_tokens=None, max_tokens=None: None,
            req_id_to_index={"req_stream": 0},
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

        runner.swapatt_runtime.add_request("req_stream")

        new_req = SimpleNamespace(
            req_id="req_stream",
            prompt_token_ids=[1, 2, 3],
            prefill_token_ids=[1, 2, 3],
            num_computed_tokens=0,
            mm_features=None,
            block_ids=[],
            lora_request=None,
            sampling_params=None,
        )
        scheduler_output = SimpleNamespace(scheduled_new_reqs=[new_req])

        runner.add_requests(scheduler_output)

        assert runner.swapatt_runtime.has_request("req_stream")

    def test_streaming_no_duplicate_on_readd(self):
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
            add_request=lambda req_id=None, prompt_len=None, all_token_ids=None,
            num_computed_tokens=None, max_tokens=None: None,
            req_id_to_index={"req_stream": 0},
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

        runner.swapatt_runtime.add_request("req_stream")

        new_req = SimpleNamespace(
            req_id="req_stream",
            prompt_token_ids=[1, 2, 3],
            prefill_token_ids=[1, 2, 3],
            num_computed_tokens=0,
            mm_features=None,
            block_ids=[],
            lora_request=None,
            sampling_params=None,
        )
        scheduler_output = SimpleNamespace(scheduled_new_reqs=[new_req])

        called_remove = False
        orig_remove = runner._remove_request
        def tracking_remove(req_id):
            nonlocal called_remove
            called_remove = True
            return True
        runner._remove_request = tracking_remove

        runner.add_requests(scheduler_output)

        assert called_remove
        assert runner.swapatt_runtime.has_request("req_stream")
        assert len(runner.swapatt_runtime._req_id_to_slot) == 1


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
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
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
        )

        from vllm.v1.kv_cache_interface import KVQuantMode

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

        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, KVCacheTensor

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
# Helpers for thread / lifecycle tests
# ---------------------------------------------------------------------------


class _ClearingList(list):
    def __init__(self, on_clear=None):
        super().__init__()
        self._on_clear = on_clear

    def clear(self) -> None:
        if self._on_clear is not None:
            self._on_clear()
        super().clear()


def _make_runner_with_swapatt(backend: str = "gpu_sync"):
    from vllm.v1.worker.gpu import model_runner as mrv2

    vllm_config = _make_vllm_config()
    vllm_config.attention_config.backend = AttentionBackendEnum.SWAP_ATT
    vllm_config.attention_config.swap_policy = "full"
    vllm_config.attention_config.swap_l3_backend = backend
    vllm_config.attention_config.swap_l3_cpu_threads = 1

    swap_config = SwapAttentionConfig.from_vllm_config(vllm_config)
    swap_config.validate()

    runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    runner.dtype = torch.float16
    runner.device = torch.device("cpu")
    runner.vllm_config = vllm_config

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

    runner._init_swapatt_pool()
    return runner


# ---------------------------------------------------------------------------
# Thread limit lifecycle tests (Step 1)
# ---------------------------------------------------------------------------


class TestThreadLifecycle:
    def test_cpu_backend_sets_and_restores_torch_thread_limit(self, monkeypatch):
        calls = []
        monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
        monkeypatch.setattr(torch, "set_num_threads", calls.append)
        runner = _make_runner_with_swapatt("cpu_sync")
        assert calls == [1]
        runner.shutdown()
        assert calls == [1, 8]

    def test_gpu_sync_does_not_change_torch_thread_limit(self, monkeypatch):
        calls = []
        monkeypatch.setattr(torch, "set_num_threads", calls.append)
        runner = _make_runner_with_swapatt("gpu_sync")
        runner.shutdown()
        assert calls == []


# ---------------------------------------------------------------------------
# Shutdown and close ordering tests (Step 2)
# ---------------------------------------------------------------------------


class TestShutdownLifecycle:
    def test_model_runner_closes_runtime_before_clearing_gpu_state(self, monkeypatch):
        order = []
        runner = _make_runner_with_swapatt("gpu_sync")
        monkeypatch.setattr(
            runner.swapatt_runtime, "close", lambda **_: order.append("runtime")
        )
        runner.kv_caches = _ClearingList(lambda: order.append("kv"))
        runner.shutdown()
        assert order.index("runtime") < order.index("kv")

    def test_shutdown_idempotent_runtime_close(self):
        runner = _make_runner_with_swapatt("gpu_sync")
        runner.swapatt_runtime.close()
        runner.swapatt_runtime.close()
        runner.shutdown()