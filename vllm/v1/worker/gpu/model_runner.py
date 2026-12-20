# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
NOTE: Coding style guide for this file:
This model runner is shared by all models: text and multimodal, generative
and embedding, public and private. As a result, this file must only contain
code that is common to every model. Model-specific behavior belongs in the
appropriate model-specific files.

In other words:
* Be paranoid about changing this file. It should remain stable.
* Be even more paranoid about adding new lines. It should remain minimal.

Even for shared features (for example, different parallelism modes), keep the
complexity out of this path. The less common the feature, the more it should be
hidden. Prefer utility functions defined elsewhere and call them from here,
instead of embedding feature-specific logic directly.
"""

import functools
import gc
import os
import time
import time as _time
from copy import deepcopy
from typing import Any, NamedTuple

import numpy as np
import psutil
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.counter import compilation_counter
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pp_group,
    prepare_communication_buffer_for_model,
)
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_utils import DeviceMemoryProfiler, format_gib
from vllm.utils.torch_utils import PIN_MEMORY, STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.swap_attn.config import (
    SwapAttentionConfig,
    parse_qwen_layer_index,
    select_active_layer_names,
)
from vllm.v1.attention.backends.swap_attn.cpu_partial_attention import (
    resolve_cpu_topology,
)
from vllm.v1.attention.backends.swap_attn.model_contract import (
    validate_qwen3_06b_contract,
)
from vllm.v1.attention.backends.swap_attn._perf_debug import (
    ENABLED as _PHASE_ON,
)
from vllm.v1.attention.backends.swap_attn._perf_debug import (
    accumulate as _phase,
)
from vllm.v1.attention.backends.swap_attn._perf_debug import (
    bump as _count,
)
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionBatchContext,
    SwapAttentionPoolSizing,
    SwapAttentionRuntime,
    calculate_swapatt_pool_sizing,
)
from vllm.v1.attention.backends.swap_attn.transaction import (
    BudgetDiscardEvidence,
    OverlayState,
    SlotOverlay,
    SpecRound,
    TargetCommitPlan,
    TierCommitPlan,
)
from vllm.v1.core.sched.output import GrammarOutput, NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.cp_utils import check_attention_cp_compatibility
from vllm.v1.worker.gpu.async_utils import AsyncOutput, AsyncPoolingOutput
from vllm.v1.worker.gpu.attn_utils import (
    build_slot_mappings_by_layer,
    get_kv_cache_spec,
    init_attn_backend,
    init_kv_cache,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import (
    async_copy_to_gpu,
    set_default_max_concurrency,
)
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
    get_uniform_token_count,
)
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    combine_sampled_and_draft_tokens,
    expand_idx_mapping,
    post_update,
    post_update_num_computed_tokens,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
)
from vllm.v1.worker.gpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    KVConnector,
    get_kv_connector,
)
from vllm.v1.worker.gpu.lora_utils import (
    LoraState,
    create_lora_capture_hook,
    get_lora_capture_cases,
    get_num_active_loras_for_dispatch,
)
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.lora import set_active_mm_loras
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.shutdown import free_before_shutdown
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    set_eagle3_aux_hidden_state_layers,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.swapatt_self.speculator import (
    SwapAttentionSelfSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.utils import KVBlockZeroer

logger = init_logger(__name__)


_VALIDATION_PRESERVE_ATEN_THREADS_ENV = "SWAPATT_VALIDATION_PRESERVE_ATEN_THREADS"


def _record_swapatt_model_step(method):
    @functools.wraps(method)
    def wrapped(self, scheduler_output, *args, **kwargs):
        runtime = getattr(self, "swapatt_runtime", None)
        dummy_run = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        record = (
            runtime is not None
            and (runtime.metrics_enabled or _PHASE_ON)
            and scheduler_output.total_num_scheduled_tokens > 0
            and not dummy_run
        )
        if not record:
            return method(self, scheduler_output, *args, **kwargs)
        started_ns = time.perf_counter_ns()
        if _PHASE_ON:
            prev = getattr(self, "_swapatt_prev_step_ns", None)
            if prev is not None:
                _phase("R_entrygap", started_ns - prev)
                # Span from one execute_model entry to the next: the true
                # step-to-step wall. Coverage = t_step / t_span says how much
                # of a decode step the instrumented entry point actually
                # occupies, which is what localizes work outside it.
                _count("t_span", started_ns - prev)
            self._swapatt_prev_step_ns = started_ns
        try:
            return method(self, scheduler_output, *args, **kwargs)
        finally:
            elapsed_us = (time.perf_counter_ns() - started_ns) // 1_000
            if _PHASE_ON:
                self._swapatt_prev_step_ns = time.perf_counter_ns()
                _count("t_step", elapsed_us * 1_000)
                _count("n_steps")
            if runtime.metrics_enabled:
                runtime.increment_counter("model_runner_step_wall_us", elapsed_us)
                runtime.increment_counter("model_runner_steps", 1)
            if _PHASE_ON:
                # execute_model is one of the two halves of a decode step (the
                # other is sample_tokens, which the commit phases time). Timing
                # it here is what makes the round's unaccounted remainder
                # visible, and it costs one perf_counter pair rather than the
                # metrics path's round trace and per-(request, layer) CUDA
                # event pairs.
                _phase("R_execute", elapsed_us * 1_000)

    return wrapped


class GPUModelRunner(LoRAModelRunnerMixin):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.observability_config = vllm_config.observability_config

        self.device = device
        self.dtype = self.model_config.dtype
        self.kv_cache_dtype = self.dtype
        if self.cache_config.cache_dtype != "auto":
            # Quantized KV cache.
            self.kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[
                self.cache_config.cache_dtype
            ]

        # Lazily initialized in _init_kv_zero_meta() when the KV cache needs
        # zeroing (e.g. hybrid models with fp8 KV cache).
        self.kv_block_zeroer: KVBlockZeroer | None = None

        self.vocab_size = self.model_config.get_vocab_size()
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.is_encoder_decoder = self.model_config.is_encoder_decoder

        self.output_copy_stream = torch.cuda.Stream(self.device)

        # Pipeline parallelism.
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.is_first_pp_rank = get_pp_group().is_first_rank
        self.is_last_pp_rank = get_pp_group().is_last_rank

        # Size the UVA buffer pools to the max number of concurrent in-flight
        # steps. Must run before any pooled buffer is constructed
        set_default_max_concurrency(vllm_config.max_concurrent_batches)

        # PP broadcast/recv helper. Runs the collective on a side stream.
        self.pp_handler: PPHandler | None = None

        # Persistent buffer for intermediate tensors (non-first PP ranks).
        self.intermediate_tensors: IntermediateTensors | None = None

        # Data parallelism.
        self.dp_size = self.parallel_config.data_parallel_size
        self.dp_rank = self.parallel_config.data_parallel_rank

        # Decode context parallelism.
        self.dcp_size = self.parallel_config.decode_context_parallel_size
        self.use_dcp = self.dcp_size > 1
        self.dcp_rank = get_dcp_group().rank_in_group if self.use_dcp else 0
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size

        # Multimodal
        self.mm_registry = MULTIMODAL_REGISTRY
        self.supports_mm_inputs = self.mm_registry.supports_multimodal_inputs(
            self.model_config
        )
        self.encoder_cache = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            self.encoder_cache = EncoderCache()

        # Speculative decoding.
        self.speculator = None
        self.use_aux_hidden_state_outputs = False
        self.num_speculative_steps = vllm_config.num_speculative_tokens
        if self.speculative_config is not None:
            if self.is_last_pp_rank:
                self.speculator = init_speculator(self.vllm_config, self.device)

            if self.speculative_config.method in ("eagle3", "dflash", "dspark"):
                # Drafting may require auxiliary hidden states from target model outputs
                self.use_aux_hidden_state_outputs = True
                if self.use_pp:
                    raise ValueError(
                        f"{self.speculative_config.method} with pipeline parallel "
                        "is not supported."
                    )

        # Draft tokens propagation - for spec-dec + struct outputs.
        self.draft_tokens_handler = DraftTokensHandler(self.device)

        # Pooling models.
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        self.pooling_runner: PoolingRunner | None = None

        # General request states.
        self.req_states = RequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            num_speculative_steps=self.num_speculative_steps,
            vocab_size=self.vocab_size,
            device=self.device,
            swapatt_self=(
                self.speculative_config is not None
                and self.speculative_config.use_swapatt_self()
            ),
        )
        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=self.device,
        )
        if self.use_pp:
            self.pp_handler = PPHandler(
                max_num_reqs=self.max_num_reqs,
                num_speculative_steps=self.num_speculative_steps,
                device=self.device,
            )

        # Samplers and decode_query_len created in load_model() after
        # model_state exists (num_new_sampled_tokens_per_step from ModelState).
        self.sampler: Sampler | None = None
        self.rejection_sampler: RejectionSampler | None = None
        self.prompt_logprobs_worker: PromptLogprobsWorker | None = None
        self.structured_outputs_worker: StructuredOutputsWorker | None = None
        self.cudagraph_manager: ModelCudaGraphManager | None = None

        # LoRA-related workers.
        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        self.lora_capture_cases = [0]
        if self.lora_config:
            self.lora_capture_cases = get_lora_capture_cases(
                self.lora_config, self.compilation_config
            )

        # KV Connector if configured.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR

        # For transferring state from execute_model to subsequent sample_tokens call.
        self.execute_model_state: ExecuteModelState | None = None

        # SwapAttention budget-discard evidence gate (Task 8): populated by
        # _consume_discarded_proposals and read by the observability layer.
        self.emitted_budget_discards: dict[str, BudgetDiscardEvidence] = {}

        # Expert parallelism load balancer.
        self.eplb = EPLBController(self.parallel_config, self.device)

        swap_config = SwapAttentionConfig.from_vllm_config(vllm_config)
        if (
            vllm_config.attention_config.backend == AttentionBackendEnum.SWAP_ATT
            and swap_config.policy != "passthrough"
        ):
            self.swapatt_runtime = SwapAttentionRuntime(
                self.max_num_reqs,
                swap_config,
                max_draft_tokens=(
                    self.num_speculative_steps
                    if self.speculative_config is not None
                    and self.speculative_config.use_swapatt_self()
                    else 0
                ),
                metrics_enabled=(
                    vllm_config.observability_config.swap_attention_metrics
                ),
            )
            self._swapatt_pool_initialized = False
        else:
            self.swapatt_runtime: SwapAttentionRuntime | None = None
            self._swapatt_pool_initialized = False

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len
        self.req_states.max_model_len = max_model_len

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            # Do not rely on pooling_runner here, since this information is needed
            # on the first PP rank, while pooling_runner is only initialized
            # on the last PP rank.
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def load_model(self, load_dummy_weights: bool = False, *args, **kwargs) -> None:
        time_before_load = time.perf_counter()
        if load_dummy_weights:
            self.load_config.load_format = "dummy"
        self.eplb.prepare_load()
        eplb_models_added = False
        with DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info("Loading model from scratch...")

            self.model = model_loader.load_model(
                vllm_config=self.vllm_config, model_config=self.vllm_config.model_config
            )
            if self.lora_config:
                self.model = self.load_lora_model(
                    self.model, self.vllm_config, self.device
                )

            if self.use_aux_hidden_state_outputs:
                assert self.speculative_config is not None
                set_eagle3_aux_hidden_state_layers(self.model, self.speculative_config)
            if isinstance(self.speculator, DraftModelSpeculator):
                self.speculator.load_model(self.model)
                eplb_models_added = self.eplb.maybe_register_speculator(
                    self.speculator, self.speculative_config, load_dummy_weights
                )
            if isinstance(self.speculator, SwapAttentionSelfSpeculator):
                self.speculator.bind_target_model(self.model)
        time_after_load = time.perf_counter()

        self.model_memory_usage = m.consumed_memory
        logger.info(
            "Model loading took %s GiB and %.6f seconds",
            format_gib(m.consumed_memory),
            time_after_load - time_before_load,
        )

        if not load_dummy_weights:
            prepare_communication_buffer_for_model(self.model)
            if self.speculator is not None and not isinstance(
                self.speculator, SwapAttentionSelfSpeculator
            ):
                prepare_communication_buffer_for_model(self.speculator.model)

        # Initialize the components that require the model.
        self.model_state = init_model_state(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )

        self.decode_query_len = (
            self.num_speculative_steps
            + self.model_state.num_new_sampled_tokens_per_step
        )

        # Initialize samplers. Model states may override via custom_sampler().
        if self.is_last_pp_rank and not self.is_pooling_model:
            self.sampler = Sampler(
                max_num_reqs=self.max_num_reqs,
                vocab_size=self.vocab_size,
                device=self.device,
                req_states=self.req_states,
                logprobs_mode=self.model_config.logprobs_mode,
                num_speculative_tokens=self.decode_query_len,
                use_fp64_gumbel=self.model_config.use_fp64_gumbel,
            )
            custom = self.model_state.custom_sampler(self.sampler)

            if custom:
                self.sampler, self.rejection_sampler = custom
            elif self.speculative_config is not None:
                self.rejection_sampler = RejectionSampler(
                    self.sampler,
                    self.speculative_config,
                    self.device,
                )
            self.prompt_logprobs_worker = PromptLogprobsWorker(self.max_num_reqs)
            self.structured_outputs_worker = StructuredOutputsWorker(
                max_num_logits=self.max_num_reqs * self.decode_query_len,
                vocab_size=self.vocab_size,
                device=self.device,
            )

        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model)
        eplb_models_added |= self.eplb.maybe_register_model(
            self.model,
            self.model_config,
            load_dummy_weights,
        )
        self.eplb.maybe_start_async_loop(eplb_models_added)

        if not self.is_first_pp_rank:
            # For non-first PP ranks, create intermediate tensors sized
            # for the max capture size so they can be sliced per batch.
            # Save as persistent member so runtime can copy received data
            # into the same addresses that the CUDA graphs captured.
            self.intermediate_tensors = self.model.make_empty_intermediate_tensors(
                batch_size=self.max_num_tokens,
                dtype=self.model_config.dtype,
                device=self.device,
            )

    def get_model(self) -> nn.Module:
        return self.model

    def reload_weights(self, *args, **kwargs) -> None:
        # TODO(Wentao): Use full version instead of import when fully migrated to v2
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as GPUModelRunnerV1

        GPUModelRunnerV1.reload_weights(self, *args, **kwargs)  # type: ignore[arg-type]

    def update_config(self, *args, **kwargs) -> None:
        # TODO(Wentao): Use full version instead of import when fully migrated to v2
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as GPUModelRunnerV1

        GPUModelRunnerV1.update_config(self, *args, **kwargs)  # type: ignore[arg-type]

        # v2 reads config via self.vllm_config (e.g. in load_model), so keep it
        # in sync with the attributes the v1 helper just replaced.
        self.vllm_config.model_config = self.model_config
        self.vllm_config.load_config = self.load_config

    @functools.cached_property
    def main_stream(self) -> torch.cuda.Stream:
        # Cache the default CUDA stream to avoid lookup overhead.
        return torch.cuda.current_stream(self.device)

    def get_kv_cache_spec(self):
        return get_kv_cache_spec(self.vllm_config)

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config

        block_table_max_model_len = self.max_model_len
        if self.is_encoder_decoder:
            # Cross-attention block tables need to index encoder tokens, which
            # can exceed the decoder's max_model_len.
            block_table_max_model_len = max(
                block_table_max_model_len,
                self.scheduler_config.max_num_encoder_input_tokens,
                getattr(self.model_config.hf_config, "max_source_positions", 0),
            )

        block_sizes = []
        max_num_blocks_per_group = []
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            spec = kv_cache_group.kv_cache_spec
            block_sizes.append(spec.block_size)
            # When using DCP, each request's KV cache is sharded among different ranks.
            # As a result, one block on the current rank covers `block_size * cp_size`
            # tokens in the full, global (unsharded) sequence.
            max_num_blocks = cdiv(
                block_table_max_model_len, spec.block_size * self.dcp_size
            )
            # Align to a multiple of (128 / block_size) as required by some attention
            # backends such as TRTLLM (#39324)
            if spec.block_size <= 128:
                alignment = 128 // spec.block_size
                max_num_blocks = cdiv(max_num_blocks, alignment) * alignment
            # For Mamba/Hybrid Model, KVCaches need extra blocks for speculative tokens
            if isinstance(spec, MambaSpec):
                max_num_blocks = (
                    max_num_blocks if self.cache_config.enable_prefix_caching else 1
                ) + spec.num_speculative_blocks
            max_num_blocks_per_group.append(max_num_blocks)

        self.attn_groups, attn_cg_support, self.kernel_block_sizes = init_attn_backend(
            self.kv_cache_config, self.vllm_config, self.device
        )
        self.block_tables = BlockTables(
            block_sizes=block_sizes,
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            kernel_block_sizes=self.kernel_block_sizes,
            cp_size=self.dcp_size,
            cp_rank=self.dcp_rank,
            cp_interleave=self.cp_interleave,
        )
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config, self.kv_cache_config
        )
        cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
            attn_cg_support.min_cg_support,
            attn_cg_support.min_cg_attn_backend,
            self.decode_query_len,
            use_v2_model_runner=True,
            tensor_parallel_size=self.parallel_config.tensor_parallel_size,
            kv_cache_config=self.kv_cache_config,
            max_num_reqs=self.max_num_reqs,
        )
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=self.decode_query_len,
            lora_capture_cases=self.lora_capture_cases,
        )
        if self.speculator is not None:
            self.speculator.init_cudagraph_manager(cudagraph_mode)

        check_attention_cp_compatibility(self.vllm_config)
        if isinstance(self.speculator, DraftModelSpeculator):
            # HACK(woosuk)
            self.speculator.set_attn(
                self.model_state, self.kv_cache_config, self.block_tables
            )

        self.kv_caches: list[torch.Tensor] = []
        kv_caches_dict = init_kv_cache(
            self.kv_caches,
            self.compilation_config.static_forward_context,
            self.kv_cache_config,
            self.attn_groups,
            self.device,
            self.cache_config.cache_dtype,
            self.kernel_block_sizes,
            self.vllm_config,
        )
        self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)
        if isinstance(self.speculator, SwapAttentionSelfSpeculator):
            assert self.swapatt_runtime is not None
            self.speculator.bind_execution_state(
                self.model_state,
                self.block_tables,
                self.kv_cache_config,
                self.swapatt_runtime,
            )
            self.swapatt_runtime.bind_paged_kv(kv_caches_dict)

    def _init_kv_zero_meta(self) -> None:
        """Build KV-block zeroing metadata; invoked from gpu_worker."""
        self.kv_block_zeroer = KVBlockZeroer(
            self.device,
            pin_memory=PIN_MEMORY,
            attn_groups_iter=(g for groups in self.attn_groups for g in groups),
            kernel_block_sizes=self.kernel_block_sizes,
            cache_dtype=self.cache_config.cache_dtype,
            static_forward_context=self.compilation_config.static_forward_context,
        )

    @torch.inference_mode()
    @step_eplb_after(is_dummy=True)
    def _dummy_run(
        self,
        num_tokens: int,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        skip_eplb: bool = False,
        is_profile: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if skip_attn and not is_profile:
            raise ValueError(
                "skip_attn must only be True for initial memory profiling."
            )

        # Create a dummy scheduler output.
        num_reqs = min(num_tokens, self.max_num_reqs)
        if uniform_decode:
            # HACK(lucas): for now since the worker is shared between MRV1 and MRV2,
            # and for spec-decode with MTP we want to make sure the dummy runs use
            # 1+num_speculative_tokens we use max here, this will likely be eventually
            # changed in the worker: https://github.com/vllm-project/vllm/pull/35243
            num_tokens = max(num_tokens, self.decode_query_len)
            num_reqs = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0
        num_tokens_per_request = [num_tokens // num_reqs] * num_reqs
        num_tokens_per_request[-1] += num_tokens % num_reqs

        assert sum(num_tokens_per_request) == num_tokens
        num_scheduled_tokens = {
            f"_dummy_req_{i}": n for i, n in enumerate(num_tokens_per_request)
        }
        dummy_scheduler_output = SchedulerOutput.make_empty()
        dummy_scheduler_output.total_num_scheduled_tokens = num_tokens
        dummy_scheduler_output.num_scheduled_tokens = num_scheduled_tokens

        # Disable any use of KVConnector for dummy runs.
        self.kv_connector.set_disabled(True)

        # Get the intermediate tensors for the dummy run.
        intermediate_tensors = None
        if not self.is_first_pp_rank:
            assert self.intermediate_tensors is not None
            intermediate_tensors = self.intermediate_tensors[:num_tokens]

        max_loras = self.lora_config.max_loras if self.lora_config is not None else 0
        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens=np.array(num_tokens_per_request, dtype=np.int32),
            num_sampled_tokens=None,
            remove_lora=True,
            num_active_loras=max_loras,
        ):
            # Execute the model.
            self.execute_model(
                dummy_scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                is_profile=is_profile,
            )
        self.kv_connector.set_disabled(False)

        # Non-last PP ranks don't produce output for sampling.
        if not self.is_last_pp_rank:
            return None, None

        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        self.execute_model_state = None

        # dummy run the eagle speculator's propose to ensure DP/EP sync.
        if self.speculator is not None:
            assert self.sampler is not None
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
            if self.speculator.supports_mm_inputs:
                mm_inputs = (
                    [],
                    torch.zeros(
                        input_batch.num_tokens,
                        dtype=torch.bool,
                        device=self.device,
                    ),
                )

            # Let the target override the hidden state fed to the drafter
            # (e.g. DeepSeek V4 MTP needs the pre-hc_head residual). The
            # target returns a persistent buffer sized at max_num_batched_tokens;
            # slice to the active token count that propose() expects.
            spec_hidden_states = hidden_states
            if hasattr(self.model, "get_mtp_target_hidden_states"):
                pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()
                spec_hidden_states = pre_hc_hidden_states[: hidden_states.shape[0]]  # type: ignore[union-attr]
            self.speculator.propose(
                input_batch=input_batch,
                attn_metadata=attn_metadata,
                slot_mappings=slot_mappings_by_layer,
                last_hidden_states=spec_hidden_states,
                aux_hidden_states=aux_hidden_states,
                num_sampled=torch.ones(
                    input_batch.num_reqs, dtype=torch.int32, device=self.device
                ),
                num_rejected=torch.zeros(
                    input_batch.num_reqs, dtype=torch.int32, device=self.device
                ),
                last_sampled=self.req_states.last_sampled_tokens,
                next_prefill_tokens=self.req_states.next_prefill_tokens,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seeds=self.sampler.sampling_states.seeds.gpu,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
            )

        assert hidden_states is not None  # Last PP rank always has hidden_states
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        return hidden_states, sample_hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        dummy_input_batch = InputBatch.make_dummy(
            num_reqs, num_reqs, self.input_buffers
        )

        # NOTE(woosuk): During the initial memory profiling, the sampler may skip
        # top_k, top_p, and logprobs, using less GPU memory than what is possible
        # during actual execution.
        assert self.sampler is not None
        self.sampler(logits, dummy_input_batch)

    @torch.inference_mode()
    def _dummy_pooler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.pooling_runner is not None
        self.pooling_runner.dummy_pooler_run(hidden_states)

    @torch.inference_mode()
    def profile_run(self) -> None:
        if self.swapatt_runtime is not None and not self._swapatt_pool_initialized:
            self._init_swapatt_pool()

        hidden_states, sample_hidden_states = self._dummy_run(
            self.max_num_tokens, skip_attn=True, is_profile=True
        )

        # Only run sampler/pooler on last PP rank (non-last ranks return None).
        if self.is_last_pp_rank:
            assert sample_hidden_states is not None
            if self.pooling_runner is None:
                self._dummy_sampler_run(sample_hidden_states)
            else:
                self._dummy_pooler_run(hidden_states)

        torch.accelerator.synchronize()
        del hidden_states, sample_hidden_states
        gc.collect()

    def _init_swapatt_pool(self) -> None:
        assert self.swapatt_runtime is not None
        assert hasattr(self, "vllm_config"), "vllm_config must be set before pool init"

        swap_config = SwapAttentionConfig.from_vllm_config(self.vllm_config)
        if swap_config.policy == "passthrough":
            self._swapatt_pool_initialized = True
            return

        try:
            contract = validate_qwen3_06b_contract(self.vllm_config.model_config.model)
            active_layers, q_heads, kv_heads, head_dim = self._resolve_swapatt_layers()
            sizing = calculate_swapatt_pool_sizing(
                config=swap_config,
                active_layer_count=len(active_layers),
                request_capacity=self.max_num_reqs,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                dtype=self.dtype,
                target_slots=(
                    self.max_num_reqs
                    if swap_config.l3_backend == "cpu_async"
                    else 1
                ),
            )
            self._validate_swapatt_memory_feasibility(sizing)
            preserve_text = os.environ.get(_VALIDATION_PRESERVE_ATEN_THREADS_ENV, "0")
            if preserve_text not in ("0", "1"):
                raise RuntimeError(
                    "SWAPATT_VALIDATION_PRESERVE_ATEN_THREADS must be 0 or 1"
                )
            # Opt-in determinism control, off by default. All score/selection
            # math is order-fixed in the native extension (bit-exact at any
            # thread count, proven by the 40-seed oracle suite) and ATen here
            # only moves data, so forcing single-threaded ATen buys no
            # determinism while costing real throughput. Set =1 only to
            # reproduce the legacy forced-single-thread behavior.
            #
            # The default used to be "1", which made this backend unusable out
            # of the box: with metrics off (the default) the guard below raised
            # "ATen validation control requires validation metrics" before the
            # engine could start. The guard is kept for the opt-in path.
            preserve_aten_threads = preserve_text == "1"
            metrics_enabled = (
                self.vllm_config.observability_config.swap_attention_metrics
            )
            if preserve_aten_threads and not metrics_enabled:
                raise RuntimeError(
                    "ATen validation control requires validation metrics"
                )

            topology = None
            if swap_config.uses_cpu_l3:
                topology = resolve_cpu_topology(self.device, swap_config.l3_cpu_threads)
                saved_threads = torch.get_num_threads()
                self.swapatt_runtime.save_torch_threads(saved_threads)
                if preserve_aten_threads:
                    if saved_threads <= 1:
                        raise RuntimeError(
                            "ATen validation control requires initial threads > 1"
                        )
                else:
                    torch.set_num_threads(1)
                active_threads = torch.get_num_threads()
                self.swapatt_runtime.record_aten_thread_state(
                    before=saved_threads,
                    active=active_threads,
                    forced_one=not preserve_aten_threads,
                )
            self.swapatt_runtime.initialize_pool(
                contract=contract,
                active_layers=active_layers,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                dtype=self.dtype,
                device=self.device,
                cpu_topology=topology,
            )
        except Exception:
            self.swapatt_runtime.close()
            raise
        self._swapatt_pool_initialized = True

    def _resolve_swapatt_layers(self) -> tuple[list[str], int, int, int]:
        """Resolve the exact active SwapAttention model-layer set.

        Filters static forward-context entries to ``SwapAttentionSpec``,
        requires exact configured active model-layer coverage, verifies every
        active layer reports identical Q/KV heads and head dimension, and
        returns the sorted model-layer names plus Q/KV/head dimensions.
        """
        from vllm.v1.attention.backends.swap_attn.spec import SwapAttentionSpec

        swap_config = SwapAttentionConfig.from_vllm_config(self.vllm_config)
        layer_names = list(self.compilation_config.static_forward_context.keys())
        num_hidden_layers = self.vllm_config.model_config.get_num_layers(
            self.vllm_config.parallel_config
        )
        candidates = select_active_layer_names(
            layer_names, swap_config, num_hidden_layers
        )

        active_layers: list[str] = []
        for name in candidates:
            layer = self.compilation_config.static_forward_context[name]
            if not hasattr(layer, "get_kv_cache_spec"):
                continue
            spec = layer.get_kv_cache_spec(self.vllm_config)
            if not isinstance(spec, SwapAttentionSpec):
                continue
            active_layers.append(name)

        if not active_layers:
            raise RuntimeError(
                "SwapAttention: zero active layers resolved by "
                f"policy={swap_config.policy} "
                f"start_layer={swap_config.start_layer} "
                f"end_layer={swap_config.end_layer} "
                f"num_hidden_layers={num_hidden_layers}"
            )

        expected_indices = {
            idx
            for idx in range(num_hidden_layers)
            if swap_config.is_active_layer(idx, num_hidden_layers)
        }
        actual_indices: set[int] = set()
        for name in active_layers:
            idx = parse_qwen_layer_index(name)
            if idx is not None:
                actual_indices.add(idx)

        missing = expected_indices - actual_indices
        extra = actual_indices - expected_indices
        if missing or extra:
            raise RuntimeError(
                "SwapAttention: active layer mismatch. "
                f"expected {sorted(expected_indices)}, "
                f"got {sorted(actual_indices)}. "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )

        first_layer = self.compilation_config.static_forward_context[active_layers[0]]
        q_heads = first_layer.num_heads
        kv_heads = first_layer.num_kv_heads
        head_dim = first_layer.head_size
        for name in active_layers[1:]:
            layer = self.compilation_config.static_forward_context[name]
            if (
                layer.num_heads != q_heads
                or layer.num_kv_heads != kv_heads
                or layer.head_size != head_dim
            ):
                raise RuntimeError(
                    "SwapAttention: active layer shape mismatch. "
                    f"{active_layers[0]} has "
                    f"q_heads={q_heads} kv_heads={kv_heads} head_dim={head_dim}, "
                    f"but {name} has "
                    f"q_heads={layer.num_heads} kv_heads={layer.num_kv_heads} "
                    f"head_dim={layer.head_size}"
                )

        active_layers.sort(key=lambda name: parse_qwen_layer_index(name) or 0)
        return active_layers, q_heads, kv_heads, head_dim

    def _validate_swapatt_memory_feasibility(
        self, sizing: SwapAttentionPoolSizing
    ) -> None:
        """Reject GPU or pinned-host memory deficits before any allocation."""
        deficits: list[str] = []
        if self.device.type == "cuda":
            try:
                total_bytes, free_bytes = torch.cuda.mem_get_info(self.device)
            except Exception as exc:
                raise RuntimeError(
                    f"SwapAttention: failed to query GPU memory: {exc}"
                ) from exc
            utilization = getattr(
                self.vllm_config.cache_config,
                "gpu_memory_utilization",
                0.9,
            )
            allowance = int(total_bytes * utilization) - (total_bytes - free_bytes)
            gpu_need = sizing.gpu_compact_pool_bytes + sizing.target_workspace_bytes
            if gpu_need > allowance:
                deficits.append(
                    f"GPU needs {gpu_need} bytes but only {allowance} "
                    "bytes are available"
                )
        if sizing.cpu_pinned_pool_bytes > 0:
            host_available = psutil.virtual_memory().available
            if sizing.cpu_pinned_pool_bytes > host_available:
                deficits.append(
                    "pinned host needs "
                    f"{sizing.cpu_pinned_pool_bytes} bytes but only "
                    f"{host_available} bytes are available"
                )
        if deficits:
            raise RuntimeError(
                "SwapAttention: insufficient memory for compact pools: "
                + "; ".join(deficits)
                + " "
                + (
                    f"[l1_tier_bytes={sizing.l1_tier_bytes}, "
                    f"l2_tier_bytes={sizing.l2_tier_bytes}, "
                    f"l3_tier_bytes={sizing.l3_tier_bytes}, "
                    f"cpu_l2_replica_bytes={sizing.cpu_l2_replica_bytes}, "
                    f"seq_metadata_bytes={sizing.seq_metadata_bytes}, "
                    f"target_workspace_bytes={sizing.target_workspace_bytes}, "
                    f"cpu_transfer_lease_bytes="
                    f"{sizing.cpu_transfer_lease_bytes}, "
                    f"retention_scratch_bytes="
                    f"{sizing.retention_scratch_bytes}, "
                    f"tier_pool_bytes={sizing.tier_pool_bytes}, "
                    f"gpu_compact_pool_bytes="
                    f"{sizing.gpu_compact_pool_bytes}, "
                    f"cpu_pinned_pool_bytes="
                    f"{sizing.cpu_pinned_pool_bytes}]"
                )
            )

    def post_kv_cache_wake_up(self) -> None:
        self.block_tables.init_block_table_layout_tensors()

    def reset_mm_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()

    def _get_num_input_tokens(self, num_scheduled_tokens: int) -> int:
        # SP is not supported yet.
        return num_scheduled_tokens

    def profile_cudagraph_memory(self) -> int:
        # NOTE(woosuk): It is TBD whether we keep this API or not.
        return 0

    @torch.inference_mode()
    def capture_model(self) -> int:
        assert self.cudagraph_manager is not None
        if not self.cudagraph_manager.needs_capture():
            logger.warning(
                "Skipping CUDA graph capture. To turn on CUDA graph capture, "
                "ensure `cudagraph_mode` was not manually set to `NONE`"
            )
            return 0

        compilation_counter.num_gpu_runner_capture_triggers += 1

        start_time = time.perf_counter()
        gc.collect()
        torch.accelerator.empty_cache()
        start_free_gpu_memory = torch.accelerator.get_memory_info()[0]

        with self.maybe_setup_dummy_loras(self.lora_config):
            attn_states = self.cudagraph_manager.capture(
                self.model,
                self.model_state,
                self.input_buffers,
                self.intermediate_tensors,
                self.block_tables,
                self.attn_groups,
                self.kv_cache_config,
                has_lora=self.lora_config is not None,
                use_aux_hidden_state_outputs=self.use_aux_hidden_state_outputs,
                lora_capture_hook=create_lora_capture_hook(self.lora_config, self),
            )
            if self.speculator is not None:
                self.speculator.capture(attn_states)

        end_time = time.perf_counter()
        end_free_gpu_memory = torch.accelerator.get_memory_info()[0]
        elapsed_time = end_time - start_time
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        # This usually takes 5~20 seconds.
        logger.info(
            "Graph capturing finished in %.0f secs, took %.2f GiB",
            elapsed_time,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size

    def _remove_request(self, req_id: str) -> bool:
        # Call model_state.remove_request *before* req_states.remove_request
        # so the model_state can still look up the slot index.
        self.model_state.remove_request(req_id)
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        if self.pp_handler is not None:
            self.pp_handler.on_req_idx_freed(req_idx)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        preempted_req_ids = scheduler_output.preempted_req_ids or set()
        for req_id in finished_req_ids | preempted_req_ids:
            if self.swapatt_runtime is not None:
                self.swapatt_runtime.remove_request(
                    req_id, preempted=req_id in preempted_req_ids
                )
            speculator = getattr(self, "speculator", None)
            if isinstance(speculator, SwapAttentionSelfSpeculator):
                speculator.drop_request(req_id)
            self._remove_request(req_id)

    def free_states(self, scheduler_output: SchedulerOutput) -> None:
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def update_pp_decode_requests(self):
        # For non-last PP ranks, update decode requests with sampler output from
        # the prior step in which they were scheduled (pp_size steps ago).
        if self.pp_handler is not None:
            outputs = self.pp_handler.get_prev_sampled_outputs()
            if outputs is not None:
                self.postprocess_sampled(**outputs)

    def _validate_swapatt_new_request(self, new_req_data: NewRequestData) -> None:
        """Reject SwapAttention-incompatible new requests before any state
        removal, slot allocation, sampler insertion, or staged write."""
        # Kernel warmup requests (vllm/v1/worker/gpu/warmup.py) exercise all
        # sampler features and are removed after warmup; they never reach
        # SwapAttention inference, so the greedy-output contract does not apply.
        if new_req_data.req_id.startswith("_warmup_"):
            return
        params = new_req_data.sampling_params
        if params is None or params.temperature != 0.0 or params.n != 1:
            raise ValueError("SwapAttention requires one greedy output")
        if params.structured_outputs is not None:
            raise ValueError("SwapAttention does not support structured output")
        if new_req_data.lora_request is not None:
            raise ValueError("SwapAttention does not support LoRA requests")
        if new_req_data.mm_features:
            raise ValueError("SwapAttention does not support multimodal inputs")
        if new_req_data.prompt_embeds is not None:
            raise ValueError("SwapAttention requires token-ID prompt inputs")

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req_data in scheduler_output.scheduled_new_reqs:
            assert new_req_data.prompt_token_ids is not None
            assert new_req_data.prefill_token_ids is not None
            req_id = new_req_data.req_id

            if self.swapatt_runtime is not None:
                self._validate_swapatt_new_request(new_req_data)
                if self.swapatt_runtime.has_request(req_id):
                    raise RuntimeError(
                        "SwapAttention streaming continuation is not "
                        "implemented until Subproject B"
                    )
            else:
                # Streaming input update: request already exists from a prior
                # chunk. Remove old state so it can be cleanly re-added below
                # with the updated prompt_token_ids and mm_features.
                self._remove_request(req_id)

            prompt_len = len(new_req_data.prompt_token_ids)
            sampling_params = new_req_data.sampling_params
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                max_tokens=sampling_params.max_tokens if sampling_params else 1,  # type: ignore[arg-type]
            )
            req_index = self.req_states.req_id_to_index[req_id]

            if self.encoder_cache is not None:
                self.encoder_cache.add_request(req_id, new_req_data.mm_features)

            if self.swapatt_runtime is not None:
                self.swapatt_runtime.add_request(req_id)

            self.model_state.add_request(req_index, new_req_data)
            self.block_tables.append_block_ids(
                req_index, new_req_data.block_ids, overwrite=True
            )
            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)

            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                self.sampler.add_request(
                    req_index, prompt_len, new_req_data.sampling_params
                )
                assert self.prompt_logprobs_worker is not None
                self.prompt_logprobs_worker.add_request(
                    req_id, req_index, new_req_data.sampling_params
                )

        if scheduler_output.scheduled_new_reqs:
            self.req_states.apply_staged_writes()
            self.model_state.apply_staged_writes()
        if self.sampler is not None:
            self.sampler.apply_staged_writes()

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Add new blocks and update num_computed_tokens for the existing requests.
        reqs = scheduler_output.scheduled_cached_reqs
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        block_ids_to_overwrite = reqs.block_ids_to_overwrite
        for i, (req_id, num_computed_tokens, req_new_block_ids) in enumerate(
            zip(reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids)
        ):
            req_index = self.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens
            overwrite_block_ids = (
                block_ids_to_overwrite[i] if i < len(block_ids_to_overwrite) else None
            )
            if overwrite_block_ids is not None:
                self.block_tables.append_block_ids(
                    req_index, overwrite_block_ids, overwrite=True
                )
            elif req_new_block_ids is not None:
                self.block_tables.append_block_ids(
                    req_index, req_new_block_ids, overwrite=False
                )

        # Update CPU num_computed_prefill_tokens.
        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len.np,
            out=self.req_states.num_computed_prefill_tokens,
        )

        # Zero GPU memory for freshly allocated cache blocks to prevent
        # stale NaN/data from corrupting attention or SSM computation.
        if scheduler_output.new_block_ids_to_zero:
            assert self.kv_block_zeroer is not None
            self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)

    def prepare_inputs(
        self, scheduler_output: SchedulerOutput, batch_desc: BatchExecutionDescriptor
    ) -> InputBatch:
        num_tokens = scheduler_output.total_num_scheduled_tokens
        num_tokens_after_padding = batch_desc.num_tokens
        assert num_tokens > 0
        if envs.VLLM_MOE_SKIP_PADDING:
            # Mark trailing cudagraph-padding rows so kernels can skip work for
            # them when supported.
            self.input_buffers.is_padding[:num_tokens].fill_(False)
            self.input_buffers.is_padding[num_tokens:num_tokens_after_padding].fill_(
                True
            )
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)

        # Decode first, then prefill.
        # batch_idx -> req_id
        req_ids = sorted(num_tokens_per_req, key=num_tokens_per_req.get)  # type: ignore[arg-type]
        numtoks_iter = map(num_tokens_per_req.get, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)

        idx_mapping_iter = map(self.req_states.req_id_to_index.get, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.int32, count=num_reqs)
        idx_mapping = async_copy_to_gpu(idx_mapping_np, device=self.device)

        # Get the number of draft tokens for each request.
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        num_draft_tokens_per_req = None
        if not draft_tokens:
            # No draft token scheduled (common case).
            total_num_draft_tokens = 0
            total_num_logits = num_reqs
            cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
            cu_num_logits = torch.arange(
                num_reqs + 1, device=self.device, dtype=torch.int32
            )
            expanded_idx_mapping = idx_mapping
            expanded_local_pos = torch.zeros(
                num_reqs, dtype=torch.int32, device=self.device
            )
        else:
            num_draft_tokens_per_req = np.fromiter(
                (len(draft_tokens.get(req_id, ())) for req_id in req_ids),
                dtype=np.int32,
                count=num_reqs,
            )
            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            num_logits = num_draft_tokens_per_req + num_bonus_tokens
            cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
            cu_num_logits_np[0] = 0
            np.cumsum(num_logits, out=cu_num_logits_np[1:])
            cu_num_logits = async_copy_to_gpu(cu_num_logits_np, device=self.device)

            max_expand_len = self.decode_query_len
            expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
                idx_mapping, total_num_logits, cu_num_logits, max_expand_len
            )

        # Get query_start_loc.
        # num_reqs_padded is None for PIECEWISE graphs (no request padding needed)
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        query_start_loc_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens, out=query_start_loc_np[1 : num_reqs + 1])
        # Pad for full CUDA graph mode.
        # Some attention backends like FA3 require query_start_loc to be non-decreasing.
        query_start_loc_np[num_reqs + 1 :] = num_tokens
        async_copy_to_gpu(query_start_loc_np, out=self.input_buffers.query_start_loc)
        query_start_loc_np = query_start_loc_np[: num_reqs_padded + 1]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs_padded + 1]
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens
        num_computed_prefill_tokens_np = computed_prefill_tokens_np[idx_mapping_np]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np

        # Get prefill tokens if any.
        if np.any(is_prefilling_np):
            prepare_prefill_inputs(
                self.input_buffers.input_ids,
                self.req_states.next_prefill_tokens,
                idx_mapping,
                query_start_loc,
                self.req_states.all_token_ids.gpu,
                self.req_states.prefill_len.gpu,
                self.req_states.num_computed_tokens.gpu,
            )

        # Prepare positions and seq_lens.
        prepare_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            self.req_states.num_computed_tokens.gpu,
            self.input_buffers.positions,
            self.input_buffers.seq_lens,
        )
        seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]

        dcp_local_seq_lens = None
        if self.use_dcp:
            # Prepare dcp local seq_lens.
            prepare_dcp_local_seq_lens(
                self.input_buffers.dcp_local_seq_lens,
                self.input_buffers.seq_lens,
                num_reqs,
                self.dcp_size,
                self.dcp_rank,
                self.cp_interleave,
            )
            dcp_local_seq_lens = self.input_buffers.dcp_local_seq_lens[:num_reqs_padded]

        # Some input token ids are directly read from the last sampled tokens
        # and draft tokens. Also, get the logits indices to sample tokens from.
        logits_indices = combine_sampled_and_draft_tokens(
            self.input_buffers.input_ids,
            idx_mapping,
            self.req_states.last_sampled_tokens,
            query_start_loc,
            seq_lens,
            self.req_states.prefill_len.gpu,
            self.req_states.draft_tokens,
            cu_num_logits,
            total_num_logits,
            self.model_state.num_new_sampled_tokens_per_step,
        )

        # CPU upper bound on seq_lens; padded entries left at zero.
        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(
            num_computed_tokens_np,
            num_scheduled_tokens,
            out=seq_lens_cpu_upper_bound_np[:num_reqs],
        )
        seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)

        # Proposer eligibility honors each request's prompt_len + max_tokens
        # (also consumed by the PP `compute_need_sampled_mask`).
        max_seq_len_np = self.req_states.max_seq_len[idx_mapping_np]

        prompt_lens = None
        if self.model_config.rswa_window is not None:
            # prompt_lens is only used in R-SWA case.
            prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]

        return InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=dcp_local_seq_lens,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            max_seq_len_np=max_seq_len_np,
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            is_padding=self.input_buffers.is_padding[:num_tokens_after_padding],
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=prompt_lens,
        )

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        # Block tables: num_kv_cache_groups x [num_reqs_padded, max_num_blocks].
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
        )
        # Slot mappings: [num_kv_cache_groups, num_tokens_padded].
        # Kernel pads beyond num_tokens with PAD_SLOT_ID.
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def prepare_dummy_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        block_tables = self.block_tables.get_dummy_block_tables(input_batch.num_reqs)
        slot_mappings = self.block_tables.get_dummy_slot_mappings(
            input_batch.num_tokens
        )
        return block_tables, slot_mappings

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        logits = self.model.compute_logits(sample_hidden_states)
        if grammar_output is not None:
            # Apply grammar bitmask to the logits in-place.
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )

        if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
            )

        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,  # May include -1 for masked entries
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
    ) -> None:
        # Update the number of computed tokens.
        if self.is_last_pp_rank:
            assert self.sampler is not None
            output_bin_counts = self.sampler.penalties_state.output_bin_counts
        else:
            output_bin_counts = None
        post_update(
            idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens,
            output_bin_counts,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
        )

        self.model_state.postprocess_state(
            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu
        )

    @torch.inference_mode()
    @_record_swapatt_model_step
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if not dummy_run:
            # Update the request states.
            self.update_pp_decode_requests()
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            self._consume_discarded_proposals(scheduler_output.discarded_spec_proposals)
            self.block_tables.apply_staged_writes()
            if scheduler_output.total_num_scheduled_tokens == 0:
                # No need to run the model.
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return empty_output

        # Get batch descriptor and sync across DP ranks.
        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())
        uniform_tok_count = get_uniform_token_count(num_reqs, num_toks, max_query_len)

        num_active_loras = 0
        if self.lora_config:
            req_ids = list(scheduler_output.num_scheduled_tokens.keys())
            num_active_loras = get_num_active_loras_for_dispatch(
                self.lora_config, self.lora_state, req_ids, dummy_run
            )

        skip_compiled = False
        if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
            # Encoder-decoder models such as Whisper should run eager/non-compiled
            # when encoder inputs are scheduled, because this step updates
            # cross-attention cache with dynamic encoder outputs.
            skip_compiled = True

        batch_desc, num_tokens_across_dp = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
        )

        if batch_desc.num_tokens == 0:
            # All DP ranks have zero tokens to run.
            empty_output = self.kv_connector.no_forward(scheduler_output)
            return empty_output

        if not dummy_run:
            # Common case.
            # Prepare all the inputs and copy to the input buffers.
            input_batch = self.prepare_inputs(scheduler_output, batch_desc)
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            # Mamba "align" pre-copy: migrate recurrent state across block
            # boundaries before the forward. Runs only on real batches, and
            # before model_state.prepare_attn gathers num_accepted_tokens so the
            # boundary reset is visible to the attention metadata.
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )

            if self.lora_config:
                # Activate LoRA adapters.
                lora_inputs = self.lora_state.make_lora_inputs(
                    input_batch.req_ids,
                    input_batch.idx_mapping_np,
                    input_batch.num_scheduled_tokens,
                )
                self._set_active_loras(*lora_inputs)
        else:
            # No actual tokens to run. A dummy run for DP or memory profiling.
            input_batch = InputBatch.make_dummy(
                batch_desc.num_reqs or num_reqs,
                batch_desc.num_tokens,
                self.input_buffers,
            )
            if not skip_attn_for_dummy_run:
                block_tables, slot_mappings = self.prepare_dummy_attn(input_batch)
            else:
                assert batch_desc.cg_mode != CUDAGraphMode.FULL, (
                    "Attention metadata must be prepared for dummy runs when using "
                    "FULL cudagraph mode."
                )
                block_tables = None
                slot_mappings = None

        attn_metadata = None
        slot_mappings_by_layer = None
        if not (dummy_run and skip_attn_for_dummy_run):
            assert slot_mappings is not None
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            )
            assert block_tables is not None
            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                self.attn_groups,
                self.kv_cache_config,
            )

        input_ids = input_batch.input_ids
        inputs_embeds = None
        # Reuse each proposal round for the target forward, or open a direct
        # d=0 round for a scheduled decode request with no proposal. The frozen
        # rounds travel through the forward context for the target impl. Never
        # run for dummy/profile batches: their fake req_ids carry no runtime
        # state (InputBatch.make_dummy builds non-prefill placeholder ids).
        if (
            not dummy_run
            and self.speculative_config is not None
            and isinstance(self.speculator, SwapAttentionSelfSpeculator)
        ):
            self._swapatt_rounds = self.speculator.prepare_target_rounds(input_batch)
        else:
            self._swapatt_rounds = {}
        if self.supports_mm_inputs and self.is_first_pp_rank:
            # Run MM encoder (if needed) and get multimodal embeddings.
            # Only first PP rank prepares multimodal embeddings.
            if dummy_run:
                # Obtain mm embeddings of correct shape for compiled model.
                inputs_embeds = self.model_state.dummy_inputs_embeds(
                    input_batch.num_tokens_after_padding
                )
            else:
                scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
                if self.lora_config is not None:
                    set_active_mm_loras(
                        model=self.model,
                        lora_manager=self.lora_manager,
                        encoder_cache=self.encoder_cache,
                        req_id_to_index=self.req_states.req_id_to_index,
                        lora_state=self.lora_state,
                        scheduled_encoder_inputs=scheduled_encoder_inputs,
                    )
                inputs_embeds = self.model_state.get_mm_embeddings(
                    scheduled_encoder_inputs, input_batch, self.req_states
                )
            if inputs_embeds is not None and not self.model.requires_raw_input_tokens:
                input_ids = None

        model_inputs = {
            "input_ids": input_ids,
            "positions": input_batch.positions,
            "inputs_embeds": inputs_embeds,
            "intermediate_tensors": None,
            # NOTE: Values returned by `prepare_inputs` will override the default
            # values above.
            **self.model_state.prepare_inputs(input_batch, self.req_states),
        }
        if not self.is_first_pp_rank:
            # Update for non-first PP ranks.
            model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = None

            # Prepare the intermediate tensors.
            assert intermediate_tensors is not None
            assert self.intermediate_tensors is not None
            n = input_batch.num_tokens_after_padding
            new_tensors = {
                k: v[:n]
                if dummy_run
                else v[:n].copy_(intermediate_tensors.tensors[k][:n])
                for k, v in self.intermediate_tensors.tensors.items()
            }
            model_inputs["intermediate_tensors"] = IntermediateTensors(new_tensors)
            del intermediate_tensors

        # Update the EPLB meta.
        self.eplb.prepare_forward(self.model_config, input_batch.num_tokens)

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            # NOTE(woosuk): Here, we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(scheduler_output)
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
        else:
            # For piecewise and eager mode, just call model().
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                has_lora=self.lora_config is not None,
                num_active_loras=batch_desc.num_active_loras,
            )

            swapatt_kwargs = {}
            if self.swapatt_runtime is not None:
                batch_ctx = SwapAttentionBatchContext(
                    req_ids=tuple(input_batch.req_ids),
                    query_start_loc_np=input_batch.query_start_loc_np,
                    num_scheduled_tokens=input_batch.num_scheduled_tokens,
                    num_computed_tokens=input_batch.num_computed_tokens_np,
                    prefill_lens=input_batch.prefill_len_np,
                    is_prefilling=input_batch.is_prefilling_np,
                    runtime=self.swapatt_runtime,
                )
                self.swapatt_runtime.begin_step(batch_ctx)
                # Immutable top-level forward mode (parent design Section 10.3).
                swapatt_kwargs = {
                    "swapatt": batch_ctx,
                    "swapatt_mode": "target",
                    "swapatt_rounds": self._swapatt_rounds,
                }
                # Task 8: the impl's target-row overlays publish against
                # each active layer's bound kv cache group. Unbound
                # (dummy/profile) speculators carry no mapping.
                cache_groups = getattr(
                    getattr(self, "speculator", None),
                    "swapatt_layer_to_cache_group",
                    None,
                )
                if cache_groups is not None:
                    swapatt_kwargs["swapatt_cache_groups"] = cache_groups

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=batch_descriptor,
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
                is_padding=input_batch.is_padding,
                additional_kwargs=swapatt_kwargs if swapatt_kwargs else None,
            ):
                self.kv_connector.pre_forward(scheduler_output)
                if batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    # Run the PIECEWISE graph (compiled PW cudagraph or breakable
                    # cudagraph, chosen inside run_pw_graph). cg_mode is only
                    # PIECEWISE after the cudagraph manager exists.
                    assert self.cudagraph_manager is not None
                    model_output = self.cudagraph_manager.run_pw_graph(
                        self.model, model_inputs
                    )
                else:
                    # Eager (NONE): call the raw model directly.
                    model_output = self.model(**model_inputs)

        if self.is_last_pp_rank:
            if self.use_aux_hidden_state_outputs:
                assert isinstance(model_output, tuple)
                hidden_states, aux_hidden_states = model_output
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            output_intermediate_tensors = None
        else:
            assert isinstance(model_output, IntermediateTensors)
            hidden_states = None
            aux_hidden_states = None
            output_intermediate_tensors = model_output

        finished_req_ids = scheduler_output.finished_req_ids
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            finished_req_ids=finished_req_ids,
            num_spec_tokens_scheduled=int(
                getattr(scheduler_output, "num_spec_tokens_to_schedule", 0) or 0
            ),
        )

        if not self.is_last_pp_rank:
            # Non-last PP rank: return IntermediateTensors for sending.
            return output_intermediate_tensors
        return None

    def _record_draft_acceptance_evidence(self, target_plan: TargetCommitPlan) -> None:
        """Record the per-round draft acceptance evidence (spec Section 20)."""
        assert self.swapatt_runtime is not None
        for i, req_id in enumerate(target_plan.req_ids):
            d = int(target_plan.query_lens[i]) - 1  # ragged proposal length
            rejected = int(target_plan.num_rejected[i])  # SamplerOutput (P8)
            self.swapatt_runtime.increment_counter("draft_tokens_proposed", d)
            self.swapatt_runtime.increment_counter("draft_tokens_rejected", rejected)
            self.swapatt_runtime.increment_counter(
                "draft_tokens_accepted", d - rejected
            )

    def _run_swapatt_target_commit(
        self,
        input_batch: InputBatch,
        sampler_output: SamplerOutput | None,
        num_sampled: int | None,
        num_rejected: int | None,
        slot_mapping: torch.Tensor | None,
        hidden_states: torch.Tensor | None = None,
        grammar_output: GrammarOutput | None = None,
        attn_metadata: dict[str, Any] | None = None,
        slot_mappings_by_layer: dict[str, torch.Tensor] | None = None,
        aux_hidden_states: list[torch.Tensor] | None = None,
        num_spec_tokens_scheduled: int = 0,
    ) -> tuple[SamplerOutput, int, int]:
        """Reordered swapatt-only target commit (2026-08-03 spec Section 18).

        Runs the full swapatt-only sequence for the active path: sample ->
        build/validate TargetCommitPlan and per-layer TierCommitPlans ->
        target postprocess -> mark_target_postprocess_done -> per-plan
        apply_tier_writes/publish_l2_replica -> commit_barrier -> release
        the C-owned round identities (complete_round) and seed final-prefill
        requests -> propose. Returns the fresh sampler output triple. Every
        other path keeps the original sample -> postprocess -> propose order.
        """
        assert self.swapatt_runtime is not None
        assert self.speculator is not None
        import time as _time
        from vllm.v1.attention.backends.swap_attn._perf_debug import (
            accumulate as _dbg_phase,
        )

        _dbg_t = _time.perf_counter_ns()

        # The previous step closed with sync_mirror_d2h(), so the L1 ring is
        # quiesced: settle any deferred pinned write-through and mirror the
        # full ring plane for requests entering a new generation. Ring rows
        # written before the round-scoped write-through existed (bootstrap,
        # prefill, any L1-fill path) are covered only here, and the replay
        # reads the mirror for displaced rows.
        self.swapatt_runtime.sync_mirror_d2h()
        _dbg_phase("dbg_sync_mirror", _time.perf_counter_ns() - _dbg_t)
        _dbg_t = _time.perf_counter_ns()
        self.swapatt_runtime.refresh_l1_mirrors()
        _dbg_phase("dbg_refresh_l1", _time.perf_counter_ns() - _dbg_t)
        _dbg_t = _time.perf_counter_ns()
        # 1. sample (step 1).
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
        _dbg_phase("dbg_sample", _time.perf_counter_ns() - _dbg_t)
        _dbg_t = _time.perf_counter_ns()
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "commit_sample_us", (_time.perf_counter_ns() - _dbg_t) // 1_000)
        if _PHASE_ON:
            _phase("commit_sample", _time.perf_counter_ns() - _dbg_t)
            # Definitive accounting: how many tokens this commit emitted, per
            # frozen round, straight from the sampler. This settles the mismatch
            # between engine-reported totals and Mean acceptance length.
            try:
                _ns = num_sampled
                _tot = int(_ns.sum().item()) if hasattr(_ns, "sum") else int(_ns)
                _n = int(_ns.numel()) if hasattr(_ns, "numel") else 1
                _count("emit_total", 0, _tot)
                _count("emit_rounds", 0, _n)
                _count("emit_hist_%d" % min(_tot, 40), 0, 1)
                if hasattr(num_rejected, "sum"):
                    _count("rej_total", 0, int(num_rejected.sum().item()))
            except Exception:
                _count("emit_err", 0, 1)
        # 2. build and validate the commit plans from the journal and
        #    SamplerOutput.num_rejected (B2 P7/P8/P9; steps 1-5). One round
        #    per frozen request; the singular build_tier_commit_plan runs
        #    once per active layer (P9 ordered accepted-query replay, P4).
        round_plans: dict[SpecRound, tuple[TargetCommitPlan, list[TierCommitPlan]]] = {}
        _tplan = _time.perf_counter_ns()
        try:
            for req_id, round_identity in self._swapatt_rounds.items():
                target_plan = self.swapatt_runtime.build_target_commit_plan(
                    round_identity, input_batch, sampler_output, slot_mapping
                )
                import os as _os2
                _par = 0
                if _os2.environ.get("SWAPATT_PLAN_PAR_OK", "0") == "1":
                    try:
                        _par = int(_os2.environ.get("SWAPATT_PLAN_PAR", "0"))
                    except ValueError:
                        _par = 0
                tier_plans = self.swapatt_runtime.build_tier_commit_plans(
                    round_identity, req_id,
                    list(self.swapatt_runtime.active_layer_names),
                    max_workers=_par,
                )
                round_plans[round_identity] = (target_plan, tier_plans)
                self._record_draft_acceptance_evidence(target_plan)
            # Authoritative per-round evidence rows (Task 9): prepare after
            # every target/tier plan is built but before target postprocess;
            # any pre-postprocess failure drops the pending accumulator
            # through abort_round below. Metrics-disabled runs keep the whole
            # trace machinery inert (begin/record are gated the same way).
            if self.swapatt_runtime.metrics_enabled:
                for round_identity, (target_plan, tier_plans) in round_plans.items():
                    req_id = target_plan.req_ids[0]
                    batch_index = input_batch.req_ids.index(req_id)
                    proposal_length = int(target_plan.query_lens[0]) - 1
                    draft_steps, first_trigger_step = (
                        self.speculator.trace_round_metadata(req_id)
                    )
                    discard = self.emitted_budget_discards.pop(req_id, None)
                    discarded_draft_count = 0
                    if discard is not None:
                        if (
                            discard.request_slot != round_identity.request_slot
                            or discard.request_generation
                            != round_identity.request_generation
                            or discard.round_id != round_identity.round_id
                        ):
                            raise RuntimeError("trace budget-discard identity mismatch")
                        discarded_draft_count = discard.discarded_draft_count
                    num_rejected_i = int(target_plan.num_rejected[0])
                    accepted_count = int(target_plan.accepted_target_input_counts[0])
                    emitted_count = int(num_sampled[batch_index].item())
                    emitted_token_ids = sampler_output.sampled_token_ids[
                        batch_index, :emitted_count
                    ].tolist()
                    tier_dispositions = [
                        (
                            plan.layer_name,
                            move.absolute_position,
                            move.destination.name,
                        )
                        for plan in tier_plans
                        for move in plan.moves
                    ]
                    self.swapatt_runtime.prepare_round_trace(
                        round_identity,
                        num_speculative_tokens=self.num_speculative_steps,
                        proposal_length=proposal_length,
                        first_trigger_step=first_trigger_step,
                        num_rejected=num_rejected_i,
                        accepted_count=accepted_count,
                        discarded_draft_count=discarded_draft_count,
                        tier_dispositions=tier_dispositions,
                        emitted_token_ids=emitted_token_ids,
                    )
        except Exception:
            # On any plan-build exception before postprocess, abort every
            # frozen round (canonical generation g stays unchanged) and
            # release the C-owned identities, then re-raise.
            for req_id, round_identity in self._swapatt_rounds.items():
                self.swapatt_runtime.abort_round(
                    round_identity, reason="plan_build_failed"
                )
                self.speculator.complete_round(req_id, round_identity)
            raise
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "commit_plan_us", (_time.perf_counter_ns() - _tplan) // 1_000)
        if _PHASE_ON:
            _phase("commit_plan", _time.perf_counter_ns() - _tplan)
        # 3. vLLM target postprocess and synchronize its eager GPU work
        #    (step 6), then the fail-closed boundary.
        _tpp = _time.perf_counter_ns()
        self.postprocess_sampled(
            input_batch.idx_mapping if input_batch is not None else None,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc if input_batch is not None else None,
        )
        for round_identity in round_plans:
            self.swapatt_runtime.mark_target_postprocess_done(round_identity)
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "commit_postprocess_us", (_time.perf_counter_ns() - _tpp) // 1_000)
        # Resolve the completed target-partial/merge CUDA timing pairs after
        # the eager target-postprocess barrier (Task 9); stale/aborted rounds
        # never reach here and leave their pairs unreleased.
        if self.swapatt_runtime.metrics_enabled:
            partial_pairs = self.swapatt_runtime._target_partial_event_pairs
            if partial_pairs:
                merge_pairs = self.swapatt_runtime._target_merge_event_pairs
                for round_identity, (target_plan, _tier_plans) in round_plans.items():
                    req_id = target_plan.req_ids[0]
                    slot, _generation = self.swapatt_runtime._req_id_to_slot[req_id]
                    for li in range(len(partial_pairs)):
                        p_start, p_end = partial_pairs[li][slot]
                        m_start, m_end = merge_pairs[li][slot]
                        self.swapatt_runtime.increment_counter(
                            "target_gpu_partial_us",
                            int(p_start.elapsed_time(p_end) * 1_000),
                        )
                        self.swapatt_runtime.increment_counter(
                            "target_gpu_partial_calls", 1
                        )
                        self.swapatt_runtime.increment_counter(
                            "target_merge_us",
                            int(m_start.elapsed_time(m_end) * 1_000),
                        )
                        self.swapatt_runtime.increment_counter("target_merge_calls", 1)
        # 4. physical commit (steps 7-9): every per-plan method runs for
        #    every TierCommitPlan; commit_barrier then atomically advances
        #    generations, publishes ACCEPTED_PAGED/RESERVED overlays,
        #    releases journals/plans, and zeroes the round's live counts
        #    (step 10).
        _tapply = _time.perf_counter_ns()
        _tstep4 = _time.perf_counter_ns()
        # Batch-granularity commit: three sweeps over ALL requests instead of
        # a per-request pipeline. The per-request form interleaved apply and
        # publish so each layer's cold rows stayed cache-hot, but it paid one
        # device barrier per request (on top of the per-layer one this replaced)
        # and, more importantly, it made the unit of work "one request": the
        # per-plan cost could not fall with concurrency, which is the flat
        # throughput this work exists to fix. Layers are disjoint (layer, slot)
        # state, so every request's applies may be issued before any publish.
        _tw = _time.perf_counter_ns()
        _tr_acc = 0
        _tw_acc = 0
        _tloop0 = _time.perf_counter_ns()
        # The sweep stays sequential. apply_tier_writes is dominated by CUDA
        # launches (non-blocking D2H, index_select, index_copy_) that are
        # already asynchronous, so running the plans on a thread pool only adds
        # GIL and CUDA-API contention: measured at conc=16/64 it cost 2.8%/1.6%
        # against this loop. The parallelism that pays is across the plans'
        # *host* work (build_tier_commit_plans), not across these launches.
        for _round_identity, (_tp, tier_plans) in round_plans.items():
            for plan in tier_plans:
                _t1 = _time.perf_counter_ns()
                self.swapatt_runtime.apply_tier_writes(
                    plan, defer_arena_barrier=True
                )  # async: no source_rows
                _t2 = _time.perf_counter_ns()
                _tw_acc += _t2 - _t1
                if _PHASE_ON:
                    _phase("apply_writes", _t2 - _t1)
                    _phase("__total__", 0)
        # One barrier for every arena row D2H issued above. The sole host
        # reader of a layer's cold rows is that layer's publish_l2_replica
        # gather (pinned staging, CPU side), so one drain ahead of the first
        # publish covers every request at once.
        self.swapatt_runtime.drain_arena_d2h()
        for _round_identity, (_tp, tier_plans) in round_plans.items():
            for plan in tier_plans:
                _t2 = _time.perf_counter_ns()
                self.swapatt_runtime.publish_l2_replica(plan)
                _t3 = _time.perf_counter_ns()
                _tr_acc += _t3 - _t2
                if _PHASE_ON:
                    _phase("publish_replica", _t3 - _t2)
                    _phase("__total__", 0)
        if self.swapatt_runtime.metrics_enabled:
            _n_plans = sum(len(tp) for _t, tp in round_plans.values())
            self.swapatt_runtime.increment_counter(
                "apply_writes_us", _tw_acc // 1_000)
            self.swapatt_runtime.increment_counter(
                "apply_replica_us", _tr_acc // 1_000)
            self.swapatt_runtime.increment_counter(
                "loop_wall_us",
                (_time.perf_counter_ns() - _tloop0) // 1_000)
            self.swapatt_runtime.increment_counter("loop_plans", _n_plans)
        # The deferred mirror D2Hs are NOT awaited here: the mirror is
        # per (layer, slot), so one request's copies cannot collide with
        # another's, and the mirror is first read by the next round's replay.
        for round_identity, (_tp, _tier_plans) in round_plans.items():
            _tbar = _time.perf_counter_ns()
            self.swapatt_runtime.commit_barrier(round_identity)
            if self.swapatt_runtime.metrics_enabled:
                self.swapatt_runtime.increment_counter(
                    "commit_barrier_us",
                    (_time.perf_counter_ns() - _tbar) // 1_000)
            _ttrace = _time.perf_counter_ns()
            if self.swapatt_runtime.metrics_enabled:
                # Publish the prepared evidence row immediately after the
                # barrier; a failure here is engine-fatal (Task 9).
                self.swapatt_runtime.publish_round_trace(round_identity)
                self.swapatt_runtime.increment_counter(
                    "apply_trace_us",
                    (_time.perf_counter_ns() - _ttrace) // 1_000)
        if _PHASE_ON:
            _phase("step4_loop", _time.perf_counter_ns() - _tstep4)
        # One device barrier per round for every request's deferred mirror
        # D2Hs. All of this round's ring->mirror copies are stream-ordered
        # after their ring writes, and the mirrors are read only by the next
        # round's replay, so a single barrier after the whole batch preserves
        # both orderings. Per request it was N full synchronizes per round.
        _tm = _time.perf_counter_ns()
        self.swapatt_runtime.sync_mirror_d2h()
        # Same boundary, same reason: the pooled partial-attention status
        # planes latch their non-finite flag for the whole step, so one
        # readback here replaces one device synchronization per launch.
        self.swapatt_runtime.drain_partial_status()
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "mirror_sync_us",
                (_time.perf_counter_ns() - _tm) // 1_000)
        if _PHASE_ON:
            _phase("mirror_sync", _time.perf_counter_ns() - _tm)
            _phase("step5", _time.perf_counter_ns() - _tm)
        # 5. Release the C-owned round identity and derive the next uncomputed
        #    input position from the accepted target-input prefix. Then seed
        #    final-prefill requests, which had no target transaction this step.
        _trel = _time.perf_counter_ns()
        for round_identity, (target_plan, _tier_plans) in round_plans.items():
            req_id = target_plan.req_ids[0]
            next_input_position = int(target_plan.absolute_positions[0]) + int(
                target_plan.accepted_target_input_counts[0]
            )
            self.speculator.complete_round(req_id, round_identity, next_input_position)
        if _PHASE_ON:
            _phase("step5_loop", _time.perf_counter_ns() - _trel)
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "apply_release_us",
                (_time.perf_counter_ns() - _trel) // 1_000)
        _tboot = _time.perf_counter_ns()
        _boot_reqs = 0
        _boot_layers = 0
        if input_batch is not None:
            for i, req_id in enumerate(input_batch.req_ids):
                if bool(input_batch.is_prefilling_np[i]) and int(
                    input_batch.num_computed_tokens_np[i]
                ) + int(input_batch.num_scheduled_tokens[i]) == int(
                    input_batch.prefill_len_np[i]
                ):
                    _boot_reqs += 1
                    self.speculator.seed_next_input_position(
                        req_id, int(input_batch.prefill_len_np[i])
                    )
                    # Spec 11.3: final-prefill bootstrap before the first
                    # proposal fills every active layer's cold arena from
                    # the paged prompt history.
                    num_history = int(input_batch.prefill_len_np[i])
                    assert attn_metadata is not None
                    block_table = attn_metadata[
                        self.swapatt_runtime.active_layer_names[0]
                    ].block_table[i]
                    block_size = None
                    for layer_name in self.swapatt_runtime.active_layer_names:
                        kv_cache = self.swapatt_runtime.paged_kv_cache(layer_name)
                        if block_size is None:
                            block_size = kv_cache.shape[2]
                        plan = self.swapatt_runtime.build_bootstrap_plan(
                            req_id,
                            layer_name,
                            kv_cache,
                            block_table,
                            num_history,
                            block_size,
                        )
                        plan.validate()
                        self.swapatt_runtime.apply_bootstrap_plan(
                            plan, kv_cache, block_table, block_size
                        )
                        _boot_layers += 1
                        if _PHASE_ON:
                            _phase("boot_layer_each", 1)
        if _PHASE_ON:
            _phase("bootstrap", _time.perf_counter_ns() - _tboot)
            if _boot_reqs:
                _phase("boot_req_each", _boot_reqs)
        # 6. Propose only after the new generation is visible and all old
        #    C-owned round identities are gone (step 11).
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "commit_apply_us", (_time.perf_counter_ns() - _tapply) // 1_000)
        if _PHASE_ON:
            _phase("commit_apply", _time.perf_counter_ns() - _tapply)
            # Decisive structure measure: how many requests one commit round
            # actually serves. Flat total throughput across concurrency is
            # explained by rounds serving fewer than the batch, which serializes
            # requests instead of batching them.
            _count("plans_per_round", 0, len(round_plans))
            _count("rounds")
        assert self.sampler is not None
        _tprop = _time.perf_counter_ns()
        draft_tokens = self.speculator.propose(
            input_batch,
            attn_metadata if attn_metadata is not None else {},
            (
                slot_mappings_by_layer
                if slot_mappings_by_layer is not None
                else {
                    layer_name: slot_mapping
                    for layer_name in self.swapatt_runtime.active_layer_names
                }
            ),
            hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            self.req_states.last_sampled_tokens,
            self.req_states.next_prefill_tokens,
            self.sampler.sampling_states.temperature.gpu,
            self.sampler.sampling_states.seeds.gpu,
            mm_inputs=None,
            num_spec_tokens_scheduled=num_spec_tokens_scheduled,
        )
        if self.swapatt_runtime.metrics_enabled:
            self.swapatt_runtime.increment_counter(
                "commit_propose_us", (_time.perf_counter_ns() - _tprop) // 1_000)
        if _PHASE_ON:
            _phase("R_propose", _time.perf_counter_ns() - _tprop)
        if input_batch is not None:
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
            self.req_states.draft_token_lengths[input_batch.idx_mapping_np] = (
                self.speculator.draft_token_lengths[: input_batch.num_reqs]
            )
        return sampler_output, num_sampled, num_rejected

    def _consume_discarded_proposals(self, discarded: dict[str, int]) -> None:
        """Consume SchedulerOutput.discarded_spec_proposals (B2 Section 10.3).

        Every discard emits a BudgetDiscardEvidence, returns all d DRAFT
        proposal-input overlays of every active layer to RESERVED, keeps the
        same frozen round/generation, marks it a direct target
        (set_proposal_length(req_id, 0)) and counts ``budget_discards``.
        """
        for req_id, d in discarded.items():
            if self.speculator is None or not isinstance(
                self.speculator, SwapAttentionSelfSpeculator
            ):
                continue
            assert self.swapatt_runtime is not None
            try:
                round_identity = self.speculator.frozen_round(req_id)
            except KeyError:
                # PRIORITY preemption leaves a same-step discard entry for a
                # request whose round was already removed by finish_requests;
                # nothing C-owned remains to return (Task 2 Minor 2).
                continue
            evidence = BudgetDiscardEvidence(
                req_id=req_id,
                request_slot=round_identity.request_slot,
                request_generation=round_identity.request_generation,
                round_id=round_identity.round_id,
                discarded_draft_count=d,
            )
            self.emitted_budget_discards[req_id] = evidence
            # Atomic budget discard: return all d provisional input rows
            # p..p+d-1 for every active layer to RESERVED. The same frozen
            # round then runs a one-row direct target at p via
            # RESERVED -> TARGET.
            for (
                layer_name,
                cache_group,
                pos,
                slot,
            ) in self.speculator.discarded_proposal_overlays(req_id, d):
                self.swapatt_runtime.set_overlay(
                    SlotOverlay(
                        request_slot=round_identity.request_slot,
                        request_generation=round_identity.request_generation,
                        round_id=round_identity.round_id,
                        cache_group=cache_group,
                        layer_name=layer_name,
                        absolute_position=pos,
                        physical_slot=slot,
                        state=OverlayState.RESERVED,
                    )
                )
            # The round continues as a one-row direct target (d = 0).
            self.swapatt_runtime.set_proposal_length(req_id, 0)
            self.swapatt_runtime.increment_counter("budget_discards", 1)

    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        num_spec_tokens_scheduled = (
            self.execute_model_state.num_spec_tokens_scheduled
        )

        self.execute_model_state = None

        if not self.is_last_pp_rank:
            # Non-last PP rank: hidden_states is None because this rank produced
            # IntermediateTensors instead of final hidden states. Receive the
            # sampled tokens broadcast from the last rank and update local state.
            assert self.pp_handler is not None
            all_decode_next = self.pp_handler.receive(input_batch)
            # Optimistically update num_computed_tokens for entire batch here.
            # Will be adjusted for rejections if necessary in update_requests.
            self.postprocess_num_computed_tokens(input_batch)
            if not all_decode_next:
                # Might contain non-final prefill chunks, which will be scheduled
                # in the immediate next step (rather than in pp_size steps).
                self.model_state.postprocess_state(input_batch.idx_mapping, 0)

            # Post-step KV connector related operations.
            kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
            return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

        # Last rank: sample tokens
        swapatt_active = (
            self.swapatt_runtime is not None
            and self.speculative_config is not None
            and self.speculative_config.use_swapatt_self()
        )
        if swapatt_active:
            # SwapAttention: the prompt-logprob kernel reads
            # num_computed_tokens.gpu live, and the commit branch's
            # postprocess advances it in place, so compute the prompt
            # logprobs against the pre-step count before the branch
            # (reviewer finding C8-I1).
            assert slot_mappings_by_layer is not None
            assert self.prompt_logprobs_worker is not None
            prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
                self.model.compute_logits,
                hidden_states,
                input_batch,
                self.req_states.all_token_ids.gpu,
                self.req_states.num_computed_tokens.gpu,
                self.req_states.prompt_len.np,
            )
            # Reordered swapatt-only branch (2026-08-03 spec Section 18):
            # sampling is the branch's step 1, followed by plan building,
            # target postprocess, the physical commit, C-owned round
            # release and finally propose. The common sample/postprocess/
            # propose sequence below is skipped for this path; the branch
            # returns the fresh sampler output for the common output
            # construction.
            _tcommit = _time.perf_counter_ns()
            sampler_output, num_sampled, num_rejected = self._run_swapatt_target_commit(
                input_batch,
                None,
                None,
                None,
                slot_mappings_by_layer[self.swapatt_runtime.active_layer_names[0]],
                hidden_states,
                grammar_output,
                attn_metadata,
                slot_mappings_by_layer,
                aux_hidden_states,
                num_spec_tokens_scheduled=num_spec_tokens_scheduled,
            )
            if _PHASE_ON:
                _phase("R_commit", _time.perf_counter_ns() - _tcommit)
                _phase("__total__", 1)
        else:
            sampler_output, num_sampled, num_rejected = self.sample(
                hidden_states, input_batch, grammar_output
            )

        if self.pp_handler is not None:
            # Broadcast to non-last PP ranks (handles spec decode multi-token).
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
            )

        if not swapatt_active:
            assert self.prompt_logprobs_worker is not None
            prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
                self.model.compute_logits,
                hidden_states,
                input_batch,
                self.req_states.all_token_ids.gpu,
                self.req_states.num_computed_tokens.gpu,
                self.req_states.prompt_len.np,
            )

        # Prepare the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            # NOTE(woosuk): req_id_to_index is unused in this model runner.
            # Only for compatibility with the existing model runner and scheduler.
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            sampled_token_ids=None,  # type: ignore
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
        )
        # Start async output copy here so that it can overlap with speculator proposal.
        async_output = AsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=sampler_output,
            num_sampled_tokens=num_sampled,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
        )

        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
        if self.speculator is not None and self.speculator.supports_mm_inputs:
            # Get cached multimodal embeddings for draft forward.
            # NOTE: This is done here because postprocess updates
            # num_computed_prefill_tokens.
            # The EAGLE/MTP drafter reads one position ahead of the target.
            mm_inputs = self.model_state.gather_mm_embeddings(
                input_batch, draft_lookahead=1
            )

        if not swapatt_active:
            # Postprocess results and update request states.
            # NOTE: This is intentionally done after creating the AsyncOutput,
            # ensuring that `copy_event` is recorded before calling postprocess.
            # This sequencing may slightly reduce latency as async D2H copy does not
            # need to wait for the postprocess to finish.
            self.postprocess_sampled(
                input_batch.idx_mapping,
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch.query_start_loc,
            )

            if self.speculator is not None:
                assert self.sampler is not None
                # Let the target override the hidden state fed to the drafter
                # (e.g. DeepSeek V4 MTP needs the pre-hc_head residual). The
                # target returns a persistent buffer sized at max_num_batched_tokens;
                # slice to the active token count that propose() expects.
                spec_hidden_states = hidden_states
                if hasattr(self.model, "get_mtp_target_hidden_states"):
                    pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()
                    spec_hidden_states = pre_hc_hidden_states[: hidden_states.shape[0]]  # type: ignore[union-attr]
                if isinstance(self.speculator, SwapAttentionSelfSpeculator):
                    assert self.speculator.draft_token_lengths[
                        : input_batch.num_reqs
                    ].max() <= (self.num_speculative_steps)
                draft_tokens = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    self.req_states.last_sampled_tokens,
                    self.req_states.next_prefill_tokens,
                    self.sampler.sampling_states.temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    mm_inputs=mm_inputs,
                )
                self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
                # Ragged length sidecar: only the first d entries per request
                # publish. Only speculators that expose per-request lengths
                # (swapatt_self, Task 7) update it; other speculators keep the
                # full K initialized in RequestState.add_request.
                if hasattr(self.speculator, "draft_token_lengths"):
                    self.req_states.draft_token_lengths[input_batch.idx_mapping_np] = (
                        self.speculator.draft_token_lengths[: input_batch.num_reqs]
                    )

        if self.num_speculative_steps > 0:
            # Spec-decode and diffusion LLMs both use draft tokens but the latter does
            # not have a speculator (i.e. self.speculator is None)
            self.draft_tokens_handler.set_draft_tokens(
                input_batch,
                self.req_states.draft_tokens[input_batch.idx_mapping],
                self.req_states.draft_token_lengths[input_batch.idx_mapping_np],
            )

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
        model_runner_output.kv_connector_output = kv_connector_output

        if self.swapatt_runtime is not None:
            if swapatt_active:
                # The async target forward never runs the sync per-token
                # decode mark for multi-row steps; commit the READY ->
                # COMPRESSED barrier for every READY decode request (direct
                # spans are already marked by the impl and skipped).
                self.swapatt_runtime.mark_decode_requests_compressed()
            compressed = self.swapatt_runtime.finish_step()
            if compressed:
                model_runner_output.compressed_req_ids = compressed
            model_runner_output.swap_attention_worker_stats = (
                self.swapatt_runtime.snapshot_and_drain_counter_deltas()
            )

        return async_output

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.draft_tokens_handler.get_draft_tokens()

    @torch.inference_mode()
    @step_eplb_after()
    def pool(self) -> AsyncPoolingOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        self.execute_model_state = None

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)

        if not self.is_last_pp_rank:
            self.postprocess_num_computed_tokens(input_batch)
            return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

        assert self.pooling_runner is not None
        pooler_output, is_valid = self.pooling_runner.pool(
            hidden_states, input_batch, self.req_states
        )

        # Build the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            kv_connector_output=kv_connector_output,
        )
        async_output = AsyncPoolingOutput(
            model_runner_output=model_runner_output,
            pooler_output=pooler_output,
            is_valid=is_valid,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
        )

        self.postprocess_num_computed_tokens(input_batch)
        return async_output

    def _swap_attention_kv_layout_groups(
        self,
    ) -> list[dict[str, object]]:
        if not hasattr(self, "kv_cache_config"):
            return []
        from vllm.v1.kv_cache_interface import get_kv_cache_spec_kind

        groups: list[dict[str, object]] = []
        for group in self.kv_cache_config.kv_cache_groups:
            groups.append(
                {
                    "kind": get_kv_cache_spec_kind(group.kv_cache_spec).value,
                    "spec_class": group.kv_cache_spec.__class__.__name__,
                    "block_size": group.kv_cache_spec.block_size,
                    "page_size_bytes": group.kv_cache_spec.page_size_bytes,
                    "layer_count": len(group.layer_names),
                }
            )
        return groups

    def get_swap_attention_capacity_snapshot(
        self,
    ) -> dict[str, object]:
        runtime = (
            self.swapatt_runtime.snapshot()
            if self.swapatt_runtime is not None
            else None
        )
        return {
            "model_memory_bytes": int(self.model_memory_usage),
            "paged_kv_tensor_bytes": int(
                sum(tensor.size for tensor in self.kv_cache_config.kv_cache_tensors)
            ),
            "paged_kv_blocks": int(self.kv_cache_config.num_blocks),
            "compact_gpu_bytes": int(
                runtime["gpu_compact_pool_bytes"] if runtime is not None else 0
            ),
            "compact_cpu_pinned_bytes": int(
                runtime["cpu_pinned_pool_bytes"] if runtime is not None else 0
            ),
            "torch_allocated_bytes": int(
                torch.cuda.memory_allocated(self.device)
                if self.device.type == "cuda"
                else 0
            ),
            "torch_reserved_bytes": int(
                torch.cuda.memory_reserved(self.device)
                if self.device.type == "cuda"
                else 0
            ),
            "torch_max_allocated_bytes": int(
                torch.cuda.max_memory_allocated(self.device)
                if self.device.type == "cuda"
                else 0
            ),
            "torch_max_reserved_bytes": int(
                torch.cuda.max_memory_reserved(self.device)
                if self.device.type == "cuda"
                else 0
            ),
            "kv_cache_groups": self._swap_attention_kv_layout_groups(),
            "swap_attention": runtime,
        }

    def drain_swap_round_trace(self) -> list[dict]:
        """Worker RPC: drain the bounded in-memory swapatt round trace.

        Consumed by Subproject E's harness; returns the rows recorded since
        the previous drain.
        """
        if self.swapatt_runtime is None:
            return []
        return self.swapatt_runtime.drain_round_trace()

    def reset_swap_attention_capacity_peaks(self) -> None:
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    def postprocess_num_computed_tokens(self, input_batch: InputBatch) -> None:
        # Update the number of computed tokens.
        post_update_num_computed_tokens(
            input_batch.idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            input_batch.query_start_loc,
        )

    def shutdown(self) -> None:
        """Release GPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        if (runtime := getattr(self, "swapatt_runtime", None)) is not None:
            runtime.close()
        torch.accelerator.synchronize()
        if hasattr(self, "kv_caches"):
            self.kv_caches.clear()
        if hasattr(self, "attn_groups"):
            self.attn_groups.clear()
        if hasattr(self, "kv_cache_config"):
            del self.kv_cache_config
        free_before_shutdown(self.vllm_config)
        if hasattr(self, "model_state"):
            del self.model_state
        if getattr(self, "speculator", None) is not None:
            self.speculator = None
        if hasattr(self, "model"):
            del self.model

        gc.collect()
        torch.accelerator.empty_cache()
        logger.debug("Cleaned up model weights, KV caches, and workspace")

    ########### EPLB methods start ###########
    @property
    def eplb_state(self):
        return self.eplb.state

    @eplb_state.setter
    def eplb_state(self, state) -> None:
        self.eplb.state = state

    @property
    def eep_eplb_suppressed(self) -> bool:
        return self.eplb.suppressed

    @eep_eplb_suppressed.setter
    def eep_eplb_suppressed(self, suppressed: bool) -> None:
        self.eplb.suppressed = suppressed

    def setup_eplb_from_mapping(
        self,
        expanded_physical_to_logical: torch.Tensor,
        old_num_physical_experts: int,
    ) -> None:
        self.eplb.setup_from_mapping(
            self.model,
            self.model_config,
            expanded_physical_to_logical,
            old_num_physical_experts,
        )

    ########### EPLB methods end ###########


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any] | None
    slot_mappings_by_layer: dict[str, torch.Tensor] | None
    hidden_states: torch.Tensor | None
    aux_hidden_states: list[torch.Tensor] | None
    finished_req_ids: set[str]
    # K the scheduler chose for this step. execute_model sees the
    # SchedulerOutput and sample_tokens does not, and the swapatt_self
    # speculator needs it at propose time; carrying it here is the thread
    # between the two halves of the step.
    num_spec_tokens_scheduled: int = 0
