# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-weight same-model greedy speculator (swapatt_self).

Implements the 2026-08-03 async draft-interruption design, Subproject C.
This file is expanded across Tasks 4 and 7 of the C plan.
"""

from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator


class SwapAttentionSelfSpeculator(BaseSpeculator):
    """Draft with the shared target model over canonical L1+L2.

    Binds (does not own) the target model and its execution state. K is
    ``SpeculativeConfig.num_speculative_tokens``; no source constant assumes
    a fixed draft count.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.device = device
        assert vllm_config.speculative_config is not None
        self.speculative_config = vllm_config.speculative_config
        assert self.speculative_config.use_swapatt_self()
        self.num_speculative_steps = self.speculative_config.num_speculative_tokens
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self._model: torch.nn.Module | None = None
        self._bound_execution = False
        k = self.num_speculative_steps
        # Non-KV proposer buffers (2026-08-03 spec Section 10.2).
        self.draft_tokens = torch.zeros(
            self.max_num_reqs, k, dtype=torch.int64, device=device
        )
        self.draft_token_lengths = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._active_mask = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._compact_idx = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._proposal_lengths = np.zeros(self.max_num_reqs, dtype=np.int32)
        # request generation and round identity per request slot (B2 P6).
        self._round_ids = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._request_generations = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._first_trigger_step = np.zeros(self.max_num_reqs, dtype=np.int32)
        # No parameter or KV storage is ever owned by the speculator.
        self._owned_parameters: list[torch.Tensor] = []
        self._kv_allocator_calls = 0

    def bind_target_model(self, model: torch.nn.Module) -> None:
        """Phase 2: share the loaded target model without owning a second copy.

        After this call the speculator's ``model`` property exposes the exact
        object held by the model runner. No parameter storage is allocated.
        """
        assert self._model is None, "bind_target_model must be called once"
        self._model = model
        self._owned_parameters = []

    def bind_execution_state(
        self,
        model_state: object,
        block_tables: object,
        kv_cache_config: object,
        swapatt_runtime: object,
    ) -> None:
        """Phase 3: bind the shared execution state (model state, block tables,
        KV cache config, and the B2 SwapAttentionRuntime). No KV is allocated."""
        assert self._model is not None, "bind_target_model must be called first"
        assert not self._bound_execution, "bind_execution_state must be called once"
        self.model_state = model_state
        self.block_tables = block_tables
        self.kv_cache_config = kv_cache_config
        self.swapatt_runtime = swapatt_runtime
        self._bound_execution = True

    def _assert_no_kv_allocation(self) -> None:
        assert self._kv_allocator_calls == 0, (
            "swapatt_self must never allocate custom draft/target KV blocks"
        )

    @property
    def model(self) -> torch.nn.Module:
        assert self._model is not None, "bind_target_model must be called first"
        return self._model

    @property
    def draft_logits(self) -> None:
        # Greedy-only: no draft logits for rejection sampling.
        return None

    @property
    def supports_mm_inputs(self) -> bool:
        return False

    def init_cudagraph_manager(self, cudagraph_mode: Any) -> None:
        raise RuntimeError(
            "swapatt_self requires eager execution; CUDA graphs are unsupported"
        )

    def capture(self, attn_states: Any) -> None:
        raise RuntimeError("swapatt_self does not support CUDA graph capture")

    def propose(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError("propose is implemented in Task 7")
