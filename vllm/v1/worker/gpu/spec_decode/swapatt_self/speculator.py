# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-weight same-model greedy speculator (swapatt_self).

Implements the 2026-08-03 async draft-interruption design, Subproject C.
This file is expanded across Tasks 4 and 7 of the C plan.
"""

from typing import Any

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
