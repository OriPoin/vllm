# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention KV cache spec."""

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import AttentionSpec

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig


@dataclass(frozen=True, kw_only=True)
class SwapAttentionSpec(AttentionSpec):
    head_size_v: int = None
    l1_budget: int

    def __post_init__(self):
        if self.head_size_v is None:
            object.__setattr__(self, "head_size_v", self.head_size)

    def max_memory_usage_bytes(self, vllm_config: "VllmConfig") -> int:
        max_model_len = vllm_config.model_config.max_model_len
        return cdiv(max_model_len, self.block_size) * self.page_size_bytes

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(s, cls) for s in specs), (
            "All swap layers in the same KV cache group must be SwapAttentionSpec."
        )
        assert all(s.l1_budget == specs[0].l1_budget for s in specs), (
            "All swap layers must have same l1_budget"
        )
        return deepcopy(specs[0])
