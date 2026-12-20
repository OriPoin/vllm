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
    l2_budget: int = 0

    def __post_init__(self):
        if self.head_size_v is None:
            object.__setattr__(self, "head_size_v", self.head_size)

    def max_memory_usage_bytes(self, vllm_config: "VllmConfig") -> int:
        """Per-request paged footprint of one compressed layer.

        Only the hot ring (``l1_budget``), the GPU cold replica
        (``l2_budget``) and the rows of one in-flight step
        (``max_num_batched_tokens``) are ever paged for a compressed layer;
        the L3 arena is host-resident. Reserving the dense ``max_model_len``
        (the base implementation) makes the admission gate ignore the
        compression entirely, so the same GPU memory admits no more requests
        than the uncompressed baseline.
        """
        max_model_len = vllm_config.model_config.max_model_len
        limit = min(
            max_model_len,
            self.l1_budget
            + self.l2_budget
            + vllm_config.scheduler_config.max_num_batched_tokens,
        )
        return cdiv(limit, self.block_size) * self.page_size_bytes

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(s, cls) for s in specs), (
            "All swap layers in the same KV cache group must be SwapAttentionSpec."
        )
        assert all(s.l1_budget == specs[0].l1_budget for s in specs), (
            "All swap layers must have same l1_budget"
        )
        assert all(s.l2_budget == specs[0].l2_budget for s in specs), (
            "All swap layers must have same l2_budget"
        )
        return deepcopy(specs[0])
