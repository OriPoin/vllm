# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention single-type KV cache manager."""

from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.swap_attn.spec import SwapAttentionSpec
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager


class SwapAttentionManager(FullAttentionManager):
    def __init__(self, kv_cache_spec, **kwargs):
        super().__init__(kv_cache_spec, **kwargs)
        self._compressed: set[str] = set()
        self._block_table_dirty: set[str] = set()
        self._l1_budget = kv_cache_spec.l1_budget

    def mark_compressed(self, request_id: str) -> None:
        self._compressed.add(request_id)

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        return 0

    def remove_skipped_blocks(
        self,
        request_id: str,
        total_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        del num_prompt_tokens
        if request_id not in self._compressed:
            return
        retained_blocks = cdiv(self._l1_budget, self.block_size)
        total_blocks = total_computed_tokens // self.block_size
        skip_blocks = max(0, total_blocks - retained_blocks)
        if skip_blocks > 0:
            req_blocks = self.req_to_blocks.get(request_id, ())
            self._remove_blocks_in_range(
                request_id, 0, min(skip_blocks, len(req_blocks))
            )
            self._block_table_dirty.add(request_id)

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ):
        blocks = super().allocate_new_blocks(
            request_id, num_tokens, num_tokens_main_model
        )
        for b in blocks:
            if b.block_id not in self.new_block_ids:
                self.new_block_ids.append(b.block_id)
        return blocks

    def take_block_table_rewrite(self, request_id: str) -> bool:
        if request_id in self._block_table_dirty:
            self._block_table_dirty.discard(request_id)
            return True
        return False

    def free(self, request_id: str) -> None:
        self._compressed.discard(request_id)
        self._block_table_dirty.discard(request_id)
        super().free(request_id)

    def pop_blocks_for_free(self, request_id: str):
        self._compressed.discard(request_id)
        self._block_table_dirty.discard(request_id)
        return super().pop_blocks_for_free(request_id)

    @classmethod
    def find_longest_cache_hit(cls, *args, **kwargs):
        return tuple(
            [] for _ in range(len(kwargs.get("kv_cache_group_ids", [1])))
        )

    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        return 0
