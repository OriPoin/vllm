# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import pytest

from vllm.config import CacheConfig, DeviceConfig, ModelConfig, VllmConfig
from vllm.v1.attention.backends.swap_attn.manager import SwapAttentionManager
from vllm.v1.attention.backends.swap_attn.spec import SwapAttentionSpec
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import KVCacheSpecKind
from vllm.v1.kv_cache_spec_registry import (
    _REGISTRY_KVCACHESPEC_LIST,
    KVCacheSpecRegistry,
)
from vllm.v1.kv_cache_interface import get_kv_cache_spec_kind

pytestmark = pytest.mark.cpu_test


def make_vllm_config(max_model_len=2048) -> VllmConfig:
    return VllmConfig(
        model_config=ModelConfig(
            model="facebook/opt-125m",
            runner="generate",
            tokenizer="facebook/opt-125m",
            trust_remote_code=True,
            dtype="float16",
            seed=42,
            max_model_len=max_model_len,
        ),
        cache_config=CacheConfig(block_size=16, cache_dtype="bfloat16"),
        device_config=DeviceConfig(device="cpu"),
    )


def make_spec(block_size=16, num_kv_heads=8, head_size=128, l1_budget=128):
    return SwapAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.bfloat16,
        l1_budget=l1_budget,
    )


def make_manager(spec=None, block_pool=None):
    if spec is None:
        spec = make_spec()
    if block_pool is None:
        block_pool = BlockPool(
            num_gpu_blocks=2000,
            enable_caching=False,
            hash_block_size=spec.block_size,
        )
    return SwapAttentionManager(
        spec,
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=spec.block_size,
    )


class TestSwapAttentionSpec:
    def test_merge_ensures_all_specs_identical(self):
        spec = make_spec(block_size=16, l1_budget=128)
        merged = SwapAttentionSpec.merge([spec, spec])
        assert merged.l1_budget == spec.l1_budget

    def test_merge_rejects_different_l1_budget(self):
        s1 = make_spec(l1_budget=128)
        s2 = make_spec(l1_budget=256)
        with pytest.raises(AssertionError, match="same l1_budget"):
            SwapAttentionSpec.merge([s1, s2])

    def test_max_memory_usage_bytes_matches_full_max_model_len(self):
        spec = make_spec(block_size=16)
        vllm_config = make_vllm_config(max_model_len=2048)
        usage = spec.max_memory_usage_bytes(vllm_config)
        expected_blocks = 2048 // 16
        expected = expected_blocks * spec.page_size_bytes
        assert usage == expected

    def test_head_size_v_defaults_to_head_size(self):
        spec = make_spec(head_size=128)
        assert spec.head_size_v == 128

    def test_head_size_v_explicit(self):
        spec = SwapAttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=128,
            head_size_v=64,
            dtype=torch.bfloat16,
            l1_budget=128,
        )
        assert spec.head_size_v == 64


class TestSwapAttentionSpecKind:
    def test_swap_attention_kind_recognized(self):
        spec = make_spec()
        kind = get_kv_cache_spec_kind(spec)
        assert kind == KVCacheSpecKind.SWAP_ATTENTION


class TestSwapAttentionManager:
    def test_initial_state_not_compressed(self):
        manager = make_manager()
        assert len(manager._compressed) == 0
        assert len(manager._block_table_dirty) == 0

    def test_mark_compressed_enables_removal(self):
        manager = make_manager()
        manager.mark_compressed("req1")
        assert "req1" in manager._compressed

    def test_remove_skipped_blocks_noop_when_not_compressed(self):
        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=16
        )
        block_ids = list(range(1000, 1010))
        block_table = [KVCacheBlock(bid) for bid in block_ids]

        manager = make_manager(block_pool=block_pool)
        manager.req_to_blocks["req1"] = block_table

        manager.remove_skipped_blocks("req1", 160)
        assert [b.block_id for b in block_table] == block_ids

    def test_remove_skipped_blocks_retains_l1_tail(self):
        block_size = 16
        l1_budget = 48  # 3 blocks of tail
        spec = make_spec(block_size=block_size, l1_budget=l1_budget)

        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=block_size
        )
        block_ids = list(range(1000, 1010))  # 10 blocks
        block_table = [KVCacheBlock(bid) for bid in block_ids]

        manager = make_manager(spec=spec, block_pool=block_pool)
        manager.req_to_blocks["req1"] = block_table
        manager.mark_compressed("req1")

        # total_computed_tokens = 10 blocks * 16 = 160
        manager.remove_skipped_blocks("req1", 160)
        # Retained blocks = ceil(48 / 16) = 3
        # skip_blocks = 10 - 3 = 7 => remove first 7, keep last 3
        retained = 3
        assert len(block_table) == len(block_ids)
        for i, bid in enumerate(block_ids):
            if i < len(block_ids) - retained:
                assert block_table[i] is block_pool.null_block
            else:
                assert block_table[i].block_id == bid

    def test_block_pool_free_count_increases_after_reclaim(self):
        block_size = 16
        l1_budget = 32  # 2 blocks retained
        spec = make_spec(block_size=block_size, l1_budget=l1_budget)

        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=True, hash_block_size=block_size
        )

        manager = make_manager(spec=spec, block_pool=block_pool)
        blocks = block_pool.get_new_blocks(10)
        manager.req_to_blocks["req1"] = list(blocks)
        manager.mark_compressed("req1")

        free_before_reclaim = block_pool.get_num_free_blocks()
        manager.remove_skipped_blocks("req1", 160)
        free_after_reclaim = block_pool.get_num_free_blocks()
        # 10 blocks allocated, retain 2 (32//16), freed 8
        assert free_after_reclaim == free_before_reclaim + 8

    def test_take_block_table_rewrite_returns_true_after_removal(self):
        block_size = 16
        spec = make_spec(block_size=block_size, l1_budget=32)

        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=block_size
        )
        block_ids = list(range(1000, 1010))
        block_table = [KVCacheBlock(bid) for bid in block_ids]

        manager = make_manager(spec=spec, block_pool=block_pool)
        manager.req_to_blocks["req1"] = block_table
        manager.mark_compressed("req1")
        manager.remove_skipped_blocks("req1", 160)

        assert manager.take_block_table_rewrite("req1") is True

    def test_take_block_table_rewrite_returns_false_before_removal(self):
        manager = make_manager()
        manager._compressed.add("req1")
        assert manager.take_block_table_rewrite("req1") is False

    def test_take_block_table_rewrite_clears_flag_after_return(self):
        block_size = 16
        spec = make_spec(block_size=block_size, l1_budget=32)

        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=block_size
        )
        block_ids = list(range(1000, 1010))
        block_table = [KVCacheBlock(bid) for bid in block_ids]

        manager = make_manager(spec=spec, block_pool=block_pool)
        manager.req_to_blocks["req1"] = block_table
        manager.mark_compressed("req1")
        manager.remove_skipped_blocks("req1", 160)

        assert manager.take_block_table_rewrite("req1") is True
        assert manager.take_block_table_rewrite("req1") is False

    def test_find_longest_cache_hit_returns_empty(self):
        manager = make_manager()
        result = manager.find_longest_cache_hit(
            block_hashes=[],
            max_length=100,
            kv_cache_group_ids=[0],
            block_pool=None,
            kv_cache_spec=None,
            drop_eagle_block=False,
            alignment_tokens=16,
        )
        assert result == ([],)

    def test_get_num_common_prefix_blocks_returns_zero(self):
        manager = make_manager()
        assert manager.get_num_common_prefix_blocks("req1") == 0

    def test_allocate_new_blocks_records_new_block_ids(self):
        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=16
        )
        manager = make_manager(block_pool=block_pool)
        blocks = manager.allocate_new_blocks("req1", 64, 64)
        assert len(blocks) > 0
        for b in blocks:
            assert b.block_id in manager.new_block_ids

    def test_free_clears_compressed_and_dirty(self):
        manager = make_manager()
        manager._compressed.add("req1")
        manager._block_table_dirty.add("req1")
        manager.req_to_blocks["req1"] = []
        manager.free("req1")
        assert "req1" not in manager._compressed
        assert "req1" not in manager._block_table_dirty

    def test_pop_blocks_for_free_clears_state(self):
        manager = make_manager()
        manager._compressed.add("req1")
        manager._block_table_dirty.add("req1")
        manager.req_to_blocks["req1"] = []
        manager.pop_blocks_for_free("req1")
        assert "req1" not in manager._compressed
        assert "req1" not in manager._block_table_dirty

    def test_reclaim_noop_until_compressed_again(self):
        block_size = 16
        l1_budget = 32
        spec = make_spec(block_size=block_size, l1_budget=l1_budget)

        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=block_size
        )
        block_ids = list(range(1000, 1010))
        block_table = [KVCacheBlock(bid) for bid in block_ids]

        manager = make_manager(spec=spec, block_pool=block_pool)
        manager.req_to_blocks["req1"] = block_table
        manager.mark_compressed("req1")
        manager.remove_skipped_blocks("req1", 160)

        free_before = block_pool.get_num_free_blocks()
        manager.remove_skipped_blocks("req1", 160)
        assert block_pool.get_num_free_blocks() == free_before

    def test_new_blocks_not_freed_before_compressed(self):
        block_size = 16
        l1_budget = 32
        spec = make_spec(block_size=block_size, l1_budget=l1_budget)

        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=block_size
        )
        manager = make_manager(spec=spec, block_pool=block_pool)
        blocks = manager.allocate_new_blocks("req1", 160, 160)
        assert len(blocks) == 10

        free_before = block_pool.get_num_free_blocks()
        manager.remove_skipped_blocks("req1", 160)
        assert block_pool.get_num_free_blocks() == free_before

    def test_resume_requires_recompression(self):
        block_size = 16
        l1_budget = 32
        spec = make_spec(block_size=block_size, l1_budget=l1_budget)

        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=block_size
        )
        block_ids = list(range(1000, 1010))
        block_table = [KVCacheBlock(bid) for bid in block_ids]

        manager = make_manager(spec=spec, block_pool=block_pool)
        manager.req_to_blocks["req1"] = block_table
        manager.mark_compressed("req1")
        manager.remove_skipped_blocks("req1", 160)
        assert manager.take_block_table_rewrite("req1") is True

        manager.free("req1")
        manager.req_to_blocks["req1"] = [
            KVCacheBlock(bid + 100) for bid in block_ids
        ]

        assert "req1" not in manager._compressed
        free_before_resume = block_pool.get_num_free_blocks()
        manager.remove_skipped_blocks("req1", 160)
        assert block_pool.get_num_free_blocks() == free_before_resume

    def test_preemption_clears_compressed(self):
        manager = make_manager()
        manager._compressed.add("req1")
        manager._block_table_dirty.add("req1")
        manager.req_to_blocks["req1"] = []

        manager.pop_blocks_for_free("req1")
        assert "req1" not in manager._compressed
        assert "req1" not in manager._block_table_dirty

    def test_finish_does_not_double_free(self):
        block_size = 16
        l1_budget = 32
        spec = make_spec(block_size=block_size, l1_budget=l1_budget)

        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=block_size
        )
        manager = make_manager(spec=spec, block_pool=block_pool)
        blocks = manager.allocate_new_blocks("req1", 160, 160)
        manager.mark_compressed("req1")
        manager.remove_skipped_blocks("req1", 160)

        free_before_finish = block_pool.get_num_free_blocks()
        manager.free("req1")
        free_after_finish = block_pool.get_num_free_blocks()
        assert free_after_finish >= free_before_finish
        assert "req1" not in manager.req_to_blocks

    def test_retained_block_count_formula(self):
        block_size = 16
        l1_budget = 64
        spec = make_spec(block_size=block_size, l1_budget=l1_budget)

        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=block_size
        )
        manager = make_manager(spec=spec, block_pool=block_pool)
        blocks = manager.allocate_new_blocks("req1", 320, 320)
        assert len(manager.req_to_blocks["req1"]) == 20

        manager.mark_compressed("req1")
        manager.remove_skipped_blocks("req1", 320)

        retained = 0
        for b in manager.req_to_blocks["req1"]:
            if b is not block_pool.null_block:
                retained += 1
        expected_retained = 64 // 16  # 4 blocks
        assert retained == expected_retained

    def test_swap_attention_manager_stats_non_null(self):
        spec = make_spec(block_size=16, l1_budget=64)
        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=16
        )
        manager = SwapAttentionManager(
            spec,
            block_pool=block_pool,
            enable_caching=False,
            kv_cache_group_id=0,
            scheduler_block_size=spec.block_size,
            swap_attention_metrics_enabled=True,
        )
        manager.allocate_new_blocks("req1", 160, 160)
        null_count, non_null_count = manager._count_live_blocks()
        assert non_null_count > 0
        assert null_count == 0


class TestSwapAttentionManagerDeltas:
    def _make_request(self, block_size=16):
        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=block_size
        )
        spec = make_spec(block_size=block_size, l1_budget=64)
        manager = SwapAttentionManager(
            spec,
            block_pool=block_pool,
            enable_caching=False,
            kv_cache_group_id=0,
            scheduler_block_size=spec.block_size,
            swap_attention_metrics_enabled=True,
        )
        manager.allocate_new_blocks("req1", 160, 160)
        return manager

    def test_ack_then_next_allocation_reclaims_once(self):
        manager = self._make_request()
        manager.mark_compressed("req1")
        before = manager.snapshot_and_drain_deltas()
        assert before.compressed_acknowledgements == 1

        manager.remove_skipped_blocks("req1", total_computed_tokens=160)
        after = manager.snapshot_and_drain_deltas()
        assert after.reclaim_events == 1
        assert after.reclaimed_physical_blocks > 0

        manager.remove_skipped_blocks("req1", total_computed_tokens=160)
        repeated = manager.snapshot_and_drain_deltas()
        assert repeated.reclaim_events == 0
        assert repeated.reclaimed_physical_blocks == 0

    def test_deltas_zero_when_disabled(self):
        spec = make_spec(block_size=16, l1_budget=64)
        block_pool = BlockPool(
            num_gpu_blocks=2000, enable_caching=False, hash_block_size=16
        )
        manager = SwapAttentionManager(
            spec,
            block_pool=block_pool,
            enable_caching=False,
            kv_cache_group_id=0,
            scheduler_block_size=spec.block_size,
            swap_attention_metrics_enabled=False,
        )
        manager.allocate_new_blocks("req1", 160, 160)
        manager.mark_compressed("req1")
        manager.remove_skipped_blocks("req1", total_computed_tokens=160)
        stats = manager.snapshot_and_drain_deltas()
        assert stats.compressed_acknowledgements == 0
        assert stats.reclaim_events == 0
        assert stats.reclaimed_physical_blocks == 0
        assert stats.block_table_rewrites == 0

    def test_block_table_rewrite_counts_when_enabled(self):
        manager = self._make_request()
        manager.mark_compressed("req1")
        manager.remove_skipped_blocks("req1", total_computed_tokens=160)
        manager.take_block_table_rewrite("req1")
        manager.take_block_table_rewrite("req1")
        stats = manager.snapshot_and_drain_deltas()
        assert stats.block_table_rewrites == 1

    def test_active_compressed_requests_gauge(self):
        manager = self._make_request()
        manager.mark_compressed("req1")
        manager.allocate_new_blocks("req2", 160, 160)
        manager.mark_compressed("req2")
        stats = manager.snapshot_and_drain_deltas()
        assert stats.active_compressed_requests == 2
        manager.free("req1")
        stats = manager.snapshot_and_drain_deltas()
        assert stats.active_compressed_requests == 1

    def test_live_blocks_gauge(self):
        manager = self._make_request()
        stats = manager.snapshot_and_drain_deltas()
        assert stats.live_non_null_blocks > 0
        assert stats.live_null_blocks == 0


class TestSwapAttentionRegistry:
    def test_get_manager_class_returns_swap_attention_manager(self):
        from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs

        vllm_config = make_vllm_config()
        register_all_kvcache_specs(vllm_config)

        spec = make_spec()
        manager_cls = KVCacheSpecRegistry.get_manager_class(spec)
        assert manager_cls is SwapAttentionManager

    def test_swap_attention_spec_is_own_uniform_base(self):
        from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs

        vllm_config = make_vllm_config()
        register_all_kvcache_specs(vllm_config)

        spec = make_spec()
        base = KVCacheSpecRegistry.get_uniform_type_base_spec(spec)
        assert base is SwapAttentionSpec

    def test_swap_attention_not_uniform_with_full_attention(self):
        from vllm.v1.core.single_type_kv_cache_manager import (
            register_all_kvcache_specs,
        )
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            UniformTypeKVCacheSpecs,
        )

        vllm_config = make_vllm_config()
        register_all_kvcache_specs(vllm_config)

        swap_spec = make_spec()
        full_spec = FullAttentionSpec(
            block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
        )
        assert not UniformTypeKVCacheSpecs.is_uniform_type(
            {"layer_0": swap_spec, "layer_1": full_spec}
        )


class TestAllocateSlotsIntegration:
    def test_allocate_slots_reclaims_after_compressed_ack(self):
        from tests.v1.core.utils import create_requests
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

        spec = make_spec(block_size=16, l1_budget=32)
        kv_config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["swap.layer"], spec)],
        )
        cache_manager = KVCacheManager(
            kv_cache_config=kv_config,
            max_model_len=512,
            max_num_batched_tokens=512,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=False,
            log_stats=True,
            swap_attention_metrics_enabled=True,
        )
        request = create_requests(
            1,
            num_tokens=161,
            max_tokens=16,
            block_size=16,
            req_ids=["req"],
        )[0]
        first = cache_manager.allocate_slots(request, num_new_tokens=160)
        assert first is not None
        request.num_computed_tokens = 160
        cache_manager.mark_compressed(request.request_id)
        free_before = cache_manager.block_pool.get_num_free_blocks()

        second = cache_manager.allocate_slots(request, num_new_tokens=1)

        assert second is not None
        assert cache_manager.block_pool.get_num_free_blocks() == free_before + 7
        assert cache_manager.take_block_table_rewrite(request.request_id) is True

    def test_allocate_slots_metrics_disabled_still_reclaims(self):
        from tests.v1.core.utils import create_requests
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

        spec = make_spec(block_size=16, l1_budget=32)
        kv_config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["swap.layer"], spec)],
        )
        cache_manager = KVCacheManager(
            kv_cache_config=kv_config,
            max_model_len=512,
            max_num_batched_tokens=512,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=False,
            log_stats=True,
            swap_attention_metrics_enabled=False,
        )
        request = create_requests(
            1,
            num_tokens=161,
            max_tokens=16,
            block_size=16,
            req_ids=["req"],
        )[0]
        first = cache_manager.allocate_slots(request, num_new_tokens=160)
        assert first is not None
        request.num_computed_tokens = 160
        cache_manager.mark_compressed(request.request_id)
        free_before = cache_manager.block_pool.get_num_free_blocks()

        second = cache_manager.allocate_slots(request, num_new_tokens=1)

        assert second is not None
        assert cache_manager.block_pool.get_num_free_blocks() == free_before + 7
        assert cache_manager.take_block_table_rewrite(request.request_id) is True
        result = cache_manager.get_swap_attention_stats()
        assert result is not None
        total, _ = result
        assert total.reclaim_events == 0
        assert total.reclaimed_physical_blocks == 0
