# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from unittest import mock

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    ObservabilityConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.stats import SchedulerStats, SwapAttentionSchedulerStats

pytestmark = pytest.mark.cpu_test


def _make_vllm_config(swap_attention_metrics: bool = False) -> VllmConfig:
    return VllmConfig(
        model_config=ModelConfig(
            model="facebook/opt-125m",
            runner="generate",
            tokenizer="facebook/opt-125m",
            trust_remote_code=True,
            dtype="float16",
            seed=42,
            max_model_len=2048,
        ),
        cache_config=CacheConfig(block_size=16, cache_dtype="bfloat16"),
        device_config=DeviceConfig(device="cpu"),
        observability_config=ObservabilityConfig(
            swap_attention_metrics=swap_attention_metrics,
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=2048,
            is_encoder_decoder=False,
        ),
        load_config=LoadConfig(),
        parallel_config=ParallelConfig(),
    )


def _make_swap_attn_stats():
    return SwapAttentionSchedulerStats(
        compressed_acknowledgements=3,
        reclaim_events=2,
        reclaimed_physical_blocks=16,
        block_table_rewrites=2,
        active_compressed_requests=1,
        current_free_blocks=50,
        minimum_free_blocks=42,
        live_null_blocks_by_group={
            "swap_attention": 10,
            "inactive_full_attention": 5,
        },
        live_non_null_blocks_by_group={
            "swap_attention": 20,
            "inactive_full_attention": 30,
        },
        l3_ingest_d2h_bytes=2048,
        l1_eviction_d2h_bytes=1024,
        l2_replica_h2d_bytes=4096,
        target_query_d2h_bytes=512,
        partial_result_h2d_bytes=768,
        complete_l3_h2d_bytes=8192,
        complete_l3_d2h_bytes=4096,
        complete_l3_transfer_bytes=12288,
        cpu_partial_tasks=11,
        cpu_partial_failures=1,
        target_split_attn_layer_calls=7,
    )


class TestSwapAttentionSchedulerStats:
    def test_scheduler_stats_swap_attention_none_by_default(self):
        stats = SchedulerStats()
        assert stats.swap_attention is None

    def test_scheduler_stats_with_swap_attention(self):
        sa_stats = _make_swap_attn_stats()
        stats = SchedulerStats(swap_attention=sa_stats)
        assert stats.swap_attention is not None
        assert stats.swap_attention.compressed_acknowledgements == 3
        assert stats.swap_attention.reclaim_events == 2
        assert stats.swap_attention.reclaimed_physical_blocks == 16
        assert stats.swap_attention.block_table_rewrites == 2
        assert stats.swap_attention.active_compressed_requests == 1
        assert stats.swap_attention.current_free_blocks == 50
        assert stats.swap_attention.minimum_free_blocks == 42
        assert stats.swap_attention.live_null_blocks_by_group["swap_attention"] == 10
        assert stats.swap_attention.live_non_null_blocks_by_group["swap_attention"] == 20
        assert stats.swap_attention.cpu_partial_tasks == 11
        assert stats.swap_attention.target_split_attn_layer_calls == 7
        assert stats.swap_attention.complete_l3_transfer_bytes == 12288


class TestSwapAttentionPrometheus:
    def test_metrics_registered_when_enabled(self):
        vllm_config = _make_vllm_config(swap_attention_metrics=True)
        with mock.patch(
            "vllm.v1.metrics.prometheus.unregister_vllm_metrics"
        ):
            logger = PrometheusStatLogger(vllm_config, engine_indexes=[0])
        assert logger._swap_attn_metrics_enabled is True
        assert len(logger.counter_swap_attn_compressed_acks) > 0
        assert len(logger.counter_swap_attn_reclaim_events) > 0
        assert len(logger.counter_swap_attn_reclaimed_blocks) > 0
        assert len(logger.counter_swap_attn_block_table_rewrites) > 0
        assert len(logger.gauge_swap_attn_active_compressed) > 0
        assert len(logger.gauge_swap_attn_current_free_blocks) > 0
        assert len(logger.gauge_swap_attn_minimum_free_blocks) > 0
        assert (
            "swap_attention" in logger.gauge_swap_attn_live_null_blocks
        )
        assert (
            "inactive_full_attention" in logger.gauge_swap_attn_live_null_blocks
        )
        assert (
            "swap_attention" in logger.gauge_swap_attn_live_non_null_blocks
        )
        assert (
            "inactive_full_attention" in logger.gauge_swap_attn_live_non_null_blocks
        )
        # CPU partial / transfer pipeline metrics
        assert len(logger.counter_swap_attn_cpu_partial_tasks) > 0
        assert len(logger.counter_swap_attn_target_query_d2h_bytes) > 0
        assert len(logger.counter_swap_attn_complete_l3_transfer_bytes) > 0

    def test_metrics_not_registered_when_disabled(self):
        vllm_config = _make_vllm_config(swap_attention_metrics=False)
        with mock.patch(
            "vllm.v1.metrics.prometheus.unregister_vllm_metrics"
        ):
            logger = PrometheusStatLogger(vllm_config, engine_indexes=[0])
        assert logger._swap_attn_metrics_enabled is False
        assert len(logger.counter_swap_attn_compressed_acks) == 0
        assert len(logger.counter_swap_attn_reclaim_events) == 0
        assert len(logger.counter_swap_attn_reclaimed_blocks) == 0
        assert len(logger.counter_swap_attn_block_table_rewrites) == 0
        assert len(logger.gauge_swap_attn_active_compressed) == 0
        assert len(logger.gauge_swap_attn_current_free_blocks) == 0
        assert len(logger.gauge_swap_attn_minimum_free_blocks) == 0
        assert len(logger.gauge_swap_attn_live_null_blocks) == 0
        assert len(logger.gauge_swap_attn_live_non_null_blocks) == 0
        # CPU partial / transfer pipeline metrics absent
        assert len(logger.counter_swap_attn_cpu_partial_tasks) == 0
        assert len(logger.counter_swap_attn_target_query_d2h_bytes) == 0
        assert len(logger.counter_swap_attn_complete_l3_transfer_bytes) == 0

    def test_record_swap_attention_updates_metrics(self):
        vllm_config = _make_vllm_config(swap_attention_metrics=True)
        with mock.patch(
            "vllm.v1.metrics.prometheus.unregister_vllm_metrics"
        ):
            logger = PrometheusStatLogger(vllm_config, engine_indexes=[0])

        sa_stats = _make_swap_attn_stats()
        scheduler_stats = SchedulerStats()
        scheduler_stats.swap_attention = sa_stats

        with mock.patch.object(logger, "gauge_scheduler_running") as mock_gauge:
            logger.record(scheduler_stats, None, engine_idx=0)

            assert logger.counter_swap_attn_compressed_acks[0]._value.get() == 3
            assert logger.counter_swap_attn_reclaim_events[0]._value.get() == 2
            assert logger.counter_swap_attn_reclaimed_blocks[0]._value.get() == 16
            assert logger.counter_swap_attn_block_table_rewrites[0]._value.get() == 2
            assert logger.gauge_swap_attn_active_compressed[0]._value.get() == 1
            assert logger.gauge_swap_attn_current_free_blocks[0]._value.get() == 50
            assert logger.gauge_swap_attn_minimum_free_blocks[0]._value.get() == 42

    def test_record_cpu_partial_metrics(self):
        vllm_config = _make_vllm_config(swap_attention_metrics=True)
        with mock.patch(
            "vllm.v1.metrics.prometheus.unregister_vllm_metrics"
        ):
            logger = PrometheusStatLogger(vllm_config, engine_indexes=[0])

        sa_stats = _make_swap_attn_stats()
        scheduler_stats = SchedulerStats()
        scheduler_stats.swap_attention = sa_stats

        with mock.patch.object(logger, "gauge_scheduler_running"):
            logger.record(scheduler_stats, None, engine_idx=0)
        assert logger.counter_swap_attn_cpu_partial_tasks[0]._value.get() == 11
        assert logger.counter_swap_attn_cpu_partial_failures[0]._value.get() == 1
        assert logger.counter_swap_attn_target_query_d2h_bytes[0]._value.get() == 512
        assert logger.counter_swap_attn_complete_l3_transfer_bytes[0]._value.get() == 12288
        assert logger.counter_swap_attn_target_split_attn_layer_calls[0]._value.get() == 7

    def test_record_does_nothing_when_swap_attention_none(self):
        vllm_config = _make_vllm_config(swap_attention_metrics=True)
        with mock.patch(
            "vllm.v1.metrics.prometheus.unregister_vllm_metrics"
        ):
            logger = PrometheusStatLogger(vllm_config, engine_indexes=[0])

        scheduler_stats = SchedulerStats()
        with mock.patch.object(logger, "gauge_scheduler_running"):
            logger.record(scheduler_stats, None, engine_idx=0)

    def test_scheduler_stats_swap_attention_is_none_when_disabled(self):
        stats = SchedulerStats()
        assert stats.swap_attention is None

    def test_cpu_partial_metrics_not_registered_when_disabled(self):
        vllm_config = _make_vllm_config(swap_attention_metrics=False)
        with mock.patch(
            "vllm.v1.metrics.prometheus.unregister_vllm_metrics"
        ):
            logger = PrometheusStatLogger(vllm_config, engine_indexes=[0])
        assert len(logger.counter_swap_attn_cpu_partial_tasks) == 0
        assert len(logger.counter_swap_attn_target_query_d2h_bytes) == 0
        assert len(logger.counter_swap_attn_complete_l3_transfer_bytes) == 0
