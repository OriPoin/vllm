# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any, Literal

from pydantic import field_validator

from vllm.config.utils import config
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.swap_attn.config import VALID_L3_BACKENDS, VALID_POLICIES

IndexerKVDType = Literal["bf16", "fp8", "mxfp4", "nvfp4"]


@config
class AttentionConfig:
    """Configuration for attention mechanisms in vLLM."""

    backend: AttentionBackendEnum | None = None
    """Attention backend to use. Use "auto" or None for automatic selection."""

    flash_attn_version: Literal[2, 3, 4] | None = None
    """Force vllm to use a specific flash-attention version (2, 3, or 4).
    Only valid when using the flash-attention backend."""

    use_prefill_decode_attention: bool = False
    """Use separate prefill and decode kernels for attention instead of
    the unified triton kernel."""

    flash_attn_max_num_splits_for_cuda_graph: int = 32
    """Flash Attention max number splits for cuda graph decode."""

    tq_max_kv_splits_for_cuda_graph: int = 32
    """TurboQuant max NUM_KV_SPLITS for cuda graph decode.
    Fixes the split count so grid dimensions are constant across captures,
    and buffers can be pre-allocated to avoid inflating the memory estimate."""

    use_trtllm_attention: bool | None = None
    """If set to True/False, use or don't use the TRTLLM attention backend
    in flashinfer. If None, auto-detect the attention backend in flashinfer."""

    disable_flashinfer_q_quantization: bool = False
    """If set, when using fp8 kv, do not quantize Q to fp8."""

    mla_prefill_backend: MLAPrefillBackendEnum | None = None
    """MLA prefill backend to use. If None, will be selected automatically.
    Valid options: FLASH_ATTN (FA3/FA4), FLASHINFER, TRTLLM_RAGGED."""

    use_prefill_query_quantization: bool = False
    """If set, quantize query for attention in prefill."""

    use_fp4_indexer_cache: bool = False
    """If set, use fp4 indexer cache for dsv32 family model (not support yet)"""

    indexer_kv_dtype: IndexerKVDType = "bf16"
    """Data type for the sparse-attention indexer K cache. Quantized formats
    (fp8, mxfp4, nvfp4) require indexer kernel support in the backend."""

    use_non_causal: bool = False
    """Whether to use non-causal (bidirectional) attention."""

    flex_attn_block_m: int | None = None
    """Triton kernel BLOCK_M tile size for flex attention.
    Must be a power of 2 >= 16. If None and VLLM_BATCH_INVARIANT=1,
    defaults to 16."""

    flex_attn_block_n: int | None = None
    """Triton kernel BLOCK_N tile size for flex attention.
    Must be a power of 2 >= 16. If None and VLLM_BATCH_INVARIANT=1,
    defaults to 16."""

    flex_attn_q_block_size: int | None = None
    """Logical Q block size for the flex attention block mask.
    Must be a power of 2 and divisible by flex_attn_block_m.
    If None, uses the default (16 on PyTorch >= 2.9, 128 otherwise)."""

    flex_attn_kv_block_size: int | None = None
    """Logical KV block size for the flex attention block mask.
    Must be a power of 2 and divisible by flex_attn_block_n.
    If None, uses the default (kv_cache_block_size on PyTorch >= 2.9,
    128 otherwise)."""

    # str rather than Literal[...] because pydantic-dataclass Literal
    # handling is fragile with enum-like values.
    swap_policy: str = "full"
    """SwapAttention cache policy. One of: passthrough, l1_only, l1_l2,
    l1_l2_sink, full. Only active when backend=SWAP_ATT."""

    swap_l1_budget: int = 128
    """SwapAttention L1 budget (recent tokens kept per layer)."""

    swap_l2_budget: int = 256
    """SwapAttention L2 budget (compressed tokens kept per layer)."""

    swap_l3_budget: int = 512
    """SwapAttention L3 budget (cold buffer capacity per layer)."""

    swap_num_sink_tokens: int = 4
    """SwapAttention number of sink tokens (always-preserved initial tokens)."""

    swap_start_layer: int = 3
    """SwapAttention first layer index where compression starts (exclusive)."""

    swap_end_layer: int = -1
    """SwapAttention last layer index where compression ends (exclusive).
    -1 means num_hidden_layers."""

    swap_l3_backend: str = "gpu_sync"
    """SwapAttention L3 backend. One of: gpu_sync, cpu_sync, cpu_async."""

    swap_l3_cpu_threads: int = 1
    """SwapAttention L3 CPU worker thread count."""

    swap_l3_pending_capacity: int = 0
    """SwapAttention L3 pending capacity (0 = auto: 2 * max_lag_steps + 2)."""

    swap_l3_max_lag_steps: int = 4
    """SwapAttention L3 max lag steps for pending capacity calculation."""

    def compute_hash(self) -> str:
        """
        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        from vllm.config.utils import get_hash_factors, hash_factors

        ignored_factors: set[str] = set()
        factors = get_hash_factors(self, ignored_factors)
        return hash_factors(factors)

    @field_validator("backend", mode="before")
    @classmethod
    def validate_backend_before(cls, value: Any) -> Any:
        """Enable parsing of the `backend` enum type from string.

        The special value "auto" is treated as None, which triggers
        automatic backend selection.
        """
        if isinstance(value, str):
            if value.lower() == "auto":
                return None
            return AttentionBackendEnum[value.upper()]
        return value

    @field_validator("mla_prefill_backend", mode="before")
    @classmethod
    def validate_mla_prefill_backend_before(cls, value: Any) -> Any:
        """Enable parsing of the `mla_prefill_backend` enum type from string."""
        if isinstance(value, str):
            return MLAPrefillBackendEnum[value.upper()]
        return value

    @field_validator("swap_policy", mode="before")
    @classmethod
    def validate_swap_policy_before(cls, value: Any) -> Any:
        """Catch invalid swap_policy values early at config parse time."""
        if isinstance(value, str) and value not in VALID_POLICIES:
            raise ValueError(
                f"unsupported cache policy: {value}. "
                f"Valid policies: {sorted(VALID_POLICIES)}"
            )
        return value

    @field_validator("swap_l3_backend", mode="before")
    @classmethod
    def validate_swap_l3_backend_before(cls, value: Any) -> Any:
        """Catch invalid swap_l3_backend values early at config parse time."""
        if isinstance(value, str) and value not in VALID_L3_BACKENDS:
            raise ValueError(
                f"unsupported L3 backend: {value}. "
                f"Valid backends: {sorted(VALID_L3_BACKENDS)}"
            )
        return value
