# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention configuration."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig
    from vllm.config.vllm import VllmConfig

CachePolicy = Literal[
    "passthrough",
    "l1_only",
    "l1_l2",
    "l1_l2_sink",
    "full",
]
VALID_POLICIES = frozenset({"passthrough", "l1_only", "l1_l2", "l1_l2_sink", "full"})

L3Backend = Literal["gpu_sync", "cpu_sync", "gpu_async", "cpu_async"]
VALID_L3_BACKENDS = frozenset({"gpu_sync", "cpu_sync", "gpu_async", "cpu_async"})

_QWEN_LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def parse_qwen_layer_index(layer_name: str) -> int | None:
    match = _QWEN_LAYER_PATTERN.search(layer_name)
    return int(match.group(1)) if match is not None else None


def select_active_layer_names(
    layer_names: Iterable[str],
    config: "SwapAttentionConfig",
    num_hidden_layers: int,
) -> list[str]:
    indexed: dict[int, str] = {}
    for layer_name in layer_names:
        layer_idx = parse_qwen_layer_index(layer_name)
        if layer_idx is None or not config.is_active_layer(
            layer_idx, num_hidden_layers
        ):
            continue
        previous = indexed.get(layer_idx)
        if previous is not None:
            raise ValueError(
                "SwapAttention: duplicate Qwen layer index "
                f"{layer_idx}: {previous!r}, {layer_name!r}"
            )
        indexed[layer_idx] = layer_name
    return [indexed[idx] for idx in sorted(indexed)]


@dataclass(frozen=True)
class SwapAttentionConfig:
    policy: CachePolicy = "full"
    l1_budget: int = 128
    l2_budget: int = 256
    l3_budget: int = 512
    num_sink_tokens: int = 4
    start_layer: int = 3
    end_layer: int = -1
    l3_backend: L3Backend = "gpu_sync"
    l3_cpu_threads: int = 0

    @property
    def uses_cpu_l3(self) -> bool:
        return self.uses_l3 and self.l3_backend in {"cpu_sync", "cpu_async"}

    @property
    def uses_l2(self) -> bool:
        return self.policy in {"l1_l2", "l1_l2_sink", "full"}

    @property
    def uses_sink(self) -> bool:
        return self.policy in {"l1_l2_sink", "full"}

    @property
    def uses_l3(self) -> bool:
        return self.policy == "full"

    def is_active_layer(self, layer_idx: int, num_hidden_layers: int) -> bool:
        resolved_end = num_hidden_layers if self.end_layer == -1 else self.end_layer
        return self.start_layer < layer_idx < resolved_end

    def validate(self, speculative_config: object | None = None) -> None:
        """Validate this SwapAttention configuration.

        ``speculative_config`` may be a :class:`SpeculativeConfig`; async
        eligibility and the swapatt_self pairing are validated against it.
        """
        if self.policy not in VALID_POLICIES:
            raise ValueError(
                f"unsupported cache policy: {self.policy}. "
                f"Valid policies: {sorted(VALID_POLICIES)}"
            )
        if self.l1_budget <= 0:
            raise ValueError(f"l1_budget must be > 0, got {self.l1_budget}")
        if self.uses_l2 and self.l2_budget <= 0:
            raise ValueError(f"l2_budget must be > 0, got {self.l2_budget}")
        if self.uses_l3 and self.l3_budget <= 0:
            raise ValueError(f"l3_budget must be > 0, got {self.l3_budget}")
        if self.num_sink_tokens < 0:
            raise ValueError(
                f"num_sink_tokens must be >= 0, got {self.num_sink_tokens}"
            )
        if self.uses_sink and self.num_sink_tokens > self.l2_budget:
            raise ValueError(
                f"num_sink_tokens ({self.num_sink_tokens}) cannot exceed "
                f"l2_budget ({self.l2_budget})"
            )
        if self.start_layer < -1:
            raise ValueError(f"start_layer must be >= -1, got {self.start_layer}")
        if self.l3_backend not in VALID_L3_BACKENDS:
            raise ValueError(
                f"unsupported L3 backend: {self.l3_backend}. "
                f"Valid backends: {sorted(VALID_L3_BACKENDS)}"
            )
        if self.l3_backend in {"cpu_sync", "cpu_async"} and not self.uses_l3:
            raise ValueError(f"L3 backend {self.l3_backend!r} requires policy=full")
        if self.l3_backend in {"gpu_async", "cpu_async"} and not self.uses_l3:
            raise ValueError(f"L3 backend {self.l3_backend!r} requires policy=full")
        if self.l3_backend == "cpu_async":
            if not self.uses_l3:
                raise ValueError(f"L3 backend {self.l3_backend!r} requires policy=full")
            if not self._async_eligibility(speculative_config):
                raise ValueError(
                    "L3 backend 'cpu_async' requires method=swapatt_self, "
                    "num_speculative_tokens >= 1, and draft_sample_method=greedy"
                )
        if self.l3_cpu_threads < 0:
            raise ValueError(f"l3_cpu_threads must be >= 0, got {self.l3_cpu_threads}")
        if speculative_config is not None:
            use_swapatt_self = (
                getattr(speculative_config, "method", None) == "swapatt_self"
            )
            if self.l3_backend in {
                "gpu_async",
                "cpu_async",
            } and not self._async_eligibility(speculative_config):
                raise ValueError(
                    "L3 backend "
                    + repr(self.l3_backend)
                    + " requires speculative method swapatt_self"
                )
            if use_swapatt_self:
                if self.l3_backend not in {"gpu_async", "cpu_async"}:
                    raise ValueError("swapatt_self requires swap_l3_backend=gpu_async")
                if not self.uses_l3:
                    raise ValueError("swapatt_self requires swap_policy=full")

    def _async_eligibility(
        self, speculative_config: "SpeculativeConfig | None"
    ) -> bool:
        if speculative_config is None:
            return False
        return (
            speculative_config.use_swapatt_self()
            and speculative_config.num_speculative_tokens >= 1
            and speculative_config.draft_sample_method == "greedy"
        )

    @classmethod
    def from_vllm_config(cls, vllm_config: "VllmConfig") -> "SwapAttentionConfig":
        attn = vllm_config.attention_config
        config = cls(
            policy=attn.swap_policy,
            l1_budget=attn.swap_l1_budget,
            l2_budget=attn.swap_l2_budget,
            l3_budget=attn.swap_l3_budget,
            num_sink_tokens=attn.swap_num_sink_tokens,
            start_layer=attn.swap_start_layer,
            end_layer=attn.swap_end_layer,
            l3_backend=attn.swap_l3_backend,
            l3_cpu_threads=attn.swap_l3_cpu_threads,
        )
        config.validate(vllm_config.speculative_config)
        return config
