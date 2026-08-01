# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention Qwen3-0.6B model contract.

Validates the exact repository-local checkpoint that SwapAttention's
first-version gates are pinned to: local path, config fingerprint, resolved
model fields, and all projection tensor shapes. Metadata-only access keeps
validation free of full-weight loads.
"""

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from safetensors import safe_open

EXPECTED_CONFIG_SHA256 = (
    "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"
)
EXPECTED_MODEL_PATH = (
    Path(__file__).resolve().parents[6] / "Model" / "Qwen3-0.6B"
).resolve()
EXPECTED_PROJECTION_SHAPES = {
    "q_proj": (2048, 1024),
    "k_proj": (1024, 1024),
    "v_proj": (1024, 1024),
    "o_proj": (1024, 2048),
}
EXPECTED_RESOLVED_CONFIG = {
    "architectures": ("Qwen3ForCausalLM",),
    "num_hidden_layers": 28,
    "hidden_size": 1024,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rope_theta": 1_000_000.0,
    "rope_scaling": None,
    "attention_bias": False,
    "sliding_window": None,
}

_NUM_LAYERS = 28
_PROJECTION_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


def expected_projection_keys() -> list[str]:
    """Return all 112 ``model.layers.<i>.self_attn.<proj>.weight`` keys."""
    return [
        f"model.layers.{layer_idx}.self_attn.{proj}.weight"
        for layer_idx in range(_NUM_LAYERS)
        for proj in _PROJECTION_NAMES
    ]


def _validate_raw_config(raw_config: dict) -> dict:
    """Compare every pinned field, normalizing the JSON architecture list."""
    resolved: dict[str, object] = {}
    for key, expected in EXPECTED_RESOLVED_CONFIG.items():
        actual = raw_config.get(key)
        if key == "architectures" and isinstance(actual, list):
            actual = tuple(actual)
        if actual != expected:
            raise ValueError(
                f"Qwen3-0.6B config field {key!r} mismatch: "
                f"expected={expected!r} got={actual!r}"
            )
        resolved[key] = actual
    return resolved


def _read_projection_shapes(
    weights_path: Path,
) -> dict[str, tuple[int, ...]]:
    """Read projection shapes via safetensors metadata only."""
    with safe_open(str(weights_path), framework="pt", device="cpu") as weights:
        shapes = {
            key: tuple(weights.get_slice(key).get_shape())
            for key in expected_projection_keys()
        }
    return shapes


def _validate_projection_shapes(
    shapes: dict[str, tuple[int, ...]],
) -> None:
    """Require every pinned projection key with its exact shape."""
    for key in expected_projection_keys():
        proj = key.split(".self_attn.")[1].split(".")[0]
        expected = EXPECTED_PROJECTION_SHAPES[proj]
        actual = shapes.get(key)
        if actual != expected:
            raise ValueError(
                f"Qwen3-0.6B projection shape mismatch for {key}: "
                f"expected={expected} got={actual}"
            )


@dataclass(frozen=True)
class Qwen3ModelContract:
    model_path: str
    config_sha256: str
    resolved_config: tuple[tuple[str, object], ...]
    projection_shapes: tuple[tuple[str, tuple[int, ...]], ...]


@cache
def validate_qwen3_06b_contract(
    model_path: str | Path,
) -> Qwen3ModelContract:
    """Validate the pinned local Qwen3-0.6B checkpoint.

    Always fails on a missing or wrong path or fingerprint; it never reads
    test-only environment variables.
    """
    path = Path(model_path).expanduser().resolve()
    if path != EXPECTED_MODEL_PATH:
        raise ValueError(
            "SwapAttention requires repository-local Model/Qwen3-0.6B: "
            f"expected={EXPECTED_MODEL_PATH} actual={path}"
        )
    config_path = path / "config.json"
    weights_path = path / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise ValueError(
            "SwapAttention requires local Qwen3-0.6B config.json and "
            "model.safetensors"
        )
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if config_sha != EXPECTED_CONFIG_SHA256:
        raise ValueError(
            "SwapAttention Qwen3-0.6B config fingerprint mismatch: "
            f"expected={EXPECTED_CONFIG_SHA256} actual={config_sha}"
        )
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    resolved_config = _validate_raw_config(raw_config)
    shapes = _read_projection_shapes(weights_path)
    _validate_projection_shapes(shapes)
    return Qwen3ModelContract(
        model_path=str(path),
        config_sha256=config_sha,
        resolved_config=tuple(sorted(resolved_config.items())),
        projection_shapes=tuple(sorted(shapes.items())),
    )
