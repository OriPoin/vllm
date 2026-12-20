# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention Qwen3-0.6B model contract.

Validates the exact repository-local checkpoint that SwapAttention's
first-version gates are pinned to: local path, config fingerprint, resolved
model fields, and all projection tensor shapes. Metadata-only access keeps
validation free of full-weight loads.

A *position-extension preset* of that same checkpoint is also accepted: a
directory whose ``model.safetensors`` resolves to the pinned checkpoint's own
weights and whose ``config.json`` differs from the pinned one solely by the
RoPE extension (``rope_scaling`` + ``max_position_embeddings``), with a YaRN
``rope_scaling`` anchored at the native window. This serves one model
in-contract past ``max_position_embeddings`` from both this backend and the
native one without duplicating weights. Everything else stays enforced: the
checkpoint's own config fingerprint, every other pinned field, and all
projection shapes.
"""

import hashlib
import json
import os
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

# The checkpoint's native window. A position-extension preset may raise
# ``max_position_embeddings`` above it only through a YaRN extension anchored
# here, so the extension is a roofline change and never a re-scaling of the
# frequencies the pinned checkpoint was validated with.
_NATIVE_MAX_POSITION_EMBEDDINGS = 40960
_POSITION_EXTENSION_FIELDS = frozenset({"rope_scaling", "max_position_embeddings"})


def expected_projection_keys() -> list[str]:
    """Return all 112 ``model.layers.<i>.self_attn.<proj>.weight`` keys."""
    return [
        f"model.layers.{layer_idx}.self_attn.{proj}.weight"
        for layer_idx in range(_NUM_LAYERS)
        for proj in _PROJECTION_NAMES
    ]


def _require_yarn_extension(rope_scaling: object) -> None:
    """Require a YaRN extension anchored at the checkpoint's native window."""
    if not isinstance(rope_scaling, dict):
        raise ValueError(
            "position-extension rope_scaling must be a mapping; "
            f"got {rope_scaling!r}"
        )
    if rope_scaling.get("rope_type") != "yarn":
        raise ValueError(
            "position-extension rope_scaling must use rope_type='yarn'; "
            f"got {rope_scaling.get('rope_type')!r}"
        )
    original = rope_scaling.get("original_max_position_embeddings")
    if original != _NATIVE_MAX_POSITION_EMBEDDINGS:
        raise ValueError(
            "position-extension rope_scaling must anchor at the native window "
            f"{_NATIVE_MAX_POSITION_EMBEDDINGS}; got {original!r}"
        )
    factor = rope_scaling.get("factor")
    if not isinstance(factor, (int, float)) or isinstance(factor, bool) or factor < 1.0:
        raise ValueError(
            f"position-extension rope_scaling factor must be >= 1.0; got {factor!r}"
        )


def _require_window_coverage(rope_scaling: dict, declared_window: object) -> None:
    """Require the extension to cover the window the preset declares.

    A YaRN factor of 1.0 leaves the frequencies untouched, so without this a
    preset could declare a 131k window and pass the gates while still running
    the checkpoint past its native window unscaled -- the very regime the
    position-extension preset exists to leave.
    """
    if not isinstance(declared_window, int):
        return
    factor = rope_scaling["factor"]
    original = rope_scaling["original_max_position_embeddings"]
    covered = factor * original
    if declared_window > covered:
        raise ValueError(
            "position-extension preset declares a window its scaling does not "
            f"cover: max_position_embeddings={declared_window} > "
            f"factor*original={factor}*{original}={covered}"
        )


def _position_extension_difference(
    raw_config: dict,
    pinned_config: dict,
) -> tuple[set[str], set[str]]:
    """Split the config diff into all changed keys and the disallowed ones."""
    changed = {
        key
        for key in set(raw_config) | set(pinned_config)
        if raw_config.get(key) != pinned_config.get(key)
    }
    return changed, changed - _POSITION_EXTENSION_FIELDS


def _validate_raw_config(
    raw_config: dict, *, allow_yarn_extension: bool = False
) -> dict:
    """Compare every pinned field, normalizing the JSON architecture list.

    ``allow_yarn_extension`` admits a YaRN ``rope_scaling`` in place of the
    pinned ``None``; the extension is still checked for shape and anchor by
    ``_require_yarn_extension``.
    """
    resolved: dict[str, object] = {}
    for key, expected in EXPECTED_RESOLVED_CONFIG.items():
        actual = raw_config.get(key)
        if key == "architectures" and isinstance(actual, list):
            actual = tuple(actual)
        if key == "rope_scaling" and allow_yarn_extension and actual != expected:
            _require_yarn_extension(actual)
            _require_window_coverage(actual, raw_config.get("max_position_embeddings"))
            resolved[key] = actual
            continue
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


def _require_position_extension_preset(path: Path) -> None:
    """Require ``path`` to be the pinned checkpoint under a position extension.

    Identity is pinned by the weights themselves: the preset's
    ``model.safetensors`` must *be* the pinned checkpoint's file on disk (a
    symlink or hardlink is the same file, a copy is not), and its ``config.json``
    may differ from the pinned one only by the RoPE extension. The extension must
    actually be declared, so raising the window without a scaling -- pure
    extrapolation -- is still refused, and must cover the window the preset
    declares, so a no-op scaling cannot stand in for one.
    """
    pinned_weights = EXPECTED_MODEL_PATH / "model.safetensors"
    preset_weights = path / "model.safetensors"
    if not (
        preset_weights.is_file() and os.path.samefile(preset_weights, pinned_weights)
    ):
        raise ValueError(
            "SwapAttention requires repository-local Model/Qwen3-0.6B, or a "
            "position-extension preset whose model.safetensors is that "
            "checkpoint's own file (not a copy): "
            f"expected={EXPECTED_MODEL_PATH} actual={path}"
        )
    pinned_config_path = EXPECTED_MODEL_PATH / "config.json"
    pinned_sha = hashlib.sha256(pinned_config_path.read_bytes()).hexdigest()
    if pinned_sha != EXPECTED_CONFIG_SHA256:
        raise ValueError(
            "SwapAttention Qwen3-0.6B config fingerprint mismatch: "
            f"expected={EXPECTED_CONFIG_SHA256} actual={pinned_sha}"
        )
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ValueError(
            f"position-extension preset requires config.json: {config_path}"
        )
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    pinned_config = json.loads(pinned_config_path.read_text(encoding="utf-8"))
    changed, unexpected = _position_extension_difference(raw_config, pinned_config)
    if unexpected:
        raise ValueError(
            "position-extension preset may change only "
            f"{sorted(_POSITION_EXTENSION_FIELDS)}; also changed {sorted(unexpected)}"
        )
    if "rope_scaling" not in changed:
        raise ValueError(
            "position-extension preset must declare a rope_scaling extension; "
            "raising max_position_embeddings alone is pure extrapolation"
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
    pinned = path == EXPECTED_MODEL_PATH
    if not pinned:
        # Path identity is settled before any file is read from it, so an
        # unknown path is reported as such.
        _require_position_extension_preset(path)
    config_path = path / "config.json"
    weights_path = path / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise ValueError(
            "SwapAttention requires local Qwen3-0.6B config.json and model.safetensors"
        )
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if pinned and config_sha != EXPECTED_CONFIG_SHA256:
        raise ValueError(
            "SwapAttention Qwen3-0.6B config fingerprint mismatch: "
            f"expected={EXPECTED_CONFIG_SHA256} actual={config_sha}"
        )
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    resolved_config = _validate_raw_config(
        raw_config, allow_yarn_extension=not pinned
    )
    shapes = _read_projection_shapes(weights_path)
    _validate_projection_shapes(shapes)
    return Qwen3ModelContract(
        model_path=str(path),
        config_sha256=config_sha,
        resolved_config=tuple(sorted(resolved_config.items())),
        projection_shapes=tuple(sorted(shapes.items())),
    )
