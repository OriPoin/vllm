# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical golden identity fingerprint functions.

These are the single source of truth for computing model, seed, and code
fingerprints used by the golden generator, the test validator, and the P5.5
formal launcher. Every algorithm here MUST match the corresponding function
in ``bench/vllm_e2e/manifest.py``.
"""

import hashlib
import json
from pathlib import Path

_REQUIRED_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)

_APPROVED_SOURCE = [
    "vllm/v1/attention/backends/swap_attn/config.py",
    "vllm/v1/attention/backends/swap_attn/impl.py",
    "vllm/v1/attention/backends/swap_attn/ops.py",
    "vllm/v1/attention/backends/swap_attn/runtime.py",
    "vllm/v1/attention/backends/swap_attn/backend.py",
    "vllm/v1/attention/backends/swap_attn/manager.py",
    "vllm/v1/worker/gpu/model_runner.py",
    "vllm/v1/worker/gpu_worker.py",
    "tests/v1/e2e/swap_attn/golden/generate.py",
    "tests/v1/e2e/swap_attn/golden/__init__.py",
    "tests/v1/e2e/swap_attn/conftest.py",
    "tests/v1/e2e/swap_attn/helpers.py",
    "tests/v1/e2e/swap_attn/test_startup_and_policies.py",
    "tests/v1/e2e/swap_attn/test_long_context.py",
    "vllm/v1/attention/backends/swap_attn/cpu_l3.py",
    "tests/v1/attention/swap_attn/test_cpu_l3.py",
    "tests/v1/e2e/swap_attn/test_cpu_l3_parity.py",
]


def compute_model_fingerprint(model_path: Path) -> str:
    """NUL-separated SHA-256 of the required model files in sorted order.

    Matches ``bench/vllm_e2e/manifest.py:_compute_model_fingerprint``.
    """
    hasher = hashlib.sha256()
    for name in sorted(_REQUIRED_MODEL_FILES):
        file_path = model_path / name
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(file_path.read_bytes())
    return hasher.hexdigest()


def compute_seed_fingerprint(seed_path: Path) -> str:
    """Canonical payload digest of the seed fixture (strips ``sha256`` key).

    Matches ``bench/vllm_e2e/manifest.py:_compute_seed_fingerprint``.
    """
    data = json.loads(seed_path.read_text(encoding="utf-8"))
    pre = {k: v for k, v in data.items() if k != "sha256"}
    raw = json.dumps(pre, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_code_fingerprint(repo_root: Path) -> str:
    """SHA-256 of the approved source files with ``{rel}:{len}:`` prefix.

    Only files in ``_APPROVED_SOURCE`` are included, in sorted order.
    """
    hasher = hashlib.sha256()
    for rel in sorted(_APPROVED_SOURCE):
        path = repo_root / rel
        data = path.read_bytes()
        hasher.update(f"{rel}:{len(data)}:".encode())
        hasher.update(data)
    return hasher.hexdigest()


def get_approved_source() -> list[str]:
    """Return the immutable approved-source list."""
    return list(_APPROVED_SOURCE)
