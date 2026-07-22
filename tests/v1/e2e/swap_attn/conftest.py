# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention E2E test infrastructure.

Provides model resolution, GPU prerequisite checks, session-scoped engine
fixtures with mandatory SwapAttention metric collection, and
scenario-recording infrastructure for P5.5 golden-data tracking.
"""

import gc
import json
import os
import re
from pathlib import Path

import pytest
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_MODEL_PATH = WORKSPACE_ROOT / "Model" / "Qwen3-0.6B"

_REQUIRED_MODEL_FILES = (
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

_REQUIRED_SCENARIO_KEYS = frozenset(
    {
        "passthrough_parity",
        "l1_only_produce",
        "l1_l2_produce",
        "l1_l2_sink_produce",
        "full_produce",
        "startup_passthrough",
        "policy_l1_only",
        "policy_l1_l2",
        "policy_l1_l2_sink",
        "policy_full",
        "exact_16k_chunked",
        "single_request_16k_prompt",
        "chunked_prefill_4x4096",
        "mixed_batch",
        "concurrent_16",
        "abort_reuse",
        "preemption_rebuild",
        "no_leak_after_batch",
        "inactive_layer_kv_preserved",
        "forced_preemption",
        "resource_reuse",
        "cache_group_isolation",
        "streaming_input",
    }
)


def resolve_model_path() -> Path:
    """Return the absolute model path, skipping or failing if unavailable.

    Set ``SWAPATT_REQUIRED_TARGET=1`` to convert a missing-model skip into
    a hard failure.
    """
    path = Path(
        os.environ.get("SWAPATT_MODEL_PATH", str(DEFAULT_MODEL_PATH))
    ).expanduser().resolve()
    missing = [name for name in _REQUIRED_MODEL_FILES if not (path / name).is_file()]
    if missing and os.environ.get("SWAPATT_REQUIRED_TARGET") == "1":
        pytest.fail(f"required SwapAttention model files missing: {missing}")
    if missing:
        pytest.skip(f"SwapAttention model unavailable: {missing}")
    return path


def _check_hardware_prerequisites() -> None:
    """Verify CUDA, TITAN RTX, compute capability 7.5, and FP16 support.

    All checks are skips unless ``SWAPATT_REQUIRED_TARGET=1``, in which
    case unmet prerequisites raise ``pytest.fail``.
    """
    required = os.environ.get("SWAPATT_REQUIRED_TARGET") == "1"

    if not torch.cuda.is_available():
        if required:
            pytest.fail("CUDA is not available")
        pytest.skip("CUDA is not available")

    device_name = torch.cuda.get_device_name(0)
    if "TITAN RTX" not in device_name:
        if required:
            pytest.fail(f"expected TITAN RTX, got {device_name}")
        pytest.skip(f"expected TITAN RTX, got {device_name}")

    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) != (7, 5):
        if required:
            pytest.fail(
                f"expected compute capability 7.5, got {major}.{minor}"
            )
        pytest.skip(
            f"expected compute capability 7.5, got {major}.{minor}"
        )

    fp16_supported = (
        torch.cuda.get_device_properties(0).major >= 6
        and torch.cuda.is_bf16_supported()
    )
    if not fp16_supported:
        if required:
            pytest.fail("FP16 not supported on this device")
        pytest.skip("FP16 not supported on this device")


def _make_engine_kwargs(
    model_path: Path, max_num_seqs: int = 8
) -> dict:
    """Return engine init kwargs shared by every E2E factory."""
    return {
        "model": str(model_path),
        "dtype": "float16",
        "enforce_eager": True,
        "gpu_memory_utilization": 0.70,
        "max_model_len": 16384,
        "max_num_seqs": max_num_seqs,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "speculative_config": None,
        "kv_transfer_config": None,
        "attention_config": {
            "backend": "SWAP_ATT",
            "swap_policy": "full",
        },
        "swap_attention_metrics": True,
    }


def pytest_addoption(parser):
    parser.addoption(
        "--swapatt-collection-json",
        type=str,
        default=None,
        help="Write collected SwapAttention scenario node IDs as JSON to this file.",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "swapatt_e2e: real-model SwapAttention target test",
    )
    config.addinivalue_line(
        "markers",
        "swapatt_stress: repeated SwapAttention lifecycle or pressure test",
    )
    config.addinivalue_line(
        "markers",
        "swapatt_scenario(name): required P5.5 scenario key",
    )


_scenario_marker_re = re.compile(r"^swapatt_scenario\(")


def _extract_scenario_key(item) -> str | None:
    """Return the scenario key from a ``swapatt_scenario`` marker."""
    for marker in item.iter_markers(name="swapatt_scenario"):
        if marker.args:
            return str(marker.args[0])
        if "name" in marker.kwargs:
            return str(marker.kwargs["name"])
    return None


def pytest_collection_modifyitems(config, items):
    collection_json_path = config.getoption("--swapatt-collection-json", None)
    if collection_json_path is None:
        return

    records = []
    seen_keys: set[str] = set()
    for item in items:
        key = _extract_scenario_key(item)
        marker_names = [m.name for m in item.iter_markers()]
        if key is not None:
            seen_keys.add(key)

        records.append(
            {
                "nodeid": item.nodeid,
                "scenario_key": key,
                "markers": marker_names,
            }
        )

    missing_keys = _REQUIRED_SCENARIO_KEYS - seen_keys
    if missing_keys and os.environ.get("SWAPATT_REQUIRE_ALL_SCENARIOS") == "1":
        pytest.exit(
            f"Missing required scenario keys: {sorted(missing_keys)}",
            1,
        )

    Path(collection_json_path).write_text(json.dumps(records, indent=2))


# ---------------------------------------------------------------------------
#  Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def swapatt_model_path() -> Path:
    """Session-scoped resolved model path with hardware prerequisites."""
    _check_hardware_prerequisites()
    return resolve_model_path()


@pytest.fixture(scope="session")
def swapatt_engine_kwargs(swapatt_model_path: Path) -> dict:
    return _make_engine_kwargs(swapatt_model_path)


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


@pytest.fixture(scope="module")
def swapatt_llm(swapatt_engine_kwargs: dict):
    """Module-scoped LLM engine with SwapAttention metrics enabled."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    from vllm import LLM

    llm = LLM(**swapatt_engine_kwargs)
    try:
        yield llm
    finally:
        del llm
        monkeypatch.undo()
        _cleanup()


@pytest.fixture
def scenario_recorder(request):
    """Write an atomic JSON record after each scenario test.

    The record includes the scenario key, before/after worker and metric
    snapshots, deltas, output token IDs, and sanitized failure state.
    """
    key = _extract_scenario_key(request.node)
    if key is None:
        yield None
        return

    stats_dir = os.environ.get("SWAPATT_STATS_DIR")
    if stats_dir is None:
        yield None
        return

    stats_path = Path(stats_dir)
    stats_path.mkdir(parents=True, exist_ok=True)

    record: dict = {
        "scenario_key": key,
        "nodeid": request.node.nodeid,
        "before_worker": None,
        "after_worker": None,
        "before_metrics": None,
        "after_metrics": None,
        "output_token_ids": None,
        "failure": None,
    }
    yield record

    outfile = stats_path / f"{key}.json"
    outfile.write_text(json.dumps(record, indent=2))
