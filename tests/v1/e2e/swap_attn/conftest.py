# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention E2E test infrastructure.

Provides model resolution, GPU prerequisite checks, session-scoped engine
fixtures with mandatory SwapAttention metric collection, and
scenario-recording infrastructure for P5.5 golden-data tracking.
"""

import gc
import hashlib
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
        "startup_passthrough",
        "policy_l1_only",
        "policy_l1_l2",
        "policy_l1_l2_sink",
        "policy_full",
        "exact_16k_chunked",
        "mixed_batch",
        "concurrent_16",
        "abort_reuse",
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
    path = (
        Path(os.environ.get("SWAPATT_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
        .expanduser()
        .resolve()
    )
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
            pytest.fail(f"expected compute capability 7.5, got {major}.{minor}")
        pytest.skip(f"expected compute capability 7.5, got {major}.{minor}")

    fp16_supported = major >= 6
    if not fp16_supported:
        if required:
            pytest.fail("FP16 not supported on this device")
        pytest.skip("FP16 not supported on this device")


def _make_engine_kwargs(model_path: Path, max_num_seqs: int = 8) -> dict:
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
        "attention_config": swap_attention_config(),
        "swap_attention_metrics": True,
    }


def selected_l3_backend(policy: str) -> str:
    requested = os.environ.get("SWAPATT_L3_BACKEND", "gpu_sync")
    if requested not in {"gpu_sync", "cpu_sync", "gpu_async", "cpu_async"}:
        raise ValueError(f"unsupported SWAPATT_L3_BACKEND={requested}")
    return requested if policy == "full" else "gpu_sync"


def swap_attention_config(
    policy: str = "full",
    speculative_config: dict | None = None,
    backend: str | None = None,
) -> dict[str, object]:
    """Return the SwapAttention ``attention_config`` dict.

    A non-None ``speculative_config`` (swapatt_self) selects the
    ``gpu_async`` L3 backend; the engine is then constructed with
    ``speculative_config=...`` by the caller. An explicit ``backend``
    overrides that choice (the Subproject D ``cpu_async`` leg).
    """
    if backend is not None:
        resolved = backend
    else:
        resolved = (
            "gpu_async"
            if speculative_config is not None
            else selected_l3_backend(policy)
        )
    return {
        "backend": "SWAP_ATT",
        "swap_policy": policy,
        "swap_l3_backend": resolved,
        "swap_l3_cpu_threads": int(os.environ.get("SWAPATT_L3_CPU_THREADS", "0")),
    }


def backend_golden_path() -> Path:
    backend = selected_l3_backend("full")
    filename = "qwen3_0_6b.json" if backend == "gpu_sync" else "qwen3_0_6b_cpu.json"
    return Path(__file__).parent / "golden" / filename


def load_backend_golden() -> dict[str, object]:
    path = backend_golden_path()
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def pytest_addoption(parser):
    parser.addoption(
        "--swapatt-collection-json",
        type=str,
        default=None,
        help="Write collected SwapAttention scenario node IDs as JSON to this file.",
    )


def pytest_configure(config):
    # The SwapAttention backend requires the V2 model runner (config gate);
    # every engine-constructing test in this directory depends on it, and
    # tests that do not set the env themselves get it here.
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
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
        "cpu_l3_e2e: CPU L3 backend real-model parity and determinism tests",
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


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call":
        item.stash["swapatt_test_report"] = rep


@pytest.fixture(autouse=True)
def scenario_recorder(request):
    """Autouse fixture: write an atomic stats.json after each scenario test.

    Every test in this directory gets the fixture's teardown (stateless).
    Tests that need recording request ``scenario_recorder`` as a parameter
    and call its record methods. The record is written atomically to
    ``{SWAPATT_STATS_DIR}/{scenario_id}/stats.json`` regardless of pass/fail.
    """
    from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

    key = _extract_scenario_key(request.node)
    if key is None:
        yield None
        return

    stats_dir = os.environ.get("SWAPATT_STATS_DIR")
    if stats_dir is None:
        yield None
        return

    scenario_id = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:16]

    recorder = ScenarioRecorder(key, scenario_id, request.node.nodeid)
    yield recorder

    rep = request.node.stash.get("swapatt_test_report", None)
    if rep is not None:
        if rep.passed:
            recorder.record["status"] = "passed"
        elif rep.failed:
            recorder.record["status"] = "failed"
            recorder.record["failure"] = str(rep.longrepr)
    else:
        recorder.record["status"] = "unknown"

    out_dir = Path(stats_dir) / scenario_id
    out_dir.mkdir(parents=True, exist_ok=True)
    outfile = out_dir / "stats.json"
    tmp = str(outfile) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(recorder.record, f, indent=2)
    os.replace(tmp, outfile)
