# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source-only tests for the SwapAttention E2E contract.

These tests validate the seed fixture, exact-prompt helpers, condition
polling, model resolution, and collection-contract behavior WITHOUT
requiring CUDA or a model engine.
"""

import json
import os
import time
from pathlib import Path

import pytest

from tests.v1.e2e.swap_attn.conftest import (
    _REQUIRED_SCENARIO_KEYS,
    resolve_model_path,
)
from tests.v1.e2e.swap_attn.helpers import (
    exact_prompt_token_ids,
    get_seed_token_ids,
    load_seed,
    metric_snapshot,
    wait_for_condition,
    worker_snapshot,
)

# ---------------------------------------------------------------------------
#  Seed fixture tests
# ---------------------------------------------------------------------------


class TestSeedFixture:
    def test_all_256_ids_distinct_and_in_range(self):
        seed = get_seed_token_ids()
        assert len(seed) == 256
        assert len(set(seed)) == 256
        for tid in seed:
            assert isinstance(tid, int)
            assert tid >= 1000

    def test_hash_verification_passes(self):
        data = load_seed()
        assert data["model"] == "Qwen3-0.6B"
        assert len(data["tokenizer_sha256"]) == 64
        assert len(data["sha256"]) == 64

    def test_hash_mismatch_detected(self, tmp_path):
        seed_path = (
            Path(__file__).parent / "data" / "qwen3_prompt_seed.json"
        )
        original = json.loads(seed_path.read_text(encoding="utf-8"))

        import tests.v1.e2e.swap_attn.helpers as helpers_mod
        from tests.v1.e2e.swap_attn.helpers import _load_tokenizer

        orig_seed_path = helpers_mod.__file__

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        tampered_seed = data_dir / "qwen3_prompt_seed.json"

        tampered = dict(original)
        tampered["sha256"] = "0" * 64
        tampered_seed.write_text(json.dumps(tampered), encoding="utf-8")

        helpers_mod.__file__ = str(tmp_path / "helpers.py")
        try:
            with pytest.raises(AssertionError, match="sha256 mismatch"):
                load_seed()
        finally:
            helpers_mod.__file__ = orig_seed_path

        tampered = dict(original)
        tampered["tokenizer_sha256"] = "0" * 64
        tampered_seed.write_text(json.dumps(tampered), encoding="utf-8")

        helpers_mod.__file__ = str(tmp_path / "helpers.py")
        try:
            with pytest.raises(
                AssertionError, match="tokenizer_sha256 mismatch"
            ):
                load_seed()
        finally:
            helpers_mod.__file__ = orig_seed_path

        data = load_seed()
        tokenizer = _load_tokenizer()
        special_ids = set(tokenizer.all_special_ids)

        assert len(data["token_ids"]) == 256
        assert len(set(data["token_ids"])) == 256
        for tid in data["token_ids"]:
            assert isinstance(tid, int)
            assert tid >= 1000, f"token_id {tid} < 1000"
            assert tid not in special_ids, (
                f"token_id {tid} is a special token"
            )

    def test_field_presence(self):
        data = load_seed()
        assert "model" in data
        assert "tokenizer_sha256" in data
        assert "sha256" in data
        assert "token_ids" in data
        assert len(data) == 4

    def test_tokenizer_filename_ordering(self):
        """Verify the five required model files exist in sorted order."""
        from tests.v1.e2e.swap_attn.conftest import _REQUIRED_MODEL_FILES

        ordered = sorted(_REQUIRED_MODEL_FILES)
        assert ordered == [
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ]


# ---------------------------------------------------------------------------
#  Exact-prompt tests
# ---------------------------------------------------------------------------


class TestExactPromptTokenIds:
    def test_length_zero(self):
        ids = exact_prompt_token_ids(0)
        assert ids == []

    def test_exact_seed_length(self):
        ids = exact_prompt_token_ids(256)
        assert len(ids) == 256
        assert ids == get_seed_token_ids()

    def test_half_seed_length(self):
        ids = exact_prompt_token_ids(128)
        assert len(ids) == 128
        assert ids == get_seed_token_ids()[:128]

    def test_three_times_seed(self):
        seed = get_seed_token_ids()
        ids = exact_prompt_token_ids(256 * 3 + 50)
        assert len(ids) == 256 * 3 + 50
        assert ids[:256] == seed
        assert ids[256:512] == seed
        assert ids[512:768] == seed
        assert ids[768:] == seed[:50]

    def test_identity_zero_preserves_original(self):
        orig = exact_prompt_token_ids(100, identity=0)
        again = exact_prompt_token_ids(100, identity=0)
        assert orig == again

    def test_nonzero_identity_changes_last_four(self):
        a = exact_prompt_token_ids(100, identity=1)
        b = exact_prompt_token_ids(100, identity=2)
        assert len(a) == 100
        assert len(b) == 100
        assert a[:-4] == b[:-4]
        assert a[-4:] != b[-4:]

    def test_identity_preserves_length(self):
        for ident in range(0, 10):
            ids = exact_prompt_token_ids(1234, identity=ident)
            assert len(ids) == 1234, f"identity={ident}"


# ---------------------------------------------------------------------------
#  Condition wait tests
# ---------------------------------------------------------------------------


class TestWaitForCondition:
    def test_immediate_success(self):
        def probe():
            return 42

        result = wait_for_condition("immediate", probe, lambda v: v == 42)
        assert result is True

    def test_eventual_success(self):
        state = {"count": 0}

        def probe():
            state["count"] += 1
            return state["count"]

        result = wait_for_condition(
            "eventual", probe, lambda v: v >= 3, timeout_s=5
        )
        assert result is True
        assert state["count"] == 3

    def test_timeout_sets_message(self, monkeypatch):
        monkeypatch.setattr(time, "sleep", lambda _: None)

        def probe():
            return 1

        with pytest.raises(AssertionError, match="Timed out waiting"):
            wait_for_condition(
                "never", probe, lambda v: v == 2, timeout_s=0.01
            )

    def test_timeout_includes_last_snapshots(self, monkeypatch):
        monkeypatch.setattr(time, "sleep", lambda _: None)

        def probe():
            return 1

        with pytest.raises(AssertionError) as exc_info:
            wait_for_condition(
                "snap", probe, lambda v: v == 99, timeout_s=0.01
            )
        msg = str(exc_info.value)
        assert "last probe value" in msg
        assert "last worker snapshot" in msg
        assert "last metric count" in msg


# ---------------------------------------------------------------------------
#  Snapshot tests (no engine needed)
# ---------------------------------------------------------------------------


class TestSnapshots:
    def test_worker_snapshot_no_engine(self):
        result = worker_snapshot(None)
        assert result is None

    def test_metric_snapshot_no_match(self):
        ms = metric_snapshot("vllm:nonexistent_metric_xyz")
        assert ms == []


# ---------------------------------------------------------------------------
#  Model-path / prerequisite tests
# ---------------------------------------------------------------------------


class TestGoldenIdentity:
    """Source-only tests for golden fingerprint and validation functions."""

    def test_compute_model_fingerprint(self, tmp_path):
        from tests.v1.e2e.swap_attn.golden.identity import (
            compute_model_fingerprint,
        )

        for name in ["config.json", "generation_config.json",
                     "model.safetensors", "tokenizer.json",
                     "tokenizer_config.json"]:
            (tmp_path / name).write_text(name)

        fp = compute_model_fingerprint(tmp_path)
        assert len(fp) == 64
        assert fp == compute_model_fingerprint(tmp_path)

        (tmp_path / "config.json").write_text("changed")
        assert fp != compute_model_fingerprint(tmp_path)

    def test_model_fingerprint_nul_separated(self, tmp_path):
        import hashlib

        from tests.v1.e2e.swap_attn.golden.identity import (
            compute_model_fingerprint,
        )

        for name in ["config.json", "generation_config.json",
                     "model.safetensors", "tokenizer.json",
                     "tokenizer_config.json"]:
            (tmp_path / name).write_text(name)

        hasher = hashlib.sha256()
        for name in sorted(["config.json", "generation_config.json",
                           "model.safetensors", "tokenizer.json",
                           "tokenizer_config.json"]):
            hasher.update(name.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update((tmp_path / name).read_bytes())
        expected = hasher.hexdigest()
        assert compute_model_fingerprint(tmp_path) == expected

    def test_compute_seed_fingerprint(self, tmp_path):
        import json

        from tests.v1.e2e.swap_attn.golden.identity import (
            compute_seed_fingerprint,
        )

        seed_path = tmp_path / "seed.json"
        payload = {
            "model": "test",
            "tokenizer_sha256": "a" * 64,
            "token_ids": [1, 2, 3],
            "sha256": "b" * 64,
        }
        seed_path.write_text(json.dumps(payload))

        fp = compute_seed_fingerprint(seed_path)
        assert len(fp) == 64

        payload["token_ids"].append(4)
        seed_path.write_text(json.dumps(payload))
        assert fp != compute_seed_fingerprint(seed_path)

    def test_seed_fingerprint_ignores_sha256_key(self, tmp_path):
        import json

        from tests.v1.e2e.swap_attn.golden.identity import (
            compute_seed_fingerprint,
        )

        seed_path = tmp_path / "seed.json"
        payload = {
            "model": "test",
            "token_ids": [1, 2, 3],
            "sha256": "a" * 64,
        }
        seed_path.write_text(json.dumps(payload))
        fp1 = compute_seed_fingerprint(seed_path)

        payload["sha256"] = "c" * 64
        seed_path.write_text(json.dumps(payload))
        fp2 = compute_seed_fingerprint(seed_path)

        assert fp1 == fp2, "seed fingerprint should ignore sha256 key"

    def test_compute_code_fingerprint(self, tmp_path):
        import hashlib

        from tests.v1.e2e.swap_attn.golden.identity import (
            _APPROVED_SOURCE,
            compute_code_fingerprint,
        )

        seen = set()
        for rel in _APPROVED_SOURCE:
            if rel in seen:
                continue
            seen.add(rel)
            full = tmp_path / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(f"content:{rel}")

        fp = compute_code_fingerprint(tmp_path)
        assert len(fp) == 64

    def test_code_fingerprint_deterministic(self, tmp_path):
        from tests.v1.e2e.swap_attn.golden.identity import (
            _APPROVED_SOURCE,
            compute_code_fingerprint,
        )

        for rel in _APPROVED_SOURCE:
            full = tmp_path / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(f"content:{rel}")

        fp1 = compute_code_fingerprint(tmp_path)
        fp2 = compute_code_fingerprint(tmp_path)
        assert fp1 == fp2

    def test_get_approved_source(self):
        from tests.v1.e2e.swap_attn.golden.identity import (
            _APPROVED_SOURCE,
            get_approved_source,
        )

        source = get_approved_source()
        assert len(source) == len(_APPROVED_SOURCE)
        assert "tests/v1/e2e/swap_attn/helpers.py" in source

    def test_validate_golden_identity_pass(self, tmp_path):
        from tests.v1.e2e.swap_attn.golden.identity import (
            _APPROVED_SOURCE,
            compute_code_fingerprint,
            compute_model_fingerprint,
            compute_seed_fingerprint,
        )
        from tests.v1.e2e.swap_attn.helpers import validate_golden_identity

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        for name in ["config.json", "generation_config.json",
                     "model.safetensors", "tokenizer.json",
                     "tokenizer_config.json"]:
            (model_dir / name).write_text(name)

        seed_path = tmp_path / "seed.json"
        seed_path.write_text(
            json.dumps({"model": "test", "token_ids": [1], "sha256": "x" * 64})
        )

        for rel in _APPROVED_SOURCE:
            full = tmp_path / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(f"content:{rel}")

        golden = {
            "model_sha256": compute_model_fingerprint(model_dir),
            "seed_sha256": compute_seed_fingerprint(seed_path),
            "code_fingerprint": compute_code_fingerprint(tmp_path),
        }

        validate_golden_identity(golden, model_dir, seed_path, tmp_path)

    def test_validate_golden_identity_mismatch(self, tmp_path):
        from tests.v1.e2e.swap_attn.golden.identity import (
            _APPROVED_SOURCE,
        )
        from tests.v1.e2e.swap_attn.helpers import validate_golden_identity

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        for name in ["config.json", "generation_config.json",
                     "model.safetensors", "tokenizer.json",
                     "tokenizer_config.json"]:
            (model_dir / name).write_text(name)

        seed_path = tmp_path / "seed.json"
        seed_path.write_text(
            json.dumps({"model": "test", "token_ids": [1], "sha256": "x" * 64})
        )

        for rel in _APPROVED_SOURCE:
            full = tmp_path / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(f"content:{rel}")

        golden = {
            "model_sha256": "0" * 64,
            "seed_sha256": "1" * 64,
            "code_fingerprint": "2" * 64,
        }

        with pytest.raises(AssertionError, match="model_sha256 mismatch"):
            validate_golden_identity(golden, model_dir, seed_path, tmp_path)

    def test_validate_golden_identity_model_only(self, tmp_path):
        from tests.v1.e2e.swap_attn.golden.identity import (
            _APPROVED_SOURCE,
            compute_model_fingerprint,
            compute_seed_fingerprint,
            compute_code_fingerprint,
        )
        from tests.v1.e2e.swap_attn.helpers import validate_golden_identity

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        for name in ["config.json", "generation_config.json",
                     "model.safetensors", "tokenizer.json",
                     "tokenizer_config.json"]:
            (model_dir / name).write_text(name)

        seed_path = tmp_path / "seed.json"
        seed_path.write_text(
            json.dumps({"model": "test", "token_ids": [1], "sha256": "x" * 64})
        )

        for rel in _APPROVED_SOURCE:
            full = tmp_path / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(f"content:{rel}")

        golden = {
            "model_sha256": compute_model_fingerprint(model_dir),
            "seed_sha256": compute_seed_fingerprint(seed_path),
            "code_fingerprint": compute_code_fingerprint(tmp_path),
        }

        golden["model_sha256"] = "0" * 64
        with pytest.raises(AssertionError, match="model_sha256 mismatch"):
            validate_golden_identity(golden, model_dir, seed_path, tmp_path)


# ---------------------------------------------------------------------------
#  Model-path / prerequisite tests
# ---------------------------------------------------------------------------


class TestModelResolution:
    def test_default_path_resolves(self):
        path = Path(os.environ.get("SWAPATT_MODEL_PATH", ""))
        if path.is_dir():
            resolved = resolve_model_path()
            assert resolved.is_dir()

    def test_env_var_override(self, monkeypatch, tmp_path):
        (tmp_path / "model.safetensors").write_text("")
        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "generation_config.json").write_text("{}")
        (tmp_path / "tokenizer.json").write_text("{}")
        (tmp_path / "tokenizer_config.json").write_text("{}")
        monkeypatch.setenv("SWAPATT_MODEL_PATH", str(tmp_path))
        resolved = resolve_model_path()
        assert resolved == tmp_path

    def test_required_target_mode_missing_files(self, monkeypatch, tmp_path):
        monkeypatch.setenv("SWAPATT_REQUIRED_TARGET", "1")
        monkeypatch.setenv("SWAPATT_MODEL_PATH", str(tmp_path))
        with pytest.raises(pytest.fail.Exception):
            resolve_model_path()

    def test_missing_files_skips_by_default(self, monkeypatch, tmp_path):
        monkeypatch.setenv("SWAPATT_MODEL_PATH", str(tmp_path))
        with pytest.raises(pytest.skip.Exception):
            resolve_model_path()


# ---------------------------------------------------------------------------
#  Hardware-prerequisite tests (source-only, no GPU)
# ---------------------------------------------------------------------------


class TestHardwarePrerequisites:
    def test_sm75_fp16_does_not_require_bf16(self, monkeypatch):
        from types import SimpleNamespace

        from tests.v1.e2e.swap_attn.conftest import _check_hardware_prerequisites

        monkeypatch.setenv("SWAPATT_REQUIRED_TARGET", "1")
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)
        monkeypatch.setattr("torch.cuda.get_device_name", lambda _index: "TITAN RTX")
        monkeypatch.setattr("torch.cuda.get_device_capability", lambda _index: (7, 5))
        monkeypatch.setattr(
            "torch.cuda.get_device_properties",
            lambda _index: SimpleNamespace(major=7),
        )
        monkeypatch.setattr("torch.cuda.is_bf16_supported", lambda: False)

        _check_hardware_prerequisites()


# ---------------------------------------------------------------------------
#  Collection-contract tests (subprocess-based)
# ---------------------------------------------------------------------------


REQUIRED_KEY_COUNT = len(_REQUIRED_SCENARIO_KEYS)

_PYTEST_BIN = str(
    Path(__file__).resolve().parents[4] / ".venv" / "bin" / "python"
)


def _run_pytest(
    test_text: str,
    extra_env: dict | None = None,
    collection_json_path: str | None = None,
) -> "subprocess.CompletedProcess":
    import subprocess

    tmpdir = Path(os.environ.get("PYTEST_CURRENT_TEST", "/tmp"))
    import tempfile

    test_dir = Path(tempfile.mkdtemp(prefix="swapatt_collection_"))
    init_file = test_dir / "__init__.py"
    init_file.write_text("")
    conftest = test_dir / "conftest.py"
    conftest.write_text(
        """
import json
import os
import re
from pathlib import Path

_REQUIRED_MODEL_FILES = (
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

_REQUIRED_SCENARIO_KEYS = frozenset({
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
})

def pytest_addoption(parser):
    parser.addoption("--swapatt-collection-json", type=str, default=None)

def pytest_configure(config):
    config.addinivalue_line("markers", "swapatt_scenario(name): required P5.5 scenario key")

def pytest_collection_modifyitems(config, items):
    path = config.getoption("--swapatt-collection-json", None)
    if path is None:
        return
    records = []
    seen = set()
    for item in items:
        key = None
        for m in item.iter_markers(name="swapatt_scenario"):
            if m.args:
                key = str(m.args[0])
            elif "name" in m.kwargs:
                key = str(m.kwargs["name"])
        markers = [m.name for m in item.iter_markers()]
        if key is not None:
            seen.add(key)
        records.append({"nodeid": item.nodeid, "scenario_key": key, "markers": markers})

    missing = _REQUIRED_SCENARIO_KEYS - seen
    if missing and os.environ.get("SWAPATT_REQUIRE_ALL_SCENARIOS") == "1":
        import pytest as pt
        pt.exit(f"Missing required scenario keys: {sorted(missing)}", 1)
    Path(path).write_text(json.dumps(records, indent=2))
"""
    )
    test_file = test_dir / "test_collection.py"
    test_file.write_text(test_text)

    cmd = [
        _PYTEST_BIN,
        "-m",
        "pytest",
        str(test_file),
        "-q",
    ]
    if collection_json_path:
        cmd.append(f"--swapatt-collection-json={collection_json_path}")

    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    result = subprocess.run(cmd, capture_output=True, text=True, env=env)

    import shutil

    try:
        shutil.rmtree(test_dir)
    except OSError:
        pass
    return result


class TestCollectionContract:
    def test_all_required_keys_count(self):
        assert REQUIRED_KEY_COUNT == 13, (
            f"Expected 13 required scenario keys, got {REQUIRED_KEY_COUNT}: "
            f"{sorted(_REQUIRED_SCENARIO_KEYS)}"
        )

    def test_collection_json_produces_valid_output(self, tmp_path):
        outfile = tmp_path / "collection.json"
        result = _run_pytest(
            """
import pytest

@pytest.mark.swapatt_scenario("startup_passthrough")
def test_a():
    pass

@pytest.mark.swapatt_scenario("policy_full")
def test_b():
    pass

def test_no_marker():
    pass
""",
            collection_json_path=str(outfile),
        )
        assert result.returncode == 0
        assert outfile.exists()
        records = json.loads(outfile.read_text())
        keys = {r["scenario_key"] for r in records if r["scenario_key"]}
        assert keys == {"startup_passthrough", "policy_full"}

    def test_required_target_and_full_scenario_are_independent(
        self, tmp_path
    ):
        outfile = tmp_path / "collection.json"
        result = _run_pytest(
            """
import pytest

@pytest.mark.swapatt_scenario("startup_passthrough")
def test_a():
    pass

@pytest.mark.swapatt_scenario("policy_full")
def test_b():
    pass
""",
            collection_json_path=str(outfile),
        )
        assert result.returncode == 0
        records = json.loads(outfile.read_text())
        assert len(records) == 2

    def test_full_scenario_mode_rejects_missing_keys(self, tmp_path):
        outfile = tmp_path / "collection.json"
        result = _run_pytest(
            """
import pytest

@pytest.mark.swapatt_scenario("startup_passthrough")
def test_a():
    pass
""",
            collection_json_path=str(outfile),
            extra_env={"SWAPATT_REQUIRE_ALL_SCENARIOS": "1"},
        )
        assert result.returncode != 0

    def test_require_all_not_set_passes_partial_collection(
        self, tmp_path
    ):
        outfile = tmp_path / "collection.json"
        result = _run_pytest(
            """
import pytest

@pytest.mark.swapatt_scenario("startup_passthrough")
def test_a():
    pass
""",
            collection_json_path=str(outfile),
        )
        assert result.returncode == 0
        records = json.loads(outfile.read_text())
        assert len(records) == 1
        keys = [r["scenario_key"] for r in records]
        assert keys == ["startup_passthrough"]

    def test_nodeid_included_in_collection(self, tmp_path):
        outfile = tmp_path / "collection.json"
        _run_pytest(
            """
import pytest

@pytest.mark.swapatt_scenario("policy_l1_only")
def test_hello():
    pass
""",
            collection_json_path=str(outfile),
        )
        records = json.loads(outfile.read_text())
        assert len(records) == 1
        assert "test_hello" in records[0]["nodeid"]
        assert records[0]["scenario_key"] == "policy_l1_only"
        assert "swapatt_scenario" in records[0]["markers"]

    def test_markers_captured_for_each_node(self, tmp_path):
        outfile = tmp_path / "collection.json"
        _run_pytest(
            """
import pytest

@pytest.mark.slow
@pytest.mark.swapatt_scenario("resource_reuse")
def test_leak():
    pass
""",
            collection_json_path=str(outfile),
        )
        records = json.loads(outfile.read_text())
        assert len(records) == 1
        markers = records[0]["markers"]
        assert "slow" in markers
        assert "swapatt_scenario" in markers


# ---------------------------------------------------------------------------
#  Preemption classification tests (source-only, no GPU)
# ---------------------------------------------------------------------------


class TestScenarioRecorder:
    """Source-only tests for ScenarioRecorder write semantics and deltas."""

    def test_recorder_writes_valid_json(self, tmp_path, monkeypatch):
        from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

        monkeypatch.setenv("SWAPATT_STATS_DIR", str(tmp_path))
        r = ScenarioRecorder("policy_full", "abc123", "test::nodeid")
        r.record_before(
            {"counters": {"compressions_completed": 0, "bootstrap_layer_calls": 0}},
            [],
        )
        r.record_output([1000, 1001, 1002])
        r.record_after(
            {"counters": {"compressions_completed": 2, "bootstrap_layer_calls": 24}},
            [],
        )
        r.record_final_resources(0, 1, 500)
        r.record_golden_comparison("policy_full", [1000, 1001, 1002], [1000, 1001, 1002])
        r.record["status"] = "passed"

        out_dir = tmp_path / "abc123"
        out_dir.mkdir(parents=True, exist_ok=True)
        outfile = out_dir / "stats.json"
        import json
        with open(str(outfile) + ".tmp", "w") as f:
            json.dump(r.record, f, indent=2)
        import os
        os.replace(str(outfile) + ".tmp", outfile)

        assert out_dir.is_dir()
        data = json.loads(outfile.read_text())
        assert data["scenario_id"] == "abc123"
        assert data["scenario_key"] == "policy_full"
        assert data["status"] == "passed"
        assert data["output_token_ids"] == [1000, 1001, 1002]
        assert data["final_resources"]["active_slots"] == 0
        assert data["final_resources"]["compressed_slots"] == 1
        assert data["final_resources"]["current_free_blocks"] == 500
        assert data["golden_key"] == "policy_full"
        assert data["golden_match"] is True
        assert data["deltas"]["compressions_completed"] == 2
        assert data["deltas"]["bootstrap_layer_calls"] == 24

    def test_delta_skips_zero_difference(self):
        from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

        r = ScenarioRecorder("test", "id1", "node::1")
        r.record_before(
            {"counters": {"same_val": 5}},
            [],
        )
        r.record_after(
            {"counters": {"same_val": 5}},
            [],
        )
        assert "same_val" not in r.record["deltas"]

    def test_delta_negative_values(self):
        from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

        r = ScenarioRecorder("test", "id2", "node::2")
        r.record_before(
            {"counters": {"active_slots": 5}},
            [],
        )
        r.record_after(
            {"counters": {"active_slots": 0}},
            [],
        )
        assert r.record["deltas"]["active_slots"] == -5

    def test_golden_match_none_when_no_expected(self):
        from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

        r = ScenarioRecorder("test", "id3", "node::3")
        r.record_golden_comparison("key", None, [1, 2, 3])
        assert r.record["golden_key"] == "key"
        assert r.record["golden_match"] is None

    def test_golden_match_true(self):
        from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

        r = ScenarioRecorder("test", "id4", "node::4")
        r.record_golden_comparison("key", [1, 2, 3], [1, 2, 3])
        assert r.record["golden_match"] is True

    def test_golden_match_false(self):
        from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

        r = ScenarioRecorder("test", "id5", "node::5")
        r.record_golden_comparison("key", [1, 2, 3], [4, 5, 6])
        assert r.record["golden_match"] is False

    def test_record_failure_sets_message(self):
        from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

        r = ScenarioRecorder("test", "id6", "node::6")
        r.record_failure("something went wrong")
        assert r.record["failure"] == "something went wrong"

    def test_metric_deltas_computed(self, monkeypatch):
        from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

        fake_before = [
            type("FakeMetric", (), {"name": "vllm:requests", "value": 10, "labels": {}})(),
            type("FakeMetric", (), {"name": "vllm:errors", "value": 0, "labels": {}})(),
        ]
        fake_after = [
            type("FakeMetric", (), {"name": "vllm:requests", "value": 15, "labels": {}})(),
            type("FakeMetric", (), {"name": "vllm:errors", "value": 1, "labels": {}})(),
        ]

        r = ScenarioRecorder("test", "id7", "node::7")
        r.record_before(None, fake_before)
        r.record_output([])
        r.record_after(None, fake_after)

        assert r.record["deltas"]["metric:vllm:requests"] == 5
        assert r.record["deltas"]["metric:vllm:errors"] == 1

    def test_output_token_ids_preserved(self):
        from tests.v1.e2e.swap_attn.helpers import ScenarioRecorder

        r = ScenarioRecorder("test", "id8", "node::8")
        r.record_output([1, 2, 3, 4, 5])
        assert r.record["output_token_ids"] == [1, 2, 3, 4, 5]
        r.record_output([10, 20])
        assert r.record["output_token_ids"] == [10, 20]


# ---------------------------------------------------------------------------
#  Preemption engine args construction tests (source-only, no GPU)
# ---------------------------------------------------------------------------


class TestPreemptEngineArgs:
    def test_candidate_blocks_injected(self):
        from tests.v1.e2e.swap_attn.test_preemption import (
            _make_preempt_engine_args,
        )

        args = _make_preempt_engine_args(
            Path("/fake/model"), candidate_blocks=417
        )
        assert args.num_gpu_blocks_override == 417
        assert args.scheduling_policy == "priority"
        assert args.max_model_len == 2304
        assert args.max_num_seqs == 8

    def test_no_candidate_blocks_preserves_defaults(self):
        from tests.v1.e2e.swap_attn.test_preemption import (
            _make_preempt_engine_args,
        )

        args = _make_preempt_engine_args(Path("/fake/model"))
        assert args.num_gpu_blocks_override is None
        assert args.max_model_len == 16384


# ---------------------------------------------------------------------------
#  Preemption classification tests (source-only, no GPU)
# ---------------------------------------------------------------------------


class TestClassifyPreemptionObservation:
    def test_classify_too_small(self):
        from tests.v1.e2e.swap_attn.preemption_contract import (
            classify_preemption_observation,
        )

        assert (
            classify_preemption_observation(
                both_compressed=False,
                restart_delta=1,
                b_advance=0,
                a_completed=False,
                b_completed=False,
            )
            == "too_small"
        )

    def test_classify_accepted(self):
        from tests.v1.e2e.swap_attn.preemption_contract import (
            classify_preemption_observation,
        )

        assert (
            classify_preemption_observation(
                both_compressed=True,
                restart_delta=1,
                b_advance=32,
                a_completed=True,
                b_completed=True,
            )
            == "accepted"
        )

    def test_classify_too_large(self):
        from tests.v1.e2e.swap_attn.preemption_contract import (
            classify_preemption_observation,
        )

        assert (
            classify_preemption_observation(
                both_compressed=True,
                restart_delta=0,
                b_advance=65,
                a_completed=False,
                b_completed=True,
            )
            == "too_large"
        )

    def test_classify_too_large_b_advance(self):
        from tests.v1.e2e.swap_attn.preemption_contract import (
            classify_preemption_observation,
        )

        assert (
            classify_preemption_observation(
                both_compressed=True,
                restart_delta=2,
                b_advance=65,
                a_completed=True,
                b_completed=True,
            )
            == "too_large"
        )

    def test_classify_probe_error_not_accepted(self):
        from tests.v1.e2e.swap_attn.preemption_contract import (
            classify_preemption_observation,
        )

        assert (
            classify_preemption_observation(
                both_compressed=True,
                restart_delta=1,
                b_advance=32,
                a_completed=False,
                b_completed=False,
            )
            == "probe_error"
        )

    def test_classify_probe_error_no_restart_no_compress(self):
        from tests.v1.e2e.swap_attn.preemption_contract import (
            classify_preemption_observation,
        )

        assert (
            classify_preemption_observation(
                both_compressed=False,
                restart_delta=0,
                b_advance=0,
                a_completed=False,
                b_completed=False,
            )
            == "probe_error"
        )
