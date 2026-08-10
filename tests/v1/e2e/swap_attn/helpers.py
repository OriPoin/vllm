# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SwapAttention E2E shared helpers.

Provides deterministic exact-length prompt generation, condition polling,
snapshot collection, and a CLI for generating the checked-in seed fixture.
"""

import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.v1.e2e.swap_attn.conftest import (
    _check_hardware_prerequisites,
    resolve_model_path,
    swap_attention_config,
)
from vllm.v1.metrics.reader import (
    Counter,
    Gauge,
    Histogram,
    Metric,
    get_metrics_snapshot,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_MODEL_PATH = WORKSPACE_ROOT / "Model" / "Qwen3-0.6B"

SEED_SIZE = 256
SEED_MIN_ID = 1000

_CACHED_SEED: list[int] | None = None


def _load_tokenizer(model_path: Path | None = None):
    from transformers import AutoTokenizer

    path = model_path or DEFAULT_MODEL_PATH
    return AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)


# ---------------------------------------------------------------------------
#  Golden identity validation
# ---------------------------------------------------------------------------


def validate_golden_identity(
    golden: dict, model_path: Path, seed_path: Path, repo_root: Path
) -> None:
    """Verify golden identity fingerprints match current computed values.

    Raises ``AssertionError`` with exact diff information on any mismatch.
    """
    from tests.v1.e2e.swap_attn.golden.identity import (
        compute_code_fingerprint,
        compute_model_fingerprint,
        compute_seed_fingerprint,
    )

    model_fingerprint = compute_model_fingerprint(model_path)
    assert golden["model_sha256"] == model_fingerprint, (
        f"model_sha256 mismatch:\n"
        f"  golden:  {golden['model_sha256']}\n"
        f"  current: {model_fingerprint}"
    )

    seed_fingerprint = compute_seed_fingerprint(seed_path)
    assert golden["seed_sha256"] == seed_fingerprint, (
        f"seed_sha256 mismatch:\n"
        f"  golden:  {golden['seed_sha256']}\n"
        f"  current: {seed_fingerprint}"
    )

    code_fingerprint = compute_code_fingerprint(repo_root)
    assert golden["code_fingerprint"] == code_fingerprint, (
        f"code_fingerprint mismatch:\n"
        f"  golden:  {golden['code_fingerprint']}\n"
        f"  current: {code_fingerprint}"
    )


# ---------------------------------------------------------------------------
#  Seed generation & verification
# ---------------------------------------------------------------------------


def _generate_seed_token_ids(tokenizer) -> list[int]:
    special = set(tokenizer.all_special_ids)
    ids = []
    for i in range(tokenizer.vocab_size):
        if i >= SEED_MIN_ID and i not in special:
            ids.append(i)
            if len(ids) >= SEED_SIZE:
                break
    if len(ids) < SEED_SIZE:
        raise RuntimeError(f"Only {len(ids)} seed candidates found; need {SEED_SIZE}")
    return ids


def _compute_tokenizer_sha256(model_path: Path) -> str:
    tokenizer_json = (model_path / "tokenizer.json").read_bytes()
    return hashlib.sha256(tokenizer_json).hexdigest()


def _compute_payload_sha256(payload: dict) -> str:
    pre = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(pre, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_seed(output_path: Path) -> Path:
    """Generate the seed fixture and write it atomically."""
    model_path = DEFAULT_MODEL_PATH
    tokenizer = _load_tokenizer(model_path)
    token_ids = _generate_seed_token_ids(tokenizer)
    tokenizer_sha256 = _compute_tokenizer_sha256(model_path)

    payload = {
        "model": "Qwen3-0.6B",
        "tokenizer_sha256": tokenizer_sha256,
        "token_ids": token_ids,
    }
    sha256 = _compute_payload_sha256(payload)
    payload["sha256"] = sha256

    tmp = output_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.rename(output_path)
    return output_path


def load_seed(model_path: Path | None = None) -> dict:
    """Load and verify the checked-in seed fixture.

    Raises ``AssertionError`` on any hash mismatch.
    """
    seed_path = Path(__file__).parent / "data" / "qwen3_prompt_seed.json"
    data = json.loads(seed_path.read_text(encoding="utf-8"))

    assert data["model"] == "Qwen3-0.6B", f"unexpected model: {data['model']}"

    mp = model_path or DEFAULT_MODEL_PATH
    expected_tok_sha = _compute_tokenizer_sha256(mp)
    assert data["tokenizer_sha256"] == expected_tok_sha, (
        f"tokenizer_sha256 mismatch: "
        f"file={data['tokenizer_sha256']} "
        f"computed={expected_tok_sha}"
    )

    expected_payload_sha = _compute_payload_sha256(data)
    assert data["sha256"] == expected_payload_sha, (
        f"sha256 mismatch: file={data['sha256']} computed={expected_payload_sha}"
    )

    assert len(data["token_ids"]) == SEED_SIZE
    assert len(set(data["token_ids"])) == SEED_SIZE
    for tid in data["token_ids"]:
        assert isinstance(tid, int)
        assert tid >= SEED_MIN_ID

    return data


def get_seed_token_ids(model_path: Path | None = None) -> list[int]:
    """Return the 256 verified seed token IDs (cached)."""
    global _CACHED_SEED
    if _CACHED_SEED is not None:
        return _CACHED_SEED
    data = load_seed(model_path)
    _CACHED_SEED = data["token_ids"]
    return _CACHED_SEED


# ---------------------------------------------------------------------------
#  Exact-length prompts
# ---------------------------------------------------------------------------

_NON_SPECIAL_SEED: list[int] | None = None


def _get_non_special_seed_entries() -> list[int]:
    """Return seed entries guaranteed not to be special tokens."""
    global _NON_SPECIAL_SEED
    if _NON_SPECIAL_SEED is not None:
        return _NON_SPECIAL_SEED
    tokenizer = _load_tokenizer()
    special = set(tokenizer.all_special_ids)
    seed = get_seed_token_ids()
    _NON_SPECIAL_SEED = [tid for tid in seed if tid not in special]
    if len(_NON_SPECIAL_SEED) < 16:
        raise RuntimeError(f"Only {len(_NON_SPECIAL_SEED)} non-special seed entries")
    return _NON_SPECIAL_SEED


def exact_prompt_token_ids(length: int, identity: int = 0) -> list[int]:
    """Return a deterministic prompt of exactly *length* token IDs.

    For ``identity=0`` the prompt repeats the verified seed. For nonzero
    *identity* the final four tokens are replaced with four deterministic
    non-special seed entries while preserving the length.

    Args:
        length: Desired prompt length in tokens.
        identity: Ordinal modifier for prompt variance.

    Returns:
        A list of exactly *length* token IDs.
    """
    seed = get_seed_token_ids()
    full_repeats = length // len(seed)
    remainder = length % len(seed)
    prompt = seed * full_repeats + seed[:remainder]

    if identity != 0:
        non_special = _get_non_special_seed_entries()
        offset = (identity - 1) % (len(non_special) - 4)
        replacements = non_special[offset : offset + 4]
        prompt[-4:] = replacements

    assert len(prompt) == length
    return prompt


# ---------------------------------------------------------------------------
#  Condition wait
# ---------------------------------------------------------------------------


def wait_for_condition(
    description: str,
    probe,
    predicate,
    timeout_s: float = 600,
) -> object:
    """Poll *probe()* until *predicate(value)* is truthy.

    Uses bounded exponential backoff from 10 ms to 250 ms. On timeout,
    includes the last worker and metric snapshots in the assertion error.

    Args:
        description: Human-readable label for the waited-on condition.
        probe: Zero-argument callable returning the subject.
        predicate: Callable ``(probe_value) -> bool``.
        timeout_s: Maximum wait time in seconds.

    Returns:
        The truthy *predicate* return value.
    """
    deadline = time.monotonic() + timeout_s
    backoff = 0.01
    last_value = None
    last_worker = None
    last_metrics = None
    while time.monotonic() < deadline:
        value = probe()
        result = predicate(value)
        if result:
            return result
        last_value = value
        last_worker = worker_snapshot(None)
        last_metrics = get_metrics_snapshot()
        time.sleep(min(backoff, deadline - time.monotonic()))
        backoff = min(backoff * 1.5, 0.250)
    raise AssertionError(
        f"Timed out waiting for condition: {description}\n"
        f"last probe value: {last_value!r}\n"
        f"last worker snapshot: {last_worker}\n"
        f"last metric count: {len(last_metrics)}"
    )


# ---------------------------------------------------------------------------
#  Snapshot helpers
# ---------------------------------------------------------------------------


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def speculative_generate(
    model_path: Path,
    prompt_ids: list[int],
    max_tokens: int,
    backend: str | None,
    spec_config: dict | None,
    snapshot: bool = False,
    trace: bool = False,
):
    """Run one greedy generation with the selected L3 backend.

    Mirrors ``_generate`` in ``test_cpu_l3_parity.py``: V2 model runner,
    float16, enforce_eager, gpu_memory_utilization 0.70, max_model_len
    16384, max_num_seqs 8, no prefix cache, SwapAttention metrics on, and
    ``async_scheduling`` at its V2 default of False.

    Args:
        model_path: Resolved model directory.
        prompt_ids: Exact prompt token IDs.
        max_tokens: Maximum output tokens (ignore_eos=True).
        backend: L3 backend ("gpu_sync"/"cpu_sync"/"gpu_async"/"cpu_async")
            or None for native full-paged attention.
        spec_config: ``swapatt_self`` speculative config dict, or None.
        snapshot: Return ``(token_ids, worker_snapshot)`` when true.
        trace: Return a dict with ``token_ids``, ``trace`` (the committed
            round-trace rows carried by the worker snapshot), and
            ``proposal_lengths``/``first_trigger_steps`` for the request's
            own rounds (the highest request generation, which excludes the
            engine warmup batch).

    Returns:
        Token IDs, the ``(token_ids, snapshot)`` tuple when *snapshot*, or
        the trace dict when *trace*.
    """
    _check_hardware_prerequisites()
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    from vllm import LLM, SamplingParams

    kwargs: dict[str, Any] = {
        "model": str(model_path),
        "dtype": "float16",
        "enforce_eager": True,
        "gpu_memory_utilization": 0.70,
        "max_model_len": 16384,
        "max_num_seqs": 8,
        "enable_prefix_caching": False,
        "swap_attention_metrics": True,
    }
    if spec_config is not None or backend is not None:
        kwargs["attention_config"] = swap_attention_config(
            "full", speculative_config=spec_config
        )
        if backend is not None:
            kwargs["attention_config"] = {
                **kwargs["attention_config"],
                "swap_l3_backend": backend,
            }
    if spec_config is not None:
        kwargs["speculative_config"] = spec_config
    llm = LLM(**kwargs)
    try:
        output = llm.generate(
            [{"prompt_token_ids": prompt_ids}],
            SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True),
            use_tqdm=False,
        )[0]
        token_ids = list(output.outputs[0].token_ids)
        snap = worker_snapshot(llm) if (snapshot or trace) else None
        if not trace:
            if not snapshot:
                return token_ids
            return token_ids, snap
        rows = list(snap.get("trace", [])) if snap else []
        if rows:
            max_generation = max(int(row["request_generation"]) for row in rows)
            request_rows = [
                row for row in rows if int(row["request_generation"]) == max_generation
            ]
            # Logical round order, not ring order: the tail direct-target
            # rounds may publish in a backend-dependent interleaving.
            request_rows.sort(key=lambda row: int(row["round_id"]))
        else:
            request_rows = []
        return {
            "token_ids": token_ids,
            "trace": rows,
            "proposal_lengths": [int(row["proposal_length"]) for row in request_rows],
            "first_trigger_steps": [
                int(row["first_trigger_step"]) for row in request_rows
            ],
            "snapshot": snap,
        }
    finally:
        del llm
        monkeypatch.undo()
        _cleanup()


def worker_snapshot(engine) -> dict[str, object] | None:
    """Return the SwapAttention runtime snapshot from the engine's worker.

    Returns ``None`` when no engine is available (pure-helper call).
    """
    if engine is None:
        return None
    try:
        results = engine.llm_engine.collective_rpc("get_swap_attention_snapshot")
        if results:
            return results[0]
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
#  cpu_async lifecycle scenarios (parent design §17.4)
# ---------------------------------------------------------------------------

#: Per-scenario generation profiles for the 18 lifecycle scenarios
#: (spec §17.4; scenario names are fixed by the Task 10 gate). Every profile
#: runs on ``cpu_async`` with ``swapatt_self``; the default shape is the
#: exact-coverage 512-prompt/128-output K=4 profile. ``requests`` gives one
#: (prompt_length, identity, max_tokens) tuple per concurrent request, and
#: ``waves`` repeats the batch sequentially to exercise slot reuse.
LIFECYCLE_SCENARIO_PROFILES: dict[str, dict[str, Any]] = {
    "exact_coverage_sync_parity": {"prompt_len": 512, "max_tokens": 128, "k": 4},
    "exact_coverage_async_parity_no_custom_kv": {
        "prompt_len": 512,
        "max_tokens": 128,
        "k": 4,
    },
    "final_prefill_before_first_propose_all_drafts_accepted": {
        "prompt_len": 512,
        "max_tokens": 128,
        "k": 4,
    },
    "first_draft_rejection": {"prompt_len": 512, "max_tokens": 128, "k": 4},
    "partial_prefix_acceptance": {"prompt_len": 512, "max_tokens": 128, "k": 4},
    "all_drafts_accepted_bonus_output": {
        "prompt_len": 512,
        "max_tokens": 128,
        "k": 4,
    },
    "repeated_speculative_rounds": {
        "prompt_len": 512,
        "max_tokens": 128,
        "k": 4,
    },
    "chunked_final_prefill_bootstrap_16k": {
        "prompt_len": 16384,
        "max_tokens": 8,
        "k": 4,
        "max_num_seqs": 1,
        "max_model_len": 32768,
        "max_num_batched_tokens": 4096,
    },
    "mixed_prefill_decode_batch": {
        "prompt_len": 2048,
        "max_tokens": 8,
        "k": 4,
        "max_num_seqs": 2,
        "requests": [(4096, 1, 32), (2048, 2, 8)],
    },
    "sixteen_concurrent_requests": {
        "prompt_len": 192,
        "max_tokens": 8,
        "k": 4,
        "max_num_seqs": 16,
        "requests": [(192 + 16 * i, i + 1, 8) for i in range(16)],
    },
    "request_finish_at_round_boundary": {
        "prompt_len": 512,
        "max_tokens": 8,
        "k": 4,
    },
    "step_abort_rollback": {"prompt_len": 512, "max_tokens": 16, "k": 1},
    "forced_preemption_and_rebuild": {
        "prompt_len": 2048,
        "max_tokens": 16,
        "k": 4,
        "max_num_seqs": 2,
        "requests": [(2048, 1, 128), (2048, 2, 8)],
        "num_gpu_blocks_override": 512,
        "block_size": 16,
        "max_model_len": 2304,
        "scheduling_policy": "priority",
        "priorities": [10, 0],
    },
    "remove_and_slot_reuse_queued_cpu_task": {
        "prompt_len": 512,
        "max_tokens": 32,
        "k": 4,
        "waves": 3,
    },
    "remove_and_slot_reuse_completed_late_publication": {
        "prompt_len": 512,
        "max_tokens": 32,
        "k": 4,
        "waves": 3,
    },
    # Parent design scenario 16 ("injected CPU worker exception and
    # timeout"): the fault-injection evidence is unit-level (the pool poison
    # and the strict-barrier abort/timeout paths, see
    # test_cpu_partial_attention.py and test_cpu_async_draft.py), because an
    # injected fault fails the engine closed by design and cannot complete a
    # real E2E generation. This E2E leg runs the healthy cpu_async path and
    # the lifecycle gate asserts the fail-closed counters stayed at zero.
    "cpu_worker_fault_fail_closed": {
        "prompt_len": 512,
        "max_tokens": 64,
        "k": 4,
    },
    "compressed_streaming_continuation_cache_group_isolation": {
        "prompt_len": 1024,
        "max_tokens": 64,
        "k": 4,
    },
    "exact_1024_token_decode_stress_clean_shutdown": {
        "prompt_len": 512,
        "max_tokens": 1024,
        "k": 4,
    },
}

DEFAULT_LIFECYCLE_K = 4


def run_lifecycle_scenario(scenario: str, model_path: Path | None = None) -> dict:
    """Run one cpu_async lifecycle scenario and return its gate evidence.

    Returns ``{"ok": True, "snapshot": ..., "token_ids": [...]}``; any
    engine or generation failure propagates as an exception so the gate
    test fails loudly. The worker snapshot is taken after every request
    finishes so ``live_counts`` must be all zeros.
    """
    _check_hardware_prerequisites()
    profile = LIFECYCLE_SCENARIO_PROFILES.get(scenario)
    if profile is None:
        raise ValueError(f"unknown lifecycle scenario: {scenario}")
    resolved_model = model_path or resolve_model_path()
    k = int(profile.get("k", DEFAULT_LIFECYCLE_K))
    spec_config = {
        "method": "swapatt_self",
        "num_speculative_tokens": k,
        "draft_sample_method": "greedy",
    }
    requests = profile.get("requests")
    waves = int(profile.get("waves", 1))
    priorities = profile.get("priorities")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    from vllm import LLM, SamplingParams

    kwargs: dict[str, Any] = {
        "model": str(resolved_model),
        "dtype": "float16",
        "enforce_eager": True,
        "gpu_memory_utilization": 0.70,
        "max_model_len": profile.get("max_model_len", 16384),
        "max_num_seqs": profile.get("max_num_seqs", 8),
        "enable_prefix_caching": False,
        "attention_config": {
            **swap_attention_config("full", speculative_config=spec_config),
            "swap_l3_backend": "cpu_async",
        },
        "speculative_config": spec_config,
        "swap_attention_metrics": True,
    }
    for key in (
        "max_num_batched_tokens",
        "num_gpu_blocks_override",
        "block_size",
        "scheduling_policy",
    ):
        if key in profile:
            kwargs[key] = profile[key]
    if requests is None:
        requests = [
            (
                int(profile["prompt_len"]),
                1,
                int(profile["max_tokens"]),
            )
        ]
    llm = LLM(**kwargs)
    token_ids: list[int] = []
    try:
        for wave in range(waves):
            prompts = []
            for prompt_len, identity, max_tokens in requests:
                params = SamplingParams(
                    temperature=0,
                    max_tokens=max_tokens,
                    ignore_eos=True,
                )
                if priorities is not None:
                    params.priority = priorities[len(prompts)]
                prompts.append(
                    (
                        {
                            "prompt_token_ids": exact_prompt_token_ids(
                                prompt_len, identity=identity + wave * 100
                            )
                        },
                        params,
                    )
                )
            outputs = llm.generate(
                [prompt for prompt, _ in prompts],
                [params for _, params in prompts],
                use_tqdm=False,
            )
            for output in outputs:
                token_ids.extend(output.outputs[0].token_ids)
        snap = worker_snapshot(llm)
        return {
            "ok": True,
            "snapshot": snap,
            "token_ids": token_ids,
        }
    finally:
        del llm
        monkeypatch.undo()
        _cleanup()


def metric_snapshot(name: str, labels: dict[str, str] | None = None) -> list[Metric]:
    """Return Prometheus metrics matching *name* and optional *labels*."""
    all_metrics = get_metrics_snapshot()
    if labels is None:
        return [m for m in all_metrics if m.name == name]
    return [
        m
        for m in all_metrics
        if m.name == name and all(m.labels.get(k) == v for k, v in labels.items())
    ]


# ---------------------------------------------------------------------------
#  ScenarioRecorder — machine-readable E2E evidence
# ---------------------------------------------------------------------------


class ScenarioRecorder:
    """Collects per-test stats for formal P5.5 launcher audit.

    The fixture writes an atomic ``stats.json`` on teardown regardless of
    pass/fail.  Call record methods from the test body.
    """

    def __init__(self, scenario_key: str, scenario_id: str, nodeid: str):
        self.record: dict = {
            "scenario_id": scenario_id,
            "scenario_key": scenario_key,
            "status": "running",
            "before_worker": None,
            "after_worker": None,
            "before_metrics": None,
            "after_metrics": None,
            "deltas": {},
            "output_token_ids": None,
            "golden_key": None,
            "golden_match": None,
            "final_resources": None,
            "failure": None,
        }

    # ------------------------------------------------------------------
    #  Public helpers
    # ------------------------------------------------------------------

    def record_before(self, worker_snap: dict | None, metrics_snap: list) -> None:
        self.record["before_worker"] = worker_snap
        self.record["before_metrics"] = [self._metric_to_dict(m) for m in metrics_snap]

    def record_after(self, worker_snap: dict | None, metrics_snap: list) -> None:
        self.record["after_worker"] = worker_snap
        self.record["after_metrics"] = [self._metric_to_dict(m) for m in metrics_snap]
        self._compute_deltas()

    def record_output(self, token_ids: list[int]) -> None:
        self.record["output_token_ids"] = list(token_ids)

    def record_final_resources(
        self, active_slots: int, compressed_slots: int, free_blocks: int
    ) -> None:
        self.record["final_resources"] = {
            "active_slots": int(active_slots),
            "compressed_slots": int(compressed_slots),
            "current_free_blocks": int(free_blocks),
        }

    def record_golden_comparison(
        self,
        golden_key: str,
        expected_ids: list[int] | None,
        got_ids: list[int] | None,
    ) -> None:
        self.record["golden_key"] = golden_key
        if expected_ids is not None and got_ids is not None:
            self.record["golden_match"] = expected_ids == got_ids
        else:
            self.record["golden_match"] = None

    def record_failure(self, message: str) -> None:
        self.record["failure"] = message

    # ------------------------------------------------------------------
    #  Internal
    # ------------------------------------------------------------------

    def _compute_deltas(self) -> None:
        before_w = self.record.get("before_worker") or {}
        after_w = self.record.get("after_worker") or {}
        before_counters = before_w.get("counters", {})
        after_counters = after_w.get("counters", {})
        all_counter_keys = set(before_counters or {}) | set(after_counters or {})
        for ck in sorted(all_counter_keys):
            bv = before_counters.get(ck, 0)
            av = after_counters.get(ck, 0)
            delta = av - bv
            if delta != 0:
                self.record["deltas"][ck] = delta

        before_metrics = self.record.get("before_metrics") or []
        after_metrics = self.record.get("after_metrics") or []
        bm_by_name: dict[str, dict] = {m["name"]: m for m in before_metrics}
        for am in after_metrics:
            name = am["name"]
            bm = bm_by_name.get(name)
            bv = bm["value"] if bm else 0
            av = am["value"]
            try:
                delta = av - bv
            except (TypeError, ValueError):
                continue
            if delta != 0:
                self.record["deltas"][f"metric:{name}"] = delta

    @staticmethod
    def _metric_to_dict(m) -> dict:
        d: dict = {
            "name": m.name,
            "labels": dict(m.labels) if getattr(m, "labels", None) else {},
        }
        if isinstance(m, (Counter, Gauge)):
            d["value"] = int(m.value) if isinstance(m.value, float) else m.value
        elif isinstance(m, Histogram):
            d["value"] = getattr(m, "_sum", getattr(m, "sum", {}))
        else:
            d["value"] = getattr(m, "value", None)
        return d


# ---------------------------------------------------------------------------
#  CLI: --write-seed
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write-seed",
        type=str,
        help="Generate the seed fixture and write it to the given path.",
    )
    args = parser.parse_args()
    if args.write_seed:
        dest = write_seed(Path(args.write_seed))
        print(f"Seed fixture written to {dest}")
    else:
        parser.print_usage()
