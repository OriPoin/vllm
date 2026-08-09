# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-coverage token parity gates (cpu_l3_e2e sync pair + swapatt_e2e gpu_async).

These tests use real-model generation and require GPU. Each engine runs a
512-token history followed by 128 direct target inputs, which stays below the
L1+L2+L3 capacity ``128+256+512=896``; the gates therefore exercise exact
split-target attention coverage rather than the retention policy. ``gpu_sync``
and ``cpu_sync`` must emit exactly the same 128 greedy token IDs, and the CPU
snapshot must show nonzero query/partial transfers, zero complete-L3
transfers, and a resolved CPU worker topology.
"""

import pytest
import torch

from tests.v1.e2e.swap_attn.conftest import (
    _check_hardware_prerequisites,
    resolve_model_path,
    swap_attention_config,
)
from tests.v1.e2e.swap_attn.helpers import (
    exact_prompt_token_ids,
    speculative_generate,
    worker_snapshot,
)
from vllm import LLM, SamplingParams

PROMPT_LEN = 512
MAX_TOKENS = 128


def _spec_config(k: int) -> dict:
    return {
        "method": "swapatt_self",
        "num_speculative_tokens": k,
        "draft_sample_method": "greedy",
    }


def _cleanup():
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _generate(model_path, backend):
    _check_hardware_prerequisites()
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    llm = LLM(
        model=str(model_path),
        dtype="float16",
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=16384,
        max_num_seqs=8,
        enable_prefix_caching=False,
        attention_config={
            **swap_attention_config("full"),
            "swap_l3_backend": backend,
        },
        swap_attention_metrics=True,
    )
    try:
        prompt_ids = exact_prompt_token_ids(PROMPT_LEN)
        output = llm.generate(
            [{"prompt_token_ids": prompt_ids}],
            SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True),
            use_tqdm=False,
        )[0]
        token_ids = list(output.outputs[0].token_ids)
        snapshot = worker_snapshot(llm)
        assert snapshot is not None
        return token_ids, snapshot
    finally:
        del llm
        monkeypatch.undo()
        _cleanup()


@pytest.mark.cpu_l3_e2e
def test_cpu_sync_gpu_sync_exact_token_parity():
    """gpu_sync and cpu_sync must produce exactly identical token IDs."""
    model_path = resolve_model_path()

    gpu_ids, _ = _generate(model_path, "gpu_sync")
    cpu_ids, cpu_snapshot = _generate(model_path, "cpu_sync")

    assert len(gpu_ids) == MAX_TOKENS, (
        f"expected {MAX_TOKENS} gpu_sync tokens, got {len(gpu_ids)}"
    )
    assert cpu_ids == gpu_ids, "cpu_sync diverged from gpu_sync"
    assert cpu_snapshot["l3_backend"] == "cpu_sync"
    assert cpu_snapshot["complete_l3_transfer_bytes"] == 0, (
        "cpu_sync must never transfer complete L3 K/V, got "
        f"{cpu_snapshot['complete_l3_transfer_bytes']}"
    )
    assert cpu_snapshot["target_query_d2h_bytes"] > 0
    assert cpu_snapshot["partial_result_h2d_bytes"] > 0
    assert cpu_snapshot["resolved_cpu_threads"] >= 1
    assert cpu_snapshot["resolved_cpu_ids"]
    assert cpu_snapshot["active_slots"] == 0


@pytest.mark.swapatt_e2e
def test_gpu_async_sync_and_native_exact_token_parity():
    """gpu_async (swapatt_self K=4) must match gpu_sync and native full
    paged attention token for token under exact coverage (spec 16.1/21.5).

    cpu_async joins the matrix in Subproject D; the four-backend sync pair
    is gated by ``test_cpu_sync_gpu_sync_exact_token_parity``.
    """
    model_path = resolve_model_path()
    prompt_ids = exact_prompt_token_ids(PROMPT_LEN)

    async_ids, async_snapshot = speculative_generate(
        model_path,
        prompt_ids,
        MAX_TOKENS,
        "gpu_async",
        _spec_config(4),
        snapshot=True,
    )
    sync_ids, _ = speculative_generate(
        model_path, prompt_ids, MAX_TOKENS, "gpu_sync", None, snapshot=True
    )
    native_ids = speculative_generate(model_path, prompt_ids, MAX_TOKENS, None, None)

    assert len(async_ids) == MAX_TOKENS, (
        f"expected {MAX_TOKENS} gpu_async tokens, got {len(async_ids)}"
    )
    assert async_ids == sync_ids == native_ids, (
        "gpu_async diverged from gpu_sync/native under exact coverage"
    )
    assert async_snapshot is not None
    assert async_snapshot["l3_backend"] == "gpu_async"
    assert async_snapshot["custom_draft_target_kv_blocks"] == 0
    assert async_snapshot["active_slots"] == 0


@pytest.mark.swapatt_e2e
def test_cpu_async_sync_and_native_exact_token_parity():
    """cpu_async (swapatt_self K=4) joins the exact-coverage parity matrix.

    The Subproject D pairwise gate (``test_cpu_async_parity.py``) compares
    ``cpu_async`` against ``gpu_async``; this leg adds the sync and native
    references so all four backends and full paged attention agree token
    for token under exact coverage (spec §16.1/§21.5).
    """
    model_path = resolve_model_path()
    prompt_ids = exact_prompt_token_ids(PROMPT_LEN)

    async_ids, async_snapshot = speculative_generate(
        model_path,
        prompt_ids,
        MAX_TOKENS,
        "cpu_async",
        _spec_config(4),
        snapshot=True,
    )
    sync_ids, _ = speculative_generate(
        model_path, prompt_ids, MAX_TOKENS, "gpu_sync", None, snapshot=True
    )
    native_ids = speculative_generate(model_path, prompt_ids, MAX_TOKENS, None, None)

    assert len(async_ids) == MAX_TOKENS, (
        f"expected {MAX_TOKENS} cpu_async tokens, got {len(async_ids)}"
    )
    assert async_ids == sync_ids == native_ids, (
        "cpu_async diverged from gpu_sync/native under exact coverage"
    )
    assert async_snapshot is not None
    assert async_snapshot["l3_backend"] == "cpu_async"
    assert async_snapshot["custom_draft_target_kv_blocks"] == 0
    assert async_snapshot["complete_l3_transfer_bytes"] == 0
    assert async_snapshot["active_slots"] == 0
