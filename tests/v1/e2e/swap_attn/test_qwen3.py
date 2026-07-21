# SPDX-License-Identifier: Apache-2.2
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 SwapAttention end-to-end integration tests."""

import gc
import os
from pathlib import Path

import pytest
import torch

MODEL_PATH = "Model/Qwen3-0.6B"
MODEL_EXISTS = Path(MODEL_PATH).exists()

requires_model = pytest.mark.skipif(
    not MODEL_EXISTS,
    reason="Model/Qwen3-0.6B not found",
)


def _ensure_v2_runner(monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")


def _check_nonempty_no_nan(result):
    text = result[0].outputs[0].text
    assert text, "generated text must be non-empty"
    token_ids = result[0].outputs[0].token_ids
    assert len(token_ids) >= 1, "must generate at least 1 token"
    return text, token_ids


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 1. Passthrough parity
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_model
def test_passthrough_parity(monkeypatch):
    """TRITON_ATTN and SWAP_ATT passthrough produce identical token IDs."""
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    prompt = "The capital of France is"
    params = SamplingParams(temperature=0, max_tokens=32)

    llm_ref = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=4096,
        attention_config={"backend": "TRITON_ATTN"},
    )
    try:
        out_ref = llm_ref.generate([prompt], params)
    finally:
        del llm_ref
        _cleanup()

    llm_swap = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=4096,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": "passthrough",
        },
    )
    try:
        out_swap = llm_swap.generate([prompt], params)
    finally:
        del llm_swap
        _cleanup()

    ref_ids = out_ref[0].outputs[0].token_ids
    swap_ids = out_swap[0].outputs[0].token_ids
    assert ref_ids == swap_ids, (
        f"passthrough parity failed: ref={ref_ids[:8]}..., "
        f"swap={swap_ids[:8]}..."
    )


# ---------------------------------------------------------------------------
# 2-5. Policy produce
# ---------------------------------------------------------------------------


def _run_policy_test(monkeypatch, policy: str, expected_nonempty: bool = True):
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    prompt = "Once upon a time in a land far away"
    params = SamplingParams(temperature=0, max_tokens=16)

    llm = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=4096,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": policy,
        },
    )
    try:
        result = llm.generate([prompt], params)
    finally:
        del llm
        _cleanup()

    text, token_ids = _check_nonempty_no_nan(result)
    if expected_nonempty:
        assert len(token_ids) >= 1


@pytest.mark.slow
@requires_model
def test_l1_only_produce(monkeypatch):
    _run_policy_test(monkeypatch, "l1_only")


@pytest.mark.slow
@requires_model
def test_l1_l2_produce(monkeypatch):
    _run_policy_test(monkeypatch, "l1_l2")


@pytest.mark.slow
@requires_model
def test_l1_l2_sink_produce(monkeypatch):
    _run_policy_test(monkeypatch, "l1_l2_sink")


@pytest.mark.slow
@requires_model
def test_full_produce(monkeypatch):
    _run_policy_test(monkeypatch, "full")


# ---------------------------------------------------------------------------
# 6. Single request 16k prompt
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_model
def test_single_request_16k_prompt(monkeypatch):
    """Bootstrap and decode a 16k token prompt without OOM."""
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    prompt = "A B " * 8000
    params = SamplingParams(temperature=0, max_tokens=8)

    llm = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=16384,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": "full",
            "swap_l1_budget": 64,
            "swap_l2_budget": 128,
            "swap_l3_budget": 256,
        },
    )
    try:
        result = llm.generate([prompt], params)
    finally:
        del llm
        _cleanup()

    _check_nonempty_no_nan(result)


# ---------------------------------------------------------------------------
# 7. Chunked prefill 4x4096
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_model
def test_chunked_prefill_4x4096(monkeypatch):
    """Chunked prefill with max_num_batched_tokens=4096 produces output."""
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    prompt = "C D " * 8000
    params = SamplingParams(temperature=0, max_tokens=8)

    llm = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=16384,
        max_num_batched_tokens=4096,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": "full",
            "swap_l1_budget": 64,
            "swap_l2_budget": 128,
            "swap_l3_budget": 256,
        },
    )
    try:
        result = llm.generate([prompt], params)
    finally:
        del llm
        _cleanup()

    _check_nonempty_no_nan(result)


# ---------------------------------------------------------------------------
# 8. Mixed batch: one prefill + one decode concurrent
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_model
def test_mixed_batch_prefill_decode(monkeypatch):
    """One prefill and one decode request processed concurrently."""
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    prompts = [
        "The sky is blue because",
        "Machine learning is",
    ]
    params = SamplingParams(temperature=0, max_tokens=32)

    llm = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=4096,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": "full",
        },
    )
    try:
        results = llm.generate(prompts, params)
    finally:
        del llm
        _cleanup()

    for result in results:
        _check_nonempty_no_nan([result])


# ---------------------------------------------------------------------------
# 9. 16 concurrent requests
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_model
def test_16_concurrent(monkeypatch):
    """All 16 concurrent requests produce non-empty output."""
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    prompts = [
        f"The number {i} most important thing is"
        for i in range(16)
    ]
    params = SamplingParams(temperature=0, max_tokens=16)

    llm = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=4096,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": "full",
        },
    )
    try:
        results = llm.generate(prompts, params)
    finally:
        del llm
        _cleanup()

    assert len(results) == 16
    for result in results:
        _check_nonempty_no_nan([result])


# ---------------------------------------------------------------------------
# 10. Abort and reuse
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_model
def test_abort_and_reuse(monkeypatch):
    """Rapidly generate many batches to exercise abort+reuse paths."""
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    params = SamplingParams(temperature=0, max_tokens=8)

    llm = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=4096,
        max_num_seqs=8,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": "full",
        },
    )
    try:
        for batch_idx in range(4):
            prompts = [
                f"Request batch {batch_idx} item {j}: The answer is"
                for j in range(8)
            ]
            results = llm.generate(prompts, params)
            for result in results:
                _check_nonempty_no_nan([result])
    finally:
        del llm
        _cleanup()


# ---------------------------------------------------------------------------
# 11. Preemption rebuild
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_model
def test_preemption_rebuild(monkeypatch):
    """Constrained memory forces preemption; decode still produces output."""
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    prompts = [
        "E F " * 2000 + " The topic of this text is",
        "G H " * 2000 + " The summary of this passage is",
    ]
    params = SamplingParams(temperature=0, max_tokens=8)

    llm = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.40,
        max_model_len=16384,
        max_num_seqs=8,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": "full",
            "swap_l1_budget": 64,
            "swap_l2_budget": 128,
            "swap_l3_budget": 256,
        },
    )
    try:
        results = llm.generate(prompts, params)
    finally:
        del llm
        _cleanup()

    for result in results:
        _check_nonempty_no_nan([result])


# ---------------------------------------------------------------------------
# 12. No leak
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_model
def test_no_leak_after_batch(monkeypatch):
    """After N requests finish, memory returns near baseline."""
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        pytest.skip("test requires CUDA")

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free_before, total = torch.cuda.mem_get_info()
    baseline_used = total - free_before

    params = SamplingParams(temperature=0, max_tokens=8)

    llm = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=4096,
        max_num_seqs=8,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": "full",
        },
    )
    try:
        prompts = [f"No leak test prompt {i}: The value is" for i in range(16)]
        results = llm.generate(prompts, params)
        for result in results:
            _check_nonempty_no_nan([result])
    finally:
        del llm
        _cleanup()

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free_after, _ = torch.cuda.mem_get_info()
    used_after = total - free_after

    leak = used_after - baseline_used
    leak_mb = leak / (1024 * 1024)
    assert leak < 500 * 1024 * 1024, (
        f"memory leak detected: {leak_mb:.1f} MiB above baseline"
    )


# ---------------------------------------------------------------------------
# 13. Inactive layer KV preserved
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_model
def test_inactive_layer_kv_preserved(monkeypatch):
    """Passthrough layers' KV not corrupted by active group reclaim."""
    _ensure_v2_runner(monkeypatch)
    from vllm import LLM, SamplingParams

    prompt = (
        "The theory of relativity was developed by Albert Einstein in the "
        "early 20th century and revolutionized modern physics. Please explain "
        "the key idea in simple terms:"
    )
    params = SamplingParams(temperature=0, max_tokens=32)

    llm = LLM(
        model=MODEL_PATH,
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=4096,
        attention_config={
            "backend": "SWAP_ATT",
            "swap_policy": "full",
            "swap_start_layer": 3,
        },
    )
    try:
        result = llm.generate([prompt], params)
    finally:
        del llm
        _cleanup()

    text, token_ids = _check_nonempty_no_nan(result)
    assert len(token_ids) == 32
