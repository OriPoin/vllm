# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU L3 parity and repeatability tests (not part of swapatt_e2e).

These tests use real-model generation and require GPU.
"""

import pytest
import torch

from vllm import LLM, SamplingParams

from tests.v1.e2e.swap_attn.conftest import (
    _check_hardware_prerequisites,
    resolve_model_path,
    swap_attention_config,
)
from tests.v1.e2e.swap_attn.helpers import (
    exact_prompt_token_ids,
    worker_snapshot,
)


def _cleanup():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _generate(model_path, backend, prompt_len=2048, max_tokens=256):
    _check_hardware_prerequisites()
    llm = LLM(
        model=str(model_path),
        dtype="float16",
        enforce_eager=True,
        gpu_memory_utilization=0.70,
        max_model_len=16384,
        enable_prefix_caching=False,
        attention_config={
            **swap_attention_config("full"),
            "swap_l3_backend": backend,
        },
        swap_attention_metrics=True,
    )
    try:
        prompt_ids = exact_prompt_token_ids(prompt_len)
        output = llm.generate(
            [{"prompt_token_ids": prompt_ids}],
            SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True),
            use_tqdm=False,
        )[0]
        token_ids = list(output.outputs[0].token_ids)
        snapshot = worker_snapshot(llm)
        assert snapshot is not None
        return token_ids, snapshot
    finally:
        llm.shutdown()
        del llm
        _cleanup()


@pytest.mark.cpu_l3_e2e
def test_cpu_sync_async_token_parity_and_repeatability():
    """cpu_sync and cpu_async must produce identical token IDs."""
    model_path = resolve_model_path()

    sync_ids, _ = _generate(model_path, "cpu_sync")
    async_runs = [_generate(model_path, "cpu_async")[0] for _ in range(3)]

    assert len(sync_ids) == 256, f"expected 256 tokens, got {len(sync_ids)}"
    for i, ids in enumerate(async_runs):
        assert ids == sync_ids, f"cpu_async run {i} diverged from cpu_sync"
