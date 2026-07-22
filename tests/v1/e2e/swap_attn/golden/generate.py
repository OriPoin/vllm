# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Manual golden-output generator for SwapAttention E2E scenarios.

Usage (from the vllm/ directory)::

    .venv/bin/python -m tests.v1.e2e.swap_attn.golden.generate \
        --model ../Model/Qwen3-0.6B \
        --output tests/v1/e2e/swap_attn/golden/qwen3_0_6b.json

The script refuses to overwrite an existing golden file unless ``--force``
is supplied. It never runs during pytest.

Output JSON schema
------------------

.. code-block:: json

    {
      "model_sha256": "...",
      "seed_sha256": "...",
      "engine_dtype": "float16",
      "generation_config": {
        "temperature": 0,
        "l1_budget": 32,
        "l2_budget": 64,
        "l3_budget": 96,
        "num_sink_tokens": 4,
        "block_size": 16,
        "max_model_len": 16384
      },
      "prompts": {
        "startup_passthrough": [...],
        "policy_l1_only": [...],
        ...
      },
      "outputs": {
        "startup_passthrough": [...],
        "policy_l1_only": [...],
        ...
      }
    }
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from vllm import LLM, SamplingParams

PROJECT_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_MODEL = PROJECT_ROOT / "Model" / "Qwen3-0.6B"

TEST_L1 = 32
TEST_L2 = 64
TEST_L3 = 96
TEST_SINK = 4
TEST_BLOCK = 16
MAX_MODEL_LEN = 16384
DECODE_TOKENS = 8

APPROVED_FILES = [
    "tests/v1/e2e/swap_attn/golden/generate.py",
    "tests/v1/e2e/swap_attn/golden/__init__.py",
    "tests/v1/e2e/swap_attn/conftest.py",
    "tests/v1/e2e/swap_attn/helpers.py",
    "tests/v1/e2e/swap_attn/data/qwen3_prompt_seed.json",
]

SCENARIO_KEYS = [
    "startup_passthrough",
    "policy_l1_only",
    "policy_l1_l2",
    "policy_l1_l2_sink",
    "policy_full",
    "policy_l1_only_short",
    "policy_l1_l2_short",
    "policy_l1_l2_sink_short",
    "policy_full_short",
    "exact_16k_chunked",
]


def _compute_model_sha256(model_path: Path) -> str:
    h = hashlib.sha256()
    for name in sorted(
        ["model.safetensors", "config.json", "generation_config.json",
         "tokenizer.json", "tokenizer_config.json"]
    ):
        data = (model_path / name).read_bytes()
        h.update(f"{name}:{len(data)}:".encode())
        h.update(data)
    return h.hexdigest()


def _compute_seed_sha256() -> str:
    seed_path = (
        Path(__file__).resolve().parent.parent / "data" / "qwen3_prompt_seed.json"
    )
    return hashlib.sha256(seed_path.read_bytes()).hexdigest()


def _compute_code_fingerprint() -> str:
    h = hashlib.sha256()
    for rel in sorted(APPROVED_FILES):
        path = PROJECT_ROOT / rel
        data = path.read_bytes()
        h.update(f"{rel}:{len(data)}:".encode())
        h.update(data)
    return h.hexdigest()


def _build_engine_kwargs(model_path: Path, policy: str, max_num_batched_tokens=None, max_model_len=None):
    kwargs = {
        "model": str(model_path),
        "dtype": "float16",
        "enforce_eager": True,
        "gpu_memory_utilization": 0.70,
        "max_model_len": max_model_len or MAX_MODEL_LEN,
        "max_num_seqs": 1,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "attention_config": {
            "backend": "SWAP_ATT",
            "swap_policy": policy,
            "swap_l1_budget": TEST_L1,
            "swap_l2_budget": TEST_L2,
            "swap_l3_budget": TEST_L3,
            "swap_num_sink_tokens": TEST_SINK,
        },
        "swap_attention_metrics": True,
    }
    if max_num_batched_tokens is not None:
        kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    return kwargs


def generate(args):
    output_path = Path(args.output).resolve()
    if output_path.exists() and not args.force:
        print(
            f"ERROR: {output_path} already exists. Use --force to overwrite.",
            file=sys.stderr,
        )
        sys.exit(1)

    model_path = Path(args.model).resolve()
    if not model_path.is_dir():
        print(f"ERROR: model path {model_path} does not exist.", file=sys.stderr)
        sys.exit(1)

    from tests.v1.e2e.swap_attn.helpers import exact_prompt_token_ids

    model_sha256 = _compute_model_sha256(model_path)
    seed_sha256 = _compute_seed_sha256()
    code_fingerprint = _compute_code_fingerprint()

    prompt_ids = {}

    # startup_passthrough: use SWAP_ATT passthrough output
    prompt_len_128 = exact_prompt_token_ids(128)
    prompt_len_8 = exact_prompt_token_ids(8)
    prompt_len_16k = exact_prompt_token_ids(16384)

    prompt_ids["startup_passthrough"] = list(prompt_len_128)
    for key in ["policy_l1_only", "policy_l1_l2", "policy_l1_l2_sink", "policy_full"]:
        prompt_ids[key] = list(prompt_len_128)
    for key in [
        "policy_l1_only_short", "policy_l1_l2_short",
        "policy_l1_l2_sink_short", "policy_full_short",
    ]:
        prompt_ids[key] = list(prompt_len_8)
    prompt_ids["exact_16k_chunked"] = list(prompt_len_16k)

    outputs = {}
    sampling = SamplingParams(temperature=0, max_tokens=DECODE_TOKENS, ignore_eos=True)

    # 1. startup_passthrough
    print("Generating: startup_passthrough (SWAP_ATT passthrough) ...")
    llm = LLM(**_build_engine_kwargs(model_path, "passthrough"))
    try:
        r = llm.generate({"prompt_token_ids": prompt_len_128}, sampling)
        outputs["startup_passthrough"] = list(r[0].outputs[0].token_ids)
    finally:
        del llm

    # 2. policy_l1_only
    print("Generating: policy_l1_only ...")
    llm = LLM(**_build_engine_kwargs(model_path, "l1_only"))
    try:
        r = llm.generate({"prompt_token_ids": prompt_len_128}, sampling)
        outputs["policy_l1_only"] = list(r[0].outputs[0].token_ids)
    finally:
        del llm

    # 3. policy_l1_l2
    print("Generating: policy_l1_l2 ...")
    llm = LLM(**_build_engine_kwargs(model_path, "l1_l2"))
    try:
        r = llm.generate({"prompt_token_ids": prompt_len_128}, sampling)
        outputs["policy_l1_l2"] = list(r[0].outputs[0].token_ids)
    finally:
        del llm

    # 4. policy_l1_l2_sink
    print("Generating: policy_l1_l2_sink ...")
    llm = LLM(**_build_engine_kwargs(model_path, "l1_l2_sink"))
    try:
        r = llm.generate({"prompt_token_ids": prompt_len_128}, sampling)
        outputs["policy_l1_l2_sink"] = list(r[0].outputs[0].token_ids)
    finally:
        del llm

    # 5. policy_full
    print("Generating: policy_full ...")
    llm = LLM(**_build_engine_kwargs(model_path, "full"))
    try:
        r = llm.generate({"prompt_token_ids": prompt_len_128}, sampling)
        outputs["policy_full"] = list(r[0].outputs[0].token_ids)
    finally:
        del llm

    # 6-9. Short-context variants
    for policy in ["l1_only", "l1_l2", "l1_l2_sink", "full"]:
        key = f"policy_{policy}_short"
        print(f"Generating: {key} ...")
        llm = LLM(**_build_engine_kwargs(model_path, policy))
        try:
            r = llm.generate({"prompt_token_ids": prompt_len_8}, sampling)
            outputs[key] = list(r[0].outputs[0].token_ids)
        finally:
            del llm

    # 10. exact_16k_chunked
    print("Generating: exact_16k_chunked ...")
    llm = LLM(**_build_engine_kwargs(
        model_path, "full", max_num_batched_tokens=4096, max_model_len=32768
    ))
    try:
        r = llm.generate(
            {"prompt_token_ids": prompt_len_16k},
            SamplingParams(temperature=0, max_tokens=DECODE_TOKENS, ignore_eos=True),
        )
        outputs["exact_16k_chunked"] = list(r[0].outputs[0].token_ids)
    finally:
        del llm

    # Build final payload
    payload = {
        "model_sha256": model_sha256,
        "seed_sha256": seed_sha256,
        "code_fingerprint": code_fingerprint,
        "change_reason": args.change_reason or "",
        "engine_config": {
            "dtype": "float16",
            "l1_budget": TEST_L1,
            "l2_budget": TEST_L2,
            "l3_budget": TEST_L3,
            "num_sink_tokens": TEST_SINK,
            "block_size": TEST_BLOCK,
            "max_model_len": MAX_MODEL_LEN,
            "decode_tokens": DECODE_TOKENS,
        },
        "prompts": prompt_ids,
        "outputs": outputs,
    }

    tmp_path = output_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.rename(output_path)
    print(f"Golden written to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate SwapAttention E2E golden output fixture."
    )
    parser.add_argument("--model", required=True, help="Path to the model directory.")
    parser.add_argument(
        "--output", required=True, help="Path to write the golden JSON file."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite output if it already exists."
    )
    parser.add_argument(
        "--change-reason", type=str, default="",
        help="Human-readable reason for regeneration."
    )
    args = parser.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
