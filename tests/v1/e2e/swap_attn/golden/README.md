# SwapAttention E2E Golden Fixtures

## Purpose

The golden JSON fixture (`qwen3_0_6b.json`) records deterministic
greedy-decoded output token IDs for every P5.5 SwapAttention scenario.
Tests compare their outputs against these recorded values to detect
unintended behavioral drift. The fixture also carries identity
fingerprints (model, seed, and code) so the formal launcher and test
helpers can verify golden provenance.

## Identity Fingerprints

All three fingerprint algorithms live in `golden/identity.py` and are
the **single source of truth**. They MUST match the corresponding
functions in `bench/vllm_e2e/manifest.py`.

### `model_sha256`

NUL-separated SHA-256 of the five required model files in sorted order:

```
config.json
generation_config.json
model.safetensors
tokenizer.json
tokenizer_config.json
```

Algorithm: update hasher with `name.encode("utf-8") + b"\x00" + file.read_bytes()` for each file, return hex digest.

### `seed_sha256`

Canonical payload digest of `qwen3_prompt_seed.json`. The `sha256` key
is **stripped** before hashing; the remaining fields are serialized with
`json.dumps(pre, sort_keys=True, separators=(",", ":"))`.

### `code_fingerprint`

SHA-256 of the 14 approved source files (in sorted order) with
`"{rel}:{len(data)}:".encode() + data` per file. The approved list:

```
vllm/v1/attention/backends/swap_attn/config.py
vllm/v1/attention/backends/swap_attn/impl.py
vllm/v1/attention/backends/swap_attn/ops.py
vllm/v1/attention/backends/swap_attn/runtime.py
vllm/v1/attention/backends/swap_attn/backend.py
vllm/v1/attention/backends/swap_attn/manager.py
vllm/v1/worker/gpu/model_runner.py
vllm/v1/worker/gpu_worker.py
tests/v1/e2e/swap_attn/golden/generate.py
tests/v1/e2e/swap_attn/golden/__init__.py
tests/v1/e2e/swap_attn/conftest.py
tests/v1/e2e/swap_attn/helpers.py
tests/v1/e2e/swap_attn/test_startup_and_policies.py
tests/v1/e2e/swap_attn/test_long_context.py
```

NOTE: `tests/v1/e2e/swap_attn/data/qwen3_prompt_seed.json` is NOT
included in the code fingerprint because it is covered by the seed
fingerprint.

## Regeneration Protocol

```bash
cd vllm
CUDA_VISIBLE_DEVICES=0 VLLM_USE_V2_MODEL_RUNNER=1 .venv/bin/python -m \
  tests.v1.e2e.swap_attn.golden.generate \
  --model ../Model/Qwen3-0.6B \
  --output ../results/vllm_swapatt_e2e/golden_candidate.json \
  --change-reason "<brief description of why regeneration is needed>"
```

The generator refuses to overwrite an existing file unless `--force`
is supplied. Always generate to a candidate path first, then compare
outputs against the current golden before replacing it.

## Review Policy

1. **Outputs must match exactly.** Run the comparison script from the
   task brief to verify all 10 scenario outputs are identical to the
   current golden. If any output differs, investigate before replacing.

2. **Fingerprints must be verified.** After replacing the golden, run:

   ```bash
   cd vllm
   .venv/bin/python -m pytest tests/v1/e2e/swap_attn/test_helpers.py -k "golden" -q
   ```

   These tests verify `compute_model_fingerprint`, `compute_seed_fingerprint`,
   `compute_code_fingerprint`, and `validate_golden_identity`.

3. **Human review is mandatory before commit.** The code_fingerprint
   captures the exact content of all 14 approved source files, so any
   change to the SwapAttention implementation or test infrastructure
   will be detected.

## Schema

```json
{
  "model_sha256": "<canonical NUL-separated SHA-256 of five model files>",
  "seed_sha256": "<canonical payload digest of seed fixture (sha256 key stripped)>",
  "code_fingerprint": "<SHA-256 of 14 approved source files>",
  "change_reason": "<human-readable regeneration reason>",
  "engine_config": {
    "dtype": "float16",
    "l1_budget": 32,
    "l2_budget": 64,
    "l3_budget": 96,
    "num_sink_tokens": 4,
    "block_size": 16,
    "max_model_len": 16384,
    "decode_tokens": 8
  },
  "prompts": { "<scenario_key>": [<token_id>, ...] },
  "outputs": { "<scenario_key>": [<token_id>, ...] }
}
```

### Scenario Keys

| Key | Description |
|-----|-------------|
| `startup_passthrough` | SWAP_ATT passthrough policy (parity reference) |
| `policy_l1_only` | l1_only policy, 128-token prompt |
| `policy_l1_l2` | l1_l2 policy, 128-token prompt |
| `policy_l1_l2_sink` | l1_l2_sink policy, 128-token prompt |
| `policy_full` | full policy, 128-token prompt |
| `policy_l1_only_short` | l1_only, 8-token prompt |
| `policy_l1_l2_short` | l1_l2, 8-token prompt |
| `policy_l1_l2_sink_short` | l1_l2_sink, 8-token prompt |
| `policy_full_short` | full, 8-token prompt |
| `exact_16k_chunked` | full policy, 16384-token prompt, chunked-4096 prefill |

## Immutability

Once reviewed and committed, the fixture must not change without
following the full regeneration protocol and human review. The
`code_fingerprint` field captures the SHA-256 of the 14 approved source
files to detect uncoordinated regeneration. Any modification to the
SwapAttention backend, worker, or E2E test infrastructure will change
this fingerprint.
