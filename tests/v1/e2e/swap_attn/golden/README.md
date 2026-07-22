# SwapAttention E2E Golden Fixtures

## Purpose

The golden JSON fixture (`qwen3_0_6b.json`) records deterministic greedy-decoded output token IDs for every P5.5 SwapAttention scenario. Tests compare their outputs against these recorded values to detect unintended behavioral drift.

## Generation

```bash
cd vllm
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m \
  tests.v1.e2e.swap_attn.golden.generate \
  --model ../Model/Qwen3-0.6B \
  --output tests/v1/e2e/swap_attn/golden/qwen3_0_6b.json \
  --change-reason "P5.5 compact decode correctness closure"
```

The generator refuses to overwrite an existing file unless `--force` is supplied.

## Repeatability Verification

After generation, reproduce the fixture and compare byte-for-byte:

```bash
cd vllm
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m \
  tests.v1.e2e.swap_attn.golden.generate \
  --model ../Model/Qwen3-0.6B \
  --output /tmp/qwen3_0_6b_repeat.json \
  --change-reason "P5.5 compact decode correctness closure"
cmp \
  tests/v1/e2e/swap_attn/golden/qwen3_0_6b.json \
  /tmp/qwen3_0_6b_repeat.json
```

Expected: `cmp` exits 0.

## Schema

```json
{
  "model_sha256": "<sha256 of five approved model files>",
  "seed_sha256": "<sha256 of seed fixture>",
  "code_fingerprint": "<sha256 of five approved test files>",
  "change_reason": "P5.5 compact decode correctness closure",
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

Once reviewed and committed, the fixture must not change without an explicit regeneration step and human review. The `code_fingerprint` field captures the SHA-256 of the five approved test source files to detect uncoordinated regeneration.
