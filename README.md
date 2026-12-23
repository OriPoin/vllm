<!-- markdownlint-disable MD001 MD041 -->

## SwapAttention CUDA backend (this branch)

This branch (`swapatt-cuda`) implements the **SwapAttention (`swapatt`)** attention backend and its CUDA/CPU kernels on top of vLLM V1. The backend is selected with `backend="SWAP_ATT"` (`AttentionBackendEnum.SWAP_ATT`, `vllm/v1/attention/backends/registry.py:118`), implemented by `SwapAttentionBackend` (`vllm/v1/attention/backends/swap_attn/backend.py:27`) and `SwapAttentionImpl` (`vllm/v1/attention/backends/swap_attn/impl.py:84`).

SwapAttention keeps tiered per-layer KV state for selected Qwen3 layers (`swap_start_layer` is exclusive, default `3`; `swap_end_layer` is exclusive, default `-1` means the last layer):

- **L1** — recent tokens in a GPU ring (`swap_l1_budget`, default `128`).
- **L2** — compressed/retained tokens in GPU memory (`swap_l2_budget`, default `256`), optionally with always-preserved sink tokens (`swap_num_sink_tokens`, default `4`).
- **L3** — cold tokens up to `swap_l3_budget` (default `512`), backed by GPU (`gpu_sync`, `gpu_async`) or CPU (`cpu_sync`, `cpu_async`).
- Attention over the live tiers uses exact FP32 partial attention (GPU Triton or CPU native), a stable LSE-weighted merge, and one FP16 cast. Retention orders candidates by `(score descending, absolute position ascending)` (`select_retention`, `vllm/v1/attention/backends/swap_attn/retention.py:88`).

### Cache policies

| Policy | Tiers | Notes |
|---|---|---|
| `passthrough` | — | Native attention path; startup parity reference. |
| `l1_only` | L1 | Recent-token ring only. |
| `l1_l2` | L1 + L2 | Compressed L2 retention. |
| `l1_l2_sink` | L1 + L2 + sink | Adds always-preserved sink tokens. |
| `full` | L1 + L2 + L3 + sink | Enables L3 and all L3 backends. Default. |

### Requirements

`VllmConfig` gates fail closed in `_validate_swapatt_gates` (`vllm/config/vllm.py:2249`); the checkpoint contract is validated by `validate_qwen3_06b_contract` (`vllm/v1/attention/backends/swap_attn/model_contract.py:247`).

| Requirement | Value |
|---|---|
| GPU | CUDA, compute capability >= 7.5 (SM75+), FP16. The E2E harness targets TITAN RTX (SM75). |
| Environment | `VLLM_USE_V2_MODEL_RUNNER=1`; `VLLM_FLOAT32_MATMUL_PRECISION=highest` (default; must not be lowered). |
| Model | `Qwen3ForCausalLM`, FP16 weights, KV cache dtype `auto` or `float16`; repository-local checkpoint at `../Model/Qwen3-0.6B` (sibling of the repo root). The gate pins this checkpoint's config SHA-256 and all 112 attention projection shapes. A YaRN position-extension preset is allowed when its `model.safetensors` is the same file and only `rope_scaling`/`max_position_embeddings` differ. |
| Geometry | Kernels and storage handle general GQA geometry (`q_heads`, `kv_heads`, head_dim 128; CPU partial attention supports up to 32 query heads). The accepted checkpoint contract is currently Qwen3-0.6B. |
| Parallelism | Tensor, pipeline, data, decode-context, and prefill-context parallel sizes must be `1`. |
| Scheduling | `async_scheduling=False`, `max_concurrent_batches=1`, prefix caching disabled; no LoRA, multimodal input, sliding window, `attention_bias`, or KV connectors. |
| Speculation | Only `method="swapatt_self"` with `draft_sample_method="greedy"` and `num_speculative_tokens >= 1`; no separate draft model. `swapatt_self` requires `swap_policy="full"` and an async L3 backend. |
| CUDA graphs | Eager or `PIECEWISE` only; full CUDA graphs are not supported. |

### Build from source

The released wheel from the upstream Getting Started section does not contain this branch's kernels. Build from source so CMake compiles `csrc/libtorch_stable/attention/swapatt_cuda_retention.cu`, `swapatt_cpu_partial_attention.cpp`, and `swapatt_cpu_retention.cpp` (OpenMP is used for CPU retention when available):

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e . --torch-backend=auto
uv pip install -r requirements/test/cuda.in   # x86_64: requirements/test/cuda.txt
```

Do not set `VLLM_USE_PRECOMPILED=1` when building this branch.

### Run

```python
import os

os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"

from vllm import LLM, SamplingParams

llm = LLM(
    model="../Model/Qwen3-0.6B",
    dtype="float16",
    enforce_eager=True,  # or PIECEWISE CUDA graphs
    max_model_len=16384,
    max_num_seqs=8,
    enable_prefix_caching=False,
    attention_config={
        "backend": "SWAP_ATT",
        "swap_policy": "full",
        "swap_l3_backend": "gpu_sync",
    },
    swap_attention_metrics=True,  # exposes vllm:swap_attention_* metrics
)

output = llm.generate(
    {"prompt": "Hello"},
    SamplingParams(temperature=0.0, max_tokens=64),
)
```

For async L3 backends (`gpu_async` or `cpu_async`), pair the backend with `swapatt_self` speculation:

```python
llm = LLM(
    model="../Model/Qwen3-0.6B",
    dtype="float16",
    enforce_eager=True,
    max_model_len=16384,
    max_num_seqs=8,
    enable_prefix_caching=False,
    attention_config={
        "backend": "SWAP_ATT",
        "swap_policy": "full",
        "swap_l3_backend": "gpu_async",  # or "cpu_async"
    },
    speculative_config={
        "method": "swapatt_self",
        "num_speculative_tokens": 4,
        "draft_sample_method": "greedy",
    },
    swap_attention_metrics=True,
)
```

### Configuration

Fields live on `AttentionConfig` (`vllm/config/attention.py:89`) and are parsed into `SwapAttentionConfig` (`vllm/v1/attention/backends/swap_attn/config.py:57`).

| Field | Default | Meaning |
|---|---|---|
| `swap_policy` | `full` | Cache policy: `passthrough`, `l1_only`, `l1_l2`, `l1_l2_sink`, or `full`. |
| `swap_l1_budget` | `128` | Recent tokens kept per active layer in L1. |
| `swap_l2_budget` | `256` | Retained/compressed tokens kept per active layer in L2. |
| `swap_l3_budget` | `512` | Cold token capacity per active layer in L3. |
| `swap_num_sink_tokens` | `4` | Initial tokens always preserved in L2 when the policy uses sinks. |
| `swap_start_layer` | `3` | First compression layer index, exclusive. |
| `swap_end_layer` | `-1` | Last compression layer index, exclusive; `-1` means `num_hidden_layers`. |
| `swap_l3_backend` | `gpu_sync` | `gpu_sync`, `gpu_async`, `cpu_sync`, or `cpu_async`. CPU backends require `swap_policy="full"`; async backends require `swapatt_self`. |
| `swap_l3_cpu_threads` | `0` | CPU worker thread count; `0` resolves automatically from topology. |
| `swap_attention_metrics` | `False` | Enable `vllm:swap_attention_*` metrics (`--swap-attention-metrics` on the CLI). |

### Implementation map

| Component | Location |
|---|---|
| Backend registration and metadata | `SwapAttentionBackend` (`vllm/v1/attention/backends/swap_attn/backend.py:27`), `SwapAttentionImpl` (`vllm/v1/attention/backends/swap_attn/impl.py:84`); `AttentionBackendEnum.SWAP_ATT` (`vllm/v1/attention/backends/registry.py:118`). |
| CUDA retention kernels | `csrc/libtorch_stable/attention/swapatt_cuda_retention.cu`: `retention_kernel:27`, `swapatt_cuda_retention_scores:73`, `swapatt_cuda_paged_retention_scores:216`, `swapatt_cuda_select_retention:484` (dense and paged scoring plus stable selection). |
| GPU partial attention | Triton `_partial_attention_kernel` (`vllm/v1/attention/backends/swap_attn/partial_attention.py:403`) and `_partial_attention_rows_kernel` (`vllm/v1/attention/backends/swap_attn/partial_attention.py:511`); entry points `cuda_partial_attention_into` (`vllm/v1/attention/backends/swap_attn/partial_attention.py:767`) and `cuda_partial_attention_rows_into` (`vllm/v1/attention/backends/swap_attn/partial_attention.py:884`). |
| CPU L3 path | Fixed pool `CpuPartialAttentionPool` (`vllm/v1/attention/backends/swap_attn/cpu_partial_attention.py:323`) and libtorch ops `swapatt_cpu_partial_attention` (`csrc/libtorch_stable/attention/swapatt_cpu_partial_attention.cpp:57`) and retention ops in `csrc/libtorch_stable/attention/swapatt_cpu_retention.cpp:144`. |
| Runtime and transactions | `SwapAttentionRuntime` (`vllm/v1/attention/backends/swap_attn/runtime.py:787`): tier workspace/pools, host tier mirror, batched `cpu_async` layer dispatch, event-safe CPU leases and per-round journal/overlay commits (`vllm/v1/attention/backends/swap_attn/transaction.py`). |
| Speculative decoding | `swapatt_self` speculator (`vllm/v1/worker/gpu/spec_decode/swapatt_self/speculator.py`) and trigger scorer (`vllm/v1/worker/gpu/spec_decode/swapatt_self/trigger.py`); config detection in `SpeculativeConfig.use_swapatt_self` (`vllm/config/speculative.py:1280`). |
| Allocation-free copies | Triton paged/ring row copies in `vllm/v1/attention/backends/swap_attn/ops.py`. |

### Tests

```bash
# Unit and integration coverage for the backend, kernels, and runtime
.venv/bin/python -m pytest tests/v1/attention/swap_attn -q

# Scheduler, model-runner, worker, and speculator registration coverage
.venv/bin/python -m pytest \
  tests/v1/core/test_swap_attention_kv_cache_manager.py \
  tests/v1/core/test_swap_attention_scheduler_stats.py \
  tests/v1/core/test_swapatt_self_scheduler.py \
  tests/v1/worker/gpu/test_swapatt_bypass.py \
  tests/v1/worker/gpu/test_swapatt_self_propose.py \
  tests/v1/worker/gpu/test_swapatt_self_speculator.py \
  tests/v1/worker/test_gpu_model_runner_v2_swapatt.py \
  tests/v1/spec_decode/test_swapatt_self_registration.py -q

# Real-model E2E: requires ../Model/Qwen3-0.6B and TITAN RTX / SM75
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest tests/v1/e2e/swap_attn -q
```

E2E tests skip when the model or hardware is unavailable; set `SWAPATT_REQUIRED_TARGET=1` to fail instead, `SWAPATT_MODEL_PATH` to override the model path, and `SWAPATT_L3_BACKEND` (`gpu_sync`, `gpu_async`, `cpu_sync`, `cpu_async`) to select the L3 backend. Golden fixture provenance and regeneration are documented in [tests/v1/e2e/swap_attn/golden/README.md](tests/v1/e2e/swap_attn/golden/README.md).

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap LLM serving for everyone
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentation</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
</p>

🔥 We have built a vLLM website to help you get started with vLLM. Please visit [vllm.ai](https://vllm.ai) to learn more.
For events, please visit [vllm.ai/events](https://vllm.ai/events) to join us.

---

## About

vLLM is a fast and easy-to-use library for LLM inference and serving.

Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley, vLLM has grown into one of the most active open-source AI projects built and maintained by a diverse community of many dozens of academic institutions and companies from over 2000 contributors.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- Continuous batching of incoming requests, chunked prefill, prefix caching
- Fast and flexible model execution with piecewise and full CUDA/HIP graphs
- Quantization: FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, ModelOpt, TorchAO, and [more](https://docs.vllm.ai/en/latest/features/quantization/index.html)
- Optimized attention kernels including FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA, and Triton
- Optimized GEMM/MoE kernels for various precisions using CUTLASS, TRTLLM-GEN, CuTeDSL
- Speculative decoding including n-gram, suffix, EAGLE, DFlash
- Automatic kernel generation and graph-level transformations using torch.compile
- Disaggregated prefill, decode, and encode

vLLM is flexible and easy to use with:

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, and more.

vLLM seamlessly supports 200+ model architectures on Hugging Face, including:

- Decoder-only LLMs (e.g., Llama, Qwen, Gemma)
- Mixture-of-Expert LLMs (e.g., Mixtral, DeepSeek-V3, Qwen-MoE, GPT-OSS)
- Hybrid attention and state-space models (e.g., Mamba, Qwen3.5)
- Multi-modal models (e.g., LLaVA, Qwen-VL, Pixtral)
- Embedding and retrieval models (e.g., E5-Mistral, GTE, ColBERT)
- Reward and classification models (e.g., Qwen-Math)

Find the full list of supported models [here](https://docs.vllm.ai/en/latest/models/supported_models.html).

## Getting Started

Install vLLM with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
uv pip install vllm
```

Or [build from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source) for development.

> On the `swapatt-cuda` branch, build from source instead of installing the released wheel so the SwapAttention CUDA/CPU kernels are compiled; see [SwapAttention CUDA backend](#swapattention-cuda-backend-this-branch).

Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

- [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
- [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) for how to get involved.

## Citation

If you use vLLM for your research, please cite our [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact Us

<!-- --8<-- [start:contact-us] -->
- For technical questions and feature requests, please use GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- For discussing with fellow users, please use the [vLLM Forum](https://discuss.vllm.ai)
- For coordinating contributions and development, please use [Slack](https://slack.vllm.ai)
- For security disclosures, please use GitHub's [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) feature
- For collaborations and partnerships, please contact us at [collaboration@vllm.ai](mailto:collaboration@vllm.ai)
<!-- --8<-- [end:contact-us] -->

## Media Kit

- If you wish to use vLLM's logo, please refer to [our media kit repo](https://github.com/vllm-project/media-kit)
