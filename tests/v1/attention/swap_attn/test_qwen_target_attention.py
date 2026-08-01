# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real Qwen3Attention integration gate for SwapAttention exact target decode.

This source gate instantiates the actual ``Qwen3Attention`` projection /
RMSNorm / RoPE / attention / o-projection stack from
``vllm/model_executor/models/qwen3.py`` with the exact Qwen3-0.6B checkpoint
shape under a valid vLLM config and a SwapAttention backend layer name. It
loads deterministic synthetic FP16 weights into ``qkv_proj``, the q/k
RMSNorm layers and ``o_proj`` (no checkpoint weights are read), runs a native
512-token prefill, then lets the first direct target input perform the
exact-coverage bootstrap before the real projection, q/k normalization, RoPE,
exact split attention, and o-projection.

The final activation is validated against an independent FP32 oracle built
from captured post-RoPE Q/K/V, and the tensors passed to
``_target_partial_attention()`` are compared with the direct ``rotary_emb()``
output so the test fails if attention is ever invoked before RoPE.
"""

import gc
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
)
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CompilationConfig,
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import (
    create_forward_context,
    override_forward_context,
    set_forward_context,
)
from vllm.model_executor.models.qwen3 import Qwen3Attention
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.swap_attn.config import SwapAttentionConfig
from vllm.v1.attention.backends.swap_attn.model_contract import Qwen3ModelContract
from vllm.v1.attention.backends.swap_attn.runtime import (
    SwapAttentionBatchContext,
    SwapAttentionRuntime,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_MODEL_PATH = WORKSPACE_ROOT / "Model" / "Qwen3-0.6B"

HIDDEN_SIZE = 1024
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128
NUM_LAYERS = 28
BLOCK_SIZE = 16
HISTORY = 512
NUM_BLOCKS = 64
LAYER_PREFIX = "model.layers.4.self_attn"
LAYER_NAME = f"{LAYER_PREFIX}.attn"
SCALE = HEAD_DIM**-0.5

_REQUIRED_MODEL_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")


def resolve_model_path() -> Path:
    """Return the local Qwen3-0.6B path, skipping or failing on absence.

    Set ``SWAPATT_REQUIRED_TARGET=1`` to convert a missing-model skip into
    a hard failure.
    """
    path = Path(
        os.environ.get("SWAPATT_MODEL_PATH", str(DEFAULT_MODEL_PATH))
    ).expanduser().resolve()
    missing = [
        name for name in _REQUIRED_MODEL_FILES if not (path / name).is_file()
    ]
    if missing and os.environ.get("SWAPATT_REQUIRED_TARGET") == "1":
        pytest.fail(f"required Qwen3 model files missing: {missing}")
    if missing:
        pytest.skip(f"Qwen3 model unavailable: {missing}")
    return path


def _check_hardware_prerequisites() -> None:
    """Require CUDA with compute capability >= 7.5 (skip unless required)."""
    required = os.environ.get("SWAPATT_REQUIRED_TARGET") == "1"
    if not torch.cuda.is_available():
        if required:
            pytest.fail("CUDA is not available")
        pytest.skip("CUDA is not available")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) < (7, 5):
        if required:
            pytest.fail(
                f"expected compute capability >= 7.5, got {major}.{minor}"
            )
        pytest.skip(
            f"expected compute capability >= 7.5, got {major}.{minor}"
        )


def _make_vllm_config(model_path: Path) -> VllmConfig:
    model_config = ModelConfig(
        model=str(model_path),
        tokenizer=str(model_path),
        trust_remote_code=True,
        dtype="float16",
        seed=0,
        max_model_len=16384,
        enforce_eager=True,
    )
    cache_config = CacheConfig(block_size=BLOCK_SIZE, cache_dtype="auto")
    cache_config.num_gpu_blocks = NUM_BLOCKS
    cache_config.num_cpu_blocks = 0
    cache_config.enable_prefix_caching = False
    parallel_config = ParallelConfig(tensor_parallel_size=1)
    scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        enable_chunked_prefill=True,
        max_model_len=16384,
        is_encoder_decoder=model_config.is_encoder_decoder,
    )
    attention_config = AttentionConfig(
        backend=AttentionBackendEnum.SWAP_ATT,
        swap_policy="full",
        swap_l1_budget=128,
        swap_l2_budget=256,
        swap_l3_budget=512,
        swap_num_sink_tokens=4,
        swap_start_layer=3,
        swap_end_layer=-1,
        swap_l3_backend="gpu_sync",
        swap_l3_cpu_threads=1,
    )
    return VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=parallel_config,
        scheduler_config=scheduler_config,
        device_config=DeviceConfig(),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(),
        attention_config=attention_config,
    )


def _fake_contract() -> Qwen3ModelContract:
    return Qwen3ModelContract(
        model_path="/fake/Model/Qwen3-0.6B",
        config_sha256="0" * 64,
        resolved_config=(
            ("architectures", ("Qwen3ForCausalLM",)),
            ("num_hidden_layers", 28),
            ("hidden_size", 1024),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 8),
            ("head_dim", 128),
        ),
        projection_shapes=(),
    )


def _make_runtime() -> SwapAttentionRuntime:
    config = SwapAttentionConfig(
        policy="full",
        l1_budget=128,
        l2_budget=256,
        l3_budget=512,
        num_sink_tokens=4,
        start_layer=3,
        end_layer=-1,
        l3_backend="gpu_sync",
        l3_cpu_threads=1,
    )
    runtime = SwapAttentionRuntime(8, config, metrics_enabled=True)
    runtime.initialize_pool(
        contract=_fake_contract(),
        active_layers=[LAYER_NAME],
        q_heads=NUM_HEADS,
        kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cpu_topology=None,
    )
    return runtime


def _batch_context(runtime, num_scheduled, num_computed, prefill_lens,
                   is_prefilling):
    total = int(np.sum(num_scheduled))
    q_start_list = [0]
    for n in num_scheduled:
        q_start_list.append(q_start_list[-1] + int(n))
    return SwapAttentionBatchContext(
        req_ids=("req_0",),
        query_start_loc_np=np.array(q_start_list, dtype=np.int32),
        num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
        num_computed_tokens=np.array(num_computed, dtype=np.int32),
        prefill_lens=np.array(prefill_lens, dtype=np.int32),
        is_prefilling=np.array(is_prefilling, dtype=bool),
        runtime=runtime,
    )


def _run_layer_forward(vllm_config, layer, runtime, batch_ctx, positions,
                       hidden_states, kv_cache, slot_mapping):
    device = hidden_states.device
    builder_cls = layer.attn.attn_backend.get_builder_cls()
    kv_cache_spec = layer.attn.get_kv_cache_spec(vllm_config)
    builder = builder_cls(kv_cache_spec, [LAYER_NAME], vllm_config, device)

    if bool(batch_ctx.is_prefilling[0]):
        seq_len = int(batch_ctx.prefill_lens[0])
        batch_spec = BatchSpec(seq_lens=[seq_len], query_lens=[seq_len])
    else:
        seq_len = (
            int(batch_ctx.num_computed_tokens[0])
            + int(batch_ctx.num_scheduled_tokens[0])
        )
        batch_spec = BatchSpec(seq_lens=[seq_len], query_lens=[1])
    common = create_common_attn_metadata(
        batch_spec, BLOCK_SIZE, device, arange_block_indices=True
    )
    attn_metadata = builder.build(
        common_prefix_len=0, common_attn_metadata=common
    )

    fwd_ctx = create_forward_context(
        attn_metadata={LAYER_NAME: attn_metadata},
        vllm_config=vllm_config,
        slot_mapping={LAYER_NAME: slot_mapping},
        additional_kwargs={"swapatt": batch_ctx},
    )
    runtime.begin_step(batch_ctx)
    with override_forward_context(fwd_ctx):
        output = layer.forward(positions, hidden_states)
    runtime.finish_step()
    return output


def _synthetic_layer(layer: Qwen3Attention, generator) -> None:
    with torch.no_grad():
        layer.qkv_proj.weight = torch.nn.Parameter(
            (
                torch.randn(
                    4096, HIDDEN_SIZE, generator=generator, device="cuda"
                )
                * 0.02
            ).half()
        )
        layer.o_proj.weight = torch.nn.Parameter(
            (
                torch.randn(
                    HIDDEN_SIZE, 2048, generator=generator, device="cuda"
                )
                * 0.02
            ).half()
        )
        layer.q_norm.weight = torch.nn.Parameter(
            (
                torch.randn(HEAD_DIM, generator=generator, device="cuda")
                + 1.0
            ).half()
        )
        layer.k_norm.weight = torch.nn.Parameter(
            (
                torch.randn(HEAD_DIM, generator=generator, device="cuda")
                + 1.0
            ).half()
        )


def _clear_forward_context():
    try:
        set_forward_context._forward_context = None
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _reset_forward_context():
    _clear_forward_context()
    yield
    _clear_forward_context()


@pytest.fixture(autouse=True)
def _highest_fp32_precision():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestQwen3ExactTargetAttention:
    def test_real_qwen_layer_exact_split_matches_fp32_oracle(self,
                                                             monkeypatch):
        _check_hardware_prerequisites()
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
        monkeypatch.setenv("VLLM_FLOAT32_MATMUL_PRECISION", "highest")
        model_path = resolve_model_path()
        vllm_config = _make_vllm_config(model_path)
        hf = vllm_config.model_config.hf_config

        fake_tp = SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            rank=0,
            is_p_leader=True,
            is_dp_leader=True,
        )
        runtime = None
        layer = None
        with patch(
            "vllm.distributed.parallel_state.get_tp_group", lambda: fake_tp
        ), set_current_vllm_config(vllm_config):
            layer = Qwen3Attention(
                hidden_size=hf.hidden_size,
                num_heads=hf.num_attention_heads,
                num_kv_heads=hf.num_key_value_heads,
                rope_parameters=hf.rope_parameters,
                max_position=hf.max_position_embeddings,
                head_dim=getattr(hf, "head_dim", None),
                rms_norm_eps=hf.rms_norm_eps,
                cache_config=vllm_config.cache_config,
                quant_config=None,
                prefix=LAYER_PREFIX,
            )
        assert type(layer.attn.impl).__name__ == "SwapAttentionImpl"
        assert layer.attn.layer_name == LAYER_NAME

        device = torch.device("cuda")
        generator = torch.Generator(device="cuda").manual_seed(0x5EED)
        layer = layer.cuda()
        _synthetic_layer(layer, generator)
        kv_cache = torch.zeros(
            NUM_BLOCKS,
            2,
            BLOCK_SIZE,
            NUM_KV_HEADS,
            HEAD_DIM,
            dtype=torch.float16,
            device=device,
        )
        layer.attn.kv_cache = kv_cache

        runtime = _make_runtime()
        runtime.add_request("req_0")
        try:
            # ---- Native prefill of HISTORY tokens ----
            hidden_states = (
                torch.randn(
                    HISTORY, HIDDEN_SIZE, generator=generator, device=device
                )
                * 0.02
            ).half()
            positions = torch.arange(HISTORY, device=device)
            prefill_batch = _batch_context(
                runtime,
                num_scheduled=[HISTORY],
                num_computed=[0],
                prefill_lens=[HISTORY],
                is_prefilling=[True],
            )
            prefill_out = _run_layer_forward(
                vllm_config,
                layer,
                runtime,
                prefill_batch,
                positions,
                hidden_states,
                kv_cache,
                torch.arange(HISTORY, dtype=torch.int64, device=device),
            )
            assert prefill_out.shape == (HISTORY, HIDDEN_SIZE)
            assert prefill_out.dtype == torch.float16
            assert torch.isfinite(prefill_out).all()
            assert runtime.get_phase("req_0").name == "READY"
            counters = runtime._counters
            assert counters.native_full_attn_layer_calls == 1
            assert counters.target_split_attn_layer_calls == 0

            # ---- Record tensors passed to the exact split target path ----
            captured = {}
            orig_target = layer.attn.impl._target_partial_attention

            def recorder(runtime_, state, req_id, layer_name, query_block,
                         key_block, value_block, output_block):
                captured["query_block"] = query_block.detach().clone()
                captured["key_block"] = key_block.detach().clone()
                captured["value_block"] = value_block.detach().clone()
                return orig_target(
                    runtime_, state, req_id, layer_name, query_block,
                    key_block, value_block, output_block,
                )

            layer.attn.impl._target_partial_attention = recorder

            # ---- Record the direct rotary_emb() outputs ----
            rope_captured = {}
            orig_rope = layer.rotary_emb.forward

            def rope_recorder(positions_, q, k):
                q_out, k_out = orig_rope(positions_, q, k)
                rope_captured["q_out"] = q_out.detach().clone()
                rope_captured["k_out"] = k_out.detach().clone()
                return q_out, k_out

            layer.rotary_emb.forward = rope_recorder

            # ---- First direct target input: exact-coverage bootstrap ----
            decode_hidden = (
                torch.randn(1, HIDDEN_SIZE, generator=generator,
                            device=device)
                * 0.02
            ).half()
            decode_positions = torch.tensor([HISTORY], device=device)
            decode_batch = _batch_context(
                runtime,
                num_scheduled=[1],
                num_computed=[HISTORY],
                prefill_lens=[HISTORY],
                is_prefilling=[False],
            )
            decode_out = _run_layer_forward(
                vllm_config,
                layer,
                runtime,
                decode_batch,
                decode_positions,
                decode_hidden,
                kv_cache,
                torch.tensor([HISTORY], dtype=torch.int64, device=device),
            )
            assert decode_out.shape == (1, HIDDEN_SIZE)
            assert decode_out.dtype == torch.float16
            assert torch.isfinite(decode_out).all()
            assert runtime.get_phase("req_0").name == "COMPRESSED"
            counters = runtime._counters
            assert counters.bootstrap_layer_calls == 1
            assert counters.compact_decode_layer_calls == 1
            assert counters.target_split_attn_layer_calls == 1
            assert counters.native_full_attn_layer_calls == 1

            # ---- RoPE ordering gate: attention must consume post-RoPE Q/K ----
            assert len(captured) == 3, "target attention was never invoked"
            rope_q = rope_captured["q_out"].view(1, NUM_HEADS, HEAD_DIM)
            rope_k = rope_captured["k_out"].view(1, NUM_KV_HEADS, HEAD_DIM)
            assert torch.equal(captured["query_block"], rope_q), (
                "attention was invoked before RoPE: recorded query differs "
                "from direct rotary_emb() output"
            )
            assert torch.equal(captured["key_block"], rope_k), (
                "attention was invoked before RoPE: recorded key differs "
                "from direct rotary_emb() output"
            )

            # ---- Independent FP32 oracle from captured post-RoPE Q/K/V ----
            key_cache, value_cache = kv_cache.unbind(1)
            history_blocks = HISTORY // BLOCK_SIZE
            hist_k = key_cache[:history_blocks].reshape(
                HISTORY, NUM_KV_HEADS, HEAD_DIM
            ).float()
            hist_v = value_cache[:history_blocks].reshape(
                HISTORY, NUM_KV_HEADS, HEAD_DIM
            ).float()
            cur_k = captured["key_block"].float()
            cur_v = captured["value_block"].float()
            keys = torch.cat([hist_k, cur_k], dim=0)
            values = torch.cat([hist_v, cur_v], dim=0)
            groups = NUM_HEADS // NUM_KV_HEADS
            keys_r = keys.repeat_interleave(groups, dim=1)
            values_r = values.repeat_interleave(groups, dim=1)
            query = captured["query_block"].float()
            logits = (
                torch.einsum("qhd,thd->qht", query, keys_r) * SCALE
            )
            weights = torch.softmax(logits, dim=-1)
            attn_oracle = torch.einsum(
                "qht,thd->qhd", weights, values_r
            )
            with torch.no_grad():
                expected = torch.einsum(
                    "qd,do->qo",
                    attn_oracle.view(1, -1),
                    layer.o_proj.weight.float().t(),
                ).to(torch.float16)
            assert expected.shape == (1, HIDDEN_SIZE)
            torch.testing.assert_close(
                decode_out, expected, rtol=3e-3, atol=3e-3
            )
        finally:
            if runtime is not None:
                runtime.close()
            if layer is not None:
                del layer
            gc.collect()
            torch.cuda.empty_cache()
