// SPDX-License-Identifier: Apache-2.0
// Deterministic FP32 retention score producer for SwapAttention (CPU).
// Score bits must match swapatt_cuda_retention.cu for the supported Qwen
// FP16 GQA shapes. Accumulation contract:
// docs/superpowers/specs/2026-08-03-vllm-async-draft-interruption-design.md
// Section 8.1: ascending KV head, ascending matching query head, ascending
// head dimension; per-head dot * scale_f32 added to one FP32 accumulator;
// final division by the FP32 query-head count. No FMA, no reassociation.
#include "../ops.h"

#include <bit>
#include <cmath>
#include <cstdint>

#pragma STDC FP_CONTRACT OFF

namespace {

float half_to_float(uint16_t value) {
  const uint32_t sign = static_cast<uint32_t>(value & 0x8000U) << 16;
  int32_t exponent = static_cast<int32_t>((value >> 10) & 0x1FU);
  uint32_t mantissa = value & 0x03FFU;
  uint32_t bits;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      exponent = 1;
      while ((mantissa & 0x0400U) == 0) {
        mantissa <<= 1;
        --exponent;
      }
      mantissa &= 0x03FFU;
      bits = sign | (static_cast<uint32_t>(exponent + 112) << 23) |
             (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7F800000U | (mantissa << 13);
  } else {
    bits =
        sign | (static_cast<uint32_t>(exponent + 112) << 23) | (mantissa << 13);
  }
  return std::bit_cast<float>(bits);
}

void validate_score_inputs(const torch::stable::Tensor& query,
                           const torch::stable::Tensor& keys,
                           const torch::stable::Tensor& scores,
                           int64_t key_start, int64_t key_count,
                           int64_t num_kv_groups) {
  const auto fp16 = torch::headeronly::ScalarType::Half;
  const auto fp32 = torch::headeronly::ScalarType::Float;
  STD_TORCH_CHECK(query.device().is_cpu(), "retention query must be on CPU");
  STD_TORCH_CHECK(keys.device().is_cpu(), "retention keys must be on CPU");
  STD_TORCH_CHECK(scores.device().is_cpu(), "retention scores must be on CPU");
  STD_TORCH_CHECK(query.dim() == 2 && keys.dim() == 3 && scores.dim() == 1,
                  "retention Q must be rank-2, keys rank-3, scores rank-1");
  STD_TORCH_CHECK(query.scalar_type() == fp16 && keys.scalar_type() == fp16,
                  "retention Q/K must be FP16");
  STD_TORCH_CHECK(scores.scalar_type() == fp32,
                  "retention scores must be FP32");
  STD_TORCH_CHECK(
      query.is_contiguous() && keys.is_contiguous() && scores.is_contiguous(),
      "retention inputs must be contiguous");
  const int64_t q_heads = query.size(0);
  const int64_t head_dim = query.size(1);
  const int64_t kv_heads = keys.size(1);
  STD_TORCH_CHECK(q_heads == 16 && kv_heads == 8 && head_dim == 128,
                  "retention requires exact Qwen 16/8/128 dimensions");
  STD_TORCH_CHECK(query.size(1) == keys.size(2),
                  "retention head-dimension mismatch");
  STD_TORCH_CHECK(num_kv_groups > 0 && q_heads % num_kv_groups == 0,
                  "retention GQA divisibility violated");
  STD_TORCH_CHECK(q_heads / num_kv_groups == kv_heads,
                  "retention GQA head mapping mismatch");
  const bool span_valid = key_start >= 0 && key_count >= 0 &&
                          key_start <= keys.size(0) &&
                          key_count <= keys.size(0) - key_start;
  STD_TORCH_CHECK(span_valid, "retention key span out of range");
  STD_TORCH_CHECK(scores.size(0) == key_count,
                  "retention score count mismatch");
}

}  // namespace

void swapatt_cpu_retention_scores(const torch::stable::Tensor& query,
                                  const torch::stable::Tensor& keys,
                                  torch::stable::Tensor& scores,
                                  int64_t key_start, int64_t key_count,
                                  double scale, int64_t num_kv_groups) {
  validate_score_inputs(query, keys, scores, key_start, key_count,
                        num_kv_groups);
  const int64_t q_heads = query.size(0);
  const int64_t head_dim = query.size(1);
  const int64_t kv_heads = keys.size(1);
  const uint16_t* query_ptr =
      reinterpret_cast<const uint16_t*>(query.const_data_ptr());
  const uint16_t* key_ptr =
      reinterpret_cast<const uint16_t*>(keys.const_data_ptr());
  float* scores_ptr = reinterpret_cast<float*>(scores.mutable_data_ptr());
  const float scale_f = static_cast<float>(scale);
  STD_TORCH_CHECK(std::isfinite(scale_f), "non-finite retention scale");
  for (int64_t q_head = 0; q_head < q_heads; ++q_head) {
    for (int64_t d = 0; d < head_dim; ++d) {
      const float qv = half_to_float(query_ptr[q_head * head_dim + d]);
      STD_TORCH_CHECK(std::isfinite(qv), "non-finite retention query");
    }
  }

  for (int64_t i = 0; i < key_count; ++i) {
    const int64_t key_row = key_start + i;
    const uint16_t* k_row = key_ptr + key_row * kv_heads * head_dim;
    float acc = 0.0F;
    for (int64_t kv = 0; kv < kv_heads; ++kv) {
      for (int64_t qh = 0; qh < num_kv_groups; ++qh) {
        const int64_t q_head = kv * num_kv_groups + qh;
        float dot = 0.0F;
        for (int64_t d = 0; d < head_dim; ++d) {
          const float qv = half_to_float(query_ptr[q_head * head_dim + d]);
          const float kvv = half_to_float(k_row[kv * head_dim + d]);
          STD_TORCH_CHECK(std::isfinite(kvv), "non-finite retention key");
          dot = dot + qv * kvv;
        }
        dot = dot * scale_f;
        acc = acc + dot;
      }
    }
    acc = acc / static_cast<float>(q_heads);
    STD_TORCH_CHECK(std::isfinite(acc), "non-finite retention score");
    scores_ptr[i] = acc;
  }
}
