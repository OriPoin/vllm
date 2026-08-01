#include "../ops.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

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

}  // namespace

void swapatt_cpu_partial_attention(const torch::stable::Tensor& query,
                                   const torch::stable::Tensor& keys,
                                   const torch::stable::Tensor& values,
                                   torch::stable::Tensor& output,
                                   torch::stable::Tensor& lse, int64_t kv_fill,
                                   double scale, int64_t num_kv_groups,
                                   int64_t work_start, int64_t work_end) {
  const auto fp16 = torch::headeronly::ScalarType::Half;
  const auto fp32 = torch::headeronly::ScalarType::Float;
  STD_TORCH_CHECK(query.device().is_cpu(),
                  "partial-attention Q must be on CPU");
  STD_TORCH_CHECK(keys.device().is_cpu(),
                  "partial-attention keys must be on CPU");
  STD_TORCH_CHECK(values.device().is_cpu(),
                  "partial-attention values must be on CPU");
  STD_TORCH_CHECK(output.device().is_cpu(),
                  "partial-attention output must be on CPU");
  STD_TORCH_CHECK(lse.device().is_cpu(),
                  "partial-attention LSE must be on CPU");
  STD_TORCH_CHECK(query.dim() == 3 && keys.dim() == 3 && values.dim() == 3,
                  "partial-attention Q/K/V must be rank-3");
  STD_TORCH_CHECK(query.scalar_type() == fp16 && keys.scalar_type() == fp16 &&
                      values.scalar_type() == fp16,
                  "partial-attention Q/K/V must be FP16");
  STD_TORCH_CHECK(output.scalar_type() == fp32 && lse.scalar_type() == fp32,
                  "partial-attention output and LSE must be FP32");
  STD_TORCH_CHECK(
      query.is_contiguous() && keys.is_contiguous() && values.is_contiguous(),
      "partial-attention Q/K/V must be contiguous");
  STD_TORCH_CHECK(output.is_contiguous() && lse.is_contiguous(),
                  "partial-attention output and LSE must be contiguous");
  const int64_t rows = query.size(0);
  const int64_t q_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t kv_rows = keys.size(0);
  const int64_t kv_heads = keys.size(1);
  STD_TORCH_CHECK(q_heads == 16 && kv_heads == 8 && head_dim == 128,
                  "partial-attention requires exact Qwen 16/8/128 dimensions");
  STD_TORCH_CHECK(keys.size(0) == values.size(0) &&
                      keys.size(1) == values.size(1) &&
                      keys.size(2) == values.size(2),
                  "partial-attention key/value shape mismatch");
  STD_TORCH_CHECK(num_kv_groups > 0 && q_heads % num_kv_groups == 0,
                  "partial-attention GQA divisibility violated");
  STD_TORCH_CHECK(q_heads / num_kv_groups == kv_heads,
                  "partial-attention GQA head mapping mismatch");
  STD_TORCH_CHECK(output.sizes().equals(query.sizes()),
                  "partial-attention output shape mismatch");
  STD_TORCH_CHECK(lse.size(0) == q_heads && lse.size(1) == rows,
                  "partial-attention LSE shape mismatch");
  STD_TORCH_CHECK(kv_fill >= 0 && kv_fill <= kv_rows,
                  "partial-attention kv_fill out of range");
  STD_TORCH_CHECK(
      work_start >= 0 && work_start <= work_end && work_end <= rows * q_heads,
      "partial-attention work range out of bounds");

  const uint16_t* query_ptr =
      reinterpret_cast<const uint16_t*>(query.const_data_ptr());
  const uint16_t* key_ptr =
      reinterpret_cast<const uint16_t*>(keys.const_data_ptr());
  const uint16_t* value_ptr =
      reinterpret_cast<const uint16_t*>(values.const_data_ptr());
  float* output_ptr = reinterpret_cast<float*>(output.mutable_data_ptr());
  float* lse_ptr = reinterpret_cast<float*>(lse.mutable_data_ptr());
  const float scale_f = static_cast<float>(scale);
  const float neg_inf = -std::numeric_limits<float>::infinity();

  if (kv_fill == 0) {
    for (int64_t work = work_start; work < work_end; ++work) {
      const int64_t row = work / q_heads;
      const int64_t q_head = work % q_heads;
      const int64_t o_offset = (row * q_heads + q_head) * head_dim;
      for (int64_t dim = 0; dim < head_dim; ++dim) {
        output_ptr[o_offset + dim] = 0.0F;
      }
      lse_ptr[q_head * rows + row] = neg_inf;
    }
    return;
  }

  for (int64_t work = work_start; work < work_end; ++work) {
    const int64_t row = work / q_heads;
    const int64_t q_head = work % q_heads;
    const int64_t kv_head = q_head / num_kv_groups;
    const int64_t q_offset = (row * q_heads + q_head) * head_dim;
    const int64_t kv_offset_base = kv_head * head_dim;

    float query_values[128];
    float accumulator[128];
    for (int64_t dim = 0; dim < 128; ++dim) {
      query_values[dim] = half_to_float(query_ptr[q_offset + dim]);
      STD_TORCH_CHECK(std::isfinite(query_values[dim]),
                      "non-finite partial-attention query");
      accumulator[dim] = 0.0F;
    }
    float running_max = neg_inf;
    float denominator = 0.0F;
    for (int64_t token = 0; token < kv_fill; ++token) {
      const int64_t k_offset = token * kv_heads * head_dim + kv_offset_base;
      float logit = 0.0F;
      for (int64_t dim = 0; dim < 128; ++dim) {
        const float kv = half_to_float(key_ptr[k_offset + dim]);
        STD_TORCH_CHECK(std::isfinite(kv), "non-finite partial-attention key");
        logit += query_values[dim] * kv;
      }
      logit *= scale_f;
      const float next_max = std::max(running_max, logit);
      const float old_weight = std::exp(running_max - next_max);
      const float new_weight = std::exp(logit - next_max);
      for (int64_t dim = 0; dim < 128; ++dim) {
        const float vv = half_to_float(value_ptr[k_offset + dim]);
        STD_TORCH_CHECK(std::isfinite(vv),
                        "non-finite partial-attention value");
        accumulator[dim] = accumulator[dim] * old_weight + vv * new_weight;
      }
      denominator = denominator * old_weight + new_weight;
      running_max = next_max;
    }
    for (int64_t dim = 0; dim < 128; ++dim) {
      const float out = accumulator[dim] / denominator;
      STD_TORCH_CHECK(std::isfinite(out),
                      "non-finite partial-attention output");
      output_ptr[q_offset + dim] = out;
    }
    const float out_lse = std::log(denominator) + running_max;
    STD_TORCH_CHECK(std::isfinite(out_lse), "non-finite partial-attention LSE");
    lse_ptr[q_head * rows + row] = out_lse;
  }
}
