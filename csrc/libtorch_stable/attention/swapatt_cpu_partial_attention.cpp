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

// 64K-entry FP16->FP32 table: half_to_float is branchy (subnormal loop,
// NaN/Inf paths); a table turns conversions into cache hits. Filled once
// by half_to_float itself, so values are bit-identical by construction.
inline const float* fp16_to_fp32_table() {
  static float table[65536];
  static bool initialized = false;
  if (!initialized) {
    for (uint32_t i = 0; i < 65536; ++i) {
      table[i] = half_to_float(static_cast<uint16_t>(i));
    }
    initialized = true;
  }
  return table;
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
  STD_TORCH_CHECK(q_heads > 0 && kv_heads > 0 && head_dim == 128,
                  "partial-attention requires head_dim=128");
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

  // Query FP32 conversion, one row at a time. A worker's work range is a
  // contiguous slice of (row, head) pairs, so `row` is monotone inside it and
  // a single-row cache performs exactly the same number of conversions as
  // converting every row up front — while needing one fixed 8 KB buffer
  // instead of one proportional to `rows`. The previous all-rows stack buffer
  // asserted "rows<=8" in prose only, so a deeper draft depth wrote past it
  // and corrupted the worker's stack. Conversion is a pure function of
  // read-only query bits, so values stay bit-identical.
  const float* qlut = fp16_to_fp32_table();
  // Stack buffer sized for the supported Qwen3 head counts (0.6B: 16,
  // 8B: 32); no heap allocation in the kernel hot path.
  constexpr int64_t kMaxQueryHeads = 32;
  STD_TORCH_CHECK(q_heads <= kMaxQueryHeads,
                  "partial-attention supports at most 32 query heads");
  float q_row_f32[kMaxQueryHeads * 128];
  int64_t q_row_cached = -1;
  const float* lut = fp16_to_fp32_table();
  for (int64_t work = work_start; work < work_end; ++work) {
    const int64_t row = work / q_heads;
    const int64_t q_head = work % q_heads;
    const int64_t kv_head = q_head / num_kv_groups;
    const int64_t q_offset = (row * q_heads + q_head) * head_dim;
    const int64_t kv_offset_base = kv_head * head_dim;

    if (row != q_row_cached) {
      for (int64_t qh = 0; qh < q_heads; ++qh) {
        const int64_t qo = (row * q_heads + qh) * head_dim;
        for (int64_t dim = 0; dim < head_dim; ++dim) {
          float qv = qlut[query_ptr[qo + dim]];
          if (!std::isfinite(qv)) {
            STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                            "non-finite partial-attention query");
            swapatt_note_nonfinite_query(1);
            qv = 0.0F;
          }
          q_row_f32[qh * head_dim + dim] = qv;
        }
      }
      q_row_cached = row;
    }
    const float* query_values = q_row_f32 + q_head * head_dim;
    float accumulator[128];
    for (int64_t dim = 0; dim < 128; ++dim) {
      accumulator[dim] = 0.0F;
    }
    float running_max = neg_inf;
    float denominator = 0.0F;
    for (int64_t token = 0; token < kv_fill; ++token) {
      const int64_t k_offset = token * kv_heads * head_dim + kv_offset_base;
      float logit = 0.0F;
      // Prefetch next token's key/value rows while the FMA chain for the
      // current token retires (memory-level parallelism; bit-identical:
      // prefetched values are only read on the next iteration).
      const int64_t next_tok = token + 1;
      if (next_tok < kv_fill) {
        const int64_t nk = next_tok * kv_heads * head_dim + kv_offset_base;
        __builtin_prefetch(key_ptr + nk, 0, 3);
        __builtin_prefetch(value_ptr + nk, 0, 3);
      }
      for (int64_t dim = 0; dim < 128; ++dim) {
        float kv = lut[key_ptr[k_offset + dim]];
        if (!std::isfinite(kv)) {
          STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                          "non-finite partial-attention key");
          swapatt_note_nonfinite_query(1);
          kv = 0.0F;
        }
        logit += query_values[dim] * kv;
      }
      logit *= scale_f;
      const float next_max = std::max(running_max, logit);
      const float old_weight = std::exp(running_max - next_max);
      const float new_weight = std::exp(logit - next_max);
      for (int64_t dim = 0; dim < 128; ++dim) {
        float vv = lut[value_ptr[k_offset + dim]];
        if (!std::isfinite(vv)) {
          STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                          "non-finite partial-attention value");
          swapatt_note_nonfinite_query(1);
          vv = 0.0F;
        }
        accumulator[dim] = accumulator[dim] * old_weight + vv * new_weight;
      }
      denominator = denominator * old_weight + new_weight;
      running_max = next_max;
    }
    for (int64_t dim = 0; dim < 128; ++dim) {
      float out = accumulator[dim] / denominator;
      if (!std::isfinite(out)) {
        STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                        "non-finite partial-attention output");
        swapatt_note_nonfinite_query(1);
        out = 0.0F;
      }
      output_ptr[q_offset + dim] = out;
    }
    float out_lse = std::log(denominator) + running_max;
    if (!std::isfinite(out_lse)) {
      STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                      "non-finite partial-attention LSE");
      swapatt_note_nonfinite_query(1);
      out_lse = -1.0e30F;
    }
    lse_ptr[q_head * rows + row] = out_lse;
  }
}
