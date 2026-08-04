// SPDX-License-Identifier: Apache-2.0
// Deterministic FP32 retention score producer for SwapAttention (CPU).
// Score bits must match swapatt_cuda_retention.cu for the supported Qwen
// FP16 GQA shapes. Accumulation contract:
// docs/superpowers/specs/2026-08-03-vllm-async-draft-interruption-design.md
// Section 8.1: ascending KV head, ascending matching query head, ascending
// head dimension; per-head dot * scale_f32 added to one FP32 accumulator;
// final division by the FP32 query-head count. No FMA, no reassociation.
#include "../ops.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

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

void swapatt_cpu_select_retention(
    const torch::stable::Tensor& candidate_positions,
    const torch::stable::Tensor& candidate_scores,
    const torch::stable::Tensor& sink_positions,
    const torch::stable::Tensor& current_l3_positions,
    torch::stable::Tensor& l2_indices, torch::stable::Tensor& l3_indices,
    torch::stable::Tensor& evicted_indices, torch::stable::Tensor& counts,
    int64_t l2_budget, int64_t l3_budget) {
  const auto int64 = torch::headeronly::ScalarType::Long;
  const auto fp32 = torch::headeronly::ScalarType::Float;
  STD_TORCH_CHECK(candidate_positions.device().is_cpu() &&
                      candidate_scores.device().is_cpu() &&
                      sink_positions.device().is_cpu() &&
                      current_l3_positions.device().is_cpu() &&
                      l2_indices.device().is_cpu() &&
                      l3_indices.device().is_cpu() &&
                      evicted_indices.device().is_cpu() &&
                      counts.device().is_cpu(),
                  "CPU selection tensors must be on CPU");
  STD_TORCH_CHECK(candidate_positions.dim() == 1 &&
                      candidate_scores.dim() == 1 &&
                      sink_positions.dim() == 1 &&
                      current_l3_positions.dim() == 1 &&
                      l2_indices.dim() == 1 && l3_indices.dim() == 1 &&
                      evicted_indices.dim() == 1 && counts.dim() == 1,
                  "CPU selection tensors must be rank-1");
  STD_TORCH_CHECK(candidate_positions.scalar_type() == int64 &&
                      candidate_scores.scalar_type() == fp32 &&
                      sink_positions.scalar_type() == int64 &&
                      current_l3_positions.scalar_type() == int64 &&
                      l2_indices.scalar_type() == int64 &&
                      l3_indices.scalar_type() == int64 &&
                      evicted_indices.scalar_type() == int64 &&
                      counts.scalar_type() == int64,
                  "CPU selection dtype mismatch");
  STD_TORCH_CHECK(
      candidate_positions.is_contiguous() && candidate_scores.is_contiguous() &&
          sink_positions.is_contiguous() &&
          current_l3_positions.is_contiguous() && l2_indices.is_contiguous() &&
          l3_indices.is_contiguous() && evicted_indices.is_contiguous() &&
          counts.is_contiguous(),
      "CPU selection tensors must be contiguous");
  const int64_t N = candidate_positions.size(0);
  STD_TORCH_CHECK(candidate_scores.size(0) == N, "score count mismatch");
  STD_TORCH_CHECK(l2_budget >= 0 && l3_budget >= 0 &&
                      l2_indices.size(0) >= l2_budget &&
                      l3_indices.size(0) >= l3_budget,
                  "invalid selection budget");
  STD_TORCH_CHECK(evicted_indices.size(0) >= N && counts.size(0) >= 4,
                  "insufficient selection output capacity");
  const int64_t S = sink_positions.size(0);
  STD_TORCH_CHECK(S <= l2_budget, "sink count exceeds l2 budget");
  const int64_t M = current_l3_positions.size(0);

  const int64_t* pos =
      reinterpret_cast<const int64_t*>(candidate_positions.const_data_ptr());
  const float* sco =
      reinterpret_cast<const float*>(candidate_scores.const_data_ptr());
  const int64_t* sinks =
      reinterpret_cast<const int64_t*>(sink_positions.const_data_ptr());
  const int64_t* cur_l3 =
      reinterpret_cast<const int64_t*>(current_l3_positions.const_data_ptr());
  int64_t* l2_out = reinterpret_cast<int64_t*>(l2_indices.mutable_data_ptr());
  int64_t* l3_out = reinterpret_cast<int64_t*>(l3_indices.mutable_data_ptr());
  int64_t* ev_out =
      reinterpret_cast<int64_t*>(evicted_indices.mutable_data_ptr());
  int64_t* cnt = reinterpret_cast<int64_t*>(counts.mutable_data_ptr());

  for (int64_t i = 0; i < N; ++i) {
    STD_TORCH_CHECK(std::isfinite(sco[i]), "non-finite retention score");
    STD_TORCH_CHECK(pos[i] >= 0, "negative candidate position");
    for (int64_t j = 0; j < i; ++j) {
      STD_TORCH_CHECK(pos[j] != pos[i], "duplicate candidate positions");
    }
  }
  for (int64_t s = 0; s < S; ++s) {
    STD_TORCH_CHECK(sinks[s] >= 0, "negative sink position");
    for (int64_t t = 0; t < s; ++t) {
      STD_TORCH_CHECK(sinks[t] != sinks[s], "duplicate sink positions");
    }
  }
  for (int64_t m = 0; m < M; ++m) {
    STD_TORCH_CHECK(cur_l3[m] >= 0, "negative current L3 position");
  }

  // rank[i]: number of candidates strictly above i by
  // (score descending, absolute position ascending). Ranks are a
  // permutation of 0..N-1 because positions are unique.
  std::vector<int64_t> rank(N, 0);
  for (int64_t i = 0; i < N; ++i) {
    for (int64_t j = 0; j < N; ++j) {
      if (sco[j] > sco[i] || (sco[j] == sco[i] && pos[j] < pos[i])) {
        ++rank[i];
      }
    }
  }

  std::vector<char> is_sink(N, 0);
  for (int64_t s = 0; s < S; ++s) {
    bool found = false;
    for (int64_t i = 0; i < N; ++i) {
      if (pos[i] == sinks[s]) {
        is_sink[i] = 1;
        found = true;
      }
    }
    STD_TORCH_CHECK(found, "sink row not among candidates");
  }

  std::vector<int64_t> l2(sinks, sinks + S);
  std::sort(l2.begin(), l2.end());
  std::vector<int64_t> l3;
  std::vector<int64_t> evicted;
  for (int64_t r = 0; r < N; ++r) {
    int64_t i = 0;
    while (rank[i] != r) {
      ++i;
    }
    if (is_sink[i]) {
      continue;
    }
    if (static_cast<int64_t>(l2.size()) < l2_budget) {
      l2.push_back(pos[i]);
    } else if (static_cast<int64_t>(l3.size()) < l3_budget) {
      l3.push_back(pos[i]);
    } else {
      evicted.push_back(pos[i]);
    }
  }
  std::sort(l2.begin(), l2.end());
  std::sort(l3.begin(), l3.end());
  std::sort(evicted.begin(), evicted.end());

  int64_t trigger = 0;
  for (const int64_t p : l2) {
    for (int64_t m = 0; m < M; ++m) {
      if (cur_l3[m] == p) {
        trigger = 1;
        break;
      }
    }
    if (trigger) {
      break;
    }
  }

  for (int64_t k = 0; k < static_cast<int64_t>(l2.size()); ++k) {
    l2_out[k] = l2[k];
  }
  for (int64_t k = 0; k < static_cast<int64_t>(l3.size()); ++k) {
    l3_out[k] = l3[k];
  }
  for (int64_t k = 0; k < static_cast<int64_t>(evicted.size()); ++k) {
    ev_out[k] = evicted[k];
  }
  cnt[0] = static_cast<int64_t>(l2.size());
  cnt[1] = static_cast<int64_t>(l3.size());
  cnt[2] = static_cast<int64_t>(evicted.size());
  cnt[3] = trigger;
}
