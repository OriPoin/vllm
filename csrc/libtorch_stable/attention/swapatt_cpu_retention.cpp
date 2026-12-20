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
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <set>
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

// 64K FP16->FP32 table (same pattern as the CPU partial kernel): the key
// hot loop converts 768 FP16 keys per row; the table turns the branchy
// conversion into cache hits. Filled once by half_to_float itself, so
// values are bit-identical by construction.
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

// Convert one FP16 head row to FP32 through the shared table.
//
// The hot loops call this once per (row, kv head) and reuse the result for
// every GQA group of that head; they previously re-read the table once per
// (row, kv, group, dim), i.e. twice per element. Values are identical by
// construction (the same table entries, read once instead of twice), and only
// the number and locality of the lookups changes.
static inline void cvt_f16_head_row(const uint16_t* src, float* dst,
                                    int64_t n) {
  const float* lut = fp16_to_fp32_table();
  for (int64_t i = 0; i < n; ++i) {
    dst[i] = lut[src[i]];
  }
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

// Row count below which the retention scorer stays serial. An OpenMP team
// launch dominates the arithmetic for the replay's ring batches (tens of
// rows), so parallelising those is a net loss. Override with
// SWAPATT_RETENTION_PAR_MIN_ROWS for experiments.
static int64_t _retention_parallel_min_rows() {
  static const int64_t value = []() {
    const char* env = std::getenv("SWAPATT_RETENTION_PAR_MIN_ROWS");
    if (env == nullptr) {
      return int64_t{256};
    }
    try {
      const int64_t parsed = std::stoll(env);
      return parsed > 0 ? parsed : int64_t{256};
    } catch (...) {
      return int64_t{256};
    }
  }();
  return value;
}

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
  // Hoisted query FP32 conversion: 16x128 half_to_float once (was once
  // per key row x head = 768x redundant). Bit-identical: half_to_float is
  // a pure function of the query bits, which are read-only here.
  std::vector<float> q_f32(static_cast<size_t>(q_heads * head_dim));
  const float* qlut0 = fp16_to_fp32_table();
  int64_t nonfinite_queries = 0;
  for (int64_t q_head = 0; q_head < q_heads; ++q_head) {
    for (int64_t d = 0; d < head_dim; ++d) {
      float qv = qlut0[query_ptr[q_head * head_dim + d]];
      if (!std::isfinite(qv)) {
        STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                        "non-finite retention query");
        ++nonfinite_queries;
        qv = 0.0F;
      }
      q_f32[static_cast<size_t>(q_head * head_dim + d)] = qv;
    }
  }
  swapatt_note_nonfinite_query(nonfinite_queries);

  // OpenMP over independent key rows: each iteration writes exactly one
  // scores_ptr[i] from read-only inputs; FP32 accumulation order within a
  // row is unchanged, so score bits are identical to the serial loop.
  // NOTE: STD_TORCH_CHECK inside the parallel region aborts instead of
  // throwing a catchable C++ exception, so all input validation above must
  // stay serial; only the pure-math accumulation runs parallel (the
  // per-row isfinite checks replicate the serial error contract via a
  // shared flag read after the join).
  std::atomic<int> non_finite_kind{0};  // 0=ok, 1=key, 2=score
  // Small batches (replay ring scoring: tens of rows) are latency-bound, not
  // throughput-bound: an OpenMP team launch costs far more than the whole
  // serial accumulate. The serial branch is byte-identical (same per-row FP32
  // accumulation order, same validation), so only the scheduling differs.
  const int64_t parallel_min_rows =
      key_count >= _retention_parallel_min_rows() ? key_count : 0;
  #pragma omp parallel for schedule(static) if(parallel_min_rows > 0)
  for (int64_t i = 0; i < key_count; ++i) {
    const int64_t key_row = key_start + i;
    const uint16_t* k_row = key_ptr + key_row * kv_heads * head_dim;
    float acc = 0.0F;
    // One FP32 conversion per (row, kv head), shared by every GQA group of that
    // head: the previous loop re-converted the same bytes once per group.
    float k_row_f32[128];
    for (int64_t kv = 0; kv < kv_heads; ++kv) {
      cvt_f16_head_row(k_row + kv * head_dim, k_row_f32, head_dim);
      for (int64_t d = 0; d < head_dim; ++d) {
        if (!std::isfinite(k_row_f32[d])) {
          if (swapatt_allow_nonfinite_query()) {
            swapatt_note_nonfinite_query(1);
            k_row_f32[d] = 0.0F;
          } else {
            non_finite_kind.store(1, std::memory_order_relaxed);
          }
        }
      }
      for (int64_t qh = 0; qh < num_kv_groups; ++qh) {
        const int64_t q_head = kv * num_kv_groups + qh;
        float dot = 0.0F;
        const float* q_row = q_f32.data() + q_head * head_dim;
        for (int64_t d = 0; d < head_dim; ++d) {
          dot = dot + q_row[d] * k_row_f32[d];
        }
        dot = dot * scale_f;
        acc = acc + dot;
      }
    }
    acc = acc / static_cast<float>(q_heads);
    if (!std::isfinite(acc)) {
      if (swapatt_allow_nonfinite_query()) {
        swapatt_note_nonfinite_query(1);
        acc = 0.0F;
      } else {
        int expected = 0;
        non_finite_kind.compare_exchange_strong(expected, 2,
                                               std::memory_order_relaxed);
      }
    }
    scores_ptr[i] = acc;
  }
  const int kind = non_finite_kind.load(std::memory_order_relaxed);
  STD_TORCH_CHECK(kind == 0, kind == 1 ? "non-finite retention key"
                                      : "non-finite retention score");
}

// Exact single-row scorer for replay ring rows: same FP32 accumulation as
// swapatt_cpu_retention_scores over key_count=1, but serial (no OpenMP team
// launch) for the ~26us single-row regime. Bit-identical by construction.
void swapatt_cpu_retention_score_one(
    const torch::stable::Tensor& query, const torch::stable::Tensor& keys,
    torch::stable::Tensor& score_out, int64_t key_row, double scale,
    int64_t num_kv_groups) {
  validate_score_inputs(query, keys, score_out, key_row, 1, num_kv_groups);
  const int64_t q_heads = query.size(0);
  const int64_t head_dim = query.size(1);
  const int64_t kv_heads = keys.size(1);
  const uint16_t* query_ptr =
      reinterpret_cast<const uint16_t*>(query.const_data_ptr());
  const uint16_t* key_ptr =
      reinterpret_cast<const uint16_t*>(keys.const_data_ptr());
  float* out_ptr = reinterpret_cast<float*>(score_out.mutable_data_ptr());
  const float scale_f = static_cast<float>(scale);
  STD_TORCH_CHECK(std::isfinite(scale_f), "non-finite retention scale");
  const float* qlut = fp16_to_fp32_table();
  const float* lut = fp16_to_fp32_table();
  float acc = 0.0F;
  for (int64_t kv = 0; kv < kv_heads; ++kv) {
    for (int64_t qh = 0; qh < num_kv_groups; ++qh) {
      const int64_t q_head = kv * num_kv_groups + qh;
      float dot = 0.0F;
      for (int64_t d = 0; d < head_dim; ++d) {
        float qv = qlut[query_ptr[q_head * head_dim + d]];
        float kvv = lut[key_ptr[(key_row * kv_heads + kv) * head_dim + d]];
        if (!std::isfinite(qv)) {
          STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                          "non-finite retention query");
          qv = 0.0F;
        }
        if (!std::isfinite(kvv)) {
          STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                          "non-finite retention key");
          swapatt_note_nonfinite_query(1);
          kvv = 0.0F;
        }
        dot = dot + qv * kvv;
      }
      dot = dot * scale_f;
      acc = acc + dot;
    }
  }
  acc = acc / static_cast<float>(q_heads);
  if (!std::isfinite(acc)) {
    STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                    "non-finite retention score");
    swapatt_note_nonfinite_query(1);
    acc = 0.0F;
  }
  out_ptr[0] = acc;
}

void swapatt_cpu_retention_scores_batch(
    const torch::stable::Tensor& queries, const torch::stable::Tensor& keys,
    torch::stable::Tensor& scores, int64_t key_count, double scale,
    int64_t num_kv_groups) {
  STD_TORCH_CHECK(queries.dim() == 3 && keys.dim() == 4 && scores.dim() == 2,
                  "batch scorer requires [L,H,D] queries, [L,R,K,D] keys, "
                  "[L,C] scores");
  const int64_t L = queries.size(0);
  STD_TORCH_CHECK(keys.size(0) == L && scores.size(0) == L,
                  "batch layer count mismatch");
  STD_TORCH_CHECK(scores.size(1) >= key_count && key_count >= 0,
                  "batch key_count exceeds score capacity");
  const int64_t q_heads = queries.size(1);
  const int64_t head_dim = queries.size(2);
  const int64_t kv_heads = keys.size(2);
  STD_TORCH_CHECK(keys.size(3) == head_dim, "batch head_dim mismatch");
  STD_TORCH_CHECK(q_heads == kv_heads * num_kv_groups, "batch GQA mismatch");
  const uint16_t* q_ptr =
      reinterpret_cast<const uint16_t*>(queries.const_data_ptr());
  const uint16_t* k_ptr =
      reinterpret_cast<const uint16_t*>(keys.const_data_ptr());
  float* s_ptr = reinterpret_cast<float*>(scores.mutable_data_ptr());
  const float scale_f = static_cast<float>(scale);
  STD_TORCH_CHECK(std::isfinite(scale_f), "non-finite retention scale");
  const int64_t q_stride = q_heads * head_dim;
  const int64_t k_stride = keys.size(1) * kv_heads * head_dim;
  const int64_t s_stride = scores.size(1);
  // Hoisted query conversion for all L layers (pure function of read-only
  // query bits; bit-identical). Validated serially for error precedence.
  std::vector<float> q_f32(static_cast<size_t>(L * q_stride));
  const float* qlut = fp16_to_fp32_table();
  int64_t nonfinite_queries = 0;
  for (int64_t l = 0; l < L; ++l) {
    for (int64_t qh = 0; qh < q_heads; ++qh) {
      for (int64_t d = 0; d < head_dim; ++d) {
        float qv = qlut[q_ptr[l * q_stride + qh * head_dim + d]];
        if (!std::isfinite(qv)) {
          STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                          "non-finite retention query");
          ++nonfinite_queries;
          qv = 0.0F;
        }
        q_f32[static_cast<size_t>(l * q_stride + qh * head_dim + d)] = qv;
      }
    }
  }
  swapatt_note_nonfinite_query(nonfinite_queries);
  std::atomic<int> non_finite_kind{0};
  #pragma omp parallel for collapse(2) schedule(static)
  for (int64_t l = 0; l < L; ++l) {
    for (int64_t i = 0; i < key_count; ++i) {
      const float* q_base = q_f32.data() + l * q_stride;
      const uint16_t* k_row =
          k_ptr + l * k_stride + i * kv_heads * head_dim;
      float acc = 0.0F;
      // Same hoist as the single-row scorer: one exact conversion per
      // (row, kv head), shared by every GQA group.
      float k_row_f32[128];
      for (int64_t kv = 0; kv < kv_heads; ++kv) {
        cvt_f16_head_row(k_row + kv * head_dim, k_row_f32, head_dim);
        for (int64_t d = 0; d < head_dim; ++d) {
          if (!std::isfinite(k_row_f32[d])) {
            if (swapatt_allow_nonfinite_query()) {
              swapatt_note_nonfinite_query(1);
              k_row_f32[d] = 0.0F;
            } else {
              int expected = 0;
              non_finite_kind.compare_exchange_strong(
                  expected, 1, std::memory_order_relaxed);
            }
          }
        }
        for (int64_t qh = 0; qh < num_kv_groups; ++qh) {
          const int64_t q_head = kv * num_kv_groups + qh;
          float dot = 0.0F;
          const float* q_row = q_base + q_head * head_dim;
          for (int64_t d = 0; d < head_dim; ++d) {
            dot = dot + q_row[d] * k_row_f32[d];
          }
          dot = dot * scale_f;
          acc = acc + dot;
        }
      }
      acc = acc / static_cast<float>(q_heads);
      if (!std::isfinite(acc)) {
        if (swapatt_allow_nonfinite_query()) {
          swapatt_note_nonfinite_query(1);
          acc = 0.0F;
        } else {
          int expected = 0;
          non_finite_kind.compare_exchange_strong(expected, 2,
                                                 std::memory_order_relaxed);
        }
      }
      s_ptr[l * s_stride + i] = acc;
    }
  }
  const int kind = non_finite_kind.load(std::memory_order_relaxed);
  STD_TORCH_CHECK(kind == 0, kind == 1   ? "non-finite retention key"
                            : kind == 3 ? "non-finite retention query"
                                        : "non-finite retention score");
}

// Per-accept batch scorer: A query rows against one shared key arena.
// queries: [A, q_heads, head_dim] FP16; keys: [R, kv_heads, head_dim] FP16;
// scores: [A, C] FP32 with C >= key_count. One OpenMP team scores all A
// accepts in one dispatch instead of A serial dispatches. Bit-identical:
// same per-(accept,row) accumulation order as the single-query path.
void swapatt_cpu_retention_scores_accept_batch(
    const torch::stable::Tensor& queries, const torch::stable::Tensor& keys,
    torch::stable::Tensor& scores, int64_t key_count, double scale,
    int64_t num_kv_groups) {
  STD_TORCH_CHECK(queries.dim() == 3 && keys.dim() == 3 && scores.dim() == 2,
                  "accept-batch scorer requires [A,H,D] queries, [R,K,D] "
                  "keys, [A,C] scores");
  const int64_t n_accept = queries.size(0);
  STD_TORCH_CHECK(scores.size(0) == n_accept,
                  "accept-batch score row count mismatch");
  STD_TORCH_CHECK(scores.size(1) >= key_count && key_count >= 0,
                  "accept-batch key_count exceeds score capacity");
  const int64_t q_heads = queries.size(1);
  const int64_t head_dim = queries.size(2);
  const int64_t kv_heads = keys.size(1);
  STD_TORCH_CHECK(keys.size(2) == head_dim, "accept-batch head_dim mismatch");
  STD_TORCH_CHECK(q_heads == kv_heads * num_kv_groups,
                  "accept-batch GQA mismatch");
  STD_TORCH_CHECK(keys.size(0) >= key_count,
                  "accept-batch key arena underflow");
  const uint16_t* q_ptr =
      reinterpret_cast<const uint16_t*>(queries.const_data_ptr());
  const uint16_t* k_ptr =
      reinterpret_cast<const uint16_t*>(keys.const_data_ptr());
  float* s_ptr = reinterpret_cast<float*>(scores.mutable_data_ptr());
  const float scale_f = static_cast<float>(scale);
  STD_TORCH_CHECK(std::isfinite(scale_f), "non-finite retention scale");
  const int64_t q_stride = q_heads * head_dim;
  const int64_t k_stride = kv_heads * head_dim;
  const int64_t s_stride = scores.size(1);
  const float* qlut = fp16_to_fp32_table();
  std::vector<float> q_f32(static_cast<size_t>(n_accept * q_stride));
  int64_t nonfinite_queries = 0;
  for (int64_t a = 0; a < n_accept; ++a) {
    for (int64_t qh = 0; qh < q_heads; ++qh) {
      for (int64_t d = 0; d < head_dim; ++d) {
        float qv = qlut[q_ptr[a * q_stride + qh * head_dim + d]];
        if (!std::isfinite(qv)) {
          STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                          "non-finite retention query");
          ++nonfinite_queries;
          qv = 0.0F;
        }
        q_f32[static_cast<size_t>(a * q_stride + qh * head_dim + d)] = qv;
      }
    }
  }
  swapatt_note_nonfinite_query(nonfinite_queries);
  std::atomic<int> non_finite_kind{0};
  // Gate the team launch exactly like the single-query scorer: the replay's
  // ring batches are (1 accept x tens of keys) and the per-request cold-arena
  // prescore is (1 x cold depth), so the OpenMP team launch -- not the
  // arithmetic -- dominates. The loop body is per-(a, i) independent, so
  // running the range on the encountering thread is bit-identical.
  #pragma omp parallel for collapse(2) schedule(static) \
      if (n_accept * key_count >= _retention_parallel_min_rows())
  for (int64_t a = 0; a < n_accept; ++a) {
    for (int64_t i = 0; i < key_count; ++i) {
      const float* q_base = q_f32.data() + a * q_stride;
      const uint16_t* k_row = k_ptr + i * k_stride;
      float acc = 0.0F;
      for (int64_t kv = 0; kv < kv_heads; ++kv) {
        for (int64_t qh = 0; qh < num_kv_groups; ++qh) {
          const int64_t q_head = kv * num_kv_groups + qh;
          float dot = 0.0F;
          const float* q_row = q_base + q_head * head_dim;
          const float* blut = fp16_to_fp32_table();
          for (int64_t d = 0; d < head_dim; ++d) {
            const float qv = q_row[d];
            float kvv = blut[k_row[kv * head_dim + d]];
            if (!std::isfinite(kvv)) {
              if (swapatt_allow_nonfinite_query()) {
                swapatt_note_nonfinite_query(1);
                kvv = 0.0F;
              } else {
                int expected = 0;
                non_finite_kind.compare_exchange_strong(
                    expected, 1, std::memory_order_relaxed);
              }
            }
            dot = dot + qv * kvv;
          }
          dot = dot * scale_f;
          acc = acc + dot;
        }
      }
      acc = acc / static_cast<float>(q_heads);
      if (!std::isfinite(acc)) {
        if (swapatt_allow_nonfinite_query()) {
          swapatt_note_nonfinite_query(1);
          acc = 0.0F;
        } else {
          int expected = 0;
          non_finite_kind.compare_exchange_strong(expected, 2,
                                                 std::memory_order_relaxed);
        }
      }
      s_ptr[a * s_stride + i] = acc;
    }
  }
  const int kind = non_finite_kind.load(std::memory_order_relaxed);
  STD_TORCH_CHECK(kind == 0, kind == 1 ? "non-finite retention key"
                                      : "non-finite retention score");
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
  STD_TORCH_CHECK(
      candidate_positions.device().is_cpu() &&
          candidate_scores.device().is_cpu() &&
          sink_positions.device().is_cpu() &&
          current_l3_positions.device().is_cpu() &&
          l2_indices.device().is_cpu() && l3_indices.device().is_cpu() &&
          evicted_indices.device().is_cpu() && counts.device().is_cpu(),
      "CPU selection tensors must be on CPU");
  STD_TORCH_CHECK(
      candidate_positions.dim() == 1 && candidate_scores.dim() == 1 &&
          sink_positions.dim() == 1 && current_l3_positions.dim() == 1 &&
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

  // Parallel validation: each iteration writes one slot of a shared error
  // code (0=ok, 1=score, 2=position); the duplicate scan reads only
  // earlier indices, so iterations are independent. Serial CHECKs inside
  // would abort instead of throwing (see score kernel note).
  std::atomic<int> cand_err{0};
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < N; ++i) {
    if (!std::isfinite(sco[i])) {
      cand_err.store(1, std::memory_order_relaxed);
    } else if (pos[i] < 0) {
      int expected = 0;
      cand_err.compare_exchange_strong(expected, 2, std::memory_order_relaxed);
    } else {
      for (int64_t j = 0; j < i; ++j) {
        if (pos[j] == pos[i]) {
          int expected = 0;
          cand_err.compare_exchange_strong(expected, 2,
                                           std::memory_order_relaxed);
          break;
        }
      }
    }
  }
  for (int64_t i = 0; i < N; ++i) {
    for (int64_t j = 0; j < i; ++j) {
      STD_TORCH_CHECK(pos[j] != pos[i], "duplicate candidate positions");
    }
  }
  {
    const int e = cand_err.load(std::memory_order_relaxed);
    STD_TORCH_CHECK(e == 0, e == 1 ? "non-finite retention score"
                                   : "negative candidate position");
  }
  // Duplicate positions keep their dedicated message: checked serially
  // first (N<=768, negligible) so error precedence matches the serial
  // contract even when a duplicate coincides with another violation.
  for (int64_t s = 0; s < S; ++s) {
    STD_TORCH_CHECK(sinks[s] >= 0, "negative sink position");
    for (int64_t t = 0; t < s; ++t) {
      STD_TORCH_CHECK(sinks[t] != sinks[s], "duplicate sink positions");
    }
  }
  for (int64_t m = 0; m < M; ++m) {
    STD_TORCH_CHECK(cur_l3[m] >= 0, "negative current L3 position");
  }

  // order[r]: candidate index with rank r under (score descending,
  // absolute position ascending). Positions are unique, so this total
  // order assigns exactly the rank formerly counted by an O(N^2) double
  // loop; std::sort gives identical results in O(N log N).
  std::vector<int64_t> order(static_cast<size_t>(N));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
    if (sco[a] != sco[b]) {
      return sco[a] > sco[b];
    }
    return pos[a] < pos[b];
  });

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
    const int64_t i = order[static_cast<size_t>(r)];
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
// Structural-validity fast path of swapatt_cpu_select_retention.
// Same sort+assign core; skips the O(N^2) content validation the caller
// establishes structurally (unique positions, sink membership).
void swapatt_cpu_select_retention_fast(
    const torch::stable::Tensor& candidate_positions,
    const torch::stable::Tensor& candidate_scores,
    const torch::stable::Tensor& sink_positions,
    const torch::stable::Tensor& current_l3_positions,
    torch::stable::Tensor& l2_indices, torch::stable::Tensor& l3_indices,
    torch::stable::Tensor& evicted_indices, torch::stable::Tensor& counts,
    int64_t l2_budget, int64_t l3_budget) {
  const auto int64 = torch::headeronly::ScalarType::Long;
  const auto fp32 = torch::headeronly::ScalarType::Float;
  STD_TORCH_CHECK(
      candidate_positions.device().is_cpu() &&
          candidate_scores.device().is_cpu() &&
          sink_positions.device().is_cpu() &&
          current_l3_positions.device().is_cpu() &&
          l2_indices.device().is_cpu() && l3_indices.device().is_cpu() &&
          evicted_indices.device().is_cpu() && counts.device().is_cpu(),
      "CPU selection tensors must be on CPU");
  STD_TORCH_CHECK(
      candidate_positions.dim() == 1 && candidate_scores.dim() == 1 &&
          sink_positions.dim() == 1 && current_l3_positions.dim() == 1 &&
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

  // Fast-path validation: caller guarantees unique non-negative positions
  // and sink membership structurally (see Python caller); only score
  // finiteness is re-checked here (O(N), no atomics, no O(N^2) scans).
  // Scores are this module's own scratch, so under the non-finite tolerance
  // they are neutralized in place: std::sort below requires a strict weak
  // ordering, which NaN would violate.
  float* sco_mut = const_cast<float*>(sco);
  for (int64_t i = 0; i < N; ++i) {
    if (!std::isfinite(sco_mut[i])) {
      STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                      "non-finite retention score");
      swapatt_note_nonfinite_query(1);
      sco_mut[i] = 0.0F;
    }
  }
  // order[r]: candidate index with rank r under (score descending,
  // absolute position ascending). Positions are unique, so this total
  // order assigns exactly the rank formerly counted by an O(N^2) double
  // loop; std::sort gives identical results in O(N log N).
  std::vector<int64_t> order(static_cast<size_t>(N));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
    if (sco[a] != sco[b]) {
      return sco[a] > sco[b];
    }
    return pos[a] < pos[b];
  });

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
    const int64_t i = order[static_cast<size_t>(r)];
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

// ---------------------------------------------------------------------------
// Ordered accepted-query tier replay (C++).
//
// Bit-exact port of retention.replay_accepted_queries together with the stable
// L2/L3/EVICTED selection it runs once per accepted row. Every step used to
// build ~110 Python CandidateRef objects, gather their scores through a
// dict/numpy path, dispatch the native selection, then rebuild three Python
// sets; the entire per-(request, layer) replay is now one call, which is what
// removes the GIL-bound host work from the commit phase.
//
// Score contract: universe_scores[a * U + u] must hold the score that the
// Python selector would return for universe_positions[u] on accepted row `a`
// -- the ring score when the position physically lives in the L1 ring, the
// cold-arena row score otherwise. Every candidate the replay can produce is
// either an initial cold position or a row displaced out of L1, and
// universe_positions is the sorted union of those, so the table is closed
// under the replay.
//
// Semantics mirrored exactly (see retention.select_retention):
//   * candidates rank by (score descending, absolute position ascending);
//   * sinks are pre-placed into L2 and hold their slots regardless of rank;
//   * the remaining L2 budget fills in rank order, then L3 up to its budget,
//     and the overflow is EVICTED;
//   * L1 is a FIFO queue: each accepted row is appended and the oldest rows
//     are displaced while the fill exceeds the L1 budget.
//
// Outputs: final L1 in queue order; final L2/L3/EVICTED ascending; and
// counts = {l1_fill, l2_fill, l3_fill, evicted_fill, promotions, demotions}.
// ---------------------------------------------------------------------------
void swapatt_cpu_replay_tier_plan(
    const torch::stable::Tensor& accepted_positions,
    const torch::stable::Tensor& universe_positions,
    const torch::stable::Tensor& universe_scores,
    const torch::stable::Tensor& l1_positions,
    const torch::stable::Tensor& l2_positions,
    const torch::stable::Tensor& l3_positions,
    const torch::stable::Tensor& sink_positions,
    const torch::stable::Tensor& evicted_positions,
    torch::stable::Tensor& l1_out, torch::stable::Tensor& l2_out,
    torch::stable::Tensor& l3_out, torch::stable::Tensor& evicted_out,
    torch::stable::Tensor& counts, int64_t l1_budget, int64_t l2_budget,
    int64_t l3_budget) {
  const auto i64 = torch::headeronly::ScalarType::Long;
  const auto f32 = torch::headeronly::ScalarType::Float;
  STD_TORCH_CHECK(accepted_positions.dim() == 1 &&
                      accepted_positions.scalar_type() == i64,
                  "accepted_positions must be rank-1 int64");
  STD_TORCH_CHECK(universe_positions.dim() == 1 &&
                      universe_positions.scalar_type() == i64,
                  "universe_positions must be rank-1 int64");
  STD_TORCH_CHECK(universe_scores.dim() == 2 &&
                      universe_scores.scalar_type() == f32,
                  "universe_scores must be rank-2 FP32");
  STD_TORCH_CHECK(l1_positions.scalar_type() == i64 &&
                      l2_positions.scalar_type() == i64 &&
                      l3_positions.scalar_type() == i64 &&
                      sink_positions.scalar_type() == i64 &&
                      evicted_positions.scalar_type() == i64,
                  "position inputs must be int64");
  STD_TORCH_CHECK(l1_out.scalar_type() == i64 && l2_out.scalar_type() == i64 &&
                      l3_out.scalar_type() == i64 &&
                      evicted_out.scalar_type() == i64 &&
                      counts.scalar_type() == i64,
                  "outputs must be int64");
  STD_TORCH_CHECK(
      accepted_positions.is_contiguous() && universe_positions.is_contiguous() &&
          universe_scores.is_contiguous() && l1_positions.is_contiguous() &&
          l2_positions.is_contiguous() && l3_positions.is_contiguous() &&
          sink_positions.is_contiguous() &&
          evicted_positions.is_contiguous(),
      "replay inputs must be contiguous");
  STD_TORCH_CHECK(l1_budget >= 1 && l2_budget >= 0 && l3_budget >= 0,
                  "replay budgets must be >= 1 (l2/l3 may be 0)");

  const int64_t A = accepted_positions.size(0);
  const int64_t U = universe_positions.size(0);
  STD_TORCH_CHECK(universe_scores.size(0) == A && universe_scores.size(1) == U,
                  "universe_scores must be [A, U]");
  const int64_t L1N = l1_positions.size(0);
  const int64_t L2N = l2_positions.size(0);
  const int64_t L3N = l3_positions.size(0);
  const int64_t SN = sink_positions.size(0);
  STD_TORCH_CHECK(SN <= l2_budget, "sink count exceeds l2 budget");
  STD_TORCH_CHECK(l1_out.size(0) >= l1_budget, "l1_out too small");
  STD_TORCH_CHECK(l2_out.size(0) >= l2_budget, "l2_out too small");
  STD_TORCH_CHECK(l3_out.size(0) >= l3_budget, "l3_out too small");
  STD_TORCH_CHECK(evicted_out.size(0) >= L2N + L3N + A + evicted_positions.size(0),
                  "evicted_out too small");
  STD_TORCH_CHECK(counts.size(0) >= 6, "counts must hold 6 values");

  const int64_t* acc =
      reinterpret_cast<const int64_t*>(accepted_positions.const_data_ptr());
  const int64_t* upos =
      reinterpret_cast<const int64_t*>(universe_positions.const_data_ptr());
  const float* usco =
      reinterpret_cast<const float*>(universe_scores.const_data_ptr());
  const int64_t* l1p =
      reinterpret_cast<const int64_t*>(l1_positions.const_data_ptr());
  const int64_t* l2p =
      reinterpret_cast<const int64_t*>(l2_positions.const_data_ptr());
  const int64_t* l3p =
      reinterpret_cast<const int64_t*>(l3_positions.const_data_ptr());
  const int64_t* sinkp =
      reinterpret_cast<const int64_t*>(sink_positions.const_data_ptr());
  int64_t* l1_out_p = reinterpret_cast<int64_t*>(l1_out.mutable_data_ptr());
  int64_t* l2_out_p = reinterpret_cast<int64_t*>(l2_out.mutable_data_ptr());
  int64_t* l3_out_p = reinterpret_cast<int64_t*>(l3_out.mutable_data_ptr());
  int64_t* ev_out_p = reinterpret_cast<int64_t*>(evicted_out.mutable_data_ptr());
  int64_t* cnt = reinterpret_cast<int64_t*>(counts.mutable_data_ptr());

  for (int64_t a = 1; a < A; ++a) {
    STD_TORCH_CHECK(acc[a] > acc[a - 1],
                    "accepted inputs must be in strictly ascending order");
  }

  // Position -> score lookup. universe_positions is sorted, so this is a
  // binary search; U is the closed candidate universe (initial cold + A).
  auto score_of = [&](int64_t a, int64_t pos) -> float {
    const int64_t* lo = upos;
    const int64_t* hi = upos + U;
    const int64_t* it = std::lower_bound(lo, hi, pos);
    STD_TORCH_CHECK(it != hi && *it == pos,
                    "replay candidate position is not in the universe");
    float v = usco[a * U + (it - lo)];
    if (!std::isfinite(v)) {
      STD_TORCH_CHECK(swapatt_allow_nonfinite_query(),
                      "non-finite retention score");
      swapatt_note_nonfinite_query(1);
      v = 0.0F;
    }
    return v;
  };

  std::vector<int64_t> l1(l1p, l1p + L1N);
  std::set<int64_t> l2(l2p, l2p + L2N);
  std::set<int64_t> l3(l3p, l3p + L3N);
  const std::set<int64_t> sinks(sinkp, sinkp + SN);
  // The evicted set is cumulative: it carries the partition's previous
  // evictions and grows by each step's unretained candidates.
  const int64_t EN = evicted_positions.size(0);
  const int64_t* evp =
      reinterpret_cast<const int64_t*>(evicted_positions.const_data_ptr());
  std::set<int64_t> evicted(evp, evp + EN);
  std::set<int64_t> round_positions;
  for (int64_t s : sinks) {
    STD_TORCH_CHECK(l2.count(s) != 0 || l3.count(s) != 0,
                    "sink row is not a current cold row");
  }
  std::set<int64_t> prev_l2 = l2;
  std::set<int64_t> prev_l3 = l3;
  int64_t promotions = 0;
  int64_t demotions = 0;

  std::vector<int64_t> cand_pos;
  std::vector<float> cand_score;
  std::vector<int64_t> order;
  std::vector<int64_t> sel_l2;
  std::vector<int64_t> sel_l3;
  std::vector<int64_t> sel_ev;

  for (int64_t a = 0; a < A; ++a) {
    const int64_t apos = acc[a];
    round_positions.insert(apos);
    l1.push_back(apos);
    int64_t displaced = std::numeric_limits<int64_t>::min();
    while (static_cast<int64_t>(l1.size()) > l1_budget) {
      // The displaced row's CandidateSource (TARGET vs L1) only selected the
      // score map in Python; both resolve through the ring, which the caller
      // already encoded in universe_scores, so only the position is needed.
      displaced = l1.front();
      l1.erase(l1.begin());
    }

    // Candidates: sorted(l2 | l3), then the displaced row (if any).
    cand_pos.clear();
    cand_score.clear();
    auto i2 = l2.begin();
    auto i3 = l3.begin();
    while (i2 != l2.end() || i3 != l3.end()) {
      int64_t p;
      if (i2 == l2.end()) {
        p = *i3++;
      } else if (i3 == l3.end()) {
        p = *i2++;
      } else if (*i2 <= *i3) {
        p = *i2++;
      } else {
        p = *i3++;
      }
      cand_pos.push_back(p);
      cand_score.push_back(score_of(a, p));
    }
    if (displaced != std::numeric_limits<int64_t>::min()) {
      STD_TORCH_CHECK(l2.count(displaced) == 0 && l3.count(displaced) == 0,
                      "displaced row already retained");
      cand_pos.push_back(displaced);
      cand_score.push_back(score_of(a, displaced));
    }
    const int64_t N = static_cast<int64_t>(cand_pos.size());

    // Stable selection: rank by (score descending, position ascending).
    // Positions are unique, so the order is total and std::sort is
    // deterministic.
    order.resize(static_cast<size_t>(N));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::sort(order.begin(), order.end(), [&](int64_t x, int64_t y) {
      const float sx = cand_score[static_cast<size_t>(x)];
      const float sy = cand_score[static_cast<size_t>(y)];
      if (sx != sy) {
        return sx > sy;
      }
      return cand_pos[static_cast<size_t>(x)] <
             cand_pos[static_cast<size_t>(y)];
    });
    std::set<int64_t> placed(sinks);
    sel_l2.assign(sinks.begin(), sinks.end());
    sel_l3.clear();
    sel_ev.clear();
    for (int64_t i : order) {
      const int64_t p = cand_pos[static_cast<size_t>(i)];
      if (placed.count(p) != 0) {
        continue;
      }
      placed.insert(p);
      if (static_cast<int64_t>(sel_l2.size()) < l2_budget) {
        sel_l2.push_back(p);
      } else if (static_cast<int64_t>(sel_l3.size()) < l3_budget) {
        sel_l3.push_back(p);
      } else {
        sel_ev.push_back(p);
      }
    }
    std::sort(sel_l2.begin(), sel_l2.end());
    std::sort(sel_l3.begin(), sel_l3.end());
    std::sort(sel_ev.begin(), sel_ev.end());

    // Replay bookkeeping (counters are the only consumer of StableSelection).
    for (int64_t p : sel_l2) {
      if (prev_l3.count(p) != 0) {
        ++promotions;
      }
    }
    for (int64_t p : sel_l3) {
      if (prev_l2.count(p) != 0) {
        ++demotions;
      }
    }
    std::set<int64_t> retained(sel_l2.begin(), sel_l2.end());
    retained.insert(sel_l3.begin(), sel_l3.end());
    for (int64_t p : cand_pos) {
      if (retained.count(p) == 0) {
        evicted.insert(p);
      }
    }
    l2 = std::set<int64_t>(sel_l2.begin(), sel_l2.end());
    l3 = std::set<int64_t>(sel_l3.begin(), sel_l3.end());
    prev_l2 = l2;
    prev_l3 = l3;
  }

  STD_TORCH_CHECK(l1_out.size(0) >= static_cast<int64_t>(l1.size()),
                  "l1_out too small for the final fill");
  STD_TORCH_CHECK(l2_out.size(0) >= static_cast<int64_t>(l2.size()),
                  "l2_out too small for the final fill");
  STD_TORCH_CHECK(l3_out.size(0) >= static_cast<int64_t>(l3.size()),
                  "l3_out too small for the final fill");
  for (size_t k = 0; k < l1.size(); ++k) {
    l1_out_p[k] = l1[k];
  }
  int64_t kk = 0;
  for (int64_t p : l2) {
    l2_out_p[kk++] = p;
  }
  kk = 0;
  for (int64_t p : l3) {
    l3_out_p[kk++] = p;
  }
  kk = 0;
  for (int64_t p : evicted) {
    ev_out_p[kk++] = p;
  }
  cnt[0] = static_cast<int64_t>(l1.size());
  cnt[1] = static_cast<int64_t>(l2.size());
  cnt[2] = static_cast<int64_t>(l3.size());
  cnt[3] = static_cast<int64_t>(evicted.size());
  cnt[4] = promotions;
  cnt[5] = demotions;
}
