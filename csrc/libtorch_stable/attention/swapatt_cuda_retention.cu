// SPDX-License-Identifier: Apache-2.0
// Deterministic FP32 retention scorer. This file is compiled with -fmad=false.
#include "../ops.h"
#include "../torch_utils.h"

#include <algorithm>
#include <cuda_fp16.h>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

__device__ __forceinline__ float half_to_float(uint16_t value) {
  // Native IEEE 754 FP16->FP32 conversion (single cvt.f32.f16 instruction).
  // Bit-exact with the software path for normal/zero/denormal values; NaN
  // payloads may differ but NaNs are rejected by the isfinite status check
  // before any score is consumed.
  return __half2float(__ushort_as_half(static_cast<unsigned short>(value)));
}

__device__ __forceinline__ void set_status(int32_t* status, int32_t code) {
  atomicCAS(status, 0, code);
}

__global__ void retention_kernel(const uint16_t* query, const uint16_t* keys,
                                 float* scores, int32_t* status,
                                 int64_t key_start, int64_t key_count,
                                 int64_t q_heads, int64_t kv_heads,
                                 int64_t head_dim, int64_t groups,
                                 float scale) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    for (int64_t i = 0; i < q_heads * head_dim; ++i) {
      if (!::isfinite(half_to_float(query[i]))) {
        set_status(status, 1);
        return;
      }
    }
  }
  if (row >= key_count) return;
  const uint16_t* key = keys + (key_start + row) * kv_heads * head_dim;
  float acc = 0.0F;
  for (int64_t kv = 0; kv < kv_heads; ++kv) {
    for (int64_t qh = 0; qh < groups; ++qh) {
      const int64_t q_head = kv * groups + qh;
      float dot = 0.0F;
      for (int64_t d = 0; d < head_dim; ++d) {
        const float q = half_to_float(query[q_head * head_dim + d]);
        const float k = half_to_float(key[kv * head_dim + d]);
        if (!::isfinite(k)) {
          set_status(status, 1);
          return;
        }
        dot = dot + q * k;
      }
      dot = dot * scale;
      acc = acc + dot;
    }
  }
  acc = acc / static_cast<float>(q_heads);
  if (!::isfinite(acc)) {
    set_status(status, 2);
    return;
  }
  scores[row] = acc;
}

}  // namespace

void swapatt_cuda_retention_scores(const torch::stable::Tensor& query,
                                   const torch::stable::Tensor& keys,
                                   torch::stable::Tensor& scores,
                                   torch::stable::Tensor& status,
                                   int64_t key_start, int64_t key_count,
                                   double scale, int64_t num_kv_groups) {
  const auto fp16 = torch::headeronly::ScalarType::Half;
  const auto fp32 = torch::headeronly::ScalarType::Float;
  const auto int32 = torch::headeronly::ScalarType::Int;
  STD_TORCH_CHECK(query.device().is_cuda() && keys.device().is_cuda() &&
                      scores.device().is_cuda() && status.device().is_cuda(),
                  "CUDA retention tensors must be on CUDA");
  STD_TORCH_CHECK(query.get_device_index() == keys.get_device_index() &&
                      query.get_device_index() == scores.get_device_index() &&
                      query.get_device_index() == status.get_device_index(),
                  "CUDA retention tensors must share a device");
  STD_TORCH_CHECK(query.dim() == 2 && keys.dim() == 3 && scores.dim() == 1 &&
                      status.dim() == 1 && status.size(0) == 1,
                  "CUDA retention tensor ranks invalid");
  STD_TORCH_CHECK(query.scalar_type() == fp16 && keys.scalar_type() == fp16 &&
                      scores.scalar_type() == fp32 &&
                      status.scalar_type() == int32,
                  "CUDA retention dtype mismatch");
  STD_TORCH_CHECK(query.is_contiguous() && keys.is_contiguous() &&
                      scores.is_contiguous() && status.is_contiguous(),
                  "CUDA retention inputs must be contiguous");
  const int64_t q_heads = query.size(0);
  const int64_t head_dim = query.size(1);
  const int64_t kv_heads = keys.size(1);
  STD_TORCH_CHECK(q_heads > 0 && kv_heads > 0 && head_dim == 128 &&
                      keys.size(2) == head_dim,
                  "retention requires [q_heads, 128] query and "
                  "[rows, kv_heads, 128] keys");
  STD_TORCH_CHECK(
      num_kv_groups > 0 && q_heads % num_kv_groups == 0 &&
          q_heads / num_kv_groups == kv_heads,
      "retention GQA mapping mismatch");
  STD_TORCH_CHECK(key_start >= 0 && key_count >= 0 &&
                      key_start <= keys.size(0) &&
                      key_count <= keys.size(0) - key_start,
                  "retention key span out of range");
  STD_TORCH_CHECK(scores.size(0) == key_count,
                  "retention score count mismatch");
  const float scale_f = static_cast<float>(scale);
  STD_TORCH_CHECK(std::isfinite(scale_f), "non-finite retention scale");
  const torch::stable::accelerator::DeviceGuard guard(
      scores.get_device_index());
  auto stream = get_current_cuda_stream();
  const int64_t blocks = key_count == 0 ? 1 : (key_count + 255) / 256;
  retention_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(query.const_data_ptr()),
      reinterpret_cast<const uint16_t*>(keys.const_data_ptr()),
      reinterpret_cast<float*>(scores.mutable_data_ptr()),
      reinterpret_cast<int32_t*>(status.mutable_data_ptr()), key_start,
      key_count, q_heads, kv_heads, head_dim, num_kv_groups, scale_f);
}

__global__ void swapatt_cuda_paged_retention_validate_kernel(
    const uint16_t* __restrict__ query, int64_t query_elems,
    const int64_t* __restrict__ block_table, int32_t* __restrict__ status,
    int64_t block_table_start, int64_t required_blocks, int64_t num_blocks) {
  for (int64_t i = threadIdx.x; i < query_elems;) {
    if (!::isfinite(half_to_float(query[i]))) {
      set_status(status, 1);
    }
    if (i >= query_elems - blockDim.x) {
      break;
    }
    i += blockDim.x;
  }

  for (int64_t i = threadIdx.x; i < required_blocks;) {
    const int64_t block_id = block_table[block_table_start + i];
    if (block_id < 0 || block_id >= num_blocks) {
      set_status(status, 1);
    }
    if (i >= required_blocks - blockDim.x) {
      break;
    }
    i += blockDim.x;
  }
}

__global__ void swapatt_cuda_paged_retention_scores_kernel(
    const uint16_t* __restrict__ query,  // [16, 128]
    const uint16_t* __restrict__ kv_cache,
    // [num_blocks, 2, block_size, 8, 128]
    const int64_t* __restrict__ block_table,  // [max_blocks]
    float* __restrict__ scores,               // [count]
    int32_t* __restrict__ status,             // [1]
    int64_t abs_start, int64_t count, int64_t block_size, int64_t num_kv_groups,
    int64_t q_heads, int64_t kv_heads, int64_t head_dim, int64_t num_blocks,
    float scale) {
  const int64_t first_row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row = first_row; row < count;) {
    if (status[0] != 0) {
      return;
    }
    const int64_t position = abs_start + row;
    const int64_t block_table_index = position / block_size;
    const int64_t block_offset = position % block_size;
    const int64_t block_id = block_table[block_table_index];
    if (block_id < 0 || block_id >= num_blocks) {
      set_status(status, 1);
      return;
    }
    const int64_t kv_stride = kv_heads * head_dim;
    const int64_t block_stride = 2 * block_size * kv_stride;
    const uint16_t* k_row =
        kv_cache + block_id * block_stride + block_offset * kv_stride;
    float acc = 0.0F;
    for (int64_t kv = 0; kv < kv_heads; ++kv) {
      for (int64_t qh = 0; qh < num_kv_groups; ++qh) {
        const int64_t q_head = kv * num_kv_groups + qh;
        float dot = 0.0F;
        for (int64_t d = 0; d < head_dim; ++d) {
          const float qv = half_to_float(query[q_head * head_dim + d]);
          const float kvv = half_to_float(k_row[kv * head_dim + d]);
          if (!::isfinite(qv) || !::isfinite(kvv)) {
            set_status(status, 1);
            return;
          }
          dot = dot + qv * kvv;
        }
        dot = dot * scale;
        acc = acc + dot;
      }
    }
    acc = acc / static_cast<float>(q_heads);
    if (!::isfinite(acc)) {
      set_status(status, 2);
      return;
    }
    scores[row] = acc;
    if (row >= count - stride) {
      break;
    }
    row += stride;
  }
}

void swapatt_cuda_paged_retention_scores(
    const torch::stable::Tensor& query, const torch::stable::Tensor& kv_cache,
    const torch::stable::Tensor& block_table, torch::stable::Tensor& scores,
    torch::stable::Tensor& status, int64_t abs_start, int64_t count,
    double scale, int64_t num_kv_groups) {
  const auto fp16 = torch::headeronly::ScalarType::Half;
  const auto fp32 = torch::headeronly::ScalarType::Float;
  const auto int64 = torch::headeronly::ScalarType::Long;
  const auto int32 = torch::headeronly::ScalarType::Int;
  STD_TORCH_CHECK(query.device().is_cuda() && kv_cache.device().is_cuda() &&
                      block_table.device().is_cuda() &&
                      scores.device().is_cuda() && status.device().is_cuda(),
                  "paged retention tensors must be on CUDA");
  STD_TORCH_CHECK(
      query.get_device_index() == kv_cache.get_device_index() &&
          query.get_device_index() == block_table.get_device_index() &&
          query.get_device_index() == scores.get_device_index() &&
          query.get_device_index() == status.get_device_index(),
      "paged retention tensors must share a device");
  STD_TORCH_CHECK(query.dim() == 2 && kv_cache.dim() == 5 &&
                      block_table.dim() == 1 && scores.dim() == 1 &&
                      status.dim() == 1 && status.size(0) == 1,
                  "paged retention tensor ranks invalid");
  STD_TORCH_CHECK(
      query.scalar_type() == fp16 && kv_cache.scalar_type() == fp16 &&
          block_table.scalar_type() == int64 && scores.scalar_type() == fp32 &&
          status.scalar_type() == int32,
      "paged retention dtype mismatch");
  STD_TORCH_CHECK(query.is_contiguous() && kv_cache.is_contiguous() &&
                      block_table.is_contiguous() && scores.is_contiguous() &&
                      status.is_contiguous(),
                  "paged retention inputs must be contiguous");
  const int64_t q_heads = query.size(0);
  const int64_t head_dim = query.size(1);
  const int64_t num_blocks = kv_cache.size(0);
  const int64_t planes = kv_cache.size(1);
  const int64_t kv_heads = kv_cache.size(3);
  const int64_t block_size = kv_cache.size(2);
  STD_TORCH_CHECK(
      q_heads > 0 && planes == 2 && block_size > 0 && kv_heads > 0 &&
          head_dim == 128 && kv_cache.size(4) == 128,
      "paged retention requires [num_blocks, 2, positive block_size, "
      "kv_heads, 128] kv_cache");
  STD_TORCH_CHECK(num_kv_groups > 0 && q_heads % num_kv_groups == 0 &&
                      q_heads / num_kv_groups == kv_heads,
                  "retention GQA mapping mismatch");
  STD_TORCH_CHECK(abs_start >= 0 && count >= 0,
                  "paged retention range must be non-negative");
  STD_TORCH_CHECK(scores.size(0) == count, "paged score count mismatch");

  const float scale_f = static_cast<float>(scale);
  STD_TORCH_CHECK(std::isfinite(scale) && std::isfinite(scale_f),
                  "non-finite retention scale");
  constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
  STD_TORCH_CHECK(abs_start <= kInt64Max - count,
                  "paged retention int64 range overflow");
  const int64_t kv_stride = kv_heads * head_dim;
  STD_TORCH_CHECK(block_size <= kInt64Max / (2 * kv_stride),
                  "paged retention block stride overflow");
  const int64_t block_stride = 2 * block_size * kv_stride;
  STD_TORCH_CHECK(num_blocks <= kInt64Max / block_stride,
                  "paged retention cache size overflow");

  const int64_t block_table_size = block_table.size(0);
  int64_t required_blocks = 0;
  int64_t block_table_start = 0;
  if (count > 0) {
    block_table_start = abs_start / block_size;
    const int64_t block_offset = abs_start % block_size;
    const int64_t full_blocks = count / block_size;
    const int64_t remainder = count % block_size;
    required_blocks = full_blocks;
    if (remainder != 0) {
      ++required_blocks;
      if (block_offset != 0 && remainder > block_size - block_offset) {
        ++required_blocks;
      }
    } else if (block_offset != 0) {
      ++required_blocks;
    }
    STD_TORCH_CHECK(block_table_start <= block_table_size &&
                        required_blocks <= block_table_size - block_table_start,
                    "paged retention block-table coverage is insufficient");
  }

  const torch::stable::accelerator::DeviceGuard device_guard(
      scores.get_device_index());
  auto stream = get_current_cuda_stream(scores.get_device_index());
  constexpr int kThreads = 256;
  constexpr int64_t kMaxGrid = 65535;
  swapatt_cuda_paged_retention_validate_kernel<<<1, kThreads, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(query.const_data_ptr()),
      q_heads * head_dim,
      reinterpret_cast<const int64_t*>(block_table.const_data_ptr()),
      reinterpret_cast<int32_t*>(status.mutable_data_ptr()), block_table_start,
      required_blocks, num_blocks);
  if (count == 0) {
    return;
  }
  const int64_t required_grid = count / kThreads + (count % kThreads != 0);
  const int grid = static_cast<int>(std::min(required_grid, kMaxGrid));
  swapatt_cuda_paged_retention_scores_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(query.const_data_ptr()),
      reinterpret_cast<const uint16_t*>(kv_cache.const_data_ptr()),
      reinterpret_cast<const int64_t*>(block_table.const_data_ptr()),
      reinterpret_cast<float*>(scores.mutable_data_ptr()),
      reinterpret_cast<int32_t*>(status.mutable_data_ptr()), abs_start, count,
      block_size, num_kv_groups, q_heads, kv_heads, head_dim, num_blocks,
      scale_f);
}

namespace {

__device__ __forceinline__ void insertion_sort_positions(int64_t* arr,
                                                         int64_t n) {
  for (int64_t i = 1; i < n; ++i) {
    const int64_t value = arr[i];
    int64_t j = i - 1;
    while (j >= 0 && arr[j] > value) {
      arr[j + 1] = arr[j];
      --j;
    }
    arr[j + 1] = value;
  }
}

__global__ void swapatt_cuda_select_retention_kernel(
    const int64_t* __restrict__ candidate_positions,   // [N]
    const float* __restrict__ candidate_scores,        // [N]
    const int64_t* __restrict__ sink_positions,        // [S]
    const int64_t* __restrict__ current_l3_positions,  // [M]
    int64_t* __restrict__ rank_scratch,                // [N]
    int64_t* __restrict__ l2_indices,                  // [l2_budget]
    int64_t* __restrict__ l3_indices,                  // [l3_budget]
    int64_t* __restrict__ evicted_indices,             // [N]
    int64_t* __restrict__ counts,                      // [4]
    int32_t* __restrict__ status,                      // [1]
    int64_t N, int64_t S, int64_t M, int64_t l2_budget, int64_t l3_budget) {
  const int64_t tid = threadIdx.x;
  const int64_t nthreads = blockDim.x;
  // Parallel per-candidate validation + rank over N (grid-stride). The rank
  // of candidate i is the number of candidates strictly above it by
  // (score descending, absolute position ascending). Errors use set_status's
  // atomic CAS so the first detected violation wins; any non-zero status is
  // fail-closed and the selection below is skipped. Codes: 1 non-finite
  // score, 2 negative candidate position, 3 duplicate candidate positions,
  // 4 negative sink position, 5 duplicate sink positions, 6 negative current
  // L3 position, 7 sink row not among candidates.
  for (int64_t i = tid; i < N; i += nthreads) {
    if (!::isfinite(candidate_scores[i])) {
      set_status(status, 1);
      continue;
    }
    if (candidate_positions[i] < 0) {
      set_status(status, 2);
      continue;
    }
    for (int64_t j = 0; j < i; ++j) {
      if (candidate_positions[j] == candidate_positions[i]) {
        set_status(status, 3);
        break;
      }
    }
    int64_t r = 0;
    for (int64_t j = 0; j < N; ++j) {
      if (candidate_scores[j] > candidate_scores[i] ||
          (candidate_scores[j] == candidate_scores[i] &&
           candidate_positions[j] < candidate_positions[i])) {
        ++r;
      }
    }
    rank_scratch[i] = r;
  }
  __syncthreads();
  if (tid != 0) {
    return;
  }
  for (int64_t s = 0; s < S; ++s) {
    if (sink_positions[s] < 0) {
      set_status(status, 4);
      return;
    }
    for (int64_t t = 0; t < s; ++t) {
      if (sink_positions[t] == sink_positions[s]) {
        set_status(status, 5);
        return;
      }
    }
  }
  for (int64_t m = 0; m < M; ++m) {
    if (current_l3_positions[m] < 0) {
      set_status(status, 6);
      return;
    }
  }
  for (int64_t s = 0; s < S; ++s) {
    bool found = false;
    for (int64_t i = 0; i < N; ++i) {
      if (candidate_positions[i] == sink_positions[s]) {
        found = true;
        break;
      }
    }
    if (!found) {
      set_status(status, 7);
      return;
    }
  }
  if (status[0] != 0) {
    return;
  }
  // Inverse permutation in evicted_indices (reused as scratch): index r maps
  // to the candidate with rank r. The later evicted writes clobber only the
  // already-consumed low-rank inverse entries, so no extra buffer is needed.
  for (int64_t i = 0; i < N; ++i) {
    evicted_indices[rank_scratch[i]] = i;
  }
  int64_t l2_count = S;
  for (int64_t s = 0; s < S; ++s) {
    l2_indices[s] = sink_positions[s];
  }
  insertion_sort_positions(l2_indices, l2_count);
  int64_t l3_count = 0;
  int64_t evicted_count = 0;
  for (int64_t r = 0; r < N; ++r) {
    const int64_t i = evicted_indices[r];
    bool is_sink = false;
    for (int64_t s = 0; s < S; ++s) {
      if (candidate_positions[i] == sink_positions[s]) {
        is_sink = true;
        break;
      }
    }
    if (is_sink) {
      continue;
    }
    const int64_t p = candidate_positions[i];
    if (l2_count < l2_budget) {
      l2_indices[l2_count++] = p;
    } else if (l3_count < l3_budget) {
      l3_indices[l3_count++] = p;
    } else {
      evicted_indices[evicted_count++] = p;
    }
  }
  insertion_sort_positions(l2_indices, l2_count);
  insertion_sort_positions(l3_indices, l3_count);
  insertion_sort_positions(evicted_indices, evicted_count);
  int64_t trigger = 0;
  for (int64_t k = 0; k < l2_count; ++k) {
    for (int64_t m = 0; m < M; ++m) {
      if (current_l3_positions[m] == l2_indices[k]) {
        trigger = 1;
        break;
      }
    }
    if (trigger) {
      break;
    }
  }
  counts[0] = l2_count;
  counts[1] = l3_count;
  counts[2] = evicted_count;
  counts[3] = trigger;
}

}  // namespace

void swapatt_cuda_select_retention(
    const torch::stable::Tensor& candidate_positions,
    const torch::stable::Tensor& candidate_scores,
    const torch::stable::Tensor& sink_positions,
    const torch::stable::Tensor& current_l3_positions,
    torch::stable::Tensor& rank_scratch, torch::stable::Tensor& l2_indices,
    torch::stable::Tensor& l3_indices, torch::stable::Tensor& evicted_indices,
    torch::stable::Tensor& counts, torch::stable::Tensor& status,
    int64_t l2_budget, int64_t l3_budget) {
  const auto int64 = torch::headeronly::ScalarType::Long;
  const auto fp32 = torch::headeronly::ScalarType::Float;
  const auto int32 = torch::headeronly::ScalarType::Int;
  STD_TORCH_CHECK(
      candidate_positions.device().is_cuda() &&
          candidate_scores.device().is_cuda() &&
          sink_positions.device().is_cuda() &&
          current_l3_positions.device().is_cuda() &&
          rank_scratch.device().is_cuda() && l2_indices.device().is_cuda() &&
          l3_indices.device().is_cuda() && evicted_indices.device().is_cuda() &&
          counts.device().is_cuda() && status.device().is_cuda(),
      "CUDA selection tensors must be on CUDA");
  STD_TORCH_CHECK(
      candidate_positions.get_device_index() ==
              candidate_scores.get_device_index() &&
          candidate_positions.get_device_index() ==
              sink_positions.get_device_index() &&
          candidate_positions.get_device_index() ==
              current_l3_positions.get_device_index() &&
          candidate_positions.get_device_index() ==
              rank_scratch.get_device_index() &&
          candidate_positions.get_device_index() ==
              l2_indices.get_device_index() &&
          candidate_positions.get_device_index() ==
              l3_indices.get_device_index() &&
          candidate_positions.get_device_index() ==
              evicted_indices.get_device_index() &&
          candidate_positions.get_device_index() == counts.get_device_index() &&
          candidate_positions.get_device_index() == status.get_device_index(),
      "CUDA selection tensors must share a device");
  STD_TORCH_CHECK(
      candidate_positions.dim() == 1 && candidate_scores.dim() == 1 &&
          sink_positions.dim() == 1 && current_l3_positions.dim() == 1 &&
          rank_scratch.dim() == 1 && l2_indices.dim() == 1 &&
          l3_indices.dim() == 1 && evicted_indices.dim() == 1 &&
          counts.dim() == 1 && status.dim() == 1 && status.size(0) == 1,
      "CUDA selection tensor ranks invalid");
  STD_TORCH_CHECK(candidate_positions.scalar_type() == int64 &&
                      candidate_scores.scalar_type() == fp32 &&
                      sink_positions.scalar_type() == int64 &&
                      current_l3_positions.scalar_type() == int64 &&
                      rank_scratch.scalar_type() == int64 &&
                      l2_indices.scalar_type() == int64 &&
                      l3_indices.scalar_type() == int64 &&
                      evicted_indices.scalar_type() == int64 &&
                      counts.scalar_type() == int64 &&
                      status.scalar_type() == int32,
                  "CUDA selection dtype mismatch");
  const int64_t N = candidate_positions.size(0);
  STD_TORCH_CHECK(
      candidate_positions.is_contiguous() && candidate_scores.is_contiguous() &&
          sink_positions.is_contiguous() &&
          current_l3_positions.is_contiguous() &&
          rank_scratch.is_contiguous() && l2_indices.is_contiguous() &&
          l3_indices.is_contiguous() && evicted_indices.is_contiguous() &&
          counts.is_contiguous() && status.is_contiguous(),
      "CUDA selection tensors must be contiguous");
  STD_TORCH_CHECK(candidate_scores.size(0) == N, "score count mismatch");
  STD_TORCH_CHECK(rank_scratch.size(0) >= N, "rank scratch too small");
  STD_TORCH_CHECK(evicted_indices.size(0) >= N && counts.size(0) >= 4,
                  "insufficient selection output capacity");
  STD_TORCH_CHECK(l2_budget >= 0 && l3_budget >= 0 &&
                      l2_indices.size(0) >= l2_budget &&
                      l3_indices.size(0) >= l3_budget,
                  "invalid selection budget");
  const int64_t S = sink_positions.size(0);
  STD_TORCH_CHECK(S <= l2_budget, "sink count exceeds l2 budget");
  const int64_t M = current_l3_positions.size(0);
  STD_TORCH_CHECK(N <= 2048, "candidate count exceeds 2048");

  const torch::stable::accelerator::DeviceGuard device_guard(
      counts.get_device_index());
  auto stream = get_current_cuda_stream();
  swapatt_cuda_select_retention_kernel<<<1, 1024, 0, stream>>>(
      reinterpret_cast<const int64_t*>(candidate_positions.const_data_ptr()),
      reinterpret_cast<const float*>(candidate_scores.const_data_ptr()),
      reinterpret_cast<const int64_t*>(sink_positions.const_data_ptr()),
      reinterpret_cast<const int64_t*>(current_l3_positions.const_data_ptr()),
      reinterpret_cast<int64_t*>(rank_scratch.mutable_data_ptr()),
      reinterpret_cast<int64_t*>(l2_indices.mutable_data_ptr()),
      reinterpret_cast<int64_t*>(l3_indices.mutable_data_ptr()),
      reinterpret_cast<int64_t*>(evicted_indices.mutable_data_ptr()),
      reinterpret_cast<int64_t*>(counts.mutable_data_ptr()),
      reinterpret_cast<int32_t*>(status.mutable_data_ptr()), N, S, M, l2_budget,
      l3_budget);
}
