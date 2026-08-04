// SPDX-License-Identifier: Apache-2.0
// Deterministic FP32 retention scorer. This file is compiled with -fmad=false.
#include "../ops.h"
#include "../torch_utils.h"

#include <bit>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float half_to_float(uint16_t value) {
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
    bits = sign | (static_cast<uint32_t>(exponent + 112) << 23) |
           (mantissa << 13);
  }
  return std::bit_cast<float>(bits);
}

__device__ __forceinline__ void set_status(int32_t* status, int32_t code) {
  atomicCAS(status, 0, code);
}

__global__ void retention_kernel(const uint16_t* query, const uint16_t* keys,
                                 float* scores, int32_t* status,
                                 int64_t key_start, int64_t key_count,
                                 int64_t groups, float scale) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row == 0) {
    for (int64_t i = 0; i < 16 * 128; ++i) {
      if (!::isfinite(half_to_float(query[i]))) {
        set_status(status, 1);
        return;
      }
    }
  }
  if (row >= key_count) return;
  const uint16_t* key = keys + (key_start + row) * 8 * 128;
  float acc = 0.0F;
  for (int64_t kv = 0; kv < 8; ++kv) {
    for (int64_t qh = 0; qh < groups; ++qh) {
      const int64_t q_head = kv * groups + qh;
      float dot = 0.0F;
      for (int64_t d = 0; d < 128; ++d) {
        const float q = half_to_float(query[q_head * 128 + d]);
        const float k = half_to_float(key[kv * 128 + d]);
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
  acc = acc / 16.0F;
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
                      scores.scalar_type() == fp32 && status.scalar_type() == int32,
                  "CUDA retention dtype mismatch");
  STD_TORCH_CHECK(query.is_contiguous() && keys.is_contiguous() &&
                      scores.is_contiguous() && status.is_contiguous(),
                  "CUDA retention inputs must be contiguous");
  STD_TORCH_CHECK(query.size(0) == 16 && query.size(1) == 128 &&
                      keys.size(1) == 8 && keys.size(2) == 128,
                  "retention requires exact Qwen 16/8/128 dimensions");
  STD_TORCH_CHECK(num_kv_groups > 0 && 16 % num_kv_groups == 0 &&
                      16 / num_kv_groups == 8,
                  "retention GQA mapping mismatch");
  STD_TORCH_CHECK(key_start >= 0 && key_count >= 0 &&
                      key_start <= keys.size(0) &&
                      key_count <= keys.size(0) - key_start,
                  "retention key span out of range");
  STD_TORCH_CHECK(scores.size(0) == key_count,
                  "retention score count mismatch");
  const float scale_f = static_cast<float>(scale);
  STD_TORCH_CHECK(std::isfinite(scale_f), "non-finite retention scale");
  const torch::stable::accelerator::DeviceGuard guard(scores.get_device_index());
  auto stream = get_current_cuda_stream();
  const int64_t blocks = key_count == 0 ? 1 : (key_count + 255) / 256;
  retention_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(query.const_data_ptr()),
      reinterpret_cast<const uint16_t*>(keys.const_data_ptr()),
      reinterpret_cast<float*>(scores.mutable_data_ptr()),
      reinterpret_cast<int32_t*>(status.mutable_data_ptr()), key_start,
      key_count, num_kv_groups, scale_f);
}
