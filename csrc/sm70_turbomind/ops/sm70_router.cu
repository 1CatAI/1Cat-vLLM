// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <pybind11/pybind11.h>
#include <torch/library.h>
#include <torch/types.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include "sm70_router.cuh"

namespace {

void check_output(const torch::Tensor& tensor, const torch::Tensor& logits,
                  at::ScalarType type) {
  TORCH_CHECK(tensor.device() == logits.device() &&
                  tensor.scalar_type() == type && tensor.is_contiguous() &&
                  tensor.sizes() == at::IntArrayRef({logits.size(0), 10}),
              "Expected same-device contiguous router output [M,10]");
}
void check_logits(const torch::Tensor& logits, int max_m = 20) {
  TORCH_CHECK(
      logits.is_cuda() && logits.scalar_type() == at::kHalf &&
          logits.is_contiguous() && logits.dim() == 2 && logits.size(0) >= 1 &&
          logits.size(0) <= max_m && logits.size(1) == 512,
      "Expected contiguous CUDA FP16 router logits [M1..", max_m, ",512]");
}
void check_sm70() {
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 router requires V100");
}
void launch_top10(torch::Tensor weights, torch::Tensor ids,
                  torch::Tensor source, torch::Tensor logits, int max_m) {
  check_logits(logits, max_m);
  const c10::cuda::CUDAGuard guard(logits.device());
  check_sm70();
  check_output(weights, logits, at::kFloat);
  check_output(ids, logits, at::kInt);
  check_output(source, logits, at::kInt);
  const int m = logits.size(0);
  if (m >= 1 && m <= 8 &&
      reinterpret_cast<uintptr_t>(logits.data_ptr()) % 8 == 0) {
    vllm::sm70_router::select_and_plan_m8_kernel<false>
        <<<1, m * 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const half*>(logits.data_ptr()),
            weights.data_ptr<float>(), ids.data_ptr<int>(),
            source.data_ptr<int>(), nullptr, nullptr, nullptr, nullptr, m);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const int warps = m >= 4 ? 4 : 1;
  vllm::sm70_router::select_kernel<<<(m + warps - 1) / warps, warps * 32, 0,
                                     at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(logits.data_ptr()),
      weights.data_ptr<float>(), ids.data_ptr<int>(), source.data_ptr<int>(),
      m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void top10(torch::Tensor weights, torch::Tensor ids, torch::Tensor source,
           torch::Tensor logits) {
  launch_top10(weights, ids, source, logits, 20);
}
void top10_batch(torch::Tensor weights, torch::Tensor ids, torch::Tensor source,
                 torch::Tensor logits) {
  launch_top10(weights, ids, source, logits, 64);
}
void top8_e256_batch(torch::Tensor weights, torch::Tensor ids,
                     torch::Tensor source, torch::Tensor logits) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kHalf &&
                  logits.is_contiguous() && logits.dim() == 2 &&
                  logits.size(0) >= 1 && logits.size(0) <= 64 &&
                  logits.size(1) == 256,
              "Expected contiguous CUDA FP16 router logits [M1..64,256]");
  const c10::cuda::CUDAGuard guard(logits.device());
  check_sm70();
  auto check_out8 = [&](const torch::Tensor& tensor, at::ScalarType type) {
    TORCH_CHECK(tensor.device() == logits.device() &&
                    tensor.scalar_type() == type && tensor.is_contiguous() &&
                    tensor.sizes() == at::IntArrayRef({logits.size(0), 8}),
                "Expected same-device contiguous router output [M,8]");
  };
  check_out8(weights, at::kFloat);
  check_out8(ids, at::kInt);
  check_out8(source, at::kInt);
  const int m = static_cast<int>(logits.size(0));
  if (m >= 1 && m <= 8 &&
      reinterpret_cast<uintptr_t>(logits.data_ptr()) % 8 == 0) {
    vllm::sm70_router::select_e256_k8_m8_kernel<false>
        <<<1, m * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const half*>(logits.data_ptr()),
            weights.data_ptr<float>(), ids.data_ptr<int>(),
            source.data_ptr<int>(), nullptr, nullptr, nullptr, m);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const int warps = m >= 4 ? 4 : 1;
  vllm::sm70_router::
      select_e256_k8_kernel<<<(m + warps - 1) / warps, warps * 32, 0,
                              at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const half*>(logits.data_ptr()),
          weights.data_ptr<float>(), ids.data_ptr<int>(),
          source.data_ptr<int>(), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void select_and_plan_e256_k8(torch::Tensor weights, torch::Tensor perm,
                             torch::Tensor gids, torch::Tensor goff,
                             torch::Tensor logits) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kHalf &&
                  logits.is_contiguous() && logits.dim() == 2 &&
                  logits.size(0) >= 1 && logits.size(0) <= 64 &&
                  logits.size(1) == 256 &&
                  reinterpret_cast<uintptr_t>(logits.data_ptr()) % 8 == 0,
              "Expected 8B-aligned CUDA FP16 router logits [1..64,256]");
  const c10::cuda::CUDAGuard guard(logits.device());
  check_sm70();
  const int m = static_cast<int>(logits.size(0));
  const int num_slots = m * 8;
  TORCH_CHECK(
      weights.device() == logits.device() &&
          weights.scalar_type() == at::kFloat && weights.is_contiguous() &&
          weights.sizes() == at::IntArrayRef({m, 8}) &&
          perm.device() == logits.device() && perm.scalar_type() == at::kInt &&
          perm.is_contiguous() && perm.numel() == num_slots &&
          gids.device() == logits.device() && gids.scalar_type() == at::kInt &&
          gids.is_contiguous() && gids.numel() == num_slots &&
          goff.device() == logits.device() && goff.scalar_type() == at::kInt &&
          goff.is_contiguous() && goff.numel() == num_slots + 1,
      "Expected contiguous CUDA outputs for select_and_plan_e256_k8");
  if (m <= 8) {
    vllm::sm70_router::select_e256_k8_m8_kernel<true>
        <<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const half*>(logits.data_ptr()),
            weights.data_ptr<float>(), nullptr, nullptr, perm.data_ptr<int>(),
            gids.data_ptr<int>(), goff.data_ptr<int>(), m);
  } else {
    const int threads = m <= 16 ? 512 : 1024;
    vllm::sm70_router::select_and_plan_e256_k8_batch_kernel<<<
        1, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(logits.data_ptr()),
        weights.data_ptr<float>(), perm.data_ptr<int>(), gids.data_ptr<int>(),
        goff.data_ptr<int>(), m);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void plan_skinny_routes_e256(torch::Tensor perm, torch::Tensor gids,
                             torch::Tensor goff, torch::Tensor flat_ids) {
  TORCH_CHECK(flat_ids.is_cuda() && flat_ids.scalar_type() == at::kInt &&
                  flat_ids.is_contiguous() && flat_ids.dim() == 1 &&
                  flat_ids.size(0) >= 1 && flat_ids.size(0) <= 512,
              "Expected contiguous CUDA int32 flat_ids [1..512]");
  const c10::cuda::CUDAGuard guard(flat_ids.device());
  const int num_slots = static_cast<int>(flat_ids.size(0));
  TORCH_CHECK(
      perm.device() == flat_ids.device() && perm.scalar_type() == at::kInt &&
          perm.is_contiguous() && perm.numel() == num_slots &&
          gids.device() == flat_ids.device() &&
          gids.scalar_type() == at::kInt && gids.is_contiguous() &&
          gids.numel() == num_slots && goff.device() == flat_ids.device() &&
          goff.scalar_type() == at::kInt && goff.is_contiguous() &&
          goff.numel() == num_slots + 1,
      "Expected contiguous int32 route plan buffers");
  vllm::sm70_router::plan_skinny_routes_e256_lpt_kernel<<<
      1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      flat_ids.data_ptr<int>(), perm.data_ptr<int>(), gids.data_ptr<int>(),
      goff.data_ptr<int>(), num_slots);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void launch_skinny_weighted_reduce(torch::Tensor out, torch::Tensor y2,
                                   torch::Tensor weights, bool add_to_out) {
  TORCH_CHECK(y2.is_cuda() && y2.scalar_type() == at::kHalf &&
                  y2.is_contiguous() && y2.dim() == 3,
              "Expected contiguous CUDA FP16 y2 [M,K,H]");
  const c10::cuda::CUDAGuard guard(y2.device());
  const int m = static_cast<int>(y2.size(0));
  const int top_k = static_cast<int>(y2.size(1));
  const int hidden = static_cast<int>(y2.size(2));
  TORCH_CHECK(top_k >= 1 && top_k <= 16 && hidden > 0 && hidden % 8 == 0,
              "Expected 1<=top_k<=16 and hidden%8==0");
  TORCH_CHECK(out.device() == y2.device() && out.scalar_type() == at::kHalf &&
                  out.is_contiguous() &&
                  out.sizes() == at::IntArrayRef({m, hidden}) &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(y2.data_ptr()) % 16 == 0,
              "Expected 16B-aligned contiguous FP16 out [M,H]");
  TORCH_CHECK(weights.device() == y2.device() &&
                  weights.scalar_type() == at::kFloat &&
                  weights.is_contiguous() &&
                  weights.sizes() == at::IntArrayRef({m, top_k}),
              "Expected contiguous FP32 weights [M,K]");
  if (m == 0) return;
  const dim3 grid(m, (hidden + 2047) / 2048);
  if (add_to_out) {
    vllm::sm70_router::skinny_weighted_reduce_kernel<true>
        <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<half*>(out.data_ptr()),
            reinterpret_cast<const half*>(y2.data_ptr()),
            weights.data_ptr<float>(), hidden, top_k);
  } else {
    vllm::sm70_router::skinny_weighted_reduce_kernel<false>
        <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<half*>(out.data_ptr()),
            reinterpret_cast<const half*>(y2.data_ptr()),
            weights.data_ptr<float>(), hidden, top_k);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void skinny_weighted_reduce(torch::Tensor out, torch::Tensor y2,
                            torch::Tensor weights) {
  launch_skinny_weighted_reduce(out, y2, weights, false);
}
void skinny_weighted_reduce_add(torch::Tensor out, torch::Tensor y2,
                                torch::Tensor weights) {
  launch_skinny_weighted_reduce(out, y2, weights, true);
}
void select_quantize(torch::Tensor weights, torch::Tensor ids,
                     torch::Tensor source, torch::Tensor q8,
                     torch::Tensor logits, torch::Tensor x) {
  check_logits(logits);
  const c10::cuda::CUDAGuard guard(logits.device());
  check_sm70();
  check_output(weights, logits, at::kFloat);
  check_output(ids, logits, at::kInt);
  check_output(source, logits, at::kInt);
  const int m = logits.size(0);
  TORCH_CHECK(x.device() == logits.device() && x.scalar_type() == at::kHalf &&
                  x.is_contiguous() && x.sizes() == at::IntArrayRef({m, 2560}),
              "Expected FP16 router input [M,2560]");
  TORCH_CHECK(q8.device() == logits.device() && q8.scalar_type() == at::kByte &&
                  q8.is_contiguous() &&
                  q8.sizes() == at::IntArrayRef({m, 80, 36}),
              "Expected Q8_1 output [M,80,36]");
  vllm::sm70_router::select_quantize_kernel<<<
      dim3(10, m), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(logits.data_ptr()),
      reinterpret_cast<const half*>(x.data_ptr()), weights.data_ptr<float>(),
      ids.data_ptr<int>(), source.data_ptr<int>(),
      reinterpret_cast<vllm::sm70_gguf::Q8_1*>(q8.data_ptr()), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void resolve_reference_rows_out(torch::Tensor out, torch::Tensor src,
                                torch::Tensor reference_rows,
                                torch::Tensor k_ptr, torch::Tensor p_ptr,
                                double mask_value, bool topk_enabled,
                                bool topp_enabled) {
  TORCH_CHECK(out.is_cuda() && src.is_cuda() && reference_rows.is_cuda() &&
                  k_ptr.is_cuda() && p_ptr.is_cuda(),
              "resolve_reference_rows_out: CUDA tensors required");
  TORCH_CHECK(
      out.scalar_type() == at::kFloat && src.scalar_type() == at::kFloat &&
          reference_rows.scalar_type() == at::kBool &&
          k_ptr.scalar_type() == at::kInt && p_ptr.scalar_type() == at::kFloat,
      "resolve_reference_rows_out: dtype mismatch");
  TORCH_CHECK(out.dim() == 2 && src.dim() == 2 && out.sizes() == src.sizes() &&
                  out.stride(1) == 1 && src.stride(1) == 1 &&
                  reference_rows.is_contiguous() && k_ptr.is_contiguous() &&
                  p_ptr.is_contiguous(),
              "resolve_reference_rows_out: shape/stride mismatch");
  const int rows = static_cast<int>(out.size(0));
  const int vocab = static_cast<int>(out.size(1));
  if (rows == 0 || vocab == 0) return;
  const c10::cuda::CUDAGuard guard(out.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const float mv = static_cast<float>(mask_value);
  if (topk_enabled && topp_enabled) {
    vllm::sm70_router::resolve_reference_rows_kernel<true, true>
        <<<rows, 256, 0, stream>>>(
            out.data_ptr<float>(), src.data_ptr<float>(),
            reference_rows.data_ptr<bool>(), k_ptr.data_ptr<int>(),
            p_ptr.data_ptr<float>(), out.stride(0), src.stride(0), vocab, mv);
  } else if (topk_enabled) {
    vllm::sm70_router::resolve_reference_rows_kernel<true, false>
        <<<rows, 256, 0, stream>>>(
            out.data_ptr<float>(), src.data_ptr<float>(),
            reference_rows.data_ptr<bool>(), k_ptr.data_ptr<int>(),
            p_ptr.data_ptr<float>(), out.stride(0), src.stride(0), vocab, mv);
  } else if (topp_enabled) {
    vllm::sm70_router::resolve_reference_rows_kernel<false, true>
        <<<rows, 256, 0, stream>>>(
            out.data_ptr<float>(), src.data_ptr<float>(),
            reference_rows.data_ptr<bool>(), k_ptr.data_ptr<int>(),
            p_ptr.data_ptr<float>(), out.stride(0), src.stride(0), vocab, mv);
  } else {
    vllm::sm70_router::resolve_reference_rows_kernel<false, false>
        <<<rows, 256, 0, stream>>>(
            out.data_ptr<float>(), src.data_ptr<float>(),
            reference_rows.data_ptr<bool>(), k_ptr.data_ptr<int>(),
            p_ptr.data_ptr<float>(), out.stride(0), src.stride(0), vocab, mv);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
TORCH_LIBRARY(vllm_sm70_router, m) {
  m.def(
      "top10(Tensor(a!) weights, Tensor(b!) ids, Tensor(c!) source, Tensor "
      "logits) -> ()");
  m.def(
      "top10_batch(Tensor(a!) weights, Tensor(b!) ids, Tensor(c!) source, "
      "Tensor logits) -> ()");
  m.def(
      "top8_e256_batch(Tensor(a!) weights, Tensor(b!) ids, Tensor(c!) source, "
      "Tensor logits) -> ()");
  m.def(
      "select_and_plan_e256_k8(Tensor(a!) weights, Tensor(b!) perm, "
      "Tensor(c!) gids, Tensor(d!) goff, Tensor logits) -> ()");
  m.def(
      "plan_skinny_routes_e256(Tensor(a!) perm, Tensor(b!) gids, "
      "Tensor(c!) goff, Tensor flat_ids) -> ()");
  m.def(
      "skinny_weighted_reduce(Tensor(a!) out, Tensor y2, Tensor weights) -> "
      "()");
  m.def(
      "skinny_weighted_reduce_add(Tensor(a!) out, Tensor y2, Tensor weights) "
      "-> ()");
  m.def(
      "select_quantize(Tensor(a!) weights, Tensor(b!) ids, Tensor(c!) source, "
      "Tensor(d!) q8, Tensor logits, Tensor x) -> ()");
  m.def(
      "resolve_reference_rows_out(Tensor(a!) out, Tensor src, "
      "Tensor reference_rows, Tensor k_ptr, Tensor p_ptr, float mask_value, "
      "bool topk_enabled, bool topp_enabled) -> ()");
  m.impl("top10", torch::kCUDA, &top10);
  m.impl("top10_batch", torch::kCUDA, &top10_batch);
  m.impl("top8_e256_batch", torch::kCUDA, &top8_e256_batch);
  m.impl("select_and_plan_e256_k8", torch::kCUDA, &select_and_plan_e256_k8);
  m.impl("plan_skinny_routes_e256", torch::kCUDA, &plan_skinny_routes_e256);
  m.impl("skinny_weighted_reduce", torch::kCUDA, &skinny_weighted_reduce);
  m.impl("skinny_weighted_reduce_add", torch::kCUDA,
         &skinny_weighted_reduce_add);
  m.impl("select_quantize", torch::kCUDA, &select_quantize);
  m.impl("resolve_reference_rows_out", torch::kCUDA,
         &resolve_reference_rows_out);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
