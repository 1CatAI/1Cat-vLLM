// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Unified Multi-Quantization Dense Linear Ex Dispatcher.
//
// Single C ABI entry point (`onecat_dense_linear_ex`) accelerating ALL 6
// quantizations (NVFP4, FP8, W4A16/AWQ/GPTQ, W8A16, BF16/FP16, GGUF) with:
//   - Unified single-pass SMEM-staged Volta HMMA884 (`M = 17..512`)
//   - SOTA small-M HMMA884 (`M = 1..40`) for NVFP4-QPN2 & FP8-QPN8
//   - Fused Gate+Up+SiLU-Mul (+ optional K16 twin)
//   - Multi-Weight (1..4) + Multi-Output (1..4) + optional FP16 BA tail
//   - DirectPush 1-Hop NVLink epilogue (TP2/TP4, M <= 512) across all formats
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include <type_traits>

#include "dense_tiled_hmma.cuh"
#include "onecat/ops_gemm.h"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dense_detail::dp_escape_u4;
using onecat::sm70::dense_detail::kEpiMultiOut;
using onecat::sm70::dense_detail::kEpiStandard;
using onecat::sm70::dense_detail::launch_dense_tiled_hmma_typed;
using onecat::sm70::dense_detail::launch_fp8_qpn8_dense;
using onecat::sm70::dense_detail::launch_fp8_qpn8_small_m;
using onecat::sm70::dense_detail::launch_nvfp4_tiled_hmma;
using onecat::sm70::dense_detail::launch_wna16_bf16_tiled_hmma;
using onecat::sm70::dense_detail::MultiOutPod;
using onecat::sm70::dense_detail::MultiWeightPod;
using onecat::sm70::dense_detail::select_tiled_bm;
using onecat::sm70::nvfp4_detail::DirectPushMailbox;
using onecat::sm70::nvfp4_detail::dp_ld_cv_u32;
using onecat::sm70::nvfp4_detail::dp_st_vol_v4;
using onecat::sm70::nvfp4_detail::launch_nvfp4_qpn2_sota;
namespace wload = onecat::sm70::wload;

// Lightweight DirectPush post-push kernel for non-fused fallback paths
// (GGUF, small-M WNA16/BF16/FP16, raw FP8/NVFP4): coalesced 16B uint4 NVLink
// volatile stores with sentinel escaping (~4 us for M=80, N=5120).
template <int PushWorld>
__global__ __launch_bounds__(256, 4) void dense_direct_push_post_fp16_kernel(
    const uint4* __restrict__ src_u4, DirectPushMailbox mb, size_t total_u4) {
  const uint32_t slot = (dp_ld_cv_u32(mb.push_gen) + 1u) & 1u;
  uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
  uint4* const tx1 =
      (PushWorld == 4) ? ((slot == 0u) ? mb.slot0[1] : mb.slot1[1]) : nullptr;
  uint4* const tx2 =
      (PushWorld == 4) ? ((slot == 0u) ? mb.slot0[2] : mb.slot1[2]) : nullptr;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_u4; idx += stride) {
    const uint4 esc = dp_escape_u4(__ldg(src_u4 + idx));
    dp_st_vol_v4(tx0 + idx, esc);
    if constexpr (PushWorld == 4) {
      dp_st_vol_v4(tx1 + idx, esc);
      dp_st_vol_v4(tx2 + idx, esc);
    }
  }
}

OnecatStatus launch_direct_push_post(const half* src, DirectPushMailbox mb,
                                     int32_t push_world, int32_t m, int32_t n,
                                     cudaStream_t cu_stream) {
  if (push_world != 2 && push_world != 4) {
    return ONECAT_OK;
  }
  if ((n & 7) != 0 || ((reinterpret_cast<uintptr_t>(src) & 15u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t total_u4 = static_cast<size_t>(m) * static_cast<size_t>(n >> 3);
  if (total_u4 == 0) {
    return ONECAT_OK;
  }
  const unsigned blocks = static_cast<unsigned>(
      std::min<size_t>(ceil_div<size_t>(total_u4, 256u), 65535u));
  if (push_world == 4) {
    dense_direct_push_post_fp16_kernel<4><<<blocks, 256, 0, cu_stream>>>(
        reinterpret_cast<const uint4*>(src), mb, total_u4);
  } else {
    dense_direct_push_post_fp16_kernel<2><<<blocks, 256, 0, cu_stream>>>(
        reinterpret_cast<const uint4*>(src), mb, total_u4);
  }
  return check_kernel_launch("dense_direct_push_post_fp16_kernel");
}

OnecatStatus launch_ba_tail(OnecatSession sess, const OnecatDenseLinearExDesc* d,
                            OnecatStream stream) {
  if (d->n_ba <= 0) {
    return ONECAT_OK;
  }
  if (d->ba_fp16_weight == nullptr || d->out_ba == nullptr ||
      d->a_fp16 == nullptr) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex: missing BA pointer or a_fp16");
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatGemmFp16Desc ba_desc{};
  ba_desc.a = d->a_fp16;
  ba_desc.b = d->ba_fp16_weight;
  ba_desc.bias = nullptr;
  ba_desc.c = d->out_ba;
  ba_desc.m = d->m;
  ba_desc.n = d->n_ba;
  ba_desc.k = d->k;
  ba_desc.alpha = 1.0f;
  ba_desc.beta = 0.0f;
  ba_desc.out_fp32 = false;
  ba_desc.accumulate_fp32 = true;
  return onecat_gemm_fp16(sess, &ba_desc, stream);
}

}  // namespace

namespace onecat::sm70::dense_detail {

// Fused L2-Cached SplitK Reduction + Epilogue Kernel (Quant-Agnostic).
template <int SK, int EpiMode, int PushWorld = 4>
__global__ __launch_bounds__(256, 4) void dense_splitk_reduce_epilogue_kernel(
    const float* __restrict__ partials, MultiOutPod mo,
    half* __restrict__ out_k16, DirectPushMailbox mb, int32_t m,
    int32_t n_out) {
  const size_t tid_g =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (EpiMode == kEpiDirectPush) {
    const uint32_t slot = (dp_ld_cv_u32(mb.push_gen) + 1u) & 1u;
    uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
    uint4* const tx1 =
        (PushWorld == 4) ? ((slot == 0u) ? mb.slot0[1] : mb.slot1[1]) : nullptr;
    uint4* const tx2 =
        (PushWorld == 4) ? ((slot == 0u) ? mb.slot0[2] : mb.slot1[2]) : nullptr;
    const size_t tot_u4 =
        static_cast<size_t>(m) * static_cast<size_t>(n_out >> 3);
    if (tid_g >= tot_u4) return;
    const size_t slice_f4 = tot_u4 * 2u;
    const float4* p_f4 = reinterpret_cast<const float4*>(partials);
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 2
    for (int s = 0; s < SK; ++s) {
      const float4 v0 =
          __ldg(p_f4 + static_cast<size_t>(s) * slice_f4 + tid_g * 2u);
      const float4 v1 =
          __ldg(p_f4 + static_cast<size_t>(s) * slice_f4 + tid_g * 2u + 1u);
      a0.x += v0.x;
      a0.y += v0.y;
      a0.z += v0.z;
      a0.w += v0.w;
      a1.x += v1.x;
      a1.y += v1.y;
      a1.z += v1.z;
      a1.w += v1.w;
    }
    const uint4 v = make_uint4(
        pack_h2_u32(__floats2half2_rn(a0.x, a0.y)),
        pack_h2_u32(__floats2half2_rn(a0.z, a0.w)),
        pack_h2_u32(__floats2half2_rn(a1.x, a1.y)),
        pack_h2_u32(__floats2half2_rn(a1.z, a1.w)));
    reinterpret_cast<uint4*>(mo.outs[0])[tid_g] = v;
    const uint4 esc = dp_escape_u4(v);
    dp_st_vol_v4(tx0 + tid_g, esc);
    if constexpr (PushWorld == 4) {
      dp_st_vol_v4(tx1 + tid_g, esc);
      dp_st_vol_v4(tx2 + tid_g, esc);
    }
  } else if constexpr (EpiMode == kEpiSiluMul) {
    const size_t tot_f4 =
        static_cast<size_t>(m) * static_cast<size_t>(n_out >> 2);
    if (tid_g >= tot_f4) return;
    const int32_t n_f4 = n_out >> 2;
    const int32_t row = static_cast<int32_t>(tid_g / n_f4);
    const int32_t c4 =
        static_cast<int32_t>(tid_g - static_cast<size_t>(row) * n_f4);
    const size_t n2_f4 = static_cast<size_t>(n_f4) * 2u;
    const size_t slice_f4 = static_cast<size_t>(m) * n2_f4;
    const size_t off_g = static_cast<size_t>(row) * n2_f4 + c4;
    const size_t off_u = off_g + n_f4;
    const float4* p_f4 = reinterpret_cast<const float4*>(partials);
    float4 ag = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 au = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 2
    for (int s = 0; s < SK; ++s) {
      const float4 vg = __ldg(p_f4 + static_cast<size_t>(s) * slice_f4 + off_g);
      const float4 vu = __ldg(p_f4 + static_cast<size_t>(s) * slice_f4 + off_u);
      ag.x += vg.x;
      ag.y += vg.y;
      ag.z += vg.z;
      ag.w += vg.w;
      au.x += vu.x;
      au.y += vu.y;
      au.z += vu.z;
      au.w += vu.w;
    }
    const half2 h01 = __floats2half2_rn(silu_f32(ag.x) * au.x,
                                        silu_f32(ag.y) * au.y);
    const half2 h23 = __floats2half2_rn(silu_f32(ag.z) * au.z,
                                        silu_f32(ag.w) * au.w);
    reinterpret_cast<uint2*>(mo.outs[0])[tid_g] =
        make_uint2(pack_h2_u32(h01), pack_h2_u32(h23));
    if (out_k16 != nullptr) {
      const int32_t col = c4 * 4;
      *reinterpret_cast<half2*>(out_k16 + k16_half_index(row, col, m)) = h01;
      *reinterpret_cast<half2*>(out_k16 + k16_half_index(row, col + 2, m)) =
          h23;
    }
  } else {
    const size_t tot_f4 =
        static_cast<size_t>(m) * static_cast<size_t>(n_out >> 2);
    if (tid_g >= tot_f4) return;
    const float4* p_f4 = reinterpret_cast<const float4*>(partials);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < SK; ++s) {
      const float4 v = __ldg(p_f4 + static_cast<size_t>(s) * tot_f4 + tid_g);
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    const uint2 packed = make_uint2(pack_h2_u32(__floats2half2_rn(acc.x, acc.y)),
                                    pack_h2_u32(__floats2half2_rn(acc.z, acc.w)));
    if constexpr (EpiMode == kEpiMultiOut) {
      const int32_t n_f4 = n_out >> 2;
      const int32_t row = static_cast<int32_t>(tid_g / n_f4);
      const int32_t col =
          static_cast<int32_t>(tid_g - static_cast<size_t>(row) * n_f4) * 4;
      half* dst = nullptr;
      int32_t dst_stride = 0;
      int32_t dst_col0 = 0;
      resolve_out_tile(mo, col & ~31, dst, dst_stride, dst_col0);
      if (dst != nullptr) {
        *reinterpret_cast<uint2*>(dst + static_cast<size_t>(row) * dst_stride +
                                  dst_col0 + (col & 31)) = packed;
      }
    } else {
      reinterpret_cast<uint2*>(mo.outs[0])[tid_g] = packed;
    }
  }
}

OnecatStatus launch_dense_splitk_reduce(
    const float* partials, const MultiOutPod& mo, half* out_k16,
    DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul, int32_t sk,
    int32_t m, int32_t n_out, cudaStream_t cu_stream) {
  auto launch_sk = [&](auto sk_tag) -> OnecatStatus {
    constexpr int kSk = decltype(sk_tag)::value;
    if (fuse_silu_mul) {
      const size_t tot_f4 =
          static_cast<size_t>(m) * static_cast<size_t>(n_out >> 2);
      const unsigned blocks =
          static_cast<unsigned>(ceil_div<size_t>(tot_f4, 256u));
      dense_splitk_reduce_epilogue_kernel<kSk, kEpiSiluMul, 4>
          <<<blocks, 256, 0, cu_stream>>>(partials, mo, out_k16, mb, m, n_out);
    } else if (push_world == 4) {
      const size_t tot_u4 =
          static_cast<size_t>(m) * static_cast<size_t>(n_out >> 3);
      const unsigned blocks =
          static_cast<unsigned>(ceil_div<size_t>(tot_u4, 256u));
      dense_splitk_reduce_epilogue_kernel<kSk, kEpiDirectPush, 4>
          <<<blocks, 256, 0, cu_stream>>>(partials, mo, nullptr, mb, m, n_out);
    } else if (push_world == 2) {
      const size_t tot_u4 =
          static_cast<size_t>(m) * static_cast<size_t>(n_out >> 3);
      const unsigned blocks =
          static_cast<unsigned>(ceil_div<size_t>(tot_u4, 256u));
      dense_splitk_reduce_epilogue_kernel<kSk, kEpiDirectPush, 2>
          <<<blocks, 256, 0, cu_stream>>>(partials, mo, nullptr, mb, m, n_out);
    } else if (mo.num_outs > 1) {
      const size_t tot_f4 =
          static_cast<size_t>(m) * static_cast<size_t>(n_out >> 2);
      const unsigned blocks =
          static_cast<unsigned>(ceil_div<size_t>(tot_f4, 256u));
      dense_splitk_reduce_epilogue_kernel<kSk, kEpiMultiOut, 4>
          <<<blocks, 256, 0, cu_stream>>>(partials, mo, nullptr, mb, m, n_out);
    } else {
      const size_t tot_f4 =
          static_cast<size_t>(m) * static_cast<size_t>(n_out >> 2);
      const unsigned blocks =
          static_cast<unsigned>(ceil_div<size_t>(tot_f4, 256u));
      dense_splitk_reduce_epilogue_kernel<kSk, kEpiStandard, 4>
          <<<blocks, 256, 0, cu_stream>>>(partials, mo, nullptr, mb, m, n_out);
    }
    return check_kernel_launch("dense_splitk_reduce_epilogue_kernel");
  };
  if (sk == 8) {
    return launch_sk(std::integral_constant<int, 8>{});
  }
  if (sk == 4) {
    return launch_sk(std::integral_constant<int, 4>{});
  }
  if (sk == 3) {
    return launch_sk(std::integral_constant<int, 3>{});
  }
  return launch_sk(std::integral_constant<int, 2>{});
}

OnecatStatus launch_nvfp4_tiled_hmma(
    const half* a_fp16, const MultiWeightPod& mw, const MultiOutPod& mo,
    half* out_k16, void* workspace, size_t workspace_bytes,
    DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul, int32_t m,
    int32_t n_out, int32_t k, cudaStream_t cu_stream) {
  return launch_dense_tiled_hmma_typed<wload::Nvfp4Qpn2Tag>(
      a_fp16, mw, mo, out_k16, workspace, workspace_bytes, mb, push_world,
      fuse_silu_mul, m, n_out, k, cu_stream);
}

OnecatStatus launch_int8_qpn8_tiled_hmma(
    const half* a_fp16, const void* codes, const void* scales_f16,
    const MultiOutPod& mo, int32_t m, int32_t total_n, int32_t k, float alpha,
    cudaStream_t cu_stream) {
  MultiWeightPod mw{};
  mw.codes[0] = codes;
  mw.scales[0] = scales_f16;
  mw.global_scales[0] = alpha;
  mw.w_n[0] = total_n;
  mw.w_end[0] = total_n;
  mw.num_weights = 1;
  mw.total_n = total_n;
  DirectPushMailbox empty_mb{};

  const int bm = select_tiled_bm(m);
  const int gx = ceil_div(total_n, 128);
  const int gy = ceil_div(m, bm);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), 1u);
  const unsigned threads = (bm == 80) ? 320u : 256u;

  if (mo.num_outs > 1) {
    if (bm == 64) {
      dense_tiled_hmma_sm70_kernel<wload::Int8Qpn8Tag, 64, kEpiMultiOut, 4>
          <<<grid, threads, 0, cu_stream>>>(a_fp16, mw, mo, nullptr, nullptr,
                                            empty_mb, m, total_n, k, 1);
    } else {
      dense_tiled_hmma_sm70_kernel<wload::Int8Qpn8Tag, 80, kEpiMultiOut, 4>
          <<<grid, threads, 0, cu_stream>>>(a_fp16, mw, mo, nullptr, nullptr,
                                            empty_mb, m, total_n, k, 1);
    }
  } else {
    if (bm == 64) {
      dense_tiled_hmma_sm70_kernel<wload::Int8Qpn8Tag, 64, kEpiStandard, 4>
          <<<grid, threads, 0, cu_stream>>>(a_fp16, mw, mo, nullptr, nullptr,
                                            empty_mb, m, total_n, k, 1);
    } else {
      dense_tiled_hmma_sm70_kernel<wload::Int8Qpn8Tag, 80, kEpiStandard, 4>
          <<<grid, threads, 0, cu_stream>>>(a_fp16, mw, mo, nullptr, nullptr,
                                            empty_mb, m, total_n, k, 1);
    }
  }
  return check_kernel_launch("dense_tiled_hmma_sm70_kernel(int8_qpn8)");
}

OnecatStatus launch_fp8_qpn8_dense(
    const half* a_fp16, const half* a_k16, const MultiWeightPod& mw,
    const MultiOutPod& mo, half* out_k16, const half* ba_fp16_weight,
    half* out_ba, int32_t n_ba, void* workspace, size_t workspace_bytes,
    DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul, int32_t m,
    int32_t n_out, int32_t k, bool* ba_handled, cudaStream_t cu_stream) {
  if (ba_handled != nullptr) {
    *ba_handled = false;
  }
  const int32_t bk = (mw.block_k > 0) ? mw.block_k : 128;
  const bool bk_pow2 = ((bk & (bk - 1)) == 0);
  const bool tiled_eligible =
      (m >= 17 && m <= 512 && a_fp16 != nullptr && bk_pow2 &&
       ((reinterpret_cast<uintptr_t>(a_fp16) & 15u) == 0u) && (k % 64) == 0);
  // Route small/L2-hot weights (<= 4 MiB or N < 1024) at M <= 48 and medium
  // weights at M <= 32 to small-M direct coop_batch; route large weights
  // (> 4 MiB, N >= 1024) at M >= 33 (or deep K > 8192 at M >= 17) to
  // SMEM-staged dense_tiled_hmma.
  const bool prefer_tiled_mid_m =
      tiled_eligible && !fuse_silu_mul && n_ba <= 0 && n_out >= 1024 &&
      ((m >= 33 &&
        static_cast<size_t>(n_out) * static_cast<size_t>(k) >= (4u << 20)) ||
       (m >= 17 && k > 8192));
  if (m <= 16 || (m <= 48 && !prefer_tiled_mid_m)) {
    return launch_fp8_qpn8_small_m(
        a_fp16, a_k16, mw, mo, out_k16, ba_fp16_weight, out_ba, n_ba, workspace,
        workspace_bytes, mb, push_world, fuse_silu_mul, m, n_out, k, ba_handled,
        cu_stream);
  }
  if (tiled_eligible) {
    return launch_dense_tiled_hmma_typed<wload::Fp8Qpn8Tag>(
        a_fp16, mw, mo, out_k16, workspace, workspace_bytes, mb, push_world,
        fuse_silu_mul, m, n_out, k, cu_stream);
  }
  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace onecat::sm70::dense_detail

extern "C" OnecatStatus onecat_dense_linear_ex(
    OnecatSession sess, const OnecatDenseLinearExDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t m = desc->m;
  const int32_t k = desc->k;
  const int32_t num_w = desc->num_weights;
  const int32_t num_o = desc->num_outs;
  if (m < 0 || k <= 0 || num_w <= 0 || num_w > 4 || num_o <= 0 || num_o > 4 ||
      desc->w_codes == nullptr || desc->outputs == nullptr ||
      desc->w_n_list == nullptr || desc->out_n_list == nullptr ||
      (desc->a_fp16 == nullptr && desc->a_k16 == nullptr)) {
    onecat::detail::set_last_error("onecat_dense_linear_ex: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (m == 0) {
    return ONECAT_OK;
  }

  MultiWeightPod mw{};
  mw.num_weights = num_w;
  mw.block_n = desc->block_n;
  mw.block_k = desc->block_k;
  mw.zp_mode = (!desc->has_zero_point || desc->w_zeros == nullptr)
                   ? 0
                   : (desc->zeros_are_fp16 ? 2 : 1);
  int32_t total_w_n = 0;
  bool all_w_mod32 = true;
  for (int i = 0; i < num_w; ++i) {
    if (desc->w_codes[i] == nullptr || desc->w_n_list[i] <= 0) {
      onecat::detail::set_last_error("onecat_dense_linear_ex: invalid weight");
      return ONECAT_ERR_INVALID_ARG;
    }
    mw.codes[i] = desc->w_codes[i];
    mw.scales[i] = (desc->w_scales != nullptr) ? desc->w_scales[i] : nullptr;
    mw.zeros[i] = (desc->w_zeros != nullptr) ? desc->w_zeros[i] : nullptr;
    mw.global_scales[i] =
        (desc->global_scales != nullptr) ? desc->global_scales[i] : 1.0f;
    mw.w_n[i] = desc->w_n_list[i];
    total_w_n += desc->w_n_list[i];
    mw.w_end[i] = total_w_n;
    if ((desc->w_n_list[i] % 32) != 0) all_w_mod32 = false;
  }
  mw.total_n = total_w_n;

  MultiOutPod mo{};
  mo.num_outs = num_o;
  int32_t total_out_n = 0;
  bool all_o_mod32 = true;
  for (int i = 0; i < num_o; ++i) {
    if (desc->outputs[i] == nullptr || desc->out_n_list[i] <= 0) {
      onecat::detail::set_last_error("onecat_dense_linear_ex: invalid output");
      return ONECAT_ERR_INVALID_ARG;
    }
    mo.outs[i] = static_cast<half*>(desc->outputs[i]);
    mo.out_n[i] = desc->out_n_list[i];
    total_out_n += desc->out_n_list[i];
    mo.out_end[i] = total_out_n;
    if ((desc->out_n_list[i] % 32) != 0) all_o_mod32 = false;
  }

  const bool fuse_silu = desc->fuse_silu_mul;
  const int32_t expect_w_n = fuse_silu ? (total_out_n * 2) : total_out_n;
  if (total_w_n != expect_w_n || (fuse_silu && num_o != 1)) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex: weight/output N mismatch");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int32_t push_world = desc->push_world_size;
  if (push_world != 0 && push_world != 2 && push_world != 4) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex: invalid push_world_size");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (push_world > 0) {
    if (fuse_silu || num_o != 1 || desc->n_ba > 0 ||
        desc->push_gen == nullptr || desc->slot0_peer0 == nullptr ||
        desc->slot1_peer0 == nullptr) {
      onecat::detail::set_last_error(
          "onecat_dense_linear_ex: invalid DirectPush args");
      return ONECAT_ERR_INVALID_ARG;
    }
    if (push_world == 4 &&
        (desc->slot0_peer1 == nullptr || desc->slot0_peer2 == nullptr ||
         desc->slot1_peer1 == nullptr || desc->slot1_peer2 == nullptr)) {
      onecat::detail::set_last_error(
          "onecat_dense_linear_ex: missing TP4 DirectPush mailbox ptrs");
      return ONECAT_ERR_INVALID_ARG;
    }
  }

  DirectPushMailbox mb{};
  if (push_world > 0) {
    mb.slot0[0] = static_cast<uint4*>(desc->slot0_peer0);
    mb.slot0[1] = static_cast<uint4*>(desc->slot0_peer1);
    mb.slot0[2] = static_cast<uint4*>(desc->slot0_peer2);
    mb.slot1[0] = static_cast<uint4*>(desc->slot1_peer0);
    mb.slot1[1] = static_cast<uint4*>(desc->slot1_peer1);
    mb.slot1[2] = static_cast<uint4*>(desc->slot1_peer2);
    mb.push_gen = desc->push_gen;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_dense_linear_ex");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* a_fp16 = static_cast<const half*>(desc->a_fp16);
  const auto* a_k16 = static_cast<const half*>(desc->a_k16);
  auto* out_k16 = static_cast<half*>(desc->out_k16);
  const bool a_aligned16 =
      (a_fp16 != nullptr) &&
      ((reinterpret_cast<uintptr_t>(a_fp16) & 15u) == 0u);
  const bool tiled_shape_ok =
      (m <= 512) && ((k % 64) == 0) && all_w_mod32 && all_o_mod32 && a_aligned16;

  // ==========================================================================
  // 1. NVFP4 (QPN2 SOTA M=1..40 + Unified Tiled HMMA M=41..512 + Fallback)
  // ==========================================================================
  if (desc->weight_dtype == ONECAT_DTYPE_NVFP4_E2M1) {
    if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2) {
      if (num_w == 1 && num_o == 1 && desc->n_ba > 0 && m <= 8 && !fuse_silu &&
          push_world == 0 && a_fp16 != nullptr) {
        OnecatNvfp4QkvzBaDesc qd{};
        qd.a_fp16 = desc->a_fp16;
        qd.qkvz_codes = mw.codes[0];
        qd.qkvz_scales = mw.scales[0];
        qd.qkvz_global_scale = mw.global_scales[0];
        qd.ba_fp16_weight = desc->ba_fp16_weight;
        qd.out_qkvz = mo.outs[0];
        qd.out_ba = desc->out_ba;
        qd.m = m;
        qd.n_qkvz = total_out_n;
        qd.n_ba = desc->n_ba;
        qd.k = k;
        OnecatStatus st = onecat_nvfp4_gemm_qkvz_ba_m8(sess, &qd, stream);
        if (st != ONECAT_ERR_UNSUPPORTED) return st;
      }
      if (num_w == 1 && num_o > 1 && m <= 40 && !fuse_silu && push_world == 0 &&
          (k % 128) == 0 && (total_out_n % 32) == 0) {
        OnecatNvfp4Qpn2Split4Desc sd{};
        sd.a_fp16 = desc->a_fp16;
        sd.a_k16 = desc->a_k16;
        sd.w_codes = mw.codes[0];
        sd.w_scales = mw.scales[0];
        sd.global_scale = mw.global_scales[0];
        sd.out0 = mo.outs[0];
        sd.out1 = (num_o > 1) ? mo.outs[1] : nullptr;
        sd.out2 = (num_o > 2) ? mo.outs[2] : nullptr;
        sd.out3 = (num_o > 3) ? mo.outs[3] : nullptr;
        sd.w0 = mo.out_n[0];
        sd.w1 = (num_o > 1) ? mo.out_n[1] : 0;
        sd.w2 = (num_o > 2) ? mo.out_n[2] : 0;
        sd.w3 = (num_o > 3) ? mo.out_n[3] : 0;
        sd.workspace = desc->workspace;
        sd.workspace_bytes = desc->workspace_bytes;
        sd.m = m;
        sd.k = k;
        OnecatStatus st = onecat_nvfp4_gemm_qpn2_split4(sess, &sd, stream);
        if (st == ONECAT_OK) return launch_ba_tail(sess, desc, stream);
        if (st != ONECAT_ERR_UNSUPPORTED) return st;
      }
      if (num_w == 1 && num_o == 1 && m <= 40 && (k % 128) == 0 &&
          (total_out_n % 32) == 0) {
        OnecatStatus st = launch_nvfp4_qpn2_sota(
            static_cast<const uint8_t*>(mw.codes[0]),
            static_cast<const uint8_t*>(mw.scales[0]), a_fp16, a_k16,
            mw.global_scales[0], mo.outs[0], out_k16, desc->workspace,
            desc->workspace_bytes, m, total_out_n, k, fuse_silu,
            push_world > 0, mb, push_world, cu_stream);
        if (st == ONECAT_OK) return launch_ba_tail(sess, desc, stream);
        if (st != ONECAT_ERR_UNSUPPORTED) return st;
      }
      if (tiled_shape_ok) {
        OnecatStatus st = launch_nvfp4_tiled_hmma(
            a_fp16, mw, mo, out_k16, desc->workspace, desc->workspace_bytes,
            mb, push_world, fuse_silu, m, total_out_n, k, cu_stream);
        if (st != ONECAT_OK) return st;
        return launch_ba_tail(sess, desc, stream);
      }
    }
    // Fallback for single-weight NVFP4 (M > 512 or RAW/TurboMind layout).
    if (num_w == 1 && num_o == 1 && a_fp16 != nullptr) {
      OnecatGemmNvfp4Desc nd{};
      nd.input = desc->a_fp16;
      nd.weight_codes = mw.codes[0];
      nd.weight_scales = mw.scales[0];
      nd.global_scale = nullptr;
      nd.bias = nullptr;
      nd.output = mo.outs[0];
      nd.workspace = desc->workspace;
      nd.workspace_bytes = desc->workspace_bytes;
      nd.m = m;
      nd.n = total_w_n;
      nd.k = k;
      nd.global_scale_host = mw.global_scales[0];
      nd.fuse_silu_mul = fuse_silu;
      nd.layout = desc->layout;
      OnecatStatus st = onecat_gemm_nvfp4(sess, &nd, stream);
      if (st != ONECAT_OK) return st;
      st = launch_direct_push_post(mo.outs[0], mb, push_world, m, total_out_n,
                                   cu_stream);
      if (st != ONECAT_OK) return st;
      return launch_ba_tail(sess, desc, stream);
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  // ==========================================================================
  // 2. FP8 E4M3 (QPN8 SOTA M=1..40 + Unified Tiled HMMA M=41..512 + Fallback)
  // ==========================================================================
  if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3) {
    const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
    const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
    if (desc->layout == ONECAT_LAYOUT_FP8_QPN8 && m <= 512 &&
        (k % 128) == 0 && all_w_mod32 && all_o_mod32 && (bn % 32) == 0 &&
        (bk % 16) == 0) {
      bool ba_handled = false;
      OnecatStatus st = launch_fp8_qpn8_dense(
          a_fp16, a_k16, mw, mo, out_k16,
          static_cast<const half*>(desc->ba_fp16_weight),
          static_cast<half*>(desc->out_ba), desc->n_ba, desc->workspace,
          desc->workspace_bytes, mb, push_world, fuse_silu, m, total_out_n, k,
          &ba_handled, cu_stream);
      if (st == ONECAT_OK) {
        return ba_handled ? ONECAT_OK : launch_ba_tail(sess, desc, stream);
      }
      if (st != ONECAT_ERR_UNSUPPORTED) return st;
    }
    if (num_w == 1 && num_o == 1 && !fuse_silu && a_fp16 != nullptr) {
      OnecatGemmFp8Desc fd{};
      fd.input = desc->a_fp16;
      fd.weight_codes = mw.codes[0];
      fd.weight_scales = mw.scales[0];
      fd.bias = nullptr;
      fd.output = mo.outs[0];
      fd.workspace = desc->workspace;
      fd.workspace_bytes = desc->workspace_bytes;
      fd.m = m;
      fd.n = total_out_n;
      fd.k = k;
      fd.block_n = bn;
      fd.block_k = bk;
      fd.layout = desc->layout;
      OnecatStatus st = onecat_gemm_fp8(sess, &fd, stream);
      if (st != ONECAT_OK) return st;
      st = launch_direct_push_post(mo.outs[0], mb, push_world, m, total_out_n,
                                   cu_stream);
      if (st != ONECAT_OK) return st;
      return launch_ba_tail(sess, desc, stream);
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  // ==========================================================================
  // 3. W4A16 / W8A16 (AWQ / GPTQ / W8A16 QPN Tiled HMMA + Fallback)
  // ==========================================================================
  if (desc->weight_dtype == ONECAT_DTYPE_INT4_AWQ ||
      desc->weight_dtype == ONECAT_DTYPE_INT4_GPTQ ||
      desc->weight_dtype == ONECAT_DTYPE_W8A16) {
    const int32_t bits =
        (desc->weight_dtype == ONECAT_DTYPE_W8A16) ? 8 : 4;
    const int32_t eff_group = (desc->block_k > 0) ? desc->block_k : k;
    const bool group_ok =
        (eff_group >= 16) && ((eff_group % 16) == 0) && ((k % eff_group) == 0);
    if (desc->layout == ONECAT_LAYOUT_AWQ_QPN && m >= 17 && tiled_shape_ok &&
        group_ok) {
      OnecatStatus st = launch_wna16_bf16_tiled_hmma(
          desc->weight_dtype, bits, a_fp16, mw, mo, out_k16, desc->workspace,
          desc->workspace_bytes, mb, push_world, fuse_silu, m, total_out_n, k,
          cu_stream);
      if (st != ONECAT_OK) return st;
      return launch_ba_tail(sess, desc, stream);
    }
    if (num_w == 1 && num_o == 1 && a_fp16 != nullptr) {
      OnecatGemmWna16Desc wd{};
      wd.input = desc->a_fp16;
      wd.qweight = mw.codes[0];
      wd.scales = mw.scales[0];
      wd.qzeros = mw.zeros[0];
      wd.bias = nullptr;
      wd.output = mo.outs[0];
      wd.workspace = desc->workspace;
      wd.workspace_bytes = desc->workspace_bytes;
      wd.m = m;
      wd.n = total_w_n;
      wd.k = k;
      wd.bits = bits;
      wd.group_size = desc->block_k;
      wd.has_zero_point = desc->has_zero_point;
      wd.zeros_are_fp16 = desc->zeros_are_fp16;
      wd.fuse_silu_mul = fuse_silu;
      wd.layout = desc->layout;
      OnecatStatus st = onecat_gemm_wna16(sess, &wd, stream);
      if (st != ONECAT_OK) return st;
      st = launch_direct_push_post(mo.outs[0], mb, push_world, m, total_out_n,
                                   cu_stream);
      if (st != ONECAT_OK) return st;
      return launch_ba_tail(sess, desc, stream);
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  // ==========================================================================
  // 4. Native FP16 / BF16 (Tiled HMMA Fused Epilogues + cuBLAS/BF16 Fallback)
  // ==========================================================================
  if (desc->weight_dtype == ONECAT_DTYPE_FP16 ||
      desc->weight_dtype == ONECAT_DTYPE_BF16) {
    const bool want_tiled =
        (m >= 9) && tiled_shape_ok &&
        (fuse_silu || push_world > 0 || num_w > 1 || num_o > 1 ||
         desc->weight_dtype == ONECAT_DTYPE_BF16);
    if (want_tiled) {
      OnecatStatus st = launch_wna16_bf16_tiled_hmma(
          desc->weight_dtype, 16, a_fp16, mw, mo, out_k16, desc->workspace,
          desc->workspace_bytes, mb, push_world, fuse_silu, m, total_out_n, k,
          cu_stream);
      if (st != ONECAT_OK) return st;
      return launch_ba_tail(sess, desc, stream);
    }
    if (num_w == 1 && num_o == 1 && !fuse_silu && a_fp16 != nullptr) {
      OnecatStatus st = ONECAT_OK;
      if (desc->weight_dtype == ONECAT_DTYPE_FP16) {
        OnecatGemmFp16Desc fd{};
        fd.a = desc->a_fp16;
        fd.b = mw.codes[0];
        fd.bias = nullptr;
        fd.c = mo.outs[0];
        fd.m = m;
        fd.n = total_out_n;
        fd.k = k;
        fd.alpha = 1.0f;
        fd.beta = 0.0f;
        fd.out_fp32 = false;
        fd.accumulate_fp32 = true;
        st = onecat_gemm_fp16(sess, &fd, stream);
      } else {
        OnecatGemmBf16Desc bd{};
        bd.input = desc->a_fp16;
        bd.weight = mw.codes[0];
        bd.bias = nullptr;
        bd.output = mo.outs[0];
        bd.workspace = desc->workspace;
        bd.workspace_bytes = desc->workspace_bytes;
        bd.m = m;
        bd.n = total_out_n;
        bd.k = k;
        bd.alpha = 1.0f;
        bd.input_fp32 = false;
        bd.out_fp32 = false;
        bd.bias_fp32 = false;
        st = onecat_gemm_bf16_forward(sess, &bd, stream);
      }
      if (st != ONECAT_OK) return st;
      st = launch_direct_push_post(mo.outs[0], mb, push_world, m, total_out_n,
                                   cu_stream);
      if (st != ONECAT_OK) return st;
      return launch_ba_tail(sess, desc, stream);
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  // ==========================================================================
  // 5. Native GGUF (15-format __dp4a + Tile-Dequant + DirectPush Post)
  // ==========================================================================
  if (desc->weight_dtype == ONECAT_DTYPE_GGUF_RAW) {
    if (num_w == 1 && num_o == 1 && a_fp16 != nullptr) {
      OnecatGemmGgufDesc gd{};
      gd.input = desc->a_fp16;
      gd.weight = mw.codes[0];
      gd.bias = nullptr;
      gd.output = mo.outs[0];
      gd.workspace = desc->workspace;
      gd.workspace_bytes = desc->workspace_bytes;
      gd.m = m;
      gd.n = total_w_n;
      gd.k = k;
      gd.ggml_type = desc->ggml_type;
      gd.input_is_q8_1 = false;
      gd.fuse_silu_mul = fuse_silu;
      OnecatStatus st = onecat_gemm_gguf(sess, &gd, stream);
      if (st != ONECAT_OK) return st;
      st = launch_direct_push_post(mo.outs[0], mb, push_world, m, total_out_n,
                                   cu_stream);
      if (st != ONECAT_OK) return st;
      return launch_ba_tail(sess, desc, stream);
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::set_last_error(
      "onecat_dense_linear_ex: unsupported weight_dtype");
  return ONECAT_ERR_UNSUPPORTED;
}
