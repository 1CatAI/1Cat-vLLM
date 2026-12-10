# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Opt-in SM70 8-warp bank-conflict-free HMMA TQ=8 decode/verify attention kernel."""

import os

from .fp8_kv import CUDA_E4M3_HELPERS

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

CUDA_E4M3_HELPERS_PLACEHOLDER

namespace {

constexpr int HD = 128;
constexpr int HD_PAD = 136;
constexpr int BN = 64;
constexpr int BN_PAD = 72;
constexpr int NWARPS = 8;
constexpr int NTHREADS = 256;
constexpr float LOG2E_F = 1.4426950408889634074f;

__device__ __forceinline__ float ex2f(float x) {
  float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float lg2f(float x) {
  float y; asm("lg2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float rsqrtf_approx(float x) {
  float y; asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float rnd16(float x) { return __half2float(__float2half_rn(x)); }
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + ex2f(-x * LOG2E_F)); }
__device__ __forceinline__ void unpack2(uint32_t u, float& a, float& b) {
  __half2 h = *reinterpret_cast<const __half2*>(&u);
  float2 f = __half22float2(h);
  a = f.x; b = f.y;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float clip_factor(float ss, float thr, float eps) {
  float norm = ss > 0.f ? __fmul_rn(ss, rsqrtf_approx(ss)) : 0.f;
  return fminf(__fdiv_rn(thr, __fadd_rn(norm, eps)), 1.f);
}

struct Params {
  const __half *q, *r, *q_scale, *r_scale, *rel_proj, *gate, *sinks;
  const float* tau;
  const void* kv;
  const int *block_table, *seq_lens, *cu_q;
  __half* out;
  float *o_part, *lse_part;
  int* counters;
  int64_t stride_q, stride_r, stride_bt, stride_gate, stride_sink;
  int64_t stride_blk, stride_slot, stride_h;
  int T, Hq, Hkv, S, page_shift, window, E;
  float scale_log2, q_thr, r_thr, eps;
};

template <bool HAS_TAU, bool FP8_KV>
__global__ void __launch_bounds__(NTHREADS, 2) decode_tq8_hmma_kernel(const Params p) {
  constexpr int TQ = 8;
  constexpr int G = 3;
  constexpr int ROWS = 24;
  constexpr int ROWS_PAD = 32;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half* q_s   = reinterpret_cast<__half*>(smem_raw);
  __half* kv_s  = q_s + ROWS_PAD * HD_PAD;
  float*  s_s   = reinterpret_cast<float*>(kv_s + BN * HD_PAD);
  __half* p_s   = reinterpret_cast<__half*>(s_s + ROWS_PAD * BN);
  float*  r_s   = reinterpret_cast<float*>(p_s + ROWS_PAD * BN_PAD);
  __half* g_s   = reinterpret_cast<__half*>(r_s + ROWS * 16);
  float*  sk_s  = reinterpret_cast<float*>(g_s + ROWS * HD);
  float*  o_tmp = reinterpret_cast<float*>(smem_raw);

  __shared__ int s_pages[BN];
  __shared__ float s_m[ROWS_PAD], s_l[ROWS_PAD], s_alpha[ROWS_PAD];
  __shared__ int s_last;
  __shared__ float s_ms[ROWS];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int w_row = w >> 2;
  const int w_col = w & 3;

  const int split = blockIdx.x;
  const int kvh = blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = p.cu_q[req];
  const int nq = p.cu_q[req + 1] - q_start;
  const int seqlen = p.seq_lens[req];
  if (nq <= 0 || seqlen <= 0) return;
  const int ntok = nq < TQ ? nq : TQ;
  const int rows = ntok * G;
  const int pos0 = seqlen - nq;

  const int hi = pos0 + ntok;
  const int lo = p.window > 0 ? max(pos0 - p.window + 1, 0) : 0;
  const int tile0 = lo >> 6;
  const int ntiles = ((hi + BN - 1) >> 6) - tile0;
  const int active = min(p.S, ntiles);
  if (split >= active) return;

  const int page_mask = (1 << p.page_shift) - 1;
  const int64_t bt_row = (int64_t)req * p.stride_bt;

  for (int r = w; r < ROWS_PAD; r += NWARPS) {
    if (r < rows) {
      const int token = q_start + r / G;
      const int head = kvh * G + r % G;
      float tau = HAS_TAU ? p.tau[token] : 1.f;
      {
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(p.gate + (int64_t)token * p.stride_gate + head * HD + lane * 4);
        *reinterpret_cast<uint2*>(g_s + r * HD + lane * 4) = make_uint2(gp[0], gp[1]);
        if (lane == 0) sk_s[r] = __half2float(p.sinks[(int64_t)token * p.stride_sink + head]);
      }
      {
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(p.q + (int64_t)token * p.stride_q + head * HD + lane * 4);
        uint2 sv = *reinterpret_cast<const uint2*>(p.q_scale + head * HD + lane * 4);
        float x[4], sc[4];
        unpack2(qp[0], x[0], x[1]); unpack2(qp[1], x[2], x[3]);
        unpack2(sv.x, sc[0], sc[1]); unpack2(sv.y, sc[2], sc[3]);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) { x[i] = __fmul_rn(x[i], sc[i]); ss = __fadd_rn(ss, __fmul_rn(x[i], x[i])); }
        ss = warp_sum(ss);
        const float f = clip_factor(ss, p.q_thr, p.eps);
        __half h4[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float v = rnd16(__fmul_rn(x[i], f));
          if (HAS_TAU) v = rnd16(__fmul_rn(v, tau));
          h4[i] = __float2half_rn(v);
        }
        *reinterpret_cast<uint2*>(q_s + r * HD_PAD + lane * 4) = *reinterpret_cast<const uint2*>(h4);
      }
      {
        float x = 0.f;
        if (lane < 16) {
          x = __half2float(p.r[(int64_t)token * p.stride_r + head * 16 + lane]);
          x = __fmul_rn(x, __half2float(p.r_scale[head * 16 + lane]));
        }
        float ss = __fmul_rn(x, x);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
        const float f = clip_factor(ss, p.r_thr, p.eps);
        float v = rnd16(__fmul_rn(x, f));
        if (HAS_TAU) v = rnd16(__fmul_rn(v, tau));
        if (lane < 16) r_s[r * 16 + lane] = v;
      }
    } else {
      *reinterpret_cast<uint2*>(q_s + r * HD_PAD + lane * 4) = make_uint2(0u, 0u);
      if (r < ROWS && lane < 16) r_s[r * 16 + lane] = 0.f;
    }
  }
  if (tid < ROWS_PAD) { s_m[tid] = -INFINITY; s_l[tid] = 0.f; }
  __syncthreads();

  const int kr = tid >> 2;
  const int kg = tid & 3;
  auto load_tile_to_smem = [&](int base, int v_offset) {
    const int pg = s_pages[kr];
    __half* dst = kv_s + kr * HD_PAD + kg * 32;
    if (pg >= 0) {
      const int64_t off = (int64_t)pg * p.stride_blk + (int64_t)((base + kr) & page_mask) * p.stride_slot +
                          (int64_t)kvh * p.stride_h + v_offset + kg * 32;
      if constexpr (FP8_KV) {
        const uint4* ptr = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(p.kv) + off);
        uint4 r0 = __ldg(ptr); uint4 r1 = __ldg(ptr + 1);
        uint2* d2 = reinterpret_cast<uint2*>(dst);
        d2[0] = unpack_fp8x4_to_uint2(r0.x); d2[1] = unpack_fp8x4_to_uint2(r0.y);
        d2[2] = unpack_fp8x4_to_uint2(r0.z); d2[3] = unpack_fp8x4_to_uint2(r0.w);
        d2[4] = unpack_fp8x4_to_uint2(r1.x); d2[5] = unpack_fp8x4_to_uint2(r1.y);
        d2[6] = unpack_fp8x4_to_uint2(r1.z); d2[7] = unpack_fp8x4_to_uint2(r1.w);
      } else {
        const uint4* ptr = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(p.kv) + off);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        d4[0] = __ldg(ptr); d4[1] = __ldg(ptr + 1); d4[2] = __ldg(ptr + 2); d4[3] = __ldg(ptr + 3);
      }
    } else {
      uint4* d4 = reinterpret_cast<uint4*>(dst);
      d4[0] = make_uint4(0,0,0,0); d4[1] = make_uint4(0,0,0,0);
      d4[2] = make_uint4(0,0,0,0); d4[3] = make_uint4(0,0,0,0);
    }
  };

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[2];
  wmma::fill_fragment(o_frag[0], 0.f);
  wmma::fill_fragment(o_frag[1], 0.f);

  int frag_row[8];
  {
    float* probe = s_s + w * 256;
    for (int idx = lane; idx < 256; idx += 32) probe[idx] = (float)(idx >> 4);
    __syncwarp();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> pf;
    wmma::load_matrix_sync(pf, probe, 16, wmma::mem_row_major);
#pragma unroll
    for (int i = 0; i < 8; i++) frag_row[i] = w_row * 16 + (int)(pf.x[i] + 0.5f);
  }
  __syncthreads();

  for (int t = split; t < ntiles; t += p.S) {
    const int base = (tile0 + t) << 6;
    if (tid < BN) {
      const int key = base + tid;
      s_pages[tid] = (key >= lo && key < hi) ? p.block_table[bt_row + (key >> p.page_shift)] : -1;
    }
    __syncthreads();

    load_tile_to_smem(base, 0);
    __syncthreads();

    {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
      wmma::fill_fragment(sf, 0.f);
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
      const __half* q_ptr = q_s + (w_row * 16) * HD_PAD;
      const __half* k_ptr = kv_s + (w_col * 16) * HD_PAD;
#pragma unroll
      for (int k = 0; k < HD; k += 16) {
        wmma::load_matrix_sync(qa, q_ptr + k, HD_PAD);
        wmma::load_matrix_sync(kb, k_ptr + k, HD_PAD);
        wmma::mma_sync(sf, qa, kb, sf);
      }
      wmma::store_matrix_sync(s_s + (w_row * 16) * BN + w_col * 16, sf, BN, wmma::mem_row_major);
    }
    __syncthreads();

    load_tile_to_smem(base, HD);

    {
      const int key0 = base + lane;
      const int key1 = base + lane + 32;
      const bool kv0 = s_pages[lane] >= 0;
      const bool kv1 = s_pages[lane + 32] >= 0;
#pragma unroll
      for (int rr = 0; rr < 4; rr++) {
        const int r = w * 4 + rr;
        float sv0 = -INFINITY, sv1 = -INFINITY;
        if (r < rows) {
          const int tk = r / G;
          const int d0 = pos0 + tk - key0;
          const int d1 = pos0 + tk - key1;
          if (kv0 && d0 >= 0 && (p.window == 0 || d0 < p.window)) {
            float b = 0.f;
            if (d0 < p.E) {
#pragma unroll
              for (int d = 0; d < 16; d++) b = fmaf(r_s[r * 16 + d], __half2float(p.rel_proj[d * p.E + d0]), b);
              b = rnd16(b);
            }
            sv0 = fmaf(s_s[r * BN + lane], p.scale_log2, b * LOG2E_F);
          }
          if (kv1 && d1 >= 0 && (p.window == 0 || d1 < p.window)) {
            float b = 0.f;
            if (d1 < p.E) {
#pragma unroll
              for (int d = 0; d < 16; d++) b = fmaf(r_s[r * 16 + d], __half2float(p.rel_proj[d * p.E + d1]), b);
              b = rnd16(b);
            }
            sv1 = fmaf(s_s[r * BN + lane + 32], p.scale_log2, b * LOG2E_F);
          }
        }
        const float mt = warp_max(fmaxf(sv0, sv1));
        const float m_old = __shfl_sync(0xffffffffu, lane == 0 ? s_m[r] : 0.f, 0);
        const float mn = fmaxf(m_old, mt);
        const float ms = mn == -INFINITY ? 0.f : mn;
        const float alpha = (r < rows && m_old > -INFINITY) ? ex2f(m_old - ms) : 1.f;
        const float pr0 = (r < rows) ? ex2f(sv0 - ms) : 0.f;
        const float pr1 = (r < rows) ? ex2f(sv1 - ms) : 0.f;
        const float lt = warp_sum(pr0 + pr1);
        if (lane == 0) {
          s_m[r] = mn;
          s_l[r] = s_l[r] * alpha + lt;
          s_alpha[r] = alpha;
        }
        p_s[r * BN_PAD + lane]      = __float2half_rn(pr0);
        p_s[r * BN_PAD + lane + 32] = __float2half_rn(pr1);
      }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float a = s_alpha[frag_row[i]];
      o_frag[0].x[i] *= a;
      o_frag[1].x[i] *= a;
    }

    {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa[4];
      const __half* p_ptr = p_s + (w_row * 16) * BN_PAD;
#pragma unroll
      for (int k = 0; k < 4; k++) wmma::load_matrix_sync(pa[k], p_ptr + k * 16, BN_PAD);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
      const int col_base = w_col * 32;
#pragma unroll
      for (int c = 0; c < 2; c++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          wmma::load_matrix_sync(vb, kv_s + (k * 16) * HD_PAD + col_base + c * 16, HD_PAD);
          wmma::mma_sync(o_frag[c], pa[k], vb, o_frag[c]);
        }
      }
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(o_tmp + (w_row * 16) * HD + w_col * 32,      o_frag[0], HD, wmma::mem_row_major);
  wmma::store_matrix_sync(o_tmp + (w_row * 16) * HD + w_col * 32 + 16, o_frag[1], HD, wmma::mem_row_major);
  __syncthreads();

  if (tid < HD) {
    const int td = tid;
#pragma unroll 1
    for (int r = 0; r < rows; r++) {
      const float L = s_l[r];
      const float M = s_m[r];
      const float O = o_tmp[r * HD + td];
      const int token = q_start + r / G;
      const int head = kvh * G + r % G;
      const int idx = (split * p.T + token) * p.Hq + head;
      p.o_part[idx * HD + td] = L > 0.f ? O / L : 0.f;
      if (td == 0) p.lse_part[idx] = L > 0.f ? M + lg2f(L) : -INFINITY;
    }
  }

  __threadfence();
  __syncthreads();
  const int cidx = req * p.Hkv + kvh;
  if (tid == 0) {
    const int prev = atomicAdd(p.counters + cidx, 1);
    s_last = (prev == active - 1);
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid == 0) p.counters[cidx] = 0;

  for (int r = 0; r < rows; r++) {
    const int token = q_start + r / G;
    const int head = kvh * G + r % G;
    float mx = -INFINITY;
    for (int s = tid; s < active; s += NTHREADS) {
      const int idx = (s * p.T + token) * p.Hq + head;
      mx = fmaxf(mx, p.lse_part[idx]);
    }
    mx = warp_max(mx);
    if (lane == 0) o_tmp[w] = mx;
    __syncthreads();
    if (tid == 0) {
      float m_all = -INFINITY;
#pragma unroll
      for (int ww = 0; ww < NWARPS; ww++) m_all = fmaxf(m_all, o_tmp[ww]);
      const float sk = sk_s[r] * LOG2E_F;
      m_all = fmaxf(m_all, sk);
      s_ms[r] = (m_all == -INFINITY) ? 0.f : m_all;
    }
    __syncthreads();

    if (tid < HD) {
      const int td = tid;
      const float ms = s_ms[r];
      double O_acc = 0.0;
      double den_acc = (double)ex2f(sk_s[r] * LOG2E_F - ms);
      for (int s = 0; s < active; s++) {
        const int idx = (s * p.T + token) * p.Hq + head;
        const float lse = p.lse_part[idx];
        if (lse > -INFINITY) {
          const double wt = (double)ex2f(lse - ms);
          den_acc += wt;
          O_acc = fma(wt, (double)p.o_part[idx * HD + td], O_acc);
        }
      }
      const float gv = sigmoidf_(__half2float(g_s[r * HD + td]));
      const float val = den_acc > 0.0 ? (float)(O_acc / den_acc) * gv : 0.f;
      p.out[(int64_t)token * p.Hq * HD + head * HD + td] = __float2half_rn(val);
    }
  }
}

void decode_tq8_hmma_cuda(
    torch::Tensor q, torch::Tensor r, torch::Tensor q_scale, torch::Tensor r_scale,
    c10::optional<torch::Tensor> tau, torch::Tensor rel_proj, torch::Tensor kv,
    torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor cu_q,
    torch::Tensor gate, torch::Tensor sinks, torch::Tensor out,
    torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor counters,
    int64_t num_reqs, int64_t num_splits, int64_t window,
    double softmax_scale, double q_thr, double r_thr, double eps) {
  TORCH_CHECK(window == 0, "tq8_hmma supports full-attention (window == 0) only");
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.size(2) == HD,
              "q must be CUDA fp16 [T, Hq, 128]");
  TORCH_CHECK(q.size(1) == 3 * kv.size(2), "tq8_hmma requires GQA group size G == 3");
  TORCH_CHECK(r.is_cuda() && r.scalar_type() == at::kHalf && r.size(2) == 16,
              "r must be CUDA fp16 [T, Hq, 16]");
  TORCH_CHECK(q_scale.is_cuda() && q_scale.scalar_type() == at::kHalf &&
              q_scale.dim() == 2 && q_scale.size(0) == q.size(1) && q_scale.size(1) == HD &&
              q_scale.is_contiguous(),
              "q_scale must be contiguous CUDA fp16 [Hq, 128]");
  TORCH_CHECK(r_scale.is_cuda() && r_scale.scalar_type() == at::kHalf &&
              r_scale.dim() == 2 && r_scale.size(0) == q.size(1) && r_scale.size(1) == 16 &&
              r_scale.is_contiguous(),
              "r_scale must be contiguous CUDA fp16 [Hq, 16]");
  TORCH_CHECK(kv.is_cuda() && (kv.scalar_type() == at::kHalf || kv.scalar_type() == at::kByte) &&
              kv.stride(3) == 1,
              "kv must be CUDA fp16 or uint8 (fp8) with contiguous head dim");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf && out.is_contiguous(),
              "out must be contiguous CUDA fp16");
  TORCH_CHECK(num_splits >= 1 && num_splits <= 128, "num_splits must be in [1, 128]");
  Params p;
  p.q = reinterpret_cast<const __half*>(q.data_ptr());
  p.r = reinterpret_cast<const __half*>(r.data_ptr());
  p.q_scale = reinterpret_cast<const __half*>(q_scale.data_ptr());
  p.r_scale = reinterpret_cast<const __half*>(r_scale.data_ptr());
  p.tau = tau.has_value() ? tau->data_ptr<float>() : nullptr;
  p.rel_proj = reinterpret_cast<const __half*>(rel_proj.data_ptr());
  const bool fp8_kv = kv.scalar_type() == at::kByte;
  p.kv = kv.data_ptr();
  p.block_table = block_table.data_ptr<int>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cu_q = cu_q.data_ptr<int>();
  p.gate = reinterpret_cast<const __half*>(gate.data_ptr());
  p.sinks = reinterpret_cast<const __half*>(sinks.data_ptr());
  p.out = reinterpret_cast<__half*>(out.data_ptr());
  p.o_part = o_part.data_ptr<float>();
  p.lse_part = lse_part.data_ptr<float>();
  p.counters = counters.data_ptr<int>();
  p.stride_q = q.stride(0);
  p.stride_r = r.stride(0);
  p.stride_bt = block_table.stride(0);
  p.stride_gate = gate.stride(0);
  p.stride_sink = sinks.stride(0);
  p.stride_blk = kv.stride(0);
  p.stride_slot = kv.stride(1);
  p.stride_h = kv.stride(2);
  p.T = q.size(0);
  p.Hq = q.size(1);
  p.Hkv = kv.size(2);
  p.S = (int)num_splits;
  int ps = 0;
  while ((1 << ps) < kv.size(1)) ps++;
  p.page_shift = ps;
  p.window = (int)window;
  p.E = rel_proj.size(1);
  p.scale_log2 = (float)softmax_scale * LOG2E_F;
  p.q_thr = (float)q_thr;
  p.r_thr = (float)r_thr;
  p.eps = (float)eps;

  size_t smem = (32 * HD_PAD + BN * HD_PAD) * sizeof(__half) + (32 * BN) * sizeof(float)
              + (32 * BN_PAD) * sizeof(__half) + (24 * 16) * sizeof(float)
              + (24 * HD) * sizeof(__half) + 24 * sizeof(float) + 256;
  dim3 grid(p.S, p.Hkv, num_reqs);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (fp8_kv) {
    if (p.tau) decode_tq8_hmma_kernel<true, true><<<grid, NTHREADS, smem, stream>>>(p);
    else decode_tq8_hmma_kernel<false, true><<<grid, NTHREADS, smem, stream>>>(p);
  } else {
    if (p.tau) decode_tq8_hmma_kernel<true, false><<<grid, NTHREADS, smem, stream>>>(p);
    else decode_tq8_hmma_kernel<false, false><<<grid, NTHREADS, smem, stream>>>(p);
  }
}

} // namespace

void tq8_hmma_cuda(
    torch::Tensor q, torch::Tensor r, torch::Tensor q_scale, torch::Tensor r_scale,
    c10::optional<torch::Tensor> tau, torch::Tensor rel_proj, torch::Tensor kv,
    torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor cu_q,
    torch::Tensor gate, torch::Tensor sinks, torch::Tensor out,
    torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor counters,
    int64_t num_reqs, int64_t num_splits, int64_t window,
    double softmax_scale, double q_thr, double r_thr, double eps) {
  decode_tq8_hmma_cuda(q, r, q_scale, r_scale, tau, rel_proj, kv, block_table, seq_lens, cu_q,
                       gate, sinks, out, o_part, lse_part, counters, num_reqs, num_splits,
                       window, softmax_scale, q_thr, r_thr, eps);
}
"""

_CPP_SRC = r"""
void tq8_hmma_cuda(
    torch::Tensor q, torch::Tensor r, torch::Tensor q_scale, torch::Tensor r_scale,
    c10::optional<torch::Tensor> tau, torch::Tensor rel_proj, torch::Tensor kv,
    torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor cu_q,
    torch::Tensor gate, torch::Tensor sinks, torch::Tensor out,
    torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor counters,
    int64_t num_reqs, int64_t num_splits, int64_t window,
    double softmax_scale, double q_thr, double r_thr, double eps);
"""

_EXT_TQ8 = None


def get_tq8_hmma_ext():
    global _EXT_TQ8
    if _EXT_TQ8 is None:
        from torch.utils.cpp_extension import load_inline

        build_dir = os.environ.get(
            "VLLM_INKLING2_SM70_EXT_DIR",
            os.path.expanduser("~/.cache/vllm/inkling2_sm70_ext"),
        )
        build_dir = os.path.join(build_dir, "tq8_hmma")
        os.makedirs(build_dir, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
        src = _CUDA_SRC.replace("CUDA_E4M3_HELPERS_PLACEHOLDER", CUDA_E4M3_HELPERS)
        _EXT_TQ8 = load_inline(
            name="inkling2_sm70_tq8_hmma",
            cpp_sources=[_CPP_SRC],
            cuda_sources=[src],
            functions=["tq8_hmma_cuda"],
            build_directory=build_dir,
            extra_cuda_cflags=[
                "-O3",
                "-lineinfo",
                "-gencode=arch=compute_70,code=sm_70",
            ],
            verbose=False,
        )
    return _EXT_TQ8
