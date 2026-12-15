// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Row-Major FP8 Block-128 MoE Prefill WMMA Kernels (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "skinny_moe_common.cuh"

namespace {

using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::moe_gated_act_f32;
using onecat::sm70::skinny_moe_detail::align256;

// ============================================================================
// 5. Migrated Row-Major FP8 Block-128 BM64 WMMA MoE Prefill (CTest ABI Compat)
//    Migrated cleanly out of hyperconnection.cu into kernels/moe/!
// ============================================================================

using namespace nvcuda;

__device__ __forceinline__ float silu_f32_moe(float x) {
  return onecat::sm70::fast_silu_f32(x);
}

__device__ __forceinline__ uint4 pack_f32x8_to_u4_moe(float f0, float f1,
                                                      float f2, float f3,
                                                      float f4, float f5,
                                                      float f6, float f7) {
  const half2 h01 = __floats2half2_rn(f0, f1);
  const half2 h23 = __floats2half2_rn(f2, f3);
  const half2 h45 = __floats2half2_rn(f4, f5);
  const half2 h67 = __floats2half2_rn(f6, f7);
  uint4 out;
  out.x = *reinterpret_cast<const unsigned int*>(&h01);
  out.y = *reinterpret_cast<const unsigned int*>(&h23);
  out.z = *reinterpret_cast<const unsigned int*>(&h45);
  out.w = *reinterpret_cast<const unsigned int*>(&h67);
  return out;
}

__device__ __forceinline__ uint4 unpack_fp8x8_to_u4_div256(uint2 q) {
  const uint32_t w0 = q.x;
  const uint32_t e0 = ((w0 & 0x00800080u) << 8) | ((w0 & 0x007F007Fu) << 7);
  const uint32_t w0s = w0 >> 8;
  const uint32_t o0 = ((w0s & 0x00800080u) << 8) | ((w0s & 0x007F007Fu) << 7);
  const uint32_t w1 = q.y;
  const uint32_t e1 = ((w1 & 0x00800080u) << 8) | ((w1 & 0x007F007Fu) << 7);
  const uint32_t w1s = w1 >> 8;
  const uint32_t o1 = ((w1s & 0x00800080u) << 8) | ((w1s & 0x007F007Fu) << 7);
  uint4 out;
  out.x = __byte_perm(e0, o0, 0x5410u);
  out.y = __byte_perm(e0, o0, 0x7632u);
  out.z = __byte_perm(e1, o1, 0x5410u);
  out.w = __byte_perm(e1, o1, 0x7632u);
  return out;
}

__global__ __launch_bounds__(256, 4) void skinny_moe_rm_count_experts_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts,
    int32_t total_slots, int32_t num_experts) {
  const int32_t idx =
      static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total_slots) {
    const int32_t e = __ldg(expert_ids + idx);
    if (e >= 0 && e < num_experts) {
      atomicAdd(counts + e, 1);
    }
  }
}

__global__ __launch_bounds__(32, 1) void skinny_moe_rm_prefix_tiles_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors, int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_off, int32_t* __restrict__ total_tiles_out,
    int32_t num_experts) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int32_t sum = 0;
    int32_t nt = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      offsets[e] = sum;
      cursors[e] = sum;
      const int32_t cnt = counts[e];
      sum += cnt;
      for (int32_t m_off = 0; m_off < cnt; m_off += 64) {
        tile_expert[nt] = e;
        tile_m_off[nt] = m_off;
        ++nt;
      }
    }
    offsets[num_experts] = sum;
    total_tiles_out[0] = nt;
  }
}

__global__ __launch_bounds__(256, 4) void skinny_moe_rm_scatter_slots_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_slots, int32_t total_slots,
    int32_t num_experts) {
  const int32_t idx =
      static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total_slots) {
    const int32_t e = __ldg(expert_ids + idx);
    if (e >= 0 && e < num_experts) {
      const int32_t pos = atomicAdd(cursors + e, 1);
      sorted_slots[pos] = idx;
    }
  }
}

__global__ __launch_bounds__(256, 2) void skinny_moe_rm_w13_swiglu_wmma_kernel(
    const __half* __restrict__ hidden_states,
    const uint8_t* __restrict__ w13_codes, const float* __restrict__ w13_scales,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ total_tiles_ptr,
    __half* __restrict__ inter_sorted, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float swiglu_limit, int32_t activation,
    size_t w13_code_stride, size_t w13_scale_stride, int32_t num_kb) {
  union SharedW13 {
    struct {
      __half A[64][40];
      __half Bg[32][40];
      __half Bu[32][40];
    } ab;
    struct {
      float Cg[64][36];
      float Cu[64][36];
    } c;
  };
  __shared__ SharedW13 smem;
  __shared__ int32_t s_toks[64];

  const int32_t tile_id = static_cast<int32_t>(blockIdx.x);
  if (tile_id >= __ldg(total_tiles_ptr)) return;
  const int32_t c0 = static_cast<int32_t>(blockIdx.y) * 32;
  if (c0 >= inter_size) return;

  const int32_t e = __ldg(tile_expert + tile_id);
  const int32_t m_off = __ldg(tile_m_off + tile_id);
  const int32_t m_begin = __ldg(expert_offsets + e);
  const int32_t m_end = __ldg(expert_offsets + e + 1);
  const int32_t m_count = m_end - m_begin;
  const int32_t tile_rows = min(64, m_count - m_off);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 64) {
    if (tid < tile_rows) {
      const int32_t slot = __ldg(sorted_slots + m_begin + m_off + tid);
      s_toks[tid] = slot / top_k;
    } else {
      s_toks[tid] = -1;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t is_up = warp >> 2;
  const int32_t wm = warp & 3;
  const int32_t load_ar = tid >> 2;
  const int32_t load_ac = (tid & 3) << 3;
  const int32_t t128 = tid & 127;
  const int32_t load_br = t128 >> 2;
  const int32_t load_bc = (t128 & 3) << 3;

  const uint8_t* e_codes = w13_codes + static_cast<size_t>(e) * w13_code_stride;
  const float* e_scales =
      w13_scales + static_cast<size_t>(e) * w13_scale_stride;
  const int32_t nb = is_up ? ((inter_size + c0) >> 7) : (c0 >> 7);

  const uint8_t* b_row_base =
      e_codes +
      static_cast<size_t>((tid < 128 ? 0 : inter_size) + c0 + load_br) *
          hidden_size;
  const int32_t my_tok = s_toks[load_ar];
  const __half* a_row_base =
      (my_tok >= 0)
          ? (hidden_states + static_cast<size_t>(my_tok) * hidden_size)
          : nullptr;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
  wmma::fill_fragment(acc0, 0.0f);
  wmma::fill_fragment(acc1, 0.0f);

  const __half* b_tile0 = is_up ? &smem.ab.Bu[0][0] : &smem.ab.Bg[0][0];
  const __half* b_tile1 = is_up ? &smem.ab.Bu[16][0] : &smem.ab.Bg[16][0];

  for (int32_t kb = 0; kb < num_kb; ++kb) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sub0, sub1;
    wmma::fill_fragment(sub0, 0.0f);
    wmma::fill_fragment(sub1, 0.0f);

    const float sc =
        __ldg(e_scales + static_cast<size_t>(nb) * num_kb + kb) * 256.0f;
    const int32_t k_blk_base = kb << 7;

    for (int32_t step = 0; step < 4; ++step) {
      const int32_t k0 = k_blk_base + (step << 5);
      uint4 av = make_uint4(0u, 0u, 0u, 0u);
      if (a_row_base != nullptr) {
        av = __ldg(reinterpret_cast<const uint4*>(a_row_base + k0 + load_ac));
      }
      *reinterpret_cast<uint4*>(&smem.ab.A[load_ar][load_ac]) = av;

      const uint2 qb =
          __ldg(reinterpret_cast<const uint2*>(b_row_base + k0 + load_bc));
      const uint4 bv = unpack_fp8x8_to_u4_div256(qb);
      if (tid < 128) {
        *reinterpret_cast<uint4*>(&smem.ab.Bg[load_br][load_bc]) = bv;
      } else {
        *reinterpret_cast<uint4*>(&smem.ab.Bu[load_br][load_bc]) = bv;
      }
      __syncthreads();

#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &smem.ab.A[wm * 16][ks], 40);
        wmma::load_matrix_sync(fb, b_tile0 + ks, 40);
        wmma::mma_sync(sub0, fa, fb, sub0);
        wmma::load_matrix_sync(fb, b_tile1 + ks, 40);
        wmma::mma_sync(sub1, fa, fb, sub1);
      }
      __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < acc0.num_elements; ++i) {
      acc0.x[i] = fmaf(sub0.x[i], sc, acc0.x[i]);
      acc1.x[i] = fmaf(sub1.x[i], sc, acc1.x[i]);
    }
  }

  float* c0_dst = is_up ? &smem.c.Cu[wm * 16][0] : &smem.c.Cg[wm * 16][0];
  float* c1_dst = is_up ? &smem.c.Cu[wm * 16][16] : &smem.c.Cg[wm * 16][16];
  wmma::store_matrix_sync(c0_dst, acc0, 36, wmma::mem_row_major);
  wmma::store_matrix_sync(c1_dst, acc1, 36, wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 2048; idx += 256) {
    const int32_t r = idx >> 5;
    const int32_t col = idx & 31;
    if (r < tile_rows) {
      float gv = smem.c.Cg[r][col];
      float uv = smem.c.Cu[r][col];
      apply_swiglu_limit(gv, uv, swiglu_limit);
      inter_sorted[static_cast<size_t>(m_begin + m_off + r) * inter_size +
                   (c0 + col)] =
          __float2half_rn(moe_gated_act_f32(gv, uv, activation));
    }
  }
}

template <bool kSingleKb>
__global__ __launch_bounds__(256, 2) void skinny_moe_rm_w2_scatter_wmma_kernel(
    const __half* __restrict__ inter_sorted,
    const uint8_t* __restrict__ w2_codes, const float* __restrict__ w2_scales,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ total_tiles_ptr,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int32_t top_k, int32_t hidden_size, int32_t inter_size,
    size_t w2_code_stride, size_t w2_scale_stride, int32_t num_kb) {
  union SharedW2 {
    struct {
      __half A[64][40];
      __half B[64][40];
    } ab;
    float C[64][68];
  };
  __shared__ SharedW2 smem;
  __shared__ int32_t s_toks[64];
  __shared__ float s_wts[64];

  const int32_t tile_id = static_cast<int32_t>(blockIdx.x);
  if (tile_id >= __ldg(total_tiles_ptr)) return;
  const int32_t n0 = static_cast<int32_t>(blockIdx.y) * 64;
  if (n0 >= hidden_size) return;

  const int32_t e = __ldg(tile_expert + tile_id);
  const int32_t m_off = __ldg(tile_m_off + tile_id);
  const int32_t m_begin = __ldg(expert_offsets + e);
  const int32_t m_end = __ldg(expert_offsets + e + 1);
  const int32_t m_count = m_end - m_begin;
  const int32_t tile_rows = min(64, m_count - m_off);
  const float e_scale =
      (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 64) {
    if (tid < tile_rows) {
      const int32_t slot = __ldg(sorted_slots + m_begin + m_off + tid);
      s_toks[tid] = slot / top_k;
      s_wts[tid] = __ldg(expert_weights + slot) * e_scale;
    } else {
      s_toks[tid] = -1;
      s_wts[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t wm = warp >> 1;
  const int32_t wn = warp & 1;
  const int32_t load_r = tid >> 2;
  const int32_t load_c = (tid & 3) << 3;

  const uint8_t* e_codes = w2_codes + static_cast<size_t>(e) * w2_code_stride;
  const float* e_scales = w2_scales + static_cast<size_t>(e) * w2_scale_stride;
  const int32_t nb = n0 >> 7;

  const uint8_t* b_row_base =
      e_codes + static_cast<size_t>(n0 + load_r) * inter_size;
  const __half* a_row_base =
      (load_r < tile_rows)
          ? (inter_sorted +
             static_cast<size_t>(m_begin + m_off + load_r) * inter_size)
          : nullptr;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
  wmma::fill_fragment(acc0, 0.0f);
  wmma::fill_fragment(acc1, 0.0f);

  if constexpr (kSingleKb) {
    const float sc = __ldg(e_scales + static_cast<size_t>(nb)) * 256.0f;
    for (int32_t step = 0; step < 4; ++step) {
      const int32_t k0 = step << 5;
      uint4 av = make_uint4(0u, 0u, 0u, 0u);
      if (a_row_base != nullptr) {
        av = __ldg(reinterpret_cast<const uint4*>(a_row_base + k0 + load_c));
      }
      *reinterpret_cast<uint4*>(&smem.ab.A[load_r][load_c]) = av;

      const uint2 q =
          __ldg(reinterpret_cast<const uint2*>(b_row_base + k0 + load_c));
      *reinterpret_cast<uint4*>(&smem.ab.B[load_r][load_c]) =
          unpack_fp8x8_to_u4_div256(q);
      __syncthreads();

#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &smem.ab.A[wm * 16][ks], 40);
        wmma::load_matrix_sync(fb, &smem.ab.B[wn * 32][ks], 40);
        wmma::mma_sync(acc0, fa, fb, acc0);
        wmma::load_matrix_sync(fb, &smem.ab.B[wn * 32 + 16][ks], 40);
        wmma::mma_sync(acc1, fa, fb, acc1);
      }
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < acc0.num_elements; ++i) {
      acc0.x[i] *= sc;
      acc1.x[i] *= sc;
    }
  } else {
    for (int32_t kb = 0; kb < num_kb; ++kb) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> sub0, sub1;
      wmma::fill_fragment(sub0, 0.0f);
      wmma::fill_fragment(sub1, 0.0f);
      const float sc =
          __ldg(e_scales + static_cast<size_t>(nb) * num_kb + kb) * 256.0f;
      const int32_t k_blk_base = kb << 7;
      for (int32_t step = 0; step < 4; ++step) {
        const int32_t k0 = k_blk_base + (step << 5);
        uint4 av = make_uint4(0u, 0u, 0u, 0u);
        if (a_row_base != nullptr) {
          av = __ldg(reinterpret_cast<const uint4*>(a_row_base + k0 + load_c));
        }
        *reinterpret_cast<uint4*>(&smem.ab.A[load_r][load_c]) = av;
        const uint2 q =
            __ldg(reinterpret_cast<const uint2*>(b_row_base + k0 + load_c));
        *reinterpret_cast<uint4*>(&smem.ab.B[load_r][load_c]) =
            unpack_fp8x8_to_u4_div256(q);
        __syncthreads();
#pragma unroll
        for (int32_t ks = 0; ks < 32; ks += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>
              fa;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>
              fb;
          wmma::load_matrix_sync(fa, &smem.ab.A[wm * 16][ks], 40);
          wmma::load_matrix_sync(fb, &smem.ab.B[wn * 32][ks], 40);
          wmma::mma_sync(sub0, fa, fb, sub0);
          wmma::load_matrix_sync(fb, &smem.ab.B[wn * 32 + 16][ks], 40);
          wmma::mma_sync(sub1, fa, fb, sub1);
        }
        __syncthreads();
      }
#pragma unroll
      for (int i = 0; i < acc0.num_elements; ++i) {
        acc0.x[i] = fmaf(sub0.x[i], sc, acc0.x[i]);
        acc1.x[i] = fmaf(sub1.x[i], sc, acc1.x[i]);
      }
    }
  }

  wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32], acc0, 68,
                          wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32 + 16], acc1, 68,
                          wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 4096; idx += 256) {
    const int32_t r = idx >> 6;
    const int32_t col = idx & 63;
    const int32_t tok = s_toks[r];
    if (tok >= 0) {
      atomicAdd(out_f32 + static_cast<size_t>(tok) * hidden_size + (n0 + col),
                smem.C[r][col] * s_wts[r]);
    }
  }
}

__global__ __launch_bounds__(256, 4) void skinny_moe_rm_f32_to_fp16_kernel(
    const float* __restrict__ in_f32, __half* __restrict__ out_fp16,
    int64_t numel) {
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t vec_n = numel >> 3;
  const float4* iv = reinterpret_cast<const float4*>(in_f32);
  uint4* ov = reinterpret_cast<uint4*>(out_fp16);
  for (int64_t i = tid; i < vec_n; i += stride) {
    const float4 f0 = iv[2 * i];
    const float4 f1 = iv[2 * i + 1];
    ov[i] =
        pack_f32x8_to_u4_moe(f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w);
  }
  const int64_t tail = vec_n << 3;
  for (int64_t i = tail + tid; i < numel; i += stride) {
    out_fp16[i] = __float2half_rn(in_f32[i]);
  }
}

// ============================================================================
// 6. GPU-Resident FP16 GeGLU MoE Kernels (Zero Host Sync, CUDA-Graph Safe)
//    - Small-M / general dims: vectorized uint4 FP16x8 warp-GEMV (2 launches)
//    - Large-M (M > 16, H%32==0, I%16==0): grouped BM64 WMMA TensorCore
//    Both paths support optional GPU `per_expert_scale` ([E] FP32, NULL=1.0).
// ============================================================================

__device__ __forceinline__ void fma_h2_pair_moe(uint32_t x_bits,
                                                uint32_t w_bits, float& acc) {
  const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&x_bits));
  const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&w_bits));
  acc = __fmaf_rn(xf.x, wf.x, acc);
  acc = __fmaf_rn(xf.y, wf.y, acc);
}

template <bool Vec8>
__global__ __launch_bounds__(128, 8) void skinny_moe_fp16_w13_geglu_vec_kernel(
    const __half* __restrict__ hidden_states,
    const __half* __restrict__ w13_weight,
    const int32_t* __restrict__ expert_ids, __half* __restrict__ inter_slots,
    int32_t total_slots, int32_t num_experts, int32_t top_k,
    int32_t hidden_size, int32_t inter_size, float swiglu_limit) {
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 +
                      (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (col >= inter_size) return;

  const size_t expert_stride =
      static_cast<size_t>(2) * inter_size * hidden_size;

  for (int32_t slot = static_cast<int32_t>(blockIdx.y); slot < total_slots;
       slot += static_cast<int32_t>(gridDim.y)) {
    const int32_t tok = slot / top_k;
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) {
      if (lane == 0) {
        inter_slots[static_cast<size_t>(slot) * inter_size + col] =
            __float2half_rn(0.0f);
      }
      continue;
    }

    const __half* x_row =
        hidden_states + static_cast<size_t>(tok) * hidden_size;
    const __half* e_w13 = w13_weight + static_cast<size_t>(e) * expert_stride;
    const __half* g_row = e_w13 + static_cast<size_t>(col) * hidden_size;
    const __half* u_row =
        e_w13 + static_cast<size_t>(inter_size + col) * hidden_size;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if constexpr (Vec8) {
      const int32_t vec_k = hidden_size >> 3;
      const uint4* xv_ptr = reinterpret_cast<const uint4*>(x_row);
      const uint4* gv_ptr = reinterpret_cast<const uint4*>(g_row);
      const uint4* uv_ptr = reinterpret_cast<const uint4*>(u_row);
      for (int32_t k = lane; k < vec_k; k += 32) {
        const uint4 xv = __ldg(xv_ptr + k);
        const uint4 gv = __ldg(gv_ptr + k);
        const uint4 uv = __ldg(uv_ptr + k);
        fma_h2_pair_moe(xv.x, gv.x, g_acc);
        fma_h2_pair_moe(xv.y, gv.y, g_acc);
        fma_h2_pair_moe(xv.z, gv.z, g_acc);
        fma_h2_pair_moe(xv.w, gv.w, g_acc);
        fma_h2_pair_moe(xv.x, uv.x, u_acc);
        fma_h2_pair_moe(xv.y, uv.y, u_acc);
        fma_h2_pair_moe(xv.z, uv.z, u_acc);
        fma_h2_pair_moe(xv.w, uv.w, u_acc);
      }
    } else {
      for (int32_t k = lane; k < hidden_size; k += 32) {
        const float xv = __half2float(__ldg(x_row + k));
        g_acc = __fmaf_rn(xv, __half2float(__ldg(g_row + k)), g_acc);
        u_acc = __fmaf_rn(xv, __half2float(__ldg(u_row + k)), u_acc);
      }
    }

    g_acc = onecat::sm70::warp_reduce_sum(g_acc);
    u_acc = onecat::sm70::warp_reduce_sum(u_acc);
    if (lane == 0) {
      onecat::sm70::apply_swiglu_limit(g_acc, u_acc, swiglu_limit);
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half_rn(onecat::sm70::gelu_tanh_f32(g_acc) * u_acc);
    }
  }
}

template <bool Vec8>
__global__ __launch_bounds__(128, 8) void skinny_moe_fp16_w2_geglu_reduce_kernel(
    const __half* __restrict__ inter_slots,
    const __half* __restrict__ w2_weight,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, void* __restrict__ output,
    int32_t num_tokens, int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, bool out_fp32) {
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 +
                      (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (col >= hidden_size) return;

  const size_t expert_stride = static_cast<size_t>(hidden_size) * inter_size;

  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int32_t>(gridDim.y)) {
    float total = 0.0f;
    for (int32_t tk = 0; tk < top_k; ++tk) {
      const int32_t slot = tok * top_k + tk;
      const int32_t e = __ldg(expert_ids + slot);
      if (e < 0 || e >= num_experts) continue;

      const __half* a_row =
          inter_slots + static_cast<size_t>(slot) * inter_size;
      const __half* w_row = w2_weight + static_cast<size_t>(e) * expert_stride +
                            static_cast<size_t>(col) * inter_size;

      float acc = 0.0f;
      if constexpr (Vec8) {
        const int32_t vec_i = inter_size >> 3;
        const uint4* av_ptr = reinterpret_cast<const uint4*>(a_row);
        const uint4* wv_ptr = reinterpret_cast<const uint4*>(w_row);
        for (int32_t i = lane; i < vec_i; i += 32) {
          const uint4 av = __ldg(av_ptr + i);
          const uint4 wv = __ldg(wv_ptr + i);
          fma_h2_pair_moe(av.x, wv.x, acc);
          fma_h2_pair_moe(av.y, wv.y, acc);
          fma_h2_pair_moe(av.z, wv.z, acc);
          fma_h2_pair_moe(av.w, wv.w, acc);
        }
      } else {
        for (int32_t i = lane; i < inter_size; i += 32) {
          acc = __fmaf_rn(__half2float(__ldg(a_row + i)),
                          __half2float(__ldg(w_row + i)), acc);
        }
      }

      acc = onecat::sm70::warp_reduce_sum(acc);
      if (lane == 0) {
        float wt = __ldg(expert_weights + slot);
        if (per_expert_scale != nullptr) {
          wt *= __ldg(per_expert_scale + e);
        }
        total = __fmaf_rn(wt, acc, total);
      }
    }

    if (lane == 0) {
      const size_t out_idx = static_cast<size_t>(tok) * hidden_size + col;
      if (out_fp32) {
        static_cast<float*>(output)[out_idx] = total;
      } else {
        static_cast<__half*>(output)[out_idx] = __float2half_rn(total);
      }
    }
  }
}

__global__ __launch_bounds__(256, 2) void skinny_moe_rm_fp16_w13_geglu_wmma_kernel(
    const __half* __restrict__ hidden_states,
    const __half* __restrict__ w13_weight,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ total_tiles_ptr,
    __half* __restrict__ inter_sorted, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, size_t w13_stride, float swiglu_limit) {
  union SharedFp16W13 {
    struct {
      __half A[64][40];
      __half Bg[32][40];
      __half Bu[32][40];
    } ab;
    struct {
      float Cg[64][36];
      float Cu[64][36];
    } c;
  };
  __shared__ SharedFp16W13 smem;
  __shared__ int32_t s_toks[64];

  const int32_t tile_id = static_cast<int32_t>(blockIdx.x);
  if (tile_id >= __ldg(total_tiles_ptr)) return;
  const int32_t c0 = static_cast<int32_t>(blockIdx.y) * 32;
  if (c0 >= inter_size) return;

  const int32_t e = __ldg(tile_expert + tile_id);
  const int32_t m_off = __ldg(tile_m_off + tile_id);
  const int32_t m_begin = __ldg(expert_offsets + e);
  const int32_t m_end = __ldg(expert_offsets + e + 1);
  const int32_t m_count = m_end - m_begin;
  const int32_t tile_rows = min(64, m_count - m_off);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 64) {
    if (tid < tile_rows) {
      const int32_t slot = __ldg(sorted_slots + m_begin + m_off + tid);
      s_toks[tid] = slot / top_k;
    } else {
      s_toks[tid] = -1;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t is_up = warp >> 2;
  const int32_t wm = warp & 3;
  const int32_t load_ar = tid >> 2;
  const int32_t load_ac = (tid & 3) << 3;
  const int32_t t128 = tid & 127;
  const int32_t load_br = t128 >> 2;
  const int32_t load_bc = (t128 & 3) << 3;

  const __half* e_w13 = w13_weight + static_cast<size_t>(e) * w13_stride;
  const int32_t b_col = c0 + load_br;
  const __half* b_row_base =
      (b_col < inter_size)
          ? (e_w13 +
             static_cast<size_t>((tid < 128 ? 0 : inter_size) + b_col) *
                 hidden_size)
          : nullptr;
  const int32_t my_tok = s_toks[load_ar];
  const __half* a_row_base =
      (my_tok >= 0)
          ? (hidden_states + static_cast<size_t>(my_tok) * hidden_size)
          : nullptr;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
  wmma::fill_fragment(acc0, 0.0f);
  wmma::fill_fragment(acc1, 0.0f);

  const __half* b_tile0 = is_up ? &smem.ab.Bu[0][0] : &smem.ab.Bg[0][0];
  const __half* b_tile1 = is_up ? &smem.ab.Bu[16][0] : &smem.ab.Bg[16][0];

  for (int32_t k0 = 0; k0 < hidden_size; k0 += 32) {
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if (a_row_base != nullptr) {
      av = __ldg(reinterpret_cast<const uint4*>(a_row_base + k0 + load_ac));
    }
    *reinterpret_cast<uint4*>(&smem.ab.A[load_ar][load_ac]) = av;

    uint4 bv = make_uint4(0u, 0u, 0u, 0u);
    if (b_row_base != nullptr) {
      bv = __ldg(reinterpret_cast<const uint4*>(b_row_base + k0 + load_bc));
    }
    if (tid < 128) {
      *reinterpret_cast<uint4*>(&smem.ab.Bg[load_br][load_bc]) = bv;
    } else {
      *reinterpret_cast<uint4*>(&smem.ab.Bu[load_br][load_bc]) = bv;
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
      wmma::load_matrix_sync(fa, &smem.ab.A[wm * 16][ks], 40);
      wmma::load_matrix_sync(fb, b_tile0 + ks, 40);
      wmma::mma_sync(acc0, fa, fb, acc0);
      wmma::load_matrix_sync(fb, b_tile1 + ks, 40);
      wmma::mma_sync(acc1, fa, fb, acc1);
    }
    __syncthreads();
  }

  float* c0_dst = is_up ? &smem.c.Cu[wm * 16][0] : &smem.c.Cg[wm * 16][0];
  float* c1_dst = is_up ? &smem.c.Cu[wm * 16][16] : &smem.c.Cg[wm * 16][16];
  wmma::store_matrix_sync(c0_dst, acc0, 36, wmma::mem_row_major);
  wmma::store_matrix_sync(c1_dst, acc1, 36, wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 2048; idx += 256) {
    const int32_t r = idx >> 5;
    const int32_t col = idx & 31;
    if (r < tile_rows && (c0 + col) < inter_size) {
      float gv = smem.c.Cg[r][col];
      float uv = smem.c.Cu[r][col];
      onecat::sm70::apply_swiglu_limit(gv, uv, swiglu_limit);
      inter_sorted[static_cast<size_t>(m_begin + m_off + r) * inter_size +
                   (c0 + col)] =
          __float2half_rn(onecat::sm70::gelu_tanh_f32(gv) * uv);
    }
  }
}

__global__ __launch_bounds__(256, 2) void skinny_moe_rm_fp16_w2_scatter_wmma_kernel(
    const __half* __restrict__ inter_sorted,
    const __half* __restrict__ w2_weight,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ total_tiles_ptr,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int32_t top_k, int32_t hidden_size, int32_t inter_size, size_t w2_stride) {
  union SharedFp16W2 {
    struct {
      __half A[64][40];
      __half B[64][40];
    } ab;
    float C[64][68];
  };
  __shared__ SharedFp16W2 smem;
  __shared__ int32_t s_toks[64];
  __shared__ float s_wts[64];

  const int32_t tile_id = static_cast<int32_t>(blockIdx.x);
  if (tile_id >= __ldg(total_tiles_ptr)) return;
  const int32_t n0 = static_cast<int32_t>(blockIdx.y) * 64;
  if (n0 >= hidden_size) return;

  const int32_t e = __ldg(tile_expert + tile_id);
  const int32_t m_off = __ldg(tile_m_off + tile_id);
  const int32_t m_begin = __ldg(expert_offsets + e);
  const int32_t m_end = __ldg(expert_offsets + e + 1);
  const int32_t m_count = m_end - m_begin;
  const int32_t tile_rows = min(64, m_count - m_off);
  const float e_scale =
      (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 64) {
    if (tid < tile_rows) {
      const int32_t slot = __ldg(sorted_slots + m_begin + m_off + tid);
      s_toks[tid] = slot / top_k;
      s_wts[tid] = __ldg(expert_weights + slot) * e_scale;
    } else {
      s_toks[tid] = -1;
      s_wts[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t wm = warp >> 1;
  const int32_t wn = warp & 1;
  const int32_t load_r = tid >> 2;
  const int32_t load_c = (tid & 3) << 3;

  const __half* e_w2 = w2_weight + static_cast<size_t>(e) * w2_stride;
  const __half* b_row_base =
      ((n0 + load_r) < hidden_size)
          ? (e_w2 + static_cast<size_t>(n0 + load_r) * inter_size)
          : nullptr;
  const __half* a_row_base =
      (load_r < tile_rows)
          ? (inter_sorted +
             static_cast<size_t>(m_begin + m_off + load_r) * inter_size)
          : nullptr;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
  wmma::fill_fragment(acc0, 0.0f);
  wmma::fill_fragment(acc1, 0.0f);

  for (int32_t k0 = 0; k0 < inter_size; k0 += 32) {
    const bool k_in = (k0 + load_c) < inter_size;
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if (a_row_base != nullptr && k_in) {
      av = __ldg(reinterpret_cast<const uint4*>(a_row_base + k0 + load_c));
    }
    *reinterpret_cast<uint4*>(&smem.ab.A[load_r][load_c]) = av;

    uint4 bv = make_uint4(0u, 0u, 0u, 0u);
    if (b_row_base != nullptr && k_in) {
      bv = __ldg(reinterpret_cast<const uint4*>(b_row_base + k0 + load_c));
    }
    *reinterpret_cast<uint4*>(&smem.ab.B[load_r][load_c]) = bv;
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
      wmma::load_matrix_sync(fa, &smem.ab.A[wm * 16][ks], 40);
      wmma::load_matrix_sync(fb, &smem.ab.B[wn * 32][ks], 40);
      wmma::mma_sync(acc0, fa, fb, acc0);
      wmma::load_matrix_sync(fb, &smem.ab.B[wn * 32 + 16][ks], 40);
      wmma::mma_sync(acc1, fa, fb, acc1);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32], acc0, 68,
                          wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32 + 16], acc1, 68,
                          wmma::mem_row_major);
  __syncthreads();

  for (int32_t idx = tid; idx < 4096; idx += 256) {
    const int32_t r = idx >> 6;
    const int32_t col = idx & 63;
    const int32_t tok = s_toks[r];
    if (tok >= 0 && (n0 + col) < hidden_size) {
      atomicAdd(out_f32 + static_cast<size_t>(tok) * hidden_size + (n0 + col),
                smem.C[r][col] * s_wts[r]);
    }
  }
}

inline bool is_ptr_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

}  // namespace

extern "C" {

// Preserved C ABI symbol migrated cleanly from hyperconnection.cu (row-major
// FP8 Block-128 weights, exercised by test_qwen4_v41_inkling).
OnecatStatus onecat_moe_fp8_block128_prefill(
    OnecatSession sess, const OnecatMoeFusedDesc* desc, OnecatStream stream) {
  (void)sess;
  if (desc == nullptr || desc->num_tokens <= 0 || desc->num_experts <= 0 ||
      desc->top_k <= 0 || (desc->hidden_size % 128) != 0 ||
      (desc->intermediate_size % 128) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_block128_prefill: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->activation != ONECAT_MOE_ACT_SWIGLU &&
      desc->activation != ONECAT_MOE_ACT_GEGLU) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_block128_prefill: invalid activation");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t top_k = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t S = M * top_k;

  const int32_t max_tiles = ceil_div<int32_t>(S, 64) + E;
  const size_t inter_bytes =
      align256(static_cast<size_t>(S) * I * sizeof(__half));
  const size_t out_f32_bytes =
      align256(static_cast<size_t>(M) * H * sizeof(float));
  const size_t counts_bytes =
      align256(static_cast<size_t>(E) * sizeof(int32_t));
  const size_t offsets_bytes =
      align256(static_cast<size_t>(E + 1) * sizeof(int32_t));
  const size_t cursors_bytes =
      align256(static_cast<size_t>(E) * sizeof(int32_t));
  const size_t sorted_bytes =
      align256(static_cast<size_t>(S) * sizeof(int32_t));
  const size_t tiles_bytes =
      align256(static_cast<size_t>(max_tiles) * sizeof(int32_t));
  const size_t total_tiles_bytes = align256(sizeof(int32_t));
  const size_t need = inter_bytes + out_f32_bytes + counts_bytes +
                      offsets_bytes + cursors_bytes + sorted_bytes +
                      2u * tiles_bytes + total_tiles_bytes;
  if (desc->workspace == nullptr || desc->workspace_bytes < need) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_block128_prefill: workspace too small");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_fp8_block128_prefill");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  auto* ws = static_cast<uint8_t*>(desc->workspace);
  size_t off = 0;
  auto* inter_sorted = reinterpret_cast<__half*>(ws + off);
  off += inter_bytes;
  auto* out_f32 = reinterpret_cast<float*>(ws + off);
  off += out_f32_bytes;
  auto* counts = reinterpret_cast<int32_t*>(ws + off);
  off += counts_bytes;
  auto* offsets = reinterpret_cast<int32_t*>(ws + off);
  off += offsets_bytes;
  auto* cursors = reinterpret_cast<int32_t*>(ws + off);
  off += cursors_bytes;
  auto* sorted_slots = reinterpret_cast<int32_t*>(ws + off);
  off += sorted_bytes;
  auto* tile_expert = reinterpret_cast<int32_t*>(ws + off);
  off += tiles_bytes;
  auto* tile_m_off = reinterpret_cast<int32_t*>(ws + off);
  off += tiles_bytes;
  auto* total_tiles_ptr = reinterpret_cast<int32_t*>(ws + off);

  OnecatStatus st = onecat::detail::check_cuda(
      cudaMemsetAsync(out_f32, 0, static_cast<size_t>(M) * H * sizeof(float),
                      cu_stream),
      "skinny_moe_rm memset out_f32");
  if (st != ONECAT_OK) return st;
  st = onecat::detail::check_cuda(
      cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                      cu_stream),
      "skinny_moe_rm memset counts");
  if (st != ONECAT_OK) return st;

  const unsigned int slot_blocks =
      static_cast<unsigned int>(ceil_div<int32_t>(S, 256));
  skinny_moe_rm_count_experts_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
      desc->expert_ids, counts, S, E);
  skinny_moe_rm_prefix_tiles_kernel<<<1, 32, 0, cu_stream>>>(
      counts, offsets, cursors, tile_expert, tile_m_off, total_tiles_ptr, E);
  skinny_moe_rm_scatter_slots_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
      desc->expert_ids, cursors, sorted_slots, S, E);

  const int32_t w13_num_kb = H >> 7;
  const size_t w13_code_stride = static_cast<size_t>(2 * I) * H;
  const size_t w13_scale_stride =
      static_cast<size_t>((2 * I) >> 7) * w13_num_kb;
  const dim3 grid_w13(static_cast<unsigned int>(max_tiles),
                      static_cast<unsigned int>(I >> 5));
  skinny_moe_rm_w13_swiglu_wmma_kernel<<<grid_w13, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->hidden_states),
      static_cast<const uint8_t*>(desc->w13_codes),
      static_cast<const float*>(desc->w13_scales), offsets, sorted_slots,
      tile_expert, tile_m_off, total_tiles_ptr, inter_sorted, top_k, H, I,
      desc->swiglu_limit, static_cast<int32_t>(desc->activation),
      w13_code_stride, w13_scale_stride, w13_num_kb);
  st = check_kernel_launch("skinny_moe_rm_w13_swiglu_wmma_kernel");
  if (st != ONECAT_OK) return st;

  const int32_t w2_num_kb = I >> 7;
  const size_t w2_code_stride = static_cast<size_t>(H) * I;
  const size_t w2_scale_stride = static_cast<size_t>(H >> 7) * w2_num_kb;
  const dim3 grid_w2(static_cast<unsigned int>(max_tiles),
                     static_cast<unsigned int>(H >> 6));
  if (w2_num_kb == 1) {
    skinny_moe_rm_w2_scatter_wmma_kernel<true><<<grid_w2, 256, 0, cu_stream>>>(
        inter_sorted, static_cast<const uint8_t*>(desc->w2_codes),
        static_cast<const float*>(desc->w2_scales), offsets, sorted_slots,
        tile_expert, tile_m_off, total_tiles_ptr, desc->expert_weights,
        desc->per_expert_scale, out_f32, top_k, H, I, w2_code_stride,
        w2_scale_stride, w2_num_kb);
  } else {
    skinny_moe_rm_w2_scatter_wmma_kernel<false><<<grid_w2, 256, 0, cu_stream>>>(
        inter_sorted, static_cast<const uint8_t*>(desc->w2_codes),
        static_cast<const float*>(desc->w2_scales), offsets, sorted_slots,
        tile_expert, tile_m_off, total_tiles_ptr, desc->expert_weights,
        desc->per_expert_scale, out_f32, top_k, H, I, w2_code_stride,
        w2_scale_stride, w2_num_kb);
  }
  st = check_kernel_launch("skinny_moe_rm_w2_scatter_wmma_kernel");
  if (st != ONECAT_OK) return st;

  const int64_t out_numel = static_cast<int64_t>(M) * H;
  const unsigned int cast_blocks = static_cast<unsigned int>(
      std::min<int64_t>(ceil_div<int64_t>(out_numel >> 3, 256), 65535));
  skinny_moe_rm_f32_to_fp16_kernel<<<std::max(cast_blocks, 1u), 256, 0,
                                     cu_stream>>>(
      out_f32, static_cast<__half*>(desc->output), out_numel);
  return check_kernel_launch("skinny_moe_rm_f32_to_fp16_kernel");
}

OnecatStatus onecat_moe_fp16_geglu_forward(OnecatSession sess,
                                           const OnecatMoeDenseDesc* desc,
                                           const float* per_expert_scale,
                                           OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_fp16_geglu_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->hidden_states == nullptr || desc->w13_weight == nullptr ||
      desc->w2_weight == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr ||
      desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_moe_fp16_geglu_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->weight_dtype != ONECAT_DTYPE_FP16) {
    onecat::detail::set_last_error(
        "onecat_moe_fp16_geglu_forward: weight_dtype must be FP16");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t top_k = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int64_t S64 = static_cast<int64_t>(M) * top_k;
  if (S64 <= 0 || S64 > static_cast<int64_t>(INT32_MAX)) {
    onecat::detail::set_last_error(
        "onecat_moe_fp16_geglu_forward: num_tokens * top_k overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t S = static_cast<int32_t>(S64);

  const size_t min_inter_bytes = static_cast<size_t>(S) * I * sizeof(__half);
  if (desc->workspace == nullptr || desc->workspace_bytes < min_inter_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_fp16_geglu_forward: workspace too small");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_fp16_geglu_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int32_t max_tiles = ceil_div<int32_t>(S, 64) + E;
  const size_t inter_bytes = align256(min_inter_bytes);
  const size_t out_f32_bytes =
      desc->out_fp32
          ? 0u
          : align256(static_cast<size_t>(M) * H * sizeof(float));
  const size_t counts_bytes =
      align256(static_cast<size_t>(E) * sizeof(int32_t));
  const size_t offsets_bytes =
      align256(static_cast<size_t>(E + 1) * sizeof(int32_t));
  const size_t cursors_bytes =
      align256(static_cast<size_t>(E) * sizeof(int32_t));
  const size_t sorted_bytes =
      align256(static_cast<size_t>(S) * sizeof(int32_t));
  const size_t tiles_bytes =
      align256(static_cast<size_t>(max_tiles) * sizeof(int32_t));
  const size_t total_tiles_bytes = align256(sizeof(int32_t));
  const size_t wmma_need = inter_bytes + out_f32_bytes + counts_bytes +
                           offsets_bytes + cursors_bytes + sorted_bytes +
                           2u * tiles_bytes + total_tiles_bytes;

  const bool ptrs_aligned16 =
      is_ptr_aligned16(desc->hidden_states) &&
      is_ptr_aligned16(desc->w13_weight) && is_ptr_aligned16(desc->w2_weight) &&
      is_ptr_aligned16(desc->output) && is_ptr_aligned16(desc->workspace);
  const bool use_wmma = (M > 16) && ((H % 32) == 0) && ((I % 16) == 0) &&
                        ptrs_aligned16 && (desc->workspace_bytes >= wmma_need);

  if (use_wmma) {
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    size_t off = 0;
    auto* inter_sorted = reinterpret_cast<__half*>(ws + off);
    off += inter_bytes;
    float* out_f32 = nullptr;
    if (desc->out_fp32) {
      out_f32 = static_cast<float*>(desc->output);
    } else {
      out_f32 = reinterpret_cast<float*>(ws + off);
      off += out_f32_bytes;
    }
    auto* counts = reinterpret_cast<int32_t*>(ws + off);
    off += counts_bytes;
    auto* offsets = reinterpret_cast<int32_t*>(ws + off);
    off += offsets_bytes;
    auto* cursors = reinterpret_cast<int32_t*>(ws + off);
    off += cursors_bytes;
    auto* sorted_slots = reinterpret_cast<int32_t*>(ws + off);
    off += sorted_bytes;
    auto* tile_expert = reinterpret_cast<int32_t*>(ws + off);
    off += tiles_bytes;
    auto* tile_m_off = reinterpret_cast<int32_t*>(ws + off);
    off += tiles_bytes;
    auto* total_tiles_ptr = reinterpret_cast<int32_t*>(ws + off);

    OnecatStatus st = onecat::detail::check_cuda(
        cudaMemsetAsync(out_f32, 0, static_cast<size_t>(M) * H * sizeof(float),
                        cu_stream),
        "skinny_moe_fp16_geglu memset out_f32");
    if (st != ONECAT_OK) return st;
    st = onecat::detail::check_cuda(
        cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                        cu_stream),
        "skinny_moe_fp16_geglu memset counts");
    if (st != ONECAT_OK) return st;

    const unsigned int slot_blocks =
        static_cast<unsigned int>(ceil_div<int32_t>(S, 256));
    skinny_moe_rm_count_experts_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
        desc->expert_ids, counts, S, E);
    skinny_moe_rm_prefix_tiles_kernel<<<1, 32, 0, cu_stream>>>(
        counts, offsets, cursors, tile_expert, tile_m_off, total_tiles_ptr, E);
    skinny_moe_rm_scatter_slots_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
        desc->expert_ids, cursors, sorted_slots, S, E);
    st = check_kernel_launch("skinny_moe_rm_scatter_slots_kernel");
    if (st != ONECAT_OK) return st;

    const size_t w13_stride = static_cast<size_t>(2 * I) * H;
    const dim3 grid_w13(static_cast<unsigned int>(max_tiles),
                        static_cast<unsigned int>(ceil_div<int32_t>(I, 32)));
    skinny_moe_rm_fp16_w13_geglu_wmma_kernel<<<grid_w13, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->hidden_states),
        static_cast<const __half*>(desc->w13_weight), offsets, sorted_slots,
        tile_expert, tile_m_off, total_tiles_ptr, inter_sorted, top_k, H, I,
        w13_stride, desc->swiglu_limit);
    st = check_kernel_launch("skinny_moe_rm_fp16_w13_geglu_wmma_kernel");
    if (st != ONECAT_OK) return st;

    const size_t w2_stride = static_cast<size_t>(H) * I;
    const dim3 grid_w2(static_cast<unsigned int>(max_tiles),
                       static_cast<unsigned int>(ceil_div<int32_t>(H, 64)));
    skinny_moe_rm_fp16_w2_scatter_wmma_kernel<<<grid_w2, 256, 0, cu_stream>>>(
        inter_sorted, static_cast<const __half*>(desc->w2_weight), offsets,
        sorted_slots, tile_expert, tile_m_off, total_tiles_ptr,
        desc->expert_weights, per_expert_scale, out_f32, top_k, H, I,
        w2_stride);
    st = check_kernel_launch("skinny_moe_rm_fp16_w2_scatter_wmma_kernel");
    if (st != ONECAT_OK) return st;

    if (desc->out_fp32) return ONECAT_OK;

    const int64_t out_numel = static_cast<int64_t>(M) * H;
    const unsigned int cast_blocks = static_cast<unsigned int>(
        std::min<int64_t>(ceil_div<int64_t>(out_numel >> 3, 256), 65535));
    skinny_moe_rm_f32_to_fp16_kernel<<<std::max(cast_blocks, 1u), 256, 0,
                                       cu_stream>>>(
        out_f32, static_cast<__half*>(desc->output), out_numel);
    return check_kernel_launch("skinny_moe_rm_f32_to_fp16_kernel");
  }

  auto* inter_slots = static_cast<__half*>(desc->workspace);
  const auto* hidden = static_cast<const __half*>(desc->hidden_states);
  const auto* w13 = static_cast<const __half*>(desc->w13_weight);
  const auto* w2 = static_cast<const __half*>(desc->w2_weight);

  const bool vec8_w13 = ((H & 7) == 0) &&
                        is_ptr_aligned16(desc->hidden_states) &&
                        is_ptr_aligned16(desc->w13_weight);
  const bool vec8_w2 = ((I & 7) == 0) && is_ptr_aligned16(desc->workspace) &&
                       is_ptr_aligned16(desc->w2_weight);

  const dim3 grid_w13(
      static_cast<unsigned int>(ceil_div<int32_t>(I, 4)),
      static_cast<unsigned int>(std::min<int32_t>(S, 65535)), 1u);
  if (vec8_w13) {
    skinny_moe_fp16_w13_geglu_vec_kernel<true><<<grid_w13, 128, 0, cu_stream>>>(
        hidden, w13, desc->expert_ids, inter_slots, S, E, top_k, H, I,
        desc->swiglu_limit);
  } else {
    skinny_moe_fp16_w13_geglu_vec_kernel<false><<<grid_w13, 128, 0, cu_stream>>>(
        hidden, w13, desc->expert_ids, inter_slots, S, E, top_k, H, I,
        desc->swiglu_limit);
  }
  OnecatStatus st = check_kernel_launch("skinny_moe_fp16_w13_geglu_vec_kernel");
  if (st != ONECAT_OK) return st;

  const dim3 grid_w2(
      static_cast<unsigned int>(ceil_div<int32_t>(H, 4)),
      static_cast<unsigned int>(std::min<int32_t>(M, 65535)), 1u);
  if (vec8_w2) {
    skinny_moe_fp16_w2_geglu_reduce_kernel<true><<<grid_w2, 128, 0, cu_stream>>>(
        inter_slots, w2, desc->expert_ids, desc->expert_weights,
        per_expert_scale, desc->output, M, E, top_k, H, I, desc->out_fp32);
  } else {
    skinny_moe_fp16_w2_geglu_reduce_kernel<false><<<grid_w2, 128, 0, cu_stream>>>(
        inter_slots, w2, desc->expert_ids, desc->expert_weights,
        per_expert_scale, desc->output, M, E, top_k, H, I, desc->out_fp32);
  }
  return check_kernel_launch("skinny_moe_fp16_w2_geglu_reduce_kernel");
}

}  // extern "C"
