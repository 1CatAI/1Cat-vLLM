// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: SM70 FP16 LayerNorm, DSA Indexer K-Prep
// (LayerNorm + Per-64-Group Symmetric INT8 Paged Write + Q-Weight Scaling),
// and DCP-Sharded MQA/GQA Paged KV Cache Write (FP16 / UE8M0 FP8 E4M3 / INT8).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0B.

#include "../common/sm70_common.cuh"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

__host__ __device__ __forceinline__ int32_t dsa_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) ++s;
  return s;
}

// Matches dcp_token_sparse_mqa.cu virtual->physical DCP block ownership.
// virtual_dummy_block <= 0 disables dummy remapping (safe for zero-init desc).
__device__ __forceinline__ int32_t dsa_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if (dcp_mask == 0) return vb;
  return ((vb & dcp_mask) == dcp_rank) ? (vb >> dcp_shift) : -1;
}

// Resolves token -> local physical row `pb * block_size + off`, or -1 if
// out-of-bounds or owned by another DCP rank.
__device__ __forceinline__ int64_t dsa_resolve_dcp_slot_row(
    int32_t tok, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  const int32_t pos = __ldg(positions + tok);
  const int32_t seq = __ldg(token_to_seq + tok);
  if (pos < 0 || seq < 0) return -1;
  const int32_t lb = pos / block_size;
  if (lb < 0 || lb >= max_blocks_per_seq) return -1;
  const int32_t vb = __ldg(
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + lb);
  const int32_t pb = dsa_dcp_filter_block(
      vb, dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block, phys_dummy_block);
  if (pb < 0) return -1;
  const int32_t off = pos - lb * block_size;
  return static_cast<int64_t>(pb) * block_size + off;
}

// Branchless finite FP32 -> OCP FP8 E4M3FN round-to-nearest-even (max 448.0).
// Zero LUT, zero local memory (lmem == 0B) on SM70.
__device__ __forceinline__ uint8_t dsa_fp32_to_fp8_e4m3fn(float x) {
  if (isnan(x)) return 0u;
  const uint32_t raw_bits = __float_as_uint(x);
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = fminf(fabsf(x), 448.0f);
  const uint32_t bits = __float_as_uint(val);
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = (normal < 8) ? 8 : ((normal > 126) ? 126 : normal);
  int32_t sub = __float2int_rn(val * 512.0f);
  sub = (sub < 0) ? 0 : ((sub > 8) ? 8 : sub);
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ uint8_t dsa_quant_fp8_clamped(float v, float qs) {
  return dsa_fp32_to_fp8_e4m3fn(fminf(fmaxf(v * qs, -448.0f), 448.0f));
}

// Upward power-of-two UE8M0 FP32 scale from amax:
// scale = ceil_pow2(max(amax, amax_floor) / 448.0f).
__device__ __forceinline__ float dsa_ue8m0_ceil_scale(float amax,
                                                      float amax_floor) {
  const float raw = fmaxf(amax, amax_floor) / 448.0f;
  const uint32_t bits = (__float_as_uint(raw) + 0x7FFFFFu) & 0x7F800000u;
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t dsa_pack_u8x4(uint8_t b0, uint8_t b1,
                                                  uint8_t b2, uint8_t b3) {
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
         (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
}

__device__ __forceinline__ uint8_t dsa_quant_sym_i8(float v, float inv_scale) {
  const float clamped = fminf(fmaxf(v * inv_scale, -127.0f), 127.0f);
  const int32_t q = max(-127, min(127, __float2int_rn(clamped)));
  return static_cast<uint8_t>(static_cast<int8_t>(q));
}

__device__ __forceinline__ float2 dsa_load_half2_safe(const __half* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
    return __half22float2(__ldg(reinterpret_cast<const half2*>(ptr)));
  }
  return make_float2(__half2float(__ldg(ptr)), __half2float(__ldg(ptr + 1)));
}

// ============================================================================
// 1. Exact FP32 LayerNorm for FP16 Tensors (supports in-place output == input)
//    - Vec8 register-cached path: H <= 4096, H % 8 == 0, 16B aligned (1 read!)
//    - Half2 register-cached path: H <= 4096, H % 2 == 0, 4B aligned (1 read!)
//    - Generic two-pass fallback: any H > 4096, odd H, or unaligned pointers
// ============================================================================

__device__ __forceinline__ float ln_sum_h2_u32(uint32_t raw) {
  const float2 f = __half22float2(*reinterpret_cast<const half2*>(&raw));
  return f.x + f.y;
}

__device__ __forceinline__ float ln_var_h2_u32(uint32_t raw, float mean) {
  const float2 f = __half22float2(*reinterpret_cast<const half2*>(&raw));
  const float d0 = f.x - mean;
  const float d1 = f.y - mean;
  return fmaf(d0, d0, d1 * d1);
}

__device__ __forceinline__ float ln_sum_u4(uint4 v) {
  return (ln_sum_h2_u32(v.x) + ln_sum_h2_u32(v.y)) +
         (ln_sum_h2_u32(v.z) + ln_sum_h2_u32(v.w));
}

__device__ __forceinline__ float ln_var_u4(uint4 v, float mean) {
  return (ln_var_h2_u32(v.x, mean) + ln_var_h2_u32(v.y, mean)) +
         (ln_var_h2_u32(v.z, mean) + ln_var_h2_u32(v.w, mean));
}

__device__ __forceinline__ uint32_t ln_norm_pair_u32(uint32_t xb, uint32_t wb,
                                                     uint32_t bb, bool has_bias,
                                                     float mean, float rstd) {
  const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
  const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wb));
  const float2 bf =
      has_bias ? __half22float2(*reinterpret_cast<const half2*>(&bb))
               : make_float2(0.0f, 0.0f);
  const half2 out = __floats2half2_rn(fmaf((xf.x - mean) * rstd, wf.x, bf.x),
                                      fmaf((xf.y - mean) * rstd, wf.y, bf.y));
  return *reinterpret_cast<const uint32_t*>(&out);
}

__device__ __forceinline__ uint4 ln_norm_u4(uint4 xv, uint4 wv, uint4 bv,
                                            bool has_bias, float mean,
                                            float rstd) {
  return make_uint4(ln_norm_pair_u32(xv.x, wv.x, bv.x, has_bias, mean, rstd),
                    ln_norm_pair_u32(xv.y, wv.y, bv.y, has_bias, mean, rstd),
                    ln_norm_pair_u32(xv.z, wv.z, bv.z, has_bias, mean, rstd),
                    ln_norm_pair_u32(xv.w, wv.w, bv.w, has_bias, mean, rstd));
}

__global__ __launch_bounds__(256, 4) void layernorm_fp16_vec8_reg_kernel(
    const __half* input, const __half* __restrict__ weight,
    const __half* __restrict__ bias, __half* output, int32_t num_tokens,
    int32_t hidden_size, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  __shared__ float smem[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec8 = hidden_size >> 3;  // <= 512 for H <= 4096
  const uint4* x_v = reinterpret_cast<const uint4*>(
      input + static_cast<int64_t>(tok) * hidden_size);
  const uint4* w_v = reinterpret_cast<const uint4*>(weight);
  const uint4* b_v =
      (bias != nullptr) ? reinterpret_cast<const uint4*>(bias) : nullptr;
  uint4* o_v = reinterpret_cast<uint4*>(
      output + static_cast<int64_t>(tok) * hidden_size);

  const bool has0 = (tid < vec8);
  const bool has1 = (tid + 256 < vec8);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint4 v0 = has0 ? x_v[tid] : z4;
  const uint4 v1 = has1 ? x_v[tid + 256] : z4;

  const float sum = (has0 ? ln_sum_u4(v0) : 0.0f) +
                    (has1 ? ln_sum_u4(v1) : 0.0f);
  const float mean =
      block_reduce_sum<8>(sum, smem) / static_cast<float>(hidden_size);

  const float var_sum = (has0 ? ln_var_u4(v0, mean) : 0.0f) +
                        (has1 ? ln_var_u4(v1, mean) : 0.0f);
  const float rstd =
      rsqrtf(block_reduce_sum<8>(var_sum, smem) /
                 static_cast<float>(hidden_size) +
             eps);

  const bool has_bias = (b_v != nullptr);
  if (has0) {
    o_v[tid] = ln_norm_u4(v0, __ldg(w_v + tid),
                          has_bias ? __ldg(b_v + tid) : z4, has_bias, mean,
                          rstd);
  }
  if (has1) {
    const int32_t i1 = tid + 256;
    o_v[i1] = ln_norm_u4(v1, __ldg(w_v + i1), has_bias ? __ldg(b_v + i1) : z4,
                         has_bias, mean, rstd);
  }
}

// Explicit 8-slot scalar register cache (NO local arrays -> lmem == 0B).
struct Half2Reg8 {
  uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
};

__global__ __launch_bounds__(256, 4) void layernorm_fp16_h2_reg_kernel(
    const __half* input, const __half* __restrict__ weight,
    const __half* __restrict__ bias, __half* output, int32_t num_tokens,
    int32_t hidden_size, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  __shared__ float smem[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec2 = hidden_size >> 1;  // <= 2048 for H <= 4096
  const uint32_t* x_v = reinterpret_cast<const uint32_t*>(
      input + static_cast<int64_t>(tok) * hidden_size);
  const uint32_t* w_v = reinterpret_cast<const uint32_t*>(weight);
  const uint32_t* b_v =
      (bias != nullptr) ? reinterpret_cast<const uint32_t*>(bias) : nullptr;
  uint32_t* o_v = reinterpret_cast<uint32_t*>(
      output + static_cast<int64_t>(tok) * hidden_size);

  Half2Reg8 reg{};
  float sum = 0.0f;
  auto load_slot = [&](int32_t slot, uint32_t& dst) {
    const int32_t idx = tid + slot * 256;
    if (idx < vec2) {
      dst = x_v[idx];
      sum += ln_sum_h2_u32(dst);
    }
  };
  load_slot(0, reg.r0); load_slot(1, reg.r1);
  load_slot(2, reg.r2); load_slot(3, reg.r3);
  load_slot(4, reg.r4); load_slot(5, reg.r5);
  load_slot(6, reg.r6); load_slot(7, reg.r7);

  const float mean =
      block_reduce_sum<8>(sum, smem) / static_cast<float>(hidden_size);

  float var_sum = 0.0f;
  auto var_slot = [&](int32_t slot, uint32_t val) {
    if (tid + slot * 256 < vec2) var_sum += ln_var_h2_u32(val, mean);
  };
  var_slot(0, reg.r0); var_slot(1, reg.r1);
  var_slot(2, reg.r2); var_slot(3, reg.r3);
  var_slot(4, reg.r4); var_slot(5, reg.r5);
  var_slot(6, reg.r6); var_slot(7, reg.r7);

  const float rstd =
      rsqrtf(block_reduce_sum<8>(var_sum, smem) /
                 static_cast<float>(hidden_size) +
             eps);

  const bool has_bias = (b_v != nullptr);
  auto store_slot = [&](int32_t slot, uint32_t val) {
    const int32_t idx = tid + slot * 256;
    if (idx < vec2) {
      o_v[idx] = ln_norm_pair_u32(val, __ldg(w_v + idx),
                                  has_bias ? __ldg(b_v + idx) : 0u, has_bias,
                                  mean, rstd);
    }
  };
  store_slot(0, reg.r0); store_slot(1, reg.r1);
  store_slot(2, reg.r2); store_slot(3, reg.r3);
  store_slot(4, reg.r4); store_slot(5, reg.r5);
  store_slot(6, reg.r6); store_slot(7, reg.r7);
}

__global__ __launch_bounds__(256, 4) void layernorm_fp16_generic_kernel(
    const __half* input, const __half* __restrict__ weight,
    const __half* __restrict__ bias, __half* output, int32_t num_tokens,
    int32_t hidden_size, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  __shared__ float smem[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const __half* x_row = input + static_cast<int64_t>(tok) * hidden_size;
  __half* o_row = output + static_cast<int64_t>(tok) * hidden_size;

  float sum = 0.0f;
  for (int32_t i = tid; i < hidden_size; i += 256) {
    sum += __half2float(x_row[i]);
  }
  const float mean =
      block_reduce_sum<8>(sum, smem) / static_cast<float>(hidden_size);

  float var_sum = 0.0f;
  for (int32_t i = tid; i < hidden_size; i += 256) {
    const float d = __half2float(x_row[i]) - mean;
    var_sum = fmaf(d, d, var_sum);
  }
  const float rstd =
      rsqrtf(block_reduce_sum<8>(var_sum, smem) /
                 static_cast<float>(hidden_size) +
             eps);

  const bool has_bias = (bias != nullptr);
  for (int32_t i = tid; i < hidden_size; i += 256) {
    const float x = __half2float(x_row[i]);
    const float w = __half2float(__ldg(weight + i));
    const float b = has_bias ? __half2float(__ldg(bias + i)) : 0.0f;
    o_row[i] = __float2half_rn(fmaf((x - mean) * rstd, w, b));
  }
}

// ============================================================================
// 2. Fused DSA Indexer Prep: Q-Weight Scale + K LayerNorm (128) -> FP16 Round
//    -> Per-64-Group Symmetric INT8 Paged Cache Write (DCP-Sharded, lmem == 0)
//    64 threads (2 warps) per token: warp 0 = group [0..63], warp 1 = [64..127]
// ============================================================================

__global__ __launch_bounds__(64, 16) void dsa_indexer_prep_int8_kernel(
    const __half* __restrict__ k_raw_fp16,
    const __half* __restrict__ k_norm_weight_fp16,
    const __half* __restrict__ k_norm_bias_fp16,
    const __half* __restrict__ weights_raw_fp16, int8_t* __restrict__ k_cache_i8,
    float* __restrict__ k_scales_fp32, float* __restrict__ q_weights_out_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t idx_heads, int32_t max_blocks_per_seq, int32_t block_size,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block, float norm_eps,
    float weights_scale) {
  __shared__ float s_warp[2];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  // 1. Scale optional Q head weights for EVERY token on EVERY DCP rank.
  if (weights_raw_fp16 != nullptr && q_weights_out_fp32 != nullptr) {
    const int64_t w_base = static_cast<int64_t>(tok) * idx_heads;
    for (int32_t h = tid; h < idx_heads; h += 64) {
      q_weights_out_fp32[w_base + h] =
          __half2float(__ldg(weights_raw_fp16 + w_base + h)) * weights_scale;
    }
  }

  // 2. DCP ownership filter on virtual block ID.
  const int64_t dst_row = dsa_resolve_dcp_slot_row(
      tok, block_table, token_to_seq, positions, max_blocks_per_seq, block_size,
      dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block, phys_dummy_block);
  if (dst_row < 0) return;

  const int32_t grp = tid >> 5;   // 0 or 1 (each warp = one 64-element group)
  const int32_t lane = tid & 31;  // 0..31 (2 elements per lane)
  const int32_t d0 = (grp << 6) + (lane << 1);

  // 3. Exact FP32 LayerNorm over 128 elements, rounded to FP16 then FP32.
  const float2 x =
      dsa_load_half2_safe(k_raw_fp16 + static_cast<int64_t>(tok) * 128 + d0);
  const float wsum = warp_reduce_sum(x.x + x.y);
  if (lane == 0) s_warp[grp] = wsum;
  __syncthreads();
  const float mean = (s_warp[0] + s_warp[1]) / 128.0f;
  __syncthreads();

  const float dx0 = x.x - mean;
  const float dx1 = x.y - mean;
  const float wvar = warp_reduce_sum(fmaf(dx0, dx0, dx1 * dx1));
  if (lane == 0) s_warp[grp] = wvar;
  __syncthreads();
  const float rstd = rsqrtf((s_warp[0] + s_warp[1]) / 128.0f + norm_eps);

  const float2 w = dsa_load_half2_safe(k_norm_weight_fp16 + d0);
  const float2 b = (k_norm_bias_fp16 != nullptr)
                       ? dsa_load_half2_safe(k_norm_bias_fp16 + d0)
                       : make_float2(0.0f, 0.0f);
  const half2 nh = __floats2half2_rn(fmaf(dx0 * rstd, w.x, b.x),
                                     fmaf(dx1 * rstd, w.y, b.y));
  const float2 nf = __half22float2(nh);

  // 4. Per-64-group symmetric INT8 quantization (matches mla_indexer_v4).
  const float amax = warp_reduce_max(fmaxf(fabsf(nf.x), fabsf(nf.y)));
  const float scale = fmaxf(amax / 127.0f, 1e-12f);
  const float inv_scale = 1.0f / scale;
  const uint8_t q0 = dsa_quant_sym_i8(nf.x, inv_scale);
  const uint8_t q1 = dsa_quant_sym_i8(nf.y, inv_scale);

  int8_t* dst_grp = k_cache_i8 + dst_row * 128 + (grp << 6);
  if ((reinterpret_cast<uintptr_t>(dst_grp) & 1u) == 0u) {
    reinterpret_cast<uint16_t*>(dst_grp)[lane] =
        static_cast<uint16_t>(static_cast<uint32_t>(q0) |
                              (static_cast<uint32_t>(q1) << 8));
  } else {
    dst_grp[lane * 2] = static_cast<int8_t>(q0);
    dst_grp[lane * 2 + 1] = static_cast<int8_t>(q1);
  }
  if (lane == 0) k_scales_fp32[dst_row * 2 + grp] = scale;
}

// ============================================================================
// 3. DCP-Sharded MQA/GQA Paged KV Cache Write (FP16 / UE8M0 FP8 E4M3 / INT8)
//    Exact layout parity with `dcp_token_sparse_mqa.cu`:
//      slot_h = (pb * block_size + off) * num_kv_heads + kvh
//      k_cache / v_cache : [phys_blocks, block_size, num_kv_heads, head_dim]
//      k_scales / v_scales: [phys_blocks, block_size, num_kv_heads] FP32
//    2 warps (64t) per (tok, kvh): warp 0 writes K, warp 1 writes V concurrently
//    with ZERO shared memory, ZERO barriers, and lmem == 0B.
// ============================================================================

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(64, 16) void dcp_mqa_kv_write_d256_kernel(
    const __half* __restrict__ k_src_fp16,
    const __half* __restrict__ v_src_fp16, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t k_row_stride, int32_t v_row_stride, int32_t num_kv_heads,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, float fp8_amax_floor) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || kvh >= num_kv_heads) return;

  const int64_t slot_row = dsa_resolve_dcp_slot_row(
      tok, block_table, token_to_seq, positions, max_blocks_per_seq, block_size,
      dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block, phys_dummy_block);
  if (slot_row < 0) return;

  const int64_t slot_h = slot_row * num_kv_heads + kvh;
  const int64_t kv_base = slot_h << 8;
  const int32_t wid = static_cast<int32_t>(threadIdx.x) >> 5;   // 0=K, 1=V
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;  // 8 elems/lane

  const __half* src =
      (wid == 0)
          ? (k_src_fp16 + static_cast<int64_t>(tok) * k_row_stride +
             static_cast<int64_t>(kvh) * 256)
          : (v_src_fp16 + static_cast<int64_t>(tok) * v_row_stride +
             static_cast<int64_t>(kvh) * 256);
  void* dst_cache = (wid == 0) ? k_cache : v_cache;
  float* dst_scales = (wid == 0) ? k_scales : v_scales;

  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src) + lane);
  if constexpr (kCodec == ONECAT_KV_FP16) {
    reinterpret_cast<uint4*>(static_cast<__half*>(dst_cache) + kv_base)[lane] =
        raw;
  } else {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));

    float amax =
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                             fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = warp_reduce_max(amax);

    uint32_t lo = 0u, hi = 0u;
    float scale = 0.0f;
    if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
      scale = dsa_ue8m0_ceil_scale(amax, fp8_amax_floor);
      const float qs = (scale == 0.0f) ? 0.0f : (1.0f / scale);
      lo = dsa_pack_u8x4(dsa_quant_fp8_clamped(f0.x, qs),
                         dsa_quant_fp8_clamped(f0.y, qs),
                         dsa_quant_fp8_clamped(f1.x, qs),
                         dsa_quant_fp8_clamped(f1.y, qs));
      hi = dsa_pack_u8x4(dsa_quant_fp8_clamped(f2.x, qs),
                         dsa_quant_fp8_clamped(f2.y, qs),
                         dsa_quant_fp8_clamped(f3.x, qs),
                         dsa_quant_fp8_clamped(f3.y, qs));
    } else {
      scale = fmaxf(amax / 127.0f, 1e-12f);
      const float inv = 1.0f / scale;
      lo = dsa_pack_u8x4(dsa_quant_sym_i8(f0.x, inv),
                         dsa_quant_sym_i8(f0.y, inv),
                         dsa_quant_sym_i8(f1.x, inv),
                         dsa_quant_sym_i8(f1.y, inv));
      hi = dsa_pack_u8x4(dsa_quant_sym_i8(f2.x, inv),
                         dsa_quant_sym_i8(f2.y, inv),
                         dsa_quant_sym_i8(f3.x, inv),
                         dsa_quant_sym_i8(f3.y, inv));
    }
    reinterpret_cast<uint2*>(static_cast<uint8_t*>(dst_cache) + kv_base)[lane] =
        make_uint2(lo, hi);
    if (lane == 0) dst_scales[slot_h] = scale;
  }
}

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(64, 16) void dcp_mqa_kv_write_generic_kernel(
    const __half* __restrict__ k_src_fp16,
    const __half* __restrict__ v_src_fp16, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t k_row_stride, int32_t v_row_stride, int32_t num_kv_heads,
    int32_t head_dim, int32_t max_blocks_per_seq, int32_t block_size,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    float fp8_amax_floor) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || kvh >= num_kv_heads) return;

  const int64_t slot_row = dsa_resolve_dcp_slot_row(
      tok, block_table, token_to_seq, positions, max_blocks_per_seq, block_size,
      dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block, phys_dummy_block);
  if (slot_row < 0) return;

  const int64_t slot_h = slot_row * num_kv_heads + kvh;
  const int64_t kv_base = slot_h * head_dim;
  const int32_t wid = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

  const __half* src =
      (wid == 0)
          ? (k_src_fp16 + static_cast<int64_t>(tok) * k_row_stride +
             static_cast<int64_t>(kvh) * head_dim)
          : (v_src_fp16 + static_cast<int64_t>(tok) * v_row_stride +
             static_cast<int64_t>(kvh) * head_dim);
  void* dst_cache = (wid == 0) ? k_cache : v_cache;
  float* dst_scales = (wid == 0) ? k_scales : v_scales;

  if constexpr (kCodec == ONECAT_KV_FP16) {
    __half* dst = static_cast<__half*>(dst_cache) + kv_base;
    for (int32_t d = lane; d < head_dim; d += 32) dst[d] = __ldg(src + d);
  } else {
    float amax = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
      amax = fmaxf(amax, fabsf(__half2float(__ldg(src + d))));
    }
    amax = warp_reduce_max(amax);

    uint8_t* dst = static_cast<uint8_t*>(dst_cache) + kv_base;
    if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
      const float scale = dsa_ue8m0_ceil_scale(amax, fp8_amax_floor);
      const float qs = (scale == 0.0f) ? 0.0f : (1.0f / scale);
      for (int32_t d = lane; d < head_dim; d += 32) {
        dst[d] = dsa_quant_fp8_clamped(__half2float(__ldg(src + d)), qs);
      }
      if (lane == 0) dst_scales[slot_h] = scale;
    } else {
      const float scale = fmaxf(amax / 127.0f, 1e-12f);
      const float inv = 1.0f / scale;
      for (int32_t d = lane; d < head_dim; d += 32) {
        dst[d] = dsa_quant_sym_i8(__half2float(__ldg(src + d)), inv);
      }
      if (lane == 0) dst_scales[slot_h] = scale;
    }
  }
}

template <OnecatKvCodec kCodec>
OnecatStatus dispatch_dcp_mqa_kv_write(const OnecatDcpMqaKvWriteDesc* desc,
                                       int32_t k_stride, int32_t v_stride,
                                       int32_t dcp_mask, int32_t dcp_shift,
                                       cudaStream_t cu_stream) {
  const dim3 grid(static_cast<uint32_t>(desc->num_tokens),
                  static_cast<uint32_t>(desc->num_kv_heads));
  const bool fast_d256 =
      (desc->head_dim == 256) && ((k_stride & 7) == 0) &&
      ((v_stride & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->k_src_fp16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->v_src_fp16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->k_cache) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->v_cache) & 15u) == 0u);
  if (fast_d256) {
    dcp_mqa_kv_write_d256_kernel<kCodec><<<grid, 64, 0, cu_stream>>>(
        static_cast<const __half*>(desc->k_src_fp16),
        static_cast<const __half*>(desc->v_src_fp16), desc->k_cache,
        desc->v_cache, desc->k_scales, desc->v_scales, desc->block_table,
        desc->token_to_seq, desc->positions, desc->num_tokens, k_stride,
        v_stride, desc->num_kv_heads, desc->max_blocks_per_seq,
        desc->block_size, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block,
        desc->fp8_amax_floor);
  } else {
    dcp_mqa_kv_write_generic_kernel<kCodec><<<grid, 64, 0, cu_stream>>>(
        static_cast<const __half*>(desc->k_src_fp16),
        static_cast<const __half*>(desc->v_src_fp16), desc->k_cache,
        desc->v_cache, desc->k_scales, desc->v_scales, desc->block_table,
        desc->token_to_seq, desc->positions, desc->num_tokens, k_stride,
        v_stride, desc->num_kv_heads, desc->head_dim, desc->max_blocks_per_seq,
        desc->block_size, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block,
        desc->fp8_amax_floor);
  }
  return check_kernel_launch("onecat_dcp_mqa_kv_write");
}

}  // namespace

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_layernorm_fp16(const OnecatLayerNormDesc* desc,
                                   OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_layernorm_fp16: null descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->input == nullptr || desc->weight == nullptr ||
      desc->output == nullptr || desc->hidden_size <= 0 ||
      !(desc->eps >= 0.0f) || !std::isfinite(desc->eps)) {
    onecat::detail::set_last_error("onecat_layernorm_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_layernorm_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const auto* in_h = static_cast<const __half*>(desc->input);
  const auto* w_h = static_cast<const __half*>(desc->weight);
  const auto* b_h = static_cast<const __half*>(desc->bias);
  auto* out_h = static_cast<__half*>(desc->output);
  const unsigned int grid = static_cast<unsigned int>(desc->num_tokens);

  const bool a16 =
      ((reinterpret_cast<uintptr_t>(in_h) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w_h) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_h) & 15u) == 0u) &&
      (b_h == nullptr || (reinterpret_cast<uintptr_t>(b_h) & 15u) == 0u);
  const bool a4 =
      ((reinterpret_cast<uintptr_t>(in_h) & 3u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w_h) & 3u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_h) & 3u) == 0u) &&
      (b_h == nullptr || (reinterpret_cast<uintptr_t>(b_h) & 3u) == 0u);

  if (desc->hidden_size <= 4096 && (desc->hidden_size & 7) == 0 && a16) {
    layernorm_fp16_vec8_reg_kernel<<<grid, 256, 0, cu_stream>>>(
        in_h, w_h, b_h, out_h, desc->num_tokens, desc->hidden_size, desc->eps);
  } else if (desc->hidden_size <= 4096 && (desc->hidden_size & 1) == 0 && a4) {
    layernorm_fp16_h2_reg_kernel<<<grid, 256, 0, cu_stream>>>(
        in_h, w_h, b_h, out_h, desc->num_tokens, desc->hidden_size, desc->eps);
  } else {
    layernorm_fp16_generic_kernel<<<grid, 256, 0, cu_stream>>>(
        in_h, w_h, b_h, out_h, desc->num_tokens, desc->hidden_size, desc->eps);
  }
  return check_kernel_launch("onecat_layernorm_fp16");
}

OnecatStatus onecat_dsa_indexer_prep_int8(const OnecatDsaIndexerPrepDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_dsa_indexer_prep_int8: null descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->dcp_size < 0) {
    onecat::detail::set_last_error(
        "onecat_dsa_indexer_prep_int8: negative dcp_size");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  const bool emit_weights =
      (desc->weights_raw_fp16 != nullptr && desc->q_weights_out_fp32 != nullptr);
  if (desc->k_raw_fp16 == nullptr || desc->k_norm_weight_fp16 == nullptr ||
      desc->k_cache_i8 == nullptr || desc->k_scales_fp32 == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->positions == nullptr || desc->max_blocks_per_seq <= 0 ||
      desc->block_size <= 0 || (emit_weights && desc->idx_heads <= 0) ||
      (dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size || !(desc->norm_eps >= 0.0f) ||
      !std::isfinite(desc->norm_eps)) {
    onecat::detail::set_last_error(
        "onecat_dsa_indexer_prep_int8: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_dsa_indexer_prep_int8");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  dsa_indexer_prep_int8_kernel<<<static_cast<unsigned int>(desc->num_tokens),
                                 64, 0, cu_stream>>>(
      static_cast<const __half*>(desc->k_raw_fp16),
      static_cast<const __half*>(desc->k_norm_weight_fp16),
      static_cast<const __half*>(desc->k_norm_bias_fp16),
      static_cast<const __half*>(desc->weights_raw_fp16),
      static_cast<int8_t*>(desc->k_cache_i8), desc->k_scales_fp32,
      desc->q_weights_out_fp32, desc->block_table, desc->token_to_seq,
      desc->positions, desc->num_tokens, desc->idx_heads,
      desc->max_blocks_per_seq, desc->block_size, dcp_size - 1,
      dsa_pow2_shift(dcp_size), desc->dcp_rank, desc->virtual_dummy_block,
      desc->phys_dummy_block, desc->norm_eps, desc->weights_scale);
  return check_kernel_launch("onecat_dsa_indexer_prep_int8");
}

OnecatStatus onecat_dcp_mqa_kv_write(const OnecatDcpMqaKvWriteDesc* desc,
                                     OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_dcp_mqa_kv_write: null descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->dcp_size < 0) {
    onecat::detail::set_last_error(
        "onecat_dcp_mqa_kv_write: negative dcp_size");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  if (desc->k_src_fp16 == nullptr || desc->v_src_fp16 == nullptr ||
      desc->k_cache == nullptr || desc->v_cache == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->positions == nullptr || desc->num_kv_heads <= 0 ||
      desc->head_dim <= 0 || desc->max_blocks_per_seq <= 0 ||
      desc->block_size <= 0 || (dcp_size & (dcp_size - 1)) != 0 ||
      desc->dcp_rank < 0 || desc->dcp_rank >= dcp_size ||
      !(desc->fp8_amax_floor >= 0.0f) || !std::isfinite(desc->fp8_amax_floor)) {
    onecat::detail::set_last_error("onecat_dcp_mqa_kv_write: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t min_stride = desc->num_kv_heads * desc->head_dim;
  const int32_t k_stride =
      (desc->k_row_stride > 0) ? desc->k_row_stride : min_stride;
  const int32_t v_stride =
      (desc->v_row_stride > 0) ? desc->v_row_stride : min_stride;
  if (k_stride < min_stride || v_stride < min_stride) {
    onecat::detail::set_last_error(
        "onecat_dcp_mqa_kv_write: row stride smaller than num_kv_heads * "
        "head_dim");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool needs_scales =
      (desc->kv_codec == ONECAT_KV_FP8_E4M3 ||
       desc->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD);
  if (needs_scales && (desc->k_scales == nullptr || desc->v_scales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_dcp_mqa_kv_write: quantized KV codec requires k_scales/v_scales");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_dcp_mqa_kv_write");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t dcp_mask = dcp_size - 1;
  const int32_t dcp_shift = dsa_pow2_shift(dcp_size);
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return dispatch_dcp_mqa_kv_write<ONECAT_KV_FP16>(
          desc, k_stride, v_stride, dcp_mask, dcp_shift, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return dispatch_dcp_mqa_kv_write<ONECAT_KV_FP8_E4M3>(
          desc, k_stride, v_stride, dcp_mask, dcp_shift, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return dispatch_dcp_mqa_kv_write<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, k_stride, v_stride, dcp_mask, dcp_shift, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_dcp_mqa_kv_write: unsupported kv_codec "
          "(supported: FP16, FP8_E4M3, INT8_PER_TOKEN_HEAD)");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // extern "C"
