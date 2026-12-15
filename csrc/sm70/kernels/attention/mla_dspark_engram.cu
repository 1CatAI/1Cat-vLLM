// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: DeepSeek-V4.1 DSpark5 Drafter, Markov Argmax,
// C2 Rollback, Engram 264B Decode/Gate & Utility Kernels. Zero getenv, lmem == 0.

#include "mla_common.cuh"
#include "mla_dspark_generic.cuh"

namespace {

// ----------------------------------------------------------------------------
// 5C. DSpark5 Drafter & Speculative Rollback Kernels
// ----------------------------------------------------------------------------

// Captures Stage-3 aux target hidden state before layers 37, 38, 39:
// out_aux[(i * 3 + slot_idx) * H + d] = (mean(h0..h3) * 2^-6).half().
// If `src_tok_indices != nullptr`, gathers from `src_tok_indices[i]`; else `i`.
__global__ __launch_bounds__(256, 4) void v41_aux_capture_fp16_kernel(
    const float* __restrict__ hidden_fp32,
    const int32_t* __restrict__ src_tok_indices, __half* __restrict__ out_aux,
    int32_t count, int32_t slot_idx, int32_t hidden_size) {
  const int32_t out_i = static_cast<int32_t>(blockIdx.x);
  const int32_t d4 = static_cast<int32_t>(blockIdx.y) * 256 +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t h4 = hidden_size >> 2;
  if (out_i >= count || d4 >= h4) return;

  const int32_t tok =
      (src_tok_indices != nullptr) ? __ldg(src_tok_indices + out_i) : out_i;
  if (tok < 0) return;

  const float* base = hidden_fp32 + static_cast<int64_t>(tok) * 4 * hidden_size;
  const float4 x0 = __ldg(reinterpret_cast<const float4*>(base) + d4);
  const float4 x1 =
      __ldg(reinterpret_cast<const float4*>(base + hidden_size) + d4);
  const float4 x2 =
      __ldg(reinterpret_cast<const float4*>(base + 2 * hidden_size) + d4);
  const float4 x3 =
      __ldg(reinterpret_cast<const float4*>(base + 3 * hidden_size) + d4);
  constexpr float kScale = 0.25f * 0.015625f;  // mean(4) * 2^-6
  const half2 h0 = __floats2half2_rn((x0.x + x1.x + x2.x + x3.x) * kScale,
                                     (x0.y + x1.y + x2.y + x3.y) * kScale);
  const half2 h1 = __floats2half2_rn((x0.z + x1.z + x2.z + x3.z) * kScale,
                                     (x0.w + x1.w + x2.w + x3.w) * kScale);
  __half* dst =
      out_aux + (static_cast<int64_t>(out_i) * 3 + slot_idx) * hidden_size;
  reinterpret_cast<uint2*>(dst)[d4] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                 *reinterpret_cast<const uint32_t*>(&h1));
}

// DSpark5 context KV prep: KV RMSNorm(512) + window RoPE + FP8 group-128 QDQ +
// direct write into draft_kv_ring[slot, pos % ring_len, 512].
__global__ __launch_bounds__(128, 4) void v41_dspark_ctx_prep_ring_kernel(
    const __half* __restrict__ kv_raw_fp16,
    const __half* __restrict__ kv_norm_w_fp16,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, __half* __restrict__ ring_fp16,
    int32_t count, int32_t ring_len, int32_t max_position, float norm_eps) {
  __shared__ alignas(16) float s_kv[512];
  __shared__ float s_red[4];

  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= count) return;
  const int32_t slot = __ldg(state_slots + i);
  const int32_t pos = __ldg(positions + i);
  if (slot < 0 || pos < 0) return;
  const int tid = static_cast<int>(threadIdx.x);

  const uint2 xu = __ldg(
      reinterpret_cast<const uint2*>(kv_raw_fp16 + static_cast<int64_t>(i) * 512) +
      tid);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
  const float sq =
      fmaf(f1.y, f1.y, fmaf(f1.x, f1.x, fmaf(f0.y, f0.y, f0.x * f0.x)));
  const float tot_sq = v41_block_reduce_sum<4>(sq, s_red);
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + norm_eps);

  const uint2 wu = __ldg(reinterpret_cast<const uint2*>(kv_norm_w_fp16) + tid);
  const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
  float v0 = __half2float(__float2half_rn(f0.x * inv_rms * w0.x));
  float v1 = __half2float(__float2half_rn(f0.y * inv_rms * w0.y));
  float v2 = __half2float(__float2half_rn(f1.x * inv_rms * w1.x));
  float v3 = __half2float(__float2half_rn(f1.y * inv_rms * w1.y));
  s_kv[tid * 4 + 0] = v0;
  s_kv[tid * 4 + 1] = v1;
  s_kv[tid * 4 + 2] = v2;
  s_kv[tid * 4 + 3] = v3;
  __syncthreads();

  if (tid < 32) {
    int32_t rp = pos;
    if (rp >= max_position) rp = max_position - 1;
    const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 32 + tid);
    const float a = s_kv[448 + tid * 2];
    const float b = s_kv[448 + tid * 2 + 1];
    s_kv[448 + tid * 2] = __half2float(__float2half_rn(a * c - b * s));
    s_kv[448 + tid * 2 + 1] = __half2float(__float2half_rn(a * s + b * c));
  }
  __syncthreads();

  // Group-128 FP8 E4M3FN attention QDQ (1 warp = 32 threads x 4 dims = 128).
  v0 = s_kv[tid * 4 + 0];
  v1 = s_kv[tid * 4 + 1];
  v2 = s_kv[tid * 4 + 2];
  v3 = s_kv[tid * 4 + 3];
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
  }
  const unsigned bits = __float_as_uint(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  const unsigned exponent = (bits >> 23) + ((bits & 0x7FFFFFu) != 0u);
  const float qscale = __uint_as_float(exponent << 23);
  const float qrecip = __uint_as_float((254u - exponent) << 23);
  const half2 h0 = __floats2half2_rn(v41_attn_fp8_round(v0 * qrecip) * qscale,
                                     v41_attn_fp8_round(v1 * qrecip) * qscale);
  const half2 h1 = __floats2half2_rn(v41_attn_fp8_round(v2 * qrecip) * qscale,
                                     v41_attn_fp8_round(v3 * qrecip) * qscale);
  __half* dst = ring_fp16 +
                (static_cast<int64_t>(slot) * ring_len + (pos % ring_len)) * 512;
  reinterpret_cast<uint2*>(dst)[tid] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                 *reinterpret_cast<const uint32_t*>(&h1));
}

// DSpark5 Draft Query Prep: Q RoPE + KV RMSNorm(512) + KV RoPE + FP8 QDQ into
// query_kv_out[num_tokens, 512] (does NOT modify context ring!).
__global__ __launch_bounds__(128, 4) void v41_dspark_draft_prep_kernel(
    __half* __restrict__ q_inout, const __half* __restrict__ kv_raw_fp16,
    const __half* __restrict__ kv_norm_w_fp16,
    __half* __restrict__ query_kv_out, const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t num_q_heads, int32_t max_position, float norm_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t y_blk = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int32_t rp = __ldg(positions + tok);
  if (rp < 0) rp = 0;
  if (rp >= max_position) rp = max_position - 1;
  const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;

  if (y_blk > 0) {
    const int32_t h = (y_blk - 1) * 4 + warp;
    if (h >= num_q_heads) return;
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    __half* ptr = q_inout +
                  (static_cast<int64_t>(tok) * num_q_heads + h) * 512 + 448 +
                  lane * 2;
    const float a = __half2float(ptr[0]);
    const float b = __half2float(ptr[1]);
    ptr[0] = __float2half_rn(a * c - b * s);
    ptr[1] = __float2half_rn(a * s + b * c);
    return;
  }

  __shared__ alignas(16) float s_kv[512];
  __shared__ float s_red[4];

  const uint2 xu = __ldg(
      reinterpret_cast<const uint2*>(kv_raw_fp16 +
                                     static_cast<int64_t>(tok) * 512) +
      tid);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
  const float sq =
      fmaf(f1.y, f1.y, fmaf(f1.x, f1.x, fmaf(f0.y, f0.y, f0.x * f0.x)));
  const float tot_sq = v41_block_reduce_sum<4>(sq, s_red);
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + norm_eps);

  const uint2 wu = __ldg(reinterpret_cast<const uint2*>(kv_norm_w_fp16) + tid);
  const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
  s_kv[tid * 4 + 0] = __half2float(__float2half_rn(f0.x * inv_rms * w0.x));
  s_kv[tid * 4 + 1] = __half2float(__float2half_rn(f0.y * inv_rms * w0.y));
  s_kv[tid * 4 + 2] = __half2float(__float2half_rn(f1.x * inv_rms * w1.x));
  s_kv[tid * 4 + 3] = __half2float(__float2half_rn(f1.y * inv_rms * w1.y));
  __syncthreads();

  if (tid < 32) {
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 32 + tid);
    const float a = s_kv[448 + tid * 2];
    const float b = s_kv[448 + tid * 2 + 1];
    s_kv[448 + tid * 2] = __half2float(__float2half_rn(a * c - b * s));
    s_kv[448 + tid * 2 + 1] = __half2float(__float2half_rn(a * s + b * c));
  }
  __syncthreads();

  const float v0 = s_kv[tid * 4 + 0];
  const float v1 = s_kv[tid * 4 + 1];
  const float v2 = s_kv[tid * 4 + 2];
  const float v3 = s_kv[tid * 4 + 3];
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
  }
  const unsigned bits = __float_as_uint(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  const unsigned exponent = (bits >> 23) + ((bits & 0x7FFFFFu) != 0u);
  const float qscale = __uint_as_float(exponent << 23);
  const float qrecip = __uint_as_float((254u - exponent) << 23);
  const half2 h0 = __floats2half2_rn(v41_attn_fp8_round(v0 * qrecip) * qscale,
                                     v41_attn_fp8_round(v1 * qrecip) * qscale);
  const half2 h1 = __floats2half2_rn(v41_attn_fp8_round(v2 * qrecip) * qscale,
                                     v41_attn_fp8_round(v3 * qrecip) * qscale);
  reinterpret_cast<uint2*>(query_kv_out + static_cast<int64_t>(tok) * 512)[tid] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                 *reinterpret_cast<const uint32_t*>(&h1));
}

// DSpark5 Non-Causal Draft Attention (Volta WMMA 16x16x16, H=16, D=512,
// 128 context keys from ring + block_size query keys, fused inv tail-64 RoPE).
__global__ __launch_bounds__(256, 2) void v41_dspark_draft_attn_hmma_kernel(
    const __half* __restrict__ q_fp16, const __half* __restrict__ ring_fp16,
    const __half* __restrict__ query_kv_fp16,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ anchor_positions,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache, __half* __restrict__ out_fp16,
    int32_t num_seqs, int32_t block_size, int32_t ring_len,
    int32_t max_position, float softmax_scale) {
  using namespace nvcuda;
  constexpr int H = 16;
  constexpr int D = 512;
  constexpr int QLD = D + 8;
  constexpr int KLD = D + 8;
  constexpr int KC16 = 16;
  constexpr int SLD16 = KC16 + 8;
  constexpr int PLD16 = KC16 + 8;
  constexpr int NT = 256;
  constexpr int TKW = 8;
  constexpr int PER = 4;

  extern __shared__ __align__(128) unsigned char dsm[];
  half* qs = reinterpret_cast<half*>(dsm);
  half* ks = qs + H * QLD;
  float* sc = reinterpret_cast<float*>(ks + KC16 * KLD);
  half* ps = reinterpret_cast<half*>(sc + 8 * H * SLD16);

  __shared__ const half* srcs[2][KC16];
  __shared__ unsigned live_mask[2];
  __shared__ float run_m[H];
  __shared__ float run_l[H];
  __shared__ float alpha_sh[H];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t total_toks = num_seqs * block_size;
  if (tok >= total_toks) return;
  const int32_t seq = tok / block_size;
  const int32_t q_off = tok - seq * block_size;
  const int32_t slot = __ldg(state_slots + seq);
  const int32_t anchor_pos = __ldg(anchor_positions + seq);
  const int32_t q_pos = anchor_pos + q_off;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const half* qt = q_fp16 + static_cast<size_t>(tok) * H * D;
  for (int i = tid; i < H * (D / 8); i += NT) {
    const int h = i / (D / 8);
    const int c = (i % (D / 8)) * 8;
    *reinterpret_cast<uint4*>(qs + h * QLD + c) =
        __ldg(reinterpret_cast<const uint4*>(qt + h * D + c));
  }
  if (tid < H) {
    run_m[tid] = __ldg(attn_sink_fp32 + tid);
    run_l[tid] = 1.0f;
  }

  float* rid_sh = reinterpret_cast<float*>(ks);
  if (tid < 256) rid_sh[tid] = static_cast<float>(tid >> 4);
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> rid_frag;
  wmma::load_matrix_sync(rid_frag, rid_sh, 16, wmma::mem_row_major);
  int frag_row[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) frag_row[i] = static_cast<int>(rid_frag.x[i]);
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[4];
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) wmma::fill_fragment(oacc[ti], 0.0f);

  const int32_t width = 128 + block_size;
  const int32_t nchunk = (width + KC16 - 1) / KC16;
  const half* slot_ring =
      (slot >= 0) ? (ring_fp16 + static_cast<size_t>(slot) * ring_len * D)
                  : nullptr;
  const half* seq_qkv =
      query_kv_fp16 + static_cast<size_t>(seq) * block_size * D;

  auto plan = [&](int32_t chunk, int buf_slot) {
    const half* src = nullptr;
    if (lane < KC16 && slot >= 0) {
      const int32_t key = chunk * KC16 + lane;
      if (key < 128) {
        const int32_t at = anchor_pos - 128 + key;
        if (at >= 0) {
          src = slot_ring + static_cast<size_t>(at % ring_len) * D;
        }
      } else if (key < width) {
        src = seq_qkv + static_cast<size_t>(key - 128) * D;
      }
    }
    if (lane < KC16) srcs[buf_slot][lane] = src;
    const unsigned m = __ballot_sync(0xFFFFFFFFu, src != nullptr);
    if (lane == 0) live_mask[buf_slot] = m;
  };
  uint4 v[PER];
  auto fetch = [&](int buf_slot) {
    const unsigned lm = live_mask[buf_slot];
#pragma unroll
    for (int u = 0; u < PER; ++u) {
      const int i = tid + u * NT;
      const int j = i / (D / 8);
      const int c = (i % (D / 8)) * 8;
      v[u] = ((lm >> j) & 1u)
                 ? __ldg(reinterpret_cast<const uint4*>(srcs[buf_slot][j] + c))
                 : make_uint4(0, 0, 0, 0);
    }
  };

  if (warp == 0) plan(0, 0);
  __syncthreads();
  fetch(0);

  for (int32_t chunk = 0; chunk < nchunk; ++chunk) {
    const int buf_slot = chunk & 1;
    const unsigned lm = live_mask[buf_slot];
#pragma unroll
    for (int u = 0; u < PER; ++u) {
      const int i = tid + u * NT;
      const int j = i / (D / 8);
      const int c = (i % (D / 8)) * 8;
      *reinterpret_cast<uint4*>(ks + j * KLD + c) = v[u];
    }
    if (warp == 0 && chunk + 1 < nchunk) plan(chunk + 1, buf_slot ^ 1);
    __syncthreads();
    if (chunk + 1 < nchunk) fetch(buf_slot ^ 1);
    if (lm != 0u) {
      {
        const int part = warp;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int d = part * 64; d < (part + 1) * 64; d += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
          wmma::load_matrix_sync(a, qs + d, QLD);
          wmma::load_matrix_sync(b, ks + d, KLD);
          wmma::mma_sync(acc, a, b, acc);
        }
        wmma::store_matrix_sync(sc + part * H * SLD16, acc, SLD16,
                                wmma::mem_row_major);
      }
      __syncthreads();
      for (int h = warp; h < H; h += TKW) {
        const bool live = (lane < KC16) && ((lm >> lane) & 1u);
        const int o = h * SLD16 + lane;
        float raw = 0.0f;
        if (lane < KC16) {
#pragma unroll
          for (int p = 0; p < 8; ++p) raw += sc[p * H * SLD16 + o];
        }
        const float sv = live ? (raw * softmax_scale) : -INFINITY;
        float m = sv;
#pragma unroll
        for (int x = 8; x > 0; x >>= 1) {
          m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, x));
        }
        const float m_old = run_m[h];
        const float m_new = fmaxf(m_old, m);
        const float e = live ? __expf(sv - m_new) : 0.0f;
        float l = e;
#pragma unroll
        for (int x = 8; x > 0; x >>= 1) {
          l += __shfl_xor_sync(0xFFFFFFFFu, l, x);
        }
        if (lane < KC16) ps[h * PLD16 + lane] = __float2half(e);
        if (lane == 0) {
          const float a = __expf(m_old - m_new);
          alpha_sh[h] = a;
          run_l[h] = run_l[h] * a + l;
          run_m[h] = m_new;
        }
      }
      __syncthreads();
      float al[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) al[i] = alpha_sh[frag_row[i]];
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0;
      wmma::load_matrix_sync(pa0, ps, PLD16);
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        const int tile = warp + ti * TKW;
#pragma unroll
        for (int i = 0; i < 8; ++i) oacc[ti].x[i] *= al[i];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b0;
        wmma::load_matrix_sync(b0, ks + tile * 16, KLD);
        wmma::mma_sync(oacc[ti], pa0, b0, oacc[ti]);
      }
    }
    __syncthreads();
  }

  float invl[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) invl[i] = 1.0f / run_l[frag_row[i]];
  float* stg = reinterpret_cast<float*>(dsm) + warp * 256;
  const size_t n_draft_toks = static_cast<size_t>(num_seqs) * block_size;
  half* o_g0 = out_fp16 + static_cast<size_t>(tok) * 8 * D;
  half* o_g1 = out_fp16 + (n_draft_toks + tok) * 8 * D;
  int32_t rp = q_pos;
  if (rp < 0) rp = 0;
  if (rp >= max_position) rp = max_position - 1;
  const float* cs_row = cos_sin_cache + static_cast<int64_t>(rp) * 64;
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    const int tile = warp + ti * TKW;
#pragma unroll
    for (int i = 0; i < 8; ++i) oacc[ti].x[i] *= invl[i];
    wmma::store_matrix_sync(stg, oacc[ti], 16, wmma::mem_row_major);
    __syncwarp();
    const bool rot_tile = (tile >= 28);
    const int pair_base = (tile - 28) * 8;
    for (int i = lane; i < 128; i += 32) {
      const int r = i >> 3;
      const int p_off = i & 7;
      const int c2 = p_off * 2;
      float v0 = stg[r * 16 + c2];
      float v1 = stg[r * 16 + c2 + 1];
      if (rot_tile) {
        const float a = __half2float(__float2half_rn(v0));
        const float b = __half2float(__float2half_rn(v1));
        const int pair = pair_base + p_off;
        const float cv = __ldg(cs_row + pair);
        const float sv = -__ldg(cs_row + 32 + pair);
        v0 = a * cv - b * sv;
        v1 = a * sv + b * cv;
      }
      half* dst_row = (r < 8 ? o_g0 : o_g1) + (r & 7) * D;
      *reinterpret_cast<half2*>(dst_row + tile * 16 + c2) =
          __floats2half2_rn(v0, v1);
    }
    __syncwarp();
  }
}

// DSpark5 Markov Transition Step Local TP-Shard Argmax (Pass 1: block reduce).
// Loads markov_head_bf16[v, 256] ONCE per B_MAX sequences (2x HBM reduction at
// B=2, up to 4x at B>=3), software-pipelining row r+1 behind row r's FMAs &
// warp reductions, with bank-free stride-9 s_emb layout.
template <int B_MAX>
__global__ __launch_bounds__(256, (B_MAX <= 2) ? 4 : 2) void
v41_markov_step_block_argmax_kernel(
    const __half* __restrict__ base_logits_fp16,
    const __half* __restrict__ markov_embed_fp16,
    const uint16_t* __restrict__ markov_head_bf16,
    const int32_t* __restrict__ prev_tokens, float* __restrict__ block_vals,
    int32_t* __restrict__ block_ids, int32_t num_seqs, int32_t block_size,
    int32_t step, int32_t local_vocab, int32_t full_vocab,
    int32_t vocab_start) {
  // Stride-9 per 8-float lane group (32 * 9 = 288 floats) eliminates 8-way
  // SMEM bank conflicts on lane * 9 + j reads since gcd(9, 32) == 1.
  __shared__ float s_emb[B_MAX][32 * 9];
  __shared__ float s_wval[B_MAX][8];
  __shared__ int32_t s_wid[B_MAX][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int emb_store_idx = tid + (tid >> 3);  // (tid >> 3) * 9 + (tid & 7)
  const int64_t seq_logit_stride =
      static_cast<int64_t>(block_size) * local_vocab;
  const int32_t v_base = static_cast<int32_t>(blockIdx.x) * 32 + warp * 4;
  const int32_t rows = max(0, min(4, local_vocab - v_base));
  const uint4* w_ptr =
      reinterpret_cast<const uint4*>(
          markov_head_bf16 + static_cast<int64_t>(v_base) * 256) +
      lane;
  const int emb_base = lane * 9;

  const int32_t seq_stride = static_cast<int32_t>(gridDim.y) * B_MAX;
  for (int32_t seq_base = static_cast<int32_t>(blockIdx.y) * B_MAX;
       seq_base < num_seqs; seq_base += seq_stride) {
    const int32_t b_cnt = min(B_MAX, num_seqs - seq_base);

#pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
      if (b < b_cnt) {
        int32_t prev = __ldg(prev_tokens + (seq_base + b));
        if (prev < 0 || prev >= full_vocab) prev = 0;
        s_emb[b][emb_store_idx] = __half2float(
            __ldg(markov_embed_fp16 + static_cast<int64_t>(prev) * 256 + tid));
      }
    }
    __syncthreads();

    const __half* logit_base =
        base_logits_fp16 +
        static_cast<int64_t>(seq_base * block_size + step) * local_vocab;

    float best_v[B_MAX];
    int32_t best_id[B_MAX];
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
      best_v[b] = -INFINITY;
      best_id[b] = INT_MAX;
    }

    uint4 wraw = make_uint4(0u, 0u, 0u, 0u);
    if (rows > 0) {
      wraw = __ldg(w_ptr);
    }
    for (int r = 0; r < rows; ++r) {
      uint4 wnext = make_uint4(0u, 0u, 0u, 0u);
      if (r + 1 < rows) {
        wnext = __ldg(w_ptr + (r + 1) * 32);
      }
      // 32 lanes x 8 elems = 256 dims (uint4 = 8 x uint16 BF16), unpacked once.
      const float w0 = __uint_as_float((wraw.x & 0xFFFFu) << 16);
      const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
      const float w2 = __uint_as_float((wraw.y & 0xFFFFu) << 16);
      const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);
      const float w4 = __uint_as_float((wraw.z & 0xFFFFu) << 16);
      const float w5 = __uint_as_float(wraw.z & 0xFFFF0000u);
      const float w6 = __uint_as_float((wraw.w & 0xFFFFu) << 16);
      const float w7 = __uint_as_float(wraw.w & 0xFFFF0000u);
      const int32_t v = v_base + r;
      const int32_t gid = vocab_start + v;

#pragma unroll
      for (int b = 0; b < B_MAX; ++b) {
        if (b < b_cnt) {
          float dot = 0.0f;
          dot = fmaf(w0, s_emb[b][emb_base + 0], dot);
          dot = fmaf(w1, s_emb[b][emb_base + 1], dot);
          dot = fmaf(w2, s_emb[b][emb_base + 2], dot);
          dot = fmaf(w3, s_emb[b][emb_base + 3], dot);
          dot = fmaf(w4, s_emb[b][emb_base + 4], dot);
          dot = fmaf(w5, s_emb[b][emb_base + 5], dot);
          dot = fmaf(w6, s_emb[b][emb_base + 6], dot);
          dot = fmaf(w7, s_emb[b][emb_base + 7], dot);
          const float tot = warp_reduce_sum(dot);
          if (lane == 0) {
            const float score =
                __half2float(__ldg(
                    logit_base + static_cast<int64_t>(b) * seq_logit_stride +
                    v)) +
                tot;
            if (score > best_v[b] || (score == best_v[b] && gid < best_id[b])) {
              best_v[b] = score;
              best_id[b] = gid;
            }
          }
        }
      }
      wraw = wnext;
    }

    if (lane == 0) {
#pragma unroll
      for (int b = 0; b < B_MAX; ++b) {
        if (b < b_cnt) {
          s_wval[b][warp] = best_v[b];
          s_wid[b][warp] = best_id[b];
        }
      }
    }
    __syncthreads();
    if (tid < b_cnt) {
      const int b = tid;
      float mv = -INFINITY;
      int32_t mid = INT_MAX;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (s_wval[b][w] > mv || (s_wval[b][w] == mv && s_wid[b][w] < mid)) {
          mv = s_wval[b][w];
          mid = s_wid[b][w];
        }
      }
      const int64_t out_idx =
          static_cast<int64_t>(seq_base + b) * gridDim.x + blockIdx.x;
      block_vals[out_idx] = mv;
      block_ids[out_idx] = mid;
    }
    __syncthreads();
  }
}

// Pass 2: reduce block maxima into packed float[num_seqs * 2] = (val, id_bits).
__global__ __launch_bounds__(256) void v41_markov_step_reduce_local_kernel(
    const float* __restrict__ block_vals, const int32_t* __restrict__ block_ids,
    float* __restrict__ out_pair_fp32, int32_t num_seqs, int32_t num_blocks) {
  __shared__ float s_v[8];
  __shared__ int32_t s_id[8];

  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* bv = block_vals + static_cast<int64_t>(seq) * num_blocks;
  const int32_t* bi = block_ids + static_cast<int64_t>(seq) * num_blocks;
  float best_v = -INFINITY;
  int32_t best_id = INT_MAX;
  for (int32_t i = tid; i < num_blocks; i += 256) {
    const float v = __ldg(bv + i);
    const int32_t id = __ldg(bi + i);
    if (v > best_v || (v == best_v && id < best_id)) {
      best_v = v;
      best_id = id;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
    if (ov > best_v || (ov == best_v && oid < best_id)) {
      best_v = ov;
      best_id = oid;
    }
  }
  if (lane == 0) {
    s_v[warp] = best_v;
    s_id[warp] = best_id;
  }
  __syncthreads();
  if (tid == 0) {
    float mv = -INFINITY;
    int32_t mid = 0;
    for (int w = 0; w < 8; ++w) {
      if (s_v[w] > mv || (s_v[w] == mv && s_id[w] < mid)) {
        mv = s_v[w];
        mid = s_id[w];
      }
    }
    out_pair_fp32[seq * 2 + 0] = mv;
    out_pair_fp32[seq * 2 + 1] =
        __uint_as_float(static_cast<uint32_t>(mid));
  }
}

// Pass 3 (after TP AllGather of [tp_size, num_seqs, 2] pairs): pick global
// argmax per seq -> write prev_tokens[seq] & draft_out[seq * block_size + step].
__global__ __launch_bounds__(64) void v41_markov_pick_global_argmax_kernel(
    const float* __restrict__ gathered_pairs, int32_t* __restrict__ prev_tokens,
    int32_t* __restrict__ draft_out, int32_t num_seqs, int32_t tp_size,
    int32_t block_size, int32_t step) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                      static_cast<int32_t>(threadIdx.x);
  if (seq >= num_seqs) return;
  float best_v = -INFINITY;
  int32_t best_id = 0;
  for (int32_t r = 0; r < tp_size; ++r) {
    const int64_t idx = (static_cast<int64_t>(r) * num_seqs + seq) * 2;
    const float v = gathered_pairs[idx + 0];
    const int32_t id = static_cast<int32_t>(__float_as_uint(gathered_pairs[idx + 1]));
    if (v > best_v || (v == best_v && id < best_id)) {
      best_v = v;
      best_id = id;
    }
  }
  prev_tokens[seq] = best_id;
  draft_out[static_cast<int64_t>(seq) * block_size + step] = best_id;
}

// Speculative Rollback: save 6-token verify (kv_fp32, score_fp32) into history.
__global__ __launch_bounds__(256, 4) void v41_c2_save_verify_fp32_kernel(
    const float* __restrict__ kv_fp32, const float* __restrict__ score_fp32,
    float* __restrict__ hist_fp32, int32_t num_tokens) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;
  const int32_t d4 = tid;  // 256 * 4 = 1024 floats (512 kv + 512 score)
  float* dst = hist_fp32 + static_cast<int64_t>(tok) * 1024;
  if (d4 < 128) {
    reinterpret_cast<float4*>(dst)[d4] = __ldg(
        reinterpret_cast<const float4*>(kv_fp32 +
                                        static_cast<int64_t>(tok) * 512) +
        d4);
  } else {
    reinterpret_cast<float4*>(dst + 512)[d4 - 128] = __ldg(
        reinterpret_cast<const float4*>(score_fp32 +
                                        static_cast<int64_t>(tok) * 512) +
        (d4 - 128));
  }
}

// Speculative Rollback: restore exact accepted partial_state_fp32[slot] from
// hist_fp32[seq * verify_k + accept_idx[seq]].
__global__ __launch_bounds__(256, 4) void v41_c2_commit_accept_fp32_kernel(
    const float* __restrict__ hist_fp32,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ accept_idx,
    float* __restrict__ partial_state_fp32, int32_t num_seqs,
    int32_t verify_k) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int32_t slot = __ldg(state_slots + seq);
  const int32_t acc = __ldg(accept_idx + seq);
  if (slot < 0 || acc < 0 || acc >= verify_k) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float4 v = __ldg(
      reinterpret_cast<const float4*>(
          hist_fp32 + static_cast<int64_t>(seq * verify_k + acc) * 1024) +
      tid);
  reinterpret_cast<float4*>(partial_state_fp32 +
                            static_cast<int64_t>(slot) * 1024)[tid] = v;
}

// Speculative KV Staging Copy: copies num_pairs physical blocks in FP16 cache.
__global__ __launch_bounds__(256, 4) void v41_kv_block_copy_fp16_kernel(
    __half* __restrict__ cache_fp16, const int32_t* __restrict__ src_blocks,
    const int32_t* __restrict__ dst_blocks, int32_t num_pairs,
    int32_t elems_per_block) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= num_pairs) return;
  const int32_t sb = __ldg(src_blocks + p);
  const int32_t db = __ldg(dst_blocks + p);
  if (sb < 0 || db < 0 || sb == db) return;
  const int32_t n_u4 = elems_per_block >> 3;
  const int32_t i = static_cast<int32_t>(blockIdx.y) * 256 +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= n_u4) return;
  const auto* src = reinterpret_cast<const uint4*>(
      cache_fp16 + static_cast<int64_t>(sb) * elems_per_block);
  auto* dst = reinterpret_cast<uint4*>(
      cache_fp16 + static_cast<int64_t>(db) * elems_per_block);
  dst[i] = __ldg(src + i);
}

// ----------------------------------------------------------------------------
// 6. Engram Native 264B Row Decode & FP32 4-Stream Gate
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 4) void v41_engram_decode_rows_fp16_kernel(
    const uint8_t* __restrict__ raw_rows, __half* __restrict__ out_fp16,
    int32_t num_rows, int32_t row_bias) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (row >= num_rows) {
    return;
  }
  const uint8_t* src = raw_rows + static_cast<int64_t>(row) * 264;
  const uint32_t code = static_cast<uint32_t>(__ldg(src + lane));
  const int32_t exp_u =
      static_cast<int32_t>(__ldg(src + 256 + (lane >> 5))) + row_bias;
  const uint32_t sign = (code & 0x80u) << 24;
  const uint32_t mag = code & 0x7Fu;
  const float val =
      (mag >= 8u)
          ? __uint_as_float(((mag + (120u << 3)) << 20) | sign)
          : ((sign != 0u ? -1.0f : 1.0f) * static_cast<float>(mag) *
             (1.0f / 512.0f));
  const float scale =
      __uint_as_float(static_cast<uint32_t>(exp_u) << 23);
  out_fp16[static_cast<int64_t>(row) * 256 + lane] =
      __float2half_rn(val * scale);
}

__global__ __launch_bounds__(256, 4) void v41_engram_gate_fp32_kernel(
    float* __restrict__ hidden_inout_fp32,
    const __half* __restrict__ gathered_kv_fp16,
    const float* __restrict__ q_weight_fp32,
    const float* __restrict__ k_weight_fp32, int32_t num_tokens,
    int32_t hidden_size, int32_t tp_size, int32_t local_cols, float eps) {
  __shared__ float s_dot[8];
  __shared__ float s_hh[8];
  __shared__ float s_kk[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t stream_s = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || stream_s >= 4) {
    return;
  }

  float* h_row =
      hidden_inout_fp32 + (static_cast<int64_t>(tok) * 4 + stream_s) * hidden_size;
  const float* qw = q_weight_fp32 + static_cast<int64_t>(stream_s) * hidden_size;
  const float* kw = k_weight_fp32 + static_cast<int64_t>(stream_s) * hidden_size;
  const int32_t k_col_base = stream_s * hidden_size;
  const int32_t v_col_base = 4 * hidden_size;

  float dot = 0.0f;
  float hh = 0.0f;
  float kk = 0.0f;
  for (int32_t d = tid; d < hidden_size; d += 256) {
    const float h = h_row[d];
    const int32_t gcol = k_col_base + d;
    const int32_t r_idx = (tp_size > 1) ? (gcol / local_cols) : 0;
    const int32_t c_off = (tp_size > 1) ? (gcol - r_idx * local_cols) : gcol;
    const float key = __half2float(__ldg(
        gathered_kv_fp16 +
        (static_cast<int64_t>(r_idx) * num_tokens + tok) * local_cols + c_off));
    const float w = __ldg(qw + d) * __ldg(kw + d);
    dot = fmaf(h * w, key, dot);
    hh = fmaf(h, h, hh);
    kk = fmaf(key, key, kk);
  }

  const float tot_dot = v41_block_reduce_sum<8>(dot, s_dot);
  const float tot_hh = v41_block_reduce_sum<8>(hh, s_hh);
  const float tot_kk = v41_block_reduce_sum<8>(kk, s_kk);

  const float inv_h = 1.0f / static_cast<float>(hidden_size);
  const float rstd =
      rsqrtf(tot_hh * inv_h + eps) * rsqrtf(tot_kk * inv_h + eps);
  const float scaled = (tot_dot * rstd) * rsqrtf(static_cast<float>(hidden_size));
  const float root = sqrtf(fmaxf(fabsf(scaled), 1e-6f));
  const float signed_root = copysignf(root, scaled);
  const float gate = v41_sigmoid_f32(signed_root);

  for (int32_t d = tid; d < hidden_size; d += 256) {
    const int32_t gcol = v_col_base + d;
    const int32_t r_idx = (tp_size > 1) ? (gcol / local_cols) : 0;
    const int32_t c_off = (tp_size > 1) ? (gcol - r_idx * local_cols) : gcol;
    const float val = __half2float(__ldg(
        gathered_kv_fp16 +
        (static_cast<int64_t>(r_idx) * num_tokens + tok) * local_cols + c_off));
    h_row[d] = fmaf(gate, val, h_row[d]);
  }
}

// ----------------------------------------------------------------------------
// 7. Utility Kernels (Strided Slice Copy, FP32+FP16 Add, PP4 Pack/Unpack)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 4) void v41_slice_copy_fp16_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst, int32_t num_rows,
    int32_t copy_cols, int32_t src_stride, int32_t src_col_off,
    int32_t dst_stride, int32_t dst_col_off) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 +
                      static_cast<int32_t>(threadIdx.x);
  const bool vec8 = ((copy_cols | src_stride | src_col_off | dst_stride |
                      dst_col_off) &
                     7) == 0;
  if (vec8) {
    const int32_t n8 = copy_cols >> 3;
    if (idx >= n8) return;
    for (int32_t row = static_cast<int32_t>(blockIdx.y); row < num_rows;
         row += static_cast<int32_t>(gridDim.y)) {
      const auto* sp = reinterpret_cast<const uint4*>(
          src + static_cast<int64_t>(row) * src_stride + src_col_off);
      auto* dp = reinterpret_cast<uint4*>(
          dst + static_cast<int64_t>(row) * dst_stride + dst_col_off);
      dp[idx] = __ldg(sp + idx);
    }
    return;
  }
  if (idx >= copy_cols) {
    return;
  }
  for (int32_t row = static_cast<int32_t>(blockIdx.y); row < num_rows;
       row += static_cast<int32_t>(gridDim.y)) {
    dst[static_cast<int64_t>(row) * dst_stride + dst_col_off + idx] =
        __ldg(src + static_cast<int64_t>(row) * src_stride + src_col_off + idx);
  }
}

// Fast 1-launch 128-bit vectorized concat: [T, half_cols] + [T, half_cols] -> [T, 2*half_cols]
__global__ __launch_bounds__(256, 4) void v41_concat2_fp16_kernel(
    const __half* __restrict__ src0, const __half* __restrict__ src1,
    __half* __restrict__ dst, int32_t num_rows, int32_t half_cols) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t h8 = half_cols >> 3;
  if (idx >= h8 * 2) return;
  const bool right = (idx >= h8);
  const int32_t c8 = right ? (idx - h8) : idx;
  for (int32_t row = static_cast<int32_t>(blockIdx.y); row < num_rows;
       row += static_cast<int32_t>(gridDim.y)) {
    const auto* sp = reinterpret_cast<const uint4*>(
        (right ? src1 : src0) + static_cast<int64_t>(row) * half_cols);
    auto* dp = reinterpret_cast<uint4*>(
        dst + static_cast<int64_t>(row) * (half_cols * 2));
    dp[idx] = __ldg(sp + c8);
  }
}

__global__ __launch_bounds__(256, 4) void v41_add_fp32_fp16_kernel(
    const float* __restrict__ a_fp32, const __half* __restrict__ b_fp16,
    float* __restrict__ out_fp32, int64_t numel) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
  if (idx < numel) {
    out_fp32[idx] = __ldg(a_fp32 + idx) + __half2float(__ldg(b_fp16 + idx));
  }
}

}  // namespace

// ============================================================================
// DeepSeek-V4.1 DSpark5, Engram & Utility C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_tensor_concat2_fp16(const void* src0, const void* src1,
                                        void* dst, int32_t num_rows,
                                        int32_t half_cols,
                                        OnecatStream stream) {
  if (num_rows <= 0 || half_cols <= 0) return ONECAT_OK;
  if (!src0 || !src1 || !dst || (half_cols & 7) != 0) {
    onecat::detail::set_last_error("onecat_tensor_concat2_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tensor_concat2_fp16");
  }
  const int32_t total_vec8 = (half_cols >> 3) * 2;
  const dim3 grid(static_cast<unsigned>((total_vec8 + 255) / 256),
                  static_cast<unsigned>(std::min<int32_t>(num_rows, 65535)));
  v41_concat2_fp16_kernel<<<grid, 256, 0,
                            onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(src0), static_cast<const __half*>(src1),
      static_cast<__half*>(dst), num_rows, half_cols);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_tensor_concat2_fp16");
}

OnecatStatus onecat_tensor_aux_capture_fp16(const float* hidden_fp32,
                                            const int32_t* src_tok_indices,
                                            void* out_aux_fp16, int32_t count,
                                            int32_t slot_idx,
                                            int32_t hidden_size,
                                            OnecatStream stream) {
  if (count <= 0) return ONECAT_OK;
  if (!hidden_fp32 || !out_aux_fp16 || slot_idx < 0 || slot_idx > 2 ||
      hidden_size <= 0 || (hidden_size & 3) != 0) {
    onecat::detail::set_last_error(
        "onecat_tensor_aux_capture_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tensor_aux_capture_fp16");
  }
  const int32_t h4 = hidden_size >> 2;
  const dim3 grid(static_cast<unsigned int>(count),
                  static_cast<unsigned int>((h4 + 255) / 256));
  v41_aux_capture_fp16_kernel<<<grid, 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      hidden_fp32, src_tok_indices, static_cast<__half*>(out_aux_fp16), count,
      slot_idx, hidden_size);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_tensor_aux_capture_fp16");
}

OnecatStatus onecat_spec_ctx_prep_ring_fp16(const OnecatSpecDraftPrepDesc* desc,
                                            OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_ctx_prep_ring_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t head_dim = (desc->head_dim > 0) ? desc->head_dim : 512;
  if (desc->count <= 0) return ONECAT_OK;
  if (!desc->kv_raw_fp16 || !desc->kv_norm_w_fp16 || !desc->cos_sin_cache ||
      !desc->state_slots || !desc->positions || !desc->out_kv_fp16 ||
      desc->ring_len <= 0 || desc->max_position <= 0 || head_dim <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_ctx_prep_ring_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_ctx_prep_ring_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (head_dim != 512) {
    const size_t smem = static_cast<size_t>(head_dim) * sizeof(float);
    onecat::mla_detail::spec_ctx_prep_ring_generic_kernel<<<
        static_cast<unsigned int>(desc->count), 128, smem, cu_stream>>>(
        static_cast<const __half*>(desc->kv_raw_fp16),
        static_cast<const __half*>(desc->kv_norm_w_fp16), desc->cos_sin_cache,
        desc->state_slots, desc->positions,
        static_cast<__half*>(desc->out_kv_fp16), desc->count, head_dim,
        desc->ring_len, desc->max_position, desc->norm_eps);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_spec_ctx_prep_ring_fp16(generic)");
  }
  v41_dspark_ctx_prep_ring_kernel<<<static_cast<unsigned int>(desc->count), 128,
                                    0, cu_stream>>>(
      static_cast<const __half*>(desc->kv_raw_fp16),
      static_cast<const __half*>(desc->kv_norm_w_fp16), desc->cos_sin_cache,
      desc->state_slots, desc->positions,
      static_cast<__half*>(desc->out_kv_fp16), desc->count, desc->ring_len,
      desc->max_position, desc->norm_eps);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_ctx_prep_ring_fp16");
}

OnecatStatus onecat_spec_draft_prep_fp16(const OnecatSpecDraftPrepDesc* desc,
                                         OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_draft_prep_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t head_dim = (desc->head_dim > 0) ? desc->head_dim : 512;
  if (desc->count <= 0) return ONECAT_OK;
  if (!desc->q_inout || !desc->kv_raw_fp16 || !desc->kv_norm_w_fp16 ||
      !desc->out_kv_fp16 || !desc->cos_sin_cache || !desc->positions ||
      desc->num_q_heads <= 0 || desc->max_position <= 0 || head_dim <= 0) {
    onecat::detail::set_last_error("onecat_spec_draft_prep_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_draft_prep_fp16");
  }
  const int32_t q_y = (desc->num_q_heads + 3) / 4;
  const dim3 grid(static_cast<unsigned int>(desc->count),
                  static_cast<unsigned int>(1 + q_y));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (head_dim != 512) {
    const size_t smem = static_cast<size_t>(head_dim) * sizeof(float);
    onecat::mla_detail::spec_draft_prep_generic_kernel<<<grid, 128, smem,
                                                         cu_stream>>>(
        static_cast<__half*>(desc->q_inout),
        static_cast<const __half*>(desc->kv_raw_fp16),
        static_cast<const __half*>(desc->kv_norm_w_fp16),
        static_cast<__half*>(desc->out_kv_fp16), desc->cos_sin_cache,
        desc->positions, desc->count, desc->num_q_heads, head_dim,
        desc->max_position, desc->norm_eps);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_spec_draft_prep_fp16(generic)");
  }
  v41_dspark_draft_prep_kernel<<<grid, 128, 0, cu_stream>>>(
      static_cast<__half*>(desc->q_inout),
      static_cast<const __half*>(desc->kv_raw_fp16),
      static_cast<const __half*>(desc->kv_norm_w_fp16),
      static_cast<__half*>(desc->out_kv_fp16), desc->cos_sin_cache,
      desc->positions, desc->count, desc->num_q_heads, desc->max_position,
      desc->norm_eps);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_draft_prep_fp16");
}

OnecatStatus onecat_spec_draft_attn_invrope_fp16(
    OnecatSession sess, const OnecatSpecDraftAttnDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_draft_attn_invrope_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_q_heads = (desc->num_q_heads > 0) ? desc->num_q_heads : 16;
  const int32_t head_dim = (desc->head_dim > 0) ? desc->head_dim : 512;
  if (desc->num_seqs <= 0 || desc->block_size <= 0) return ONECAT_OK;
  if (!desc->q_fp16 || !desc->ring_fp16 || !desc->query_kv_fp16 ||
      !desc->state_slots || !desc->anchor_positions || !desc->attn_sink_fp32 ||
      !desc->cos_sin_cache || !desc->out_fp16 || desc->ring_len <= 0 ||
      desc->max_position <= 0 || num_q_heads <= 0 || head_dim <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_draft_attn_invrope_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_draft_attn_invrope_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total_toks = desc->num_seqs * desc->block_size;
  if (num_q_heads != 16 || head_dim != 512) {
    const dim3 ggrid(static_cast<unsigned int>(total_toks),
                     static_cast<unsigned int>(num_q_heads));
    const size_t smem = static_cast<size_t>(head_dim) * 2u * sizeof(float);
    onecat::mla_detail::spec_draft_attn_invrope_generic_kernel<<<
        ggrid, 128, smem, cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16),
        static_cast<const __half*>(desc->ring_fp16),
        static_cast<const __half*>(desc->query_kv_fp16), desc->state_slots,
        desc->anchor_positions, desc->attn_sink_fp32, desc->cos_sin_cache,
        static_cast<__half*>(desc->out_fp16), desc->num_seqs, desc->block_size,
        desc->ring_len, num_q_heads, head_dim, desc->max_position,
        desc->softmax_scale);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_spec_draft_attn_invrope_fp16(generic)");
  }
  constexpr int kDraftSmem =
      static_cast<int>(sizeof(half) * (16 * 520 + 16 * 520) +
                       sizeof(float) * (8 * 16 * 24) +
                       sizeof(half) * (16 * 24) + 256);
  static std::atomic<uint32_t> draft_smem_mask{0u};
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  if (dev_bit == 0u ||
      (draft_smem_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
    cudaFuncSetAttribute(v41_dspark_draft_attn_hmma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         kDraftSmem);
    if (dev_bit != 0u) {
      draft_smem_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
  }
  v41_dspark_draft_attn_hmma_kernel<<<static_cast<unsigned int>(total_toks),
                                      256, kDraftSmem, cu_stream>>>(
      static_cast<const __half*>(desc->q_fp16),
      static_cast<const __half*>(desc->ring_fp16),
      static_cast<const __half*>(desc->query_kv_fp16), desc->state_slots,
      desc->anchor_positions, desc->attn_sink_fp32, desc->cos_sin_cache,
      static_cast<__half*>(desc->out_fp16), desc->num_seqs, desc->block_size,
      desc->ring_len, desc->max_position, desc->softmax_scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_draft_attn_invrope_fp16");
}

OnecatStatus onecat_spec_markov_step_local_argmax_bf16(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_step_local_argmax_bf16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t block_size = desc->block_size;
  const int32_t step = desc->step;
  const int32_t local_vocab = desc->local_vocab;
  const int32_t full_vocab = desc->full_vocab;
  const int32_t vocab_start = desc->vocab_start;
  const int32_t rank_dim = (desc->rank_dim > 0) ? desc->rank_dim : 256;
  if (num_seqs <= 0) return ONECAT_OK;
  if (!desc->base_logits_fp16 || !desc->markov_embed_fp16 ||
      !desc->markov_head_bf16 || !desc->prev_or_anchor_tokens ||
      !desc->out_pair_fp32 || !desc->workspace || local_vocab <= 0 ||
      full_vocab <= 0 || block_size <= 0 || step < 0 || step >= block_size ||
      rank_dim <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_step_local_argmax_bf16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_blocks = (local_vocab + 31) / 32;
  const size_t bv_bytes =
      ((static_cast<size_t>(num_seqs) * num_blocks * sizeof(float) + 255u) &
       ~size_t(255u));
  const size_t bi_bytes =
      ((static_cast<size_t>(num_seqs) * num_blocks * sizeof(int32_t) + 255u) &
       ~size_t(255u));
  if (desc->workspace_bytes < bv_bytes + bi_bytes) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_step_local_argmax_bf16: workspace too small");
    return ONECAT_ERR_OOM;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_spec_markov_step_local_argmax_bf16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* ws = static_cast<uint8_t*>(desc->workspace);
  auto* block_vals = reinterpret_cast<float*>(ws);
  auto* block_ids = reinterpret_cast<int32_t*>(ws + bv_bytes);
  const auto* base_h = static_cast<const __half*>(desc->base_logits_fp16);
  const auto* emb_h = static_cast<const __half*>(desc->markov_embed_fp16);
  const auto* head_bf16 = static_cast<const uint16_t*>(desc->markov_head_bf16);
  if (rank_dim != 256) {
    const dim3 ggrid(static_cast<unsigned int>(num_blocks),
                     static_cast<unsigned int>(std::min<int32_t>(num_seqs, 65535)));
    onecat::mla_detail::spec_markov_step_block_argmax_generic_kernel<<<
        ggrid, 256, 0, cu_stream>>>(
        base_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, block_vals,
        block_ids, num_seqs, block_size, step, local_vocab, full_vocab,
        vocab_start, rank_dim);
  } else if (num_seqs == 1) {
    const dim3 grid(static_cast<unsigned int>(num_blocks), 1u);
    v41_markov_step_block_argmax_kernel<1><<<grid, 256, 0, cu_stream>>>(
        base_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, block_vals,
        block_ids, num_seqs, block_size, step, local_vocab, full_vocab,
        vocab_start);
  } else if (num_seqs == 2) {
    const dim3 grid(static_cast<unsigned int>(num_blocks), 1u);
    v41_markov_step_block_argmax_kernel<2><<<grid, 256, 0, cu_stream>>>(
        base_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, block_vals,
        block_ids, num_seqs, block_size, step, local_vocab, full_vocab,
        vocab_start);
  } else {
    const dim3 grid(
        static_cast<unsigned int>(num_blocks),
        static_cast<unsigned int>(std::min<int32_t>((num_seqs + 3) / 4, 65535)));
    v41_markov_step_block_argmax_kernel<4><<<grid, 256, 0, cu_stream>>>(
        base_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, block_vals,
        block_ids, num_seqs, block_size, step, local_vocab, full_vocab,
        vocab_start);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "v41_markov_step_block_argmax_kernel");
  if (st != ONECAT_OK) return st;

  v41_markov_step_reduce_local_kernel<<<static_cast<unsigned int>(num_seqs),
                                        256, 0, cu_stream>>>(
      block_vals, block_ids, desc->out_pair_fp32, num_seqs, num_blocks);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "v41_markov_step_reduce_local_kernel");
}

OnecatStatus onecat_spec_markov_pick_global_argmax(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_pick_global_argmax: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs <= 0) return ONECAT_OK;
  if (!desc->gathered_pairs_fp32 || !desc->prev_tokens_inout ||
      !desc->draft_out || desc->tp_size <= 0 || desc->block_size <= 0 ||
      desc->step < 0 || desc->step >= desc->block_size) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_pick_global_argmax: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_markov_pick_global_argmax");
  }
  const int32_t blocks = (desc->num_seqs + 63) / 64;
  v41_markov_pick_global_argmax_kernel<<<
      static_cast<unsigned int>(blocks), 64, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      desc->gathered_pairs_fp32, desc->prev_tokens_inout, desc->draft_out,
      desc->num_seqs, desc->tp_size, desc->block_size, desc->step);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_markov_pick_global_argmax");
}

OnecatStatus onecat_attn_c2_save_verify_fp32(const float* kv_fp32,
                                             const float* score_fp32,
                                             float* hist_fp32,
                                             int32_t num_tokens,
                                             OnecatStream stream) {
  if (num_tokens <= 0) return ONECAT_OK;
  if (!kv_fp32 || !score_fp32 || !hist_fp32) {
    onecat::detail::set_last_error(
        "onecat_attn_c2_save_verify_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_c2_save_verify_fp32");
  }
  v41_c2_save_verify_fp32_kernel<<<static_cast<unsigned int>(num_tokens), 256,
                                   0, onecat::detail::unwrap_stream(stream)>>>(
      kv_fp32, score_fp32, hist_fp32, num_tokens);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_c2_save_verify_fp32");
}

OnecatStatus onecat_attn_c2_commit_accept_fp32(
    const float* hist_fp32, const int32_t* state_slots,
    const int32_t* accept_idx, float* partial_state_fp32, int32_t num_seqs,
    int32_t verify_k, OnecatStream stream) {
  if (num_seqs <= 0) return ONECAT_OK;
  if (!hist_fp32 || !state_slots || !accept_idx || !partial_state_fp32 ||
      verify_k <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_c2_commit_accept_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_c2_commit_accept_fp32");
  }
  v41_c2_commit_accept_fp32_kernel<<<static_cast<unsigned int>(num_seqs), 256,
                                     0,
                                     onecat::detail::unwrap_stream(stream)>>>(
      hist_fp32, state_slots, accept_idx, partial_state_fp32, num_seqs,
      verify_k);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_c2_commit_accept_fp32");
}

OnecatStatus onecat_kv_block_copy_fp16(void* cache_fp16,
                                       const int32_t* src_blocks,
                                       const int32_t* dst_blocks,
                                       int32_t num_pairs,
                                       int32_t elems_per_block,
                                       OnecatStream stream) {
  if (num_pairs <= 0 || elems_per_block <= 0) return ONECAT_OK;
  if (!cache_fp16 || !src_blocks || !dst_blocks || (elems_per_block & 7) != 0) {
    onecat::detail::set_last_error("onecat_kv_block_copy_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_kv_block_copy_fp16");
  }
  const int32_t n_u4 = elems_per_block >> 3;
  const dim3 grid(static_cast<unsigned int>(num_pairs),
                  static_cast<unsigned int>((n_u4 + 255) / 256));
  v41_kv_block_copy_fp16_kernel<<<grid, 256, 0,
                                  onecat::detail::unwrap_stream(stream)>>>(
      static_cast<__half*>(cache_fp16), src_blocks, dst_blocks, num_pairs,
      elems_per_block);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_kv_block_copy_fp16");
}

OnecatStatus onecat_ngram_embed_decode_rows_fp16(const uint8_t* raw_rows,
                                                 void* out_fp16,
                                                 int32_t num_rows,
                                                 int32_t row_bias,
                                                 OnecatStream stream) {
  if (num_rows <= 0) {
    return ONECAT_OK;
  }
  if (!raw_rows || !out_fp16) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_decode_rows_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_ngram_embed_decode_rows_fp16");
  }
  v41_engram_decode_rows_fp16_kernel<<<static_cast<unsigned int>(num_rows), 256,
                                       0,
                                       onecat::detail::unwrap_stream(stream)>>>(
      raw_rows, static_cast<__half*>(out_fp16), num_rows, row_bias);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_ngram_embed_decode_rows_fp16");
}

OnecatStatus onecat_ngram_embed_gate_fp32(const OnecatNgramGateDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_ngram_embed_gate_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (!desc->hidden_inout_fp32 || !desc->key || !desc->q_weight_fp32 ||
      !desc->k_weight_fp32 || desc->hidden_size <= 0 || desc->tp_size <= 0 ||
      desc->local_cols <= 0) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_gate_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_ngram_embed_gate_fp32");
  }
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens), 4u);
  v41_engram_gate_fp32_kernel<<<grid, 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      desc->hidden_inout_fp32, static_cast<const __half*>(desc->key),
      desc->q_weight_fp32, desc->k_weight_fp32, desc->num_tokens,
      desc->hidden_size, desc->tp_size, desc->local_cols, desc->eps);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_ngram_embed_gate_fp32");
}

OnecatStatus onecat_tensor_slice_copy_fp16(const OnecatSliceCopyDesc* desc,
                                           OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_tensor_slice_copy_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->copy_cols <= 0) {
    return ONECAT_OK;
  }
  if (!desc->src || !desc->dst) {
    onecat::detail::set_last_error(
        "onecat_tensor_slice_copy_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tensor_slice_copy_fp16");
  }
  const bool vec8 = ((desc->copy_cols | desc->src_stride | desc->src_col_off |
                      desc->dst_stride | desc->dst_col_off) &
                     7) == 0;
  const int32_t work = vec8 ? (desc->copy_cols >> 3) : desc->copy_cols;
  const dim3 grid(
      static_cast<unsigned int>((work + 255) / 256),
      static_cast<unsigned int>(std::min<int32_t>(desc->num_rows, 65535)));
  v41_slice_copy_fp16_kernel<<<grid, 256, 0,
                               onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->src), static_cast<__half*>(desc->dst),
      desc->num_rows, desc->copy_cols, desc->src_stride, desc->src_col_off,
      desc->dst_stride, desc->dst_col_off);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_tensor_slice_copy_fp16");
}

OnecatStatus onecat_tensor_add_fp32_fp16(const float* a_fp32,
                                         const void* b_fp16, float* out_fp32,
                                         int64_t numel, OnecatStream stream) {
  if (numel <= 0) {
    return ONECAT_OK;
  }
  if (!a_fp32 || !b_fp16 || !out_fp32) {
    onecat::detail::set_last_error("onecat_tensor_add_fp32_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tensor_add_fp32_fp16");
  }
  const int64_t blocks = (numel + 255) / 256;
  v41_add_fp32_fp16_kernel<<<static_cast<unsigned int>(blocks), 256, 0,
                             onecat::detail::unwrap_stream(stream)>>>(
      a_fp32, static_cast<const __half*>(b_fp16), out_fp32, numel);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_tensor_add_fp32_fp16");
}

}  // extern "C"
