// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Internal shared helpers & launchers for HyperConnection / PLE / DFlash2 (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#define HC_MMA_8N8K4(C, A0, A1, B0, B1)                             \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

extern "C" OnecatStatus onecat_p2p_ll_get_bufs(void* handle, void* out_bufs);

namespace onecat::sm70::hc_detail {

using onecat::sm70::ceil_div;
using onecat::sm70::fast_sigmoid_f32;
using onecat::sm70::round_f32_to_bf16_rne;
using onecat::sm70::warp_reduce_sum;

static __device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
  return onecat::sm70::block_reduce_sum<8>(val, smem);
}

static __device__ __forceinline__ float silu_f32(float x) {
  return onecat::sm70::fast_silu_f32(x);
}

static __device__ __forceinline__ uint4 pack_f32x8_to_u4(float f0, float f1, float f2,
                                                  float f3, float f4, float f5,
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

static __device__ __forceinline__ void unpack_u4_to_f32x8(const uint4& raw, float& f0,
                                                   float& f1, float& f2,
                                                   float& f3, float& f4,
                                                   float& f5, float& f6,
                                                   float& f7) {
  const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
  const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
  const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
  const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
  f0 = __low2float(h01);
  f1 = __high2float(h01);
  f2 = __low2float(h23);
  f3 = __high2float(h23);
  f4 = __low2float(h45);
  f5 = __high2float(h45);
  f6 = __low2float(h67);
  f7 = __high2float(h67);
}

static __device__ __forceinline__ float clamp_fp16_f32(float x) {
  return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

struct HcxTp4LlBufs {
  int32_t rank;
  int32_t device_id;
  uint4* ar[4];
  uint4* lora[4];
  uint4* hb[4];
  float* sq;
  float* dpart;
  uint32_t* bar;
  uint32_t* seq;
};

struct Hcx1HopArgs {
  const half* p0;
  const half* res;
  const half* inj;
  const half* nw;
  int32_t nw_full;
  float eps;
  const uint4* wd_fp16;  // FP16: [64,8,4,32] u4 (1MiB)
  const half* inj_w;     // FP16: [64,4,32] half (16KiB)
  const uint4* wu_fp16;  // FP16: [64,8,4,32] u4 (1MiB)
  half* res_out;
  half* blk_out;
  half* inj_out;
  float* sq;
  float* dpart;
  uint32_t* bar;
  uint32_t* seq;
  uint4* ar[4];
  uint4* lora[4];
  uint4* hb[4];
  int32_t rank;
  int32_t M;
  // Optional Stage-0 fused K=1024 -> N=2048 K=128 signed-INT8 QPN8 out_proj
  const uint4* oproj_codes;
  const half* oproj_scales;
};

static __device__ __forceinline__ void hcx_int8x8_to_half2x4(uint2 q, half2 out[4]) {
  constexpr uint32_t kMask = 0x00ff00ffu;
  constexpr uint32_t kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  const uint32_t p0 = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  const uint32_t p1 = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  const uint32_t p2 = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  const uint32_t p3 = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
  out[0] = __hsub2(*reinterpret_cast<const half2*>(&p0), kNine);
  out[1] = __hsub2(*reinterpret_cast<const half2*>(&p1), kNine);
  out[2] = __hsub2(*reinterpret_cast<const half2*>(&p2), kNine);
  out[3] = __hsub2(*reinterpret_cast<const half2*>(&p3), kNine);
}

static __device__ __forceinline__ void hcx_mma(float (&d)[8], uint32_t a0, uint32_t a1,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void hcx_st_vol4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void hcx_st_cg4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void hcx_st_cg_f4(float4* p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

static __device__ __forceinline__ void hcx_st_cg_u2(uint2* p, uint2 v) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :
               : "l"(p), "r"(v.x), "r"(v.y)
               : "memory");
}

static __device__ __forceinline__ void hcx_st_cg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}

static __device__ __forceinline__ uint4 hcx_ldcsv(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

static __device__ __forceinline__ void hcx_load_w4(uint4 (&wreg)[4],
                                            const uint4* wp, int stagger = 0) {
  if (stagger & 1) {
    wreg[2] = hcx_ldcsv(wp + 2 * 32);
    wreg[3] = hcx_ldcsv(wp + 3 * 32);
    wreg[0] = hcx_ldcsv(wp + 0 * 32);
    wreg[1] = hcx_ldcsv(wp + 1 * 32);
  } else {
    wreg[0] = hcx_ldcsv(wp + 0 * 32);
    wreg[1] = hcx_ldcsv(wp + 1 * 32);
    wreg[2] = hcx_ldcsv(wp + 2 * 32);
    wreg[3] = hcx_ldcsv(wp + 3 * 32);
  }
}

static __device__ __forceinline__ uint2 hcx_ldcg2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p));
  return r;
}

static __device__ __forceinline__ uint32_t hcx_ld_local_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

static __device__ __forceinline__ half hcx_ld_res_half(const half* p) {
  unsigned short v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return __ushort_as_half(v);
}

static __device__ __forceinline__ void hcx_st_res_half(half* p, half h) {
  unsigned short v = __half_as_ushort(h);
  asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(p), "h"(v) : "memory");
}

static __device__ __forceinline__ void hcx_pf_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

static __device__ __forceinline__ float hcx_fast_rsqrtf(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

static __device__ __forceinline__ float hcx_fast_rcpf(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

static __device__ __forceinline__ float hcx_sigm(float x) {
  return hcx_fast_rcpf(1.0f + __expf(-x));
}

static __device__ __forceinline__ bool hcx_has_sentinel_u4(const uint4& v) {
  constexpr uint32_t s = 0x7f7f7f7fu;
  return (__vcmpeq2(v.x, s) | __vcmpeq2(v.y, s) | __vcmpeq2(v.z, s) |
          __vcmpeq2(v.w, s)) != 0u;
}

static __device__ __forceinline__ uint16_t hcx_escape_sentinel_u16(uint16_t bits) {
  return (bits == 0x7f7fu) ? static_cast<uint16_t>(0x7e00u) : bits;
}

static __device__ __forceinline__ int hcx_dp_swz_np(int np, int rw, int b_out) {
  return np ^ ((rw & 1) << 1) ^ ((rw & 4) << 2) ^ ((b_out << 3) & 0x1c);
}

static __device__ __forceinline__ int hcx_lora_off_u4(int rw, int c32) {
  return (rw * 4 + (c32 >> 3)) * 16 + (c32 & 7);
}

static __device__ __forceinline__ int hcx_inj_off_u4(int rk_slot) {
  return rk_slot * 16 + 8;
}

static __device__ __forceinline__ void hcx_grid_bar_epoch(uint32_t* bar,
                                                   uint32_t target) {
  // Flush every thread's prior global writes to GPU scope before tid==0
  // publishes arrival, then invalidate on release so peer CTA writes are visible.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t value;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(value)
                 : "l"(bar)
                 : "memory");
    if (static_cast<int32_t>((value + 1u) - target) < 0) {
      const long long start = clock64();
      uint32_t iter = 0u;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(value)
                     : "l"(bar)
                     : "memory");
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 45000000000LL)) {
          __trap();
        }
      } while (static_cast<int32_t>(value - target) < 0);
    }
  }
  __syncthreads();
  __threadfence();
}


// H=2560, LORA=320, HC=4, TP=4 (NC_T=80) shared P2P-LL ring contract.
// AR ring offsets MUST match DirectHcxPush (skinny_moe_w2_ws.cuh) byte-for-byte.
constexpr size_t kH2560Nc = 80u;
constexpr size_t kH2560ArM8PageU4 = 4u * kH2560Nc * 32u;         // 10,240 u4
constexpr size_t kH2560ArM8TotalU4 = 4u * kH2560ArM8PageU4;      // 40,960 u4 (655,360 B)
constexpr size_t kH2560ArM64PageU4 = 4u * kH2560Nc * 256u;       // 81,920 u4
constexpr size_t kH2560LoraM8PageU4 = 1024u;                     // 1,024 u4
constexpr size_t kH2560LoraM8TotalU4 = 4u * kH2560LoraM8PageU4;  // 4,096 u4 (65,536 B)
constexpr size_t kH2560LoraM64PageU4 = 5120u;                    // 5,120 u4
constexpr size_t kH2560LoraM8InjOffU4 = 512u;                    // 8*4*16 = 512
constexpr size_t kH2560LoraM64InjOffU4 = 4096u;                  // 64*4*16 = 4096
constexpr size_t kH2560HbM8PageU4 = 4u * kH2560Nc * 8u;          // 2,560 u4
constexpr size_t kH2560HbM8TotalU4 = 4u * kH2560HbM8PageU4;      // 10,240 u4 (163,840 B)
constexpr size_t kH2560HbM64PageU4 = 4u * kH2560Nc * 64u;        // 20,480 u4

static __device__ __forceinline__ int hcx_h2560_lora_off_u4(int rw, int src_rk,
                                                            int k10) {
  return (rw * 4 + src_rk) * 16 + k10;
}

static __device__ __forceinline__ int hcx_h2560_m8_inj_off_u4(int rk_slot) {
  return static_cast<int>(kH2560LoraM8InjOffU4) + rk_slot * 16;
}

static __device__ __forceinline__ int hcx_h2560_m64_inj_off_u4(int rk_slot,
                                                               int rg) {
  return static_cast<int>(kH2560LoraM64InjOffU4) + rk_slot * 16 + rg;
}

template <bool Backoff = false>
static __device__ __forceinline__ uint4 h2560_poll_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  if (__builtin_expect(hcx_has_sentinel_u4(v), 0)) {
    const long long start = clock64();
    uint32_t iter = 0u;
    do {
      if constexpr (Backoff) {
        if (iter >= 4u) asm volatile("nanosleep.u32 32;");
      }
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "l"(p));
      if (((++iter & 0x3ffu) == 0u) && (clock64() - start > 4000000000LL)) {
        __trap();
      }
    } while (hcx_has_sentinel_u4(v));
  }
  return v;
}

static __device__ __forceinline__ void h2560_load_w4(uint4 (&wreg)[4],
                                                     const uint4* wp) {
  wreg[0] = hcx_ldcsv(wp + 0);
  wreg[1] = hcx_ldcsv(wp + 32);
  wreg[2] = hcx_ldcsv(wp + 64);
  wreg[3] = hcx_ldcsv(wp + 96);
}

static __device__ __forceinline__ void h2560_load_w5(uint4 (&wreg)[5],
                                                     const uint4* wp) {
  wreg[0] = hcx_ldcsv(wp + 0);
  wreg[1] = hcx_ldcsv(wp + 32);
  wreg[2] = hcx_ldcsv(wp + 64);
  wreg[3] = hcx_ldcsv(wp + 96);
  wreg[4] = hcx_ldcsv(wp + 128);
}

static __device__ __forceinline__ void h2560_st_cg4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void h2560_st_cg_f4(float4* p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

static __device__ __forceinline__ void h2560_st_cg_u2(uint2* p, uint2 v) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :
               : "l"(p), "r"(v.x), "r"(v.y)
               : "memory");
}

static __device__ __forceinline__ void h2560_st_cg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}

static __device__ __forceinline__ uint4* h2560_ptr4(uint4* const (&p)[4],
                                                    int idx) {
  return (idx == 0) ? p[0] : ((idx == 1) ? p[1] : ((idx == 2) ? p[2] : p[3]));
}

static __device__ __forceinline__ void h2560_store_mma_f2(
    float* dst_rows, int ld, int rw_ev, int rw_od, int c_lo,
    const float (&acc)[8]) {
  *reinterpret_cast<float2*>(dst_rows + rw_ev * ld + c_lo) =
      make_float2(acc[0], acc[1]);
  *reinterpret_cast<float2*>(dst_rows + rw_od * ld + c_lo) =
      make_float2(acc[2], acc[3]);
  *reinterpret_cast<float2*>(dst_rows + rw_ev * ld + c_lo + 4) =
      make_float2(acc[4], acc[5]);
  *reinterpret_cast<float2*>(dst_rows + rw_od * ld + c_lo + 4) =
      make_float2(acc[6], acc[7]);
}

static __device__ __forceinline__ void h2560_mma_oproj_step(float (&acc)[8],
                                                            uint4 pcur,
                                                            uint4 a01,
                                                            uint4 a23) {
  half2 bw[8];
  hcx_int8x8_to_half2x4(make_uint2(pcur.x, pcur.y), bw + 0);
  hcx_int8x8_to_half2x4(make_uint2(pcur.z, pcur.w), bw + 4);
  const uint32_t* const B = reinterpret_cast<const uint32_t*>(bw);
  hcx_mma(acc, a01.x, a01.y, B[0], B[1]);
  hcx_mma(acc, a01.z, a01.w, B[2], B[3]);
  hcx_mma(acc, a23.x, a23.y, B[4], B[5]);
  hcx_mma(acc, a23.z, a23.w, B[6], B[7]);
}

static __device__ __forceinline__ void h2560_oproj_4grp(float (&acc)[8],
                                                        const uint4* code_ptr,
                                                        const half* ox_row,
                                                        int gb) {
  const uint4 pc0 = __ldcs(code_ptr + static_cast<size_t>(gb + 0) * 32);
  const uint4 pc1 = __ldcs(code_ptr + static_cast<size_t>(gb + 1) * 32);
  const uint4 pc2 = __ldcs(code_ptr + static_cast<size_t>(gb + 2) * 32);
  const uint4 pc3 = __ldcs(code_ptr + static_cast<size_t>(gb + 3) * 32);
  const uint4 a01_0 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 0) * 16));
  const uint4 a23_0 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 0) * 16 + 8));
  const uint4 a01_1 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 1) * 16));
  const uint4 a23_1 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 1) * 16 + 8));
  const uint4 a01_2 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 2) * 16));
  const uint4 a23_2 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 2) * 16 + 8));
  h2560_mma_oproj_step(acc, pc0, a01_0, a23_0);
  const uint4 a01_3 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 3) * 16));
  const uint4 a23_3 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 3) * 16 + 8));
  h2560_mma_oproj_step(acc, pc1, a01_1, a23_1);
  h2560_mma_oproj_step(acc, pc2, a01_2, a23_2);
  h2560_mma_oproj_step(acc, pc3, a01_3, a23_3);
}

template <int STEPS>
static __device__ __forceinline__ void h2560_oproj_batch_rg(
    const uint4 (&o_code)[STEPS], const half* p0, int g_base, int rg, int M,
    int r8, float (&acc)[8]) {
  const int r_glob = rg * 8 + r8;
  const half* const ox_row =
      (r_glob < M) ? (p0 + static_cast<size_t>(r_glob) * 1536) : nullptr;
#pragma unroll
  for (int step = 0; step < STEPS; ++step) {
    uint4 a01 = make_uint4(0u, 0u, 0u, 0u), a23 = a01;
    if (ox_row) {
      a01 = __ldg(
          reinterpret_cast<const uint4*>(ox_row + (g_base + step) * 16));
      a23 = __ldg(
          reinterpret_cast<const uint4*>(ox_row + (g_base + step) * 16 + 8));
    }
    h2560_mma_oproj_step(acc, o_code[step], a01, a23);
  }
}

static __device__ __forceinline__ void h2560_wd_mma_2step(
    float (&acc)[8], const half* x_row, int b_out, const uint4 (&wreg)[4]) {
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int k = (b_out * 2 + s) * 16;
    const uint4 x0 = *reinterpret_cast<const uint4*>(x_row + k);
    const uint4 x1 = *reinterpret_cast<const uint4*>(x_row + k + 8);
    const uint4 w0 = wreg[s * 2 + 0];
    const uint4 w1 = wreg[s * 2 + 1];
    hcx_mma(acc, x0.x, x0.y, w0.x, w0.y);
    hcx_mma(acc, x0.z, x0.w, w0.z, w0.w);
    hcx_mma(acc, x1.x, x1.y, w1.x, w1.y);
    hcx_mma(acc, x1.z, x1.w, w1.z, w1.w);
  }
}

static __device__ __forceinline__ void h2560_wu_mma_5step(
    float (&acc)[8], const half* l_row, int k_base, const uint4 (&wreg_u)[5]) {
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const uint4 xv = *reinterpret_cast<const uint4*>(l_row + k_base + s * 8);
    const uint4 wv = wreg_u[s];
    hcx_mma(acc, xv.x, xv.y, wv.x, wv.y);
    hcx_mma(acc, xv.z, xv.w, wv.z, wv.w);
  }
}

static __device__ __forceinline__ void h2560_decode_inj_g(uint2 inj_raw,
                                                          int lane,
                                                          float (&g)[4]) {
  float g_lane = 0.0f;
  if (lane < 4) {
    const uint32_t iw = (lane & 2) ? inj_raw.y : inj_raw.x;
    const uint16_t ih =
        static_cast<uint16_t>((lane & 1) ? (iw >> 16) : (iw & 0xffffu));
    g_lane = 2.0f * hcx_sigm(__half2float(__ushort_as_half(ih)) * 0.25f);
  }
  g[0] = __shfl_sync(0xffffffffu, g_lane, 0);
  g[1] = __shfl_sync(0xffffffffu, g_lane, 1);
  g[2] = __shfl_sync(0xffffffffu, g_lane, 2);
  g[3] = __shfl_sync(0xffffffffu, g_lane, 3);
}

static __device__ __forceinline__ float h2560_rank4_sum(int rk, float v_own,
                                                        uint16_t u1,
                                                        uint16_t u2,
                                                        uint16_t u3) {
  const float x1 = __half2float(__ushort_as_half(u1));
  const float x2 = __half2float(__ushort_as_half(u2));
  const float x3 = __half2float(__ushort_as_half(u3));
  const float near = (rk & 1) ? x1 + v_own : v_own + x1;
  const float far = (rk & 1) ? x3 + x2 : x2 + x3;
  const float v = (rk & 2) ? far + near : near + far;
  return __half2float(__float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f)));
}

static __device__ __forceinline__ void h2560_reduce_sq4_80(
    const float4* sq4_row, int lane, float& s0, float& s1, float& s2,
    float& s3) {
  const float4 q0 = __ldcg(sq4_row + lane);
  const float4 q1 = __ldcg(sq4_row + 32 + lane);
  const float4 q2 = (lane < 16) ? __ldcg(sq4_row + 64 + lane)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  s0 = (q0.x + q1.x) + q2.x;
  s1 = (q0.y + q1.y) + q2.y;
  s2 = (q0.z + q1.z) + q2.z;
  s3 = (q0.w + q1.w) + q2.w;
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, s);
    s1 += __shfl_xor_sync(0xffffffffu, s1, s);
    s2 += __shfl_xor_sync(0xffffffffu, s2, s);
    s3 += __shfl_xor_sync(0xffffffffu, s3, s);
  }
}

static __device__ __forceinline__ void h2560_clear_lora_m8(uint4* lora_rk,
                                                           uint32_t clr_page4,
                                                           int i, int lane,
                                                           uint4 sent) {
  uint4* const lora_clr =
      lora_rk + static_cast<size_t>(clr_page4) * kH2560LoraM8PageU4;
  const int rw_c = i / 10;
  const int k10_c = i - rw_c * 10;
  if (lane < 4) {
    hcx_st_vol4(lora_clr + hcx_h2560_lora_off_u4(rw_c, lane, k10_c), sent);
  }
  if (i < 4 && lane == 4) {
    hcx_st_vol4(lora_clr + hcx_h2560_m8_inj_off_u4(i), sent);
  }
}

static __device__ __forceinline__ void h2560_clear_lora_m64(uint4* lora_rk,
                                                            uint32_t clr_page4,
                                                            int i, int lane,
                                                            uint4 sent) {
  uint4* const lora_clr =
      lora_rk + kH2560LoraM8TotalU4 +
      static_cast<size_t>(clr_page4) * kH2560LoraM64PageU4;
  const int g5 = i / 5;
  const int k5 = i - g5 * 5;
  hcx_st_vol4(lora_clr + hcx_h2560_lora_off_u4(g5 * 4 + (lane >> 3),
                                               (lane >> 1) & 3,
                                               k5 * 2 + (lane & 1)),
              sent);
  if (i < 4 && lane < 8) {
    hcx_st_vol4(lora_clr + hcx_h2560_m64_inj_off_u4(i, lane), sent);
  }
}

static __device__ __forceinline__ float4 h2560_sum4_f4(const float4& v0,
                                                       const float4& v1,
                                                       const float4& v2,
                                                       const float4& v3) {
  return make_float4(
      (v0.x + v1.x) + (v2.x + v3.x), (v0.y + v1.y) + (v2.y + v3.y),
      (v0.z + v1.z) + (v2.z + v3.z), (v0.w + v1.w) + (v2.w + v3.w));
}

static __device__ __forceinline__ void h2560_ar_m8_push(
    uint4* const (&ar)[4], const uint16_t (&s_ar)[8][32], uint32_t page4,
    int rk, int p1, int p2, int p3, int i, int warp, int lane, int n_ar4) {
  if (warp < 3 && lane < n_ar4) {
    const size_t ar_poff0 = static_cast<size_t>(page4) * kH2560ArM8PageU4;
    const int dst_p = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
    hcx_st_vol4(h2560_ptr4(ar, dst_p) + ar_poff0 +
                    (static_cast<size_t>(rk) * kH2560Nc + i) * 32u + lane,
                reinterpret_cast<const uint4*>(&s_ar[0][0])[lane]);
  }
}

static __device__ __forceinline__ void h2560_last_cta_commit_seq(
    uint32_t* bar_slot, uint32_t* seq_slot, uint32_t tag, int t) {
  __threadfence();
  __syncthreads();
  if (t == 0) {
    if (atomicAdd(bar_slot, 1u) == static_cast<uint32_t>(gridDim.x) - 1u) {
      atomicExch(bar_slot, 0u);
      asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(seq_slot),
                   "r"(tag)
                   : "memory");
    }
  }
}

// Internal cross-TU host launchers for M > 8, H=2560, and generic-dim 1-hop TP4 HCX.
OnecatStatus launch_hcx_1hop_mbatch(const Hcx1HopArgs& args,
                                    int32_t num_tokens, int32_t qpn8_mode,
                                    cudaStream_t cu_stream);

OnecatStatus launch_hcx_1hop_h2560(const OnecatHc1HopDesc* desc,
                                   const HcxTp4LlBufs& bufs,
                                   cudaStream_t cu_stream);

OnecatStatus launch_hcx_1hop_ar_combine_h2560(const OnecatHc1HopDesc* desc,
                                              const HcxTp4LlBufs& bufs,
                                              cudaStream_t cu_stream);

OnecatStatus launch_hcx_1hop_generic(const OnecatHc1HopDesc* desc,
                                     const HcxTp4LlBufs& bufs,
                                     int32_t hidden_size, int32_t lora_dim,
                                     int32_t hc_count, cudaStream_t cu_stream);

OnecatStatus launch_hcx_1hop_ar_combine_generic(
    const OnecatHc1HopDesc* desc, const HcxTp4LlBufs& bufs, int32_t hidden_size,
    int32_t hc_count, cudaStream_t cu_stream);

}  // namespace onecat::sm70::hc_detail
