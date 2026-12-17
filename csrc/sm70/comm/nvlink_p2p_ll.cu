// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Low-Latency NVLink P2P Collectives & TP4 Mailbox Primitives.
//
// Pure C++20 / CUDA 12.8 SM70 (zero libtorch, zero libpython, zero hot-path getenv()).
// Houses reusable low-latency TP4 NVLink P2P kernels and single-process P2P ring state:
//   - Single-process TP4 NVLink P2P LL buffer pool (4-page 0x7f7f sentinel rings)
//   - 1-hop full-mesh NVLink LL top-1 greedy argmax reduction + packed gather (top1x)
//   - 8-CTA zero-barrier fused TP4 NVLink AllReduce + Grouped Conv + BF16-RNE Residual Add & RMSNorm (DFlash2)

#include "comm/comm_internal.hpp"
#include "onecat/comm.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {

// ============================================================================
// Buffer geometry matching 1-hop H=2048 HCX (M<=8 & 9<=M<=64), DFlash2, top1x
// ============================================================================

constexpr int32_t kTp4 = 4;

// HCX 4-page 0x7f7f-sentinel rings (M<=8 + 9<=M<=64 contiguous).
// Sized for NC_T=80, LORA=320 (H=2560) while keeping H=2048 offsets untouched.
constexpr size_t kArM8Bytes = 655360u;        // 4 * 4 * 80 * 32 * 16B = 640 KiB
constexpr size_t kArM64Bytes = 5242880u;      // 4 * 4 * 80 * 256 * 16B = 5 MiB
constexpr size_t kArTotalBytes = kArM8Bytes + kArM64Bytes;

constexpr size_t kLoraM8Bytes = 65536u;       // 4 * 1024 * 16B = 64 KiB
constexpr size_t kLoraM64Bytes = 327680u;     // 4 * 5120 * 16B = 320 KiB
constexpr size_t kLoraTotalBytes = kLoraM8Bytes + kLoraM64Bytes;

constexpr size_t kHbM8Bytes = 163840u;        // 4 * 4 * 80 * 8 * 16B = 160 KiB
constexpr size_t kHbM64Bytes = 1310720u;      // 4 * 4 * 80 * 64 * 16B = 1.25 MiB
constexpr size_t kHbTotalBytes = kHbM8Bytes + kHbM64Bytes;

constexpr size_t kSqBytes = 64u * 80u * 4u * sizeof(float);  // 80 KiB
constexpr size_t kDpartBytes = 3u * 1024u * 1024u;           // 3 MiB
constexpr size_t kBarBytes = 8u * sizeof(uint32_t);
constexpr size_t kSeqBytes = 4u * sizeof(uint32_t);

// DFlash2 4-page 0x7f7f-sentinel AR ring + control words (up to 8 parallel 8-row chunks = M<=64)
constexpr int32_t kDfPushMaxChunks = 8;
constexpr size_t kDfPushRankBytes = 8u * 2048u * 2u;         // 32 KiB
constexpr size_t kDfPushSlotBytes = 4u * kDfPushRankBytes;   // 128 KiB
constexpr size_t kDfPushChunkBytes = 4u * kDfPushSlotBytes;  // 512 KiB per chunk
constexpr size_t kDfPushEpochOff =
    static_cast<size_t>(kDfPushMaxChunks) * kDfPushChunkBytes;  // 4 MiB
constexpr size_t kDfPushCtrlStride = 128u;                      // 32 uint32s per chunk
constexpr size_t kDfPushCtrlBytes =
    static_cast<size_t>(kDfPushMaxChunks) * kDfPushCtrlStride;  // 1 KiB
constexpr size_t kDfPushTotalBytes = kDfPushEpochOff + kDfPushCtrlBytes;

// Top1x 1-hop full-mesh 4-slot tagged ring (up to 512 rows: C=1..64 DFlash2-7 / DSpark5)
constexpr int32_t kTop1MaxRows = 512;
constexpr size_t kTop1SlotStrideU4 = 4u * kTop1MaxRows;  // 2048 uint4s = 32 KiB
constexpr size_t kTop1TotalBytes = 4u * kTop1SlotStrideU4 * 16u;  // 128 KiB

// POD layout shared with L2 hyperconnection.cu via onecat_p2p_ll_get_tp4_bufs.
struct Tp4HcxBufsPod {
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

// POD layout shared with L2 v41_markov_5step.cu via onecat_p2p_ll_get_top1_bufs.
struct Tp4Top1BufsPod {
  int32_t rank;
  int32_t device_id;
  uint4* top1[4];
  uint32_t* top1_seq;
};

struct Tp4LlGroup {
  const void* key = nullptr;
  std::mutex mu;
  std::condition_variable cv;
  bool rank_ready[kTp4] = {false, false, false, false};
  int32_t ready_count = 0;
  int32_t ref_count = 0;
  int32_t device_ids[kTp4] = {-1, -1, -1, -1};

  // Peer-accessible NVLink P2P buffers (indexed by rank 0..3)
  uint4* ar[kTp4] = {nullptr, nullptr, nullptr, nullptr};
  uint4* lora[kTp4] = {nullptr, nullptr, nullptr, nullptr};
  uint4* hb[kTp4] = {nullptr, nullptr, nullptr, nullptr};
  unsigned char* dflash_ar[kTp4] = {nullptr, nullptr, nullptr, nullptr};
  uint4* top1[kTp4] = {nullptr, nullptr, nullptr, nullptr};

  // Per-rank local scratch / counters
  float* sq[kTp4] = {nullptr, nullptr, nullptr, nullptr};
  float* dpart[kTp4] = {nullptr, nullptr, nullptr, nullptr};
  uint32_t* bar[kTp4] = {nullptr, nullptr, nullptr, nullptr};
  uint32_t* seq[kTp4] = {nullptr, nullptr, nullptr, nullptr};
  uint32_t* top1_seq[kTp4] = {nullptr, nullptr, nullptr, nullptr};

  void free_all_locked() {
    for (int r = 0; r < kTp4; ++r) {
      if (device_ids[r] < 0) continue;
      onecat::detail::ScopedDevice guard(device_ids[r]);
      if (ar[r]) { cudaFree(ar[r]); ar[r] = nullptr; }
      if (lora[r]) { cudaFree(lora[r]); lora[r] = nullptr; }
      if (hb[r]) { cudaFree(hb[r]); hb[r] = nullptr; }
      if (dflash_ar[r]) { cudaFree(dflash_ar[r]); dflash_ar[r] = nullptr; }
      if (top1[r]) { cudaFree(top1[r]); top1[r] = nullptr; }
      if (sq[r]) { cudaFree(sq[r]); sq[r] = nullptr; }
      if (dpart[r]) { cudaFree(dpart[r]); dpart[r] = nullptr; }
      if (bar[r]) { cudaFree(bar[r]); bar[r] = nullptr; }
      if (seq[r]) { cudaFree(seq[r]); seq[r] = nullptr; }
      if (top1_seq[r]) { cudaFree(top1_seq[r]); top1_seq[r] = nullptr; }
    }
  }
};

struct Tp4LlRankHandle {
  std::shared_ptr<Tp4LlGroup> group;
  int32_t rank = 0;
  int32_t device_id = 0;
};

std::mutex g_ll_registry_mu;
std::unordered_map<const void*, std::shared_ptr<Tp4LlGroup>> g_ll_registry;

// ============================================================================
// Device PTX Helpers (Zero Local Memory, Zero __threadfence_system)
// ============================================================================

__device__ __forceinline__ uint32_t ll_ld_vol_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void ll_st_vol_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void ll_st_vol_u4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void ll_st_cg_u4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 ll_ld_vol_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// ============================================================================
// 1. Top1x: 1-Hop Full-Mesh NVLink LL TP4 Greedy Argmax (+ Optional Gather)
//    - 1 CTA x 64 threads, 1 <= M <= 64
//    - Latency ~2.5 us (replaces all_gather + reduce_local_argmax = 50+ us!)
//    - 100% CUDA Graph safe via GPU-resident monotonic epoch `*seq_ptr`.
// ============================================================================

struct Top1xArgs {
  const void* local_vals_or_packed;
  const int32_t* local_ids;  // nullptr => local_vals_or_packed is uint2{val_bits, id}
  int32_t* out_ids;
  uint2* out_gather_packed;  // optional [4, M] uint2 for bounded_lm_head phase2
  uint4* buf_self;
  uint4* buf_p0;
  uint4* buf_p1;
  uint4* buf_p2;
  uint32_t* seq_ptr;
  int32_t rank;
  int32_t num_rows;
};

__device__ __forceinline__ uint2 ll_poll_top1_peer(const uint4* ptr,
                                                   uint32_t tag) {
  uint4 pv;
  const long long t0 = clock64();
  unsigned iter = 0u;
  do {
    pv = ll_ld_vol_u4(ptr);
    if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 45000000000LL)) {
      __trap();
    }
  } while (pv.y != tag || pv.w != tag);
  return make_uint2(pv.x, pv.z);
}

__global__ __launch_bounds__(512, 1) void p2p_ll_top1x_tp4_kernel(Top1xArgs a) {
  const int32_t row = static_cast<int32_t>(threadIdx.x);
  const uint32_t tag = ll_ld_vol_u32(a.seq_ptr) + 1u;
  const uint32_t slot = tag & 3u;
  const size_t slot_off = static_cast<size_t>(slot) * kTop1SlotStrideU4;

  const int32_t rk = a.rank;

  if (row < a.num_rows) {
    uint32_t v_bits = 0u;
    uint32_t id_u = 0u;
    if (a.local_ids == nullptr) {
      const uint2 pk = __ldg(static_cast<const uint2*>(a.local_vals_or_packed) + row);
      v_bits = pk.x;
      id_u = pk.y;
    } else {
      v_bits = __float_as_uint(__ldg(static_cast<const float*>(a.local_vals_or_packed) + row));
      id_u = static_cast<uint32_t>(__ldg(a.local_ids + row));
    }

    // Interleave tag in BOTH 64-bit halves ({val_bits, tag, id, tag}) so a
    // torn 16B P2P write across NVLink can never pass with stale payload.
    const uint4 pkt = make_uint4(v_bits, tag, id_u, tag);
    const size_t own_idx = slot_off + static_cast<size_t>(rk) * kTop1MaxRows + row;
    ll_st_vol_u4(a.buf_p0 + own_idx, pkt);
    ll_st_vol_u4(a.buf_p1 + own_idx, pkt);
    ll_st_vol_u4(a.buf_p2 + own_idx, pkt);
    __threadfence_system();

    const uint2 own_pk = make_uint2(v_bits, id_u);
    const uint4* const base_self = a.buf_self + slot_off + row;
    const uint2 r0 = (rk == 0) ? own_pk : ll_poll_top1_peer(base_self + 0 * kTop1MaxRows, tag);
    const uint2 r1 = (rk == 1) ? own_pk : ll_poll_top1_peer(base_self + 1 * kTop1MaxRows, tag);
    const uint2 r2 = (rk == 2) ? own_pk : ll_poll_top1_peer(base_self + 2 * kTop1MaxRows, tag);
    const uint2 r3 = (rk == 3) ? own_pk : ll_poll_top1_peer(base_self + 3 * kTop1MaxRows, tag);

    if (a.out_gather_packed != nullptr) {
      a.out_gather_packed[0 * a.num_rows + row] = r0;
      a.out_gather_packed[1 * a.num_rows + row] = r1;
      a.out_gather_packed[2 * a.num_rows + row] = r2;
      a.out_gather_packed[3 * a.num_rows + row] = r3;
    }

    if (a.out_ids != nullptr) {
      float bv = __uint_as_float(r0.x);
      int32_t bi = static_cast<int32_t>(r0.y);
      const float v1 = __uint_as_float(r1.x);
      const int32_t i1 = static_cast<int32_t>(r1.y);
      if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
      const float v2 = __uint_as_float(r2.x);
      const int32_t i2 = static_cast<int32_t>(r2.y);
      if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
      const float v3 = __uint_as_float(r3.x);
      const int32_t i3 = static_cast<int32_t>(r3.y);
      if (v3 > bv || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; }
      a.out_ids[row] = bi;
    }
  }

  __syncthreads();
  if (row == 0) {
    ll_st_vol_u32(a.seq_ptr, tag);
  }
}

// ============================================================================
// 2. DFlash2 Fused 8-CTA Zero-Barrier TP4 NVLink P2P AllReduce + Grouped Conv
//    (taps=2, group_size=16) + BF16-RNE Residual Add & RMSNorm (H=2048, M=8/chunk)
//    1 CTA/row covering full H=2048 (zero grid barrier, zero libtorch, lmem=0).
// ============================================================================

constexpr uint16_t kDfPushSentinel = 0x7f7fu;
constexpr uint16_t kDfPushEscape = 0x7e00u;

struct DFlashArConvNormArgs {
  half* out_norm;
  float* out_res;
  const half* partial;
  const half* delta;
  const half* base;
  const float* residual;
  const half* norm_weight;
  const float* row_scales;  // optional [num_tokens]: pre-AR scale by row_scales[r]/residual_scale
  unsigned char* ar_self;
  unsigned char* ar_p0;
  unsigned char* ar_p1;
  unsigned char* ar_p2;
  int32_t rank;
  int32_t block_size;
  int32_t d_stride0;
  int32_t d_stride1;
  float residual_scale;
  float inv_residual_scale;
  float eps;
};

__device__ __forceinline__ uint4 df_scale_u4(uint4 v, float sc) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
  const half2 h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
  const half2 h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
  const half2 h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
  const half2 h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ float df_bf16_rne(float v) {
  const uint32_t bits = __float_as_uint(v);
  const uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
  return __uint_as_float(rounded);
}

__device__ __forceinline__ bool df_has_sentinel_u4(uint4 b) {
  constexpr uint32_t s = 0x7f7f7f7fu;
  return (__vcmpeq2(b.x, s) | __vcmpeq2(b.y, s) | __vcmpeq2(b.z, s) |
          __vcmpeq2(b.w, s)) != 0u;
}

__device__ __forceinline__ uint32_t df_escape_u32(uint32_t w) {
  if ((w & 0xffffu) == kDfPushSentinel) w = (w & 0xffff0000u) | kDfPushEscape;
  if ((w >> 16) == kDfPushSentinel)
    w = (w & 0x0000ffffu) | (static_cast<uint32_t>(kDfPushEscape) << 16);
  return w;
}

__device__ __forceinline__ uint4 df_escape_sentinel_u4(uint4 b) {
  if (__builtin_expect(df_has_sentinel_u4(b), 0)) {
    b.x = df_escape_u32(b.x);
    b.y = df_escape_u32(b.y);
    b.z = df_escape_u32(b.z);
    b.w = df_escape_u32(b.w);
  }
  return b;
}

__device__ __forceinline__ uint32_t df_sum4_h2_exact(uint32_t w0, uint32_t w1,
                                                     uint32_t w2, uint32_t w3) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&w0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&w1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&w2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&w3));
  const half2 h = __floats2half2_rn(((f0.x + f1.x) + f2.x) + f3.x,
                                    ((f0.y + f1.y) + f2.y) + f3.y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 df_reduce4_u4_exact(uint4 u0, uint4 u1,
                                                     uint4 u2, uint4 u3) {
  return make_uint4(df_sum4_h2_exact(u0.x, u1.x, u2.x, u3.x),
                    df_sum4_h2_exact(u0.y, u1.y, u2.y, u3.y),
                    df_sum4_h2_exact(u0.z, u1.z, u2.z, u3.z),
                    df_sum4_h2_exact(u0.w, u1.w, u2.w, u3.w));
}

__device__ __forceinline__ uint4 df_reduce_canon(int32_t rk, uint4 own_u4,
                                                 uint4 v_p0, uint4 v_p1,
                                                 uint4 v_p2) {
  const bool rb0 = (rk & 1) != 0;
  const bool rb1 = (rk & 2) != 0;
  const uint4 a0 = rb0 ? v_p0 : own_u4;
  const uint4 a1 = rb0 ? own_u4 : v_p0;
  const uint4 a2 = rb0 ? v_p2 : v_p1;
  const uint4 a3 = rb0 ? v_p1 : v_p2;
  const uint4 c0 = rb1 ? a2 : a0;
  const uint4 c1 = rb1 ? a3 : a1;
  const uint4 c2 = rb1 ? a0 : a2;
  const uint4 c3 = rb1 ? a1 : a3;
  return df_reduce4_u4_exact(c0, c1, c2, c3);
}

__device__ __forceinline__ void df_poll3_u4(const uint4* in_p0,
                                            const uint4* in_p1,
                                            const uint4* in_p2, int32_t u4_off,
                                            uint4& q0, uint4& q1, uint4& q2) {
  uint32_t done = 0u;
  const long long t0_poll = clock64();
  uint32_t iter = 0u;
  while (done != 7u) {
    if ((done & 1u) == 0u) {
      const uint4 v = ll_ld_vol_u4(in_p0 + u4_off);
      if (!df_has_sentinel_u4(v)) {
        q0 = v;
        done |= 1u;
      }
    }
    if ((done & 2u) == 0u) {
      const uint4 v = ll_ld_vol_u4(in_p1 + u4_off);
      if (!df_has_sentinel_u4(v)) {
        q1 = v;
        done |= 2u;
      }
    }
    if ((done & 4u) == 0u) {
      const uint4 v = ll_ld_vol_u4(in_p2 + u4_off);
      if (!df_has_sentinel_u4(v)) {
        q2 = v;
        done |= 4u;
      }
    }
    if (((++iter & 0xffffu) == 0u) && (clock64() - t0_poll > 45000000000LL)) {
      __trap();
    }
  }
}

// 8-CTA x 256-thread (1 CTA per row, full H=2048 per CTA) Zero-Barrier TP4
// NVLink P2P AllReduce + Grouped Conv + BF16-RNE Residual Add & RMSNorm:
//   - Eliminates the 16-CTA global atom.acq_rel.gpu + ld.acquire.gpu spin
//     barrier and global sq_part L2 round-trip (intra-CTA 8-warp SMEM sum in
//     bit-exact left-to-right order!).
//   - Two-stage 3-way poll (reuses 3 uint4 regs -> ~56 regs vs 96 regs).
//   - Defers 2-ahead sentinel clearing off critical path via L2-coherent st.cg
//     and commits epoch via lock-free last-CTA atomicAdd.
__global__ __launch_bounds__(256, 2) void dflash_ar_conv_rmsnorm_h2048_tp4_kernel(
    DFlashArConvNormArgs a) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);    // 0..7 within chunk
  const int32_t chunk = static_cast<int32_t>(blockIdx.y);  // 0..chunks-1
  const int32_t tid = static_cast<int32_t>(threadIdx.x);   // 0..255 (H/8)
  const int32_t warp = tid >> 5;                           // 0..7
  const int32_t lane = tid & 31;                           // 0..31
  const int32_t rk = a.rank;
  const int32_t p0 = rk ^ 1, p1 = rk ^ 2, p2 = rk ^ 3;

  const size_t chunk_byte_off = static_cast<size_t>(chunk) * kDfPushChunkBytes;
  unsigned char* const self_buf = a.ar_self + chunk_byte_off;
  unsigned char* const b_p0 = a.ar_p0 + chunk_byte_off;
  unsigned char* const b_p1 = a.ar_p1 + chunk_byte_off;
  unsigned char* const b_p2 = a.ar_p2 + chunk_byte_off;

  const int64_t row_off = static_cast<int64_t>(chunk) * 8;
  const half* const partial_c = a.partial + row_off * 2048;
  const half* const delta_c = a.delta + row_off * a.d_stride0;
  const float* const residual_c = a.residual + row_off * 2048;
  half* const out_norm_c = a.out_norm + row_off * 2048;
  float* const out_res_c = a.out_res + row_off * 2048;

  const int32_t row_u4_off = row * 256 + tid;
  const uint4* const partial_u4 = reinterpret_cast<const uint4*>(partial_c);
  uint4 raw_own = __ldg(partial_u4 + row_u4_off);
  if (a.row_scales != nullptr) {
    const float sc =
        __ldg(a.row_scales + row_off + row) * a.inv_residual_scale;
    raw_own = df_scale_u4(raw_own, sc);
  }

  uint32_t* const ctrl = reinterpret_cast<uint32_t*>(
      a.ar_self + kDfPushEpochOff +
      static_cast<size_t>(chunk) * kDfPushCtrlStride);
  const uint32_t slot = ll_ld_vol_u32(&ctrl[0]) & 3u;
  const size_t slot_base = static_cast<size_t>(slot) * kDfPushSlotBytes;
  const size_t own_off = slot_base + static_cast<size_t>(rk) * kDfPushRankBytes;

  // 1. Push sentinel-escaped own 16B packet to 3 remote peers (1 full row/CTA).
  const uint4 own_v = df_escape_sentinel_u4(raw_own);
  ll_st_vol_u4(reinterpret_cast<uint4*>(b_p0 + own_off) + row_u4_off, own_v);
  ll_st_vol_u4(reinterpret_cast<uint4*>(b_p1 + own_off) + row_u4_off, own_v);
  ll_st_vol_u4(reinterpret_cast<uint4*>(b_p2 + own_off) + row_u4_off, own_v);

  // 2. Overlap local HBM/L2 loads with 1-way NVLink flight (sentinel clears
  //    deferred off critical path after out_norm!).
  const int32_t pos = row & (a.block_size - 1);
  const int32_t grp = tid >> 1;
  const uint4* const base_u4 = reinterpret_cast<const uint4*>(a.base);
  const uint4 bv0 = __ldg(base_u4 + tid);
  const half2 d0 = __half2half2(__ldg(delta_c + row * a.d_stride0 + grp));

  uint4 own_prev = make_uint4(0u, 0u, 0u, 0u);
  uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
  half2 d1 = __float2half2_rn(0.0f);
  const int32_t prev_u4_off = (row - 1) * 256 + tid;
  if (pos >= 1) {
    uint4 raw_prev = __ldg(partial_u4 + prev_u4_off);
    if (a.row_scales != nullptr) {
      const float sc_prev =
          __ldg(a.row_scales + row_off + row - 1) * a.inv_residual_scale;
      raw_prev = df_scale_u4(raw_prev, sc_prev);
    }
    own_prev = df_escape_sentinel_u4(raw_prev);
    bv1 = __ldg(base_u4 + 256 + tid);
    d1 = __half2half2(__ldg(delta_c + row * a.d_stride0 + a.d_stride1 + grp));
  }

  const float4* const r_f4 = reinterpret_cast<const float4*>(
      residual_c + static_cast<int64_t>(row) * 2048);
  const float4 r0_f4 = __ldg(r_f4 + tid * 2);
  const float4 r1_f4 = __ldg(r_f4 + tid * 2 + 1);
  const uint4 wh_u4 = __ldg(reinterpret_cast<const uint4*>(a.norm_weight) + tid);

  // 3. Two-stage 3-way NVLink poll + canonical (0, 1, 2, 3) FP16 reduction
  //    + Grouped Conv (taps=2, group_size=16).
  const uint4* const in_p0 = reinterpret_cast<const uint4*>(
      self_buf + slot_base + static_cast<size_t>(p0) * kDfPushRankBytes);
  const uint4* const in_p1 = reinterpret_cast<const uint4*>(
      self_buf + slot_base + static_cast<size_t>(p1) * kDfPushRankBytes);
  const uint4* const in_p2 = reinterpret_cast<const uint4*>(
      self_buf + slot_base + static_cast<size_t>(p2) * kDfPushRankBytes);

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q2 = make_uint4(0u, 0u, 0u, 0u);
  df_poll3_u4(in_p0, in_p1, in_p2, row_u4_off, q0, q1, q2);
  const uint4 xv0 = df_reduce_canon(rk, own_v, q0, q1, q2);

  half2 acc0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.x), d0),
                       *reinterpret_cast<const half2*>(&xv0.x));
  half2 acc1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.y), d0),
                       *reinterpret_cast<const half2*>(&xv0.y));
  half2 acc2 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.z), d0),
                       *reinterpret_cast<const half2*>(&xv0.z));
  half2 acc3 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.w), d0),
                       *reinterpret_cast<const half2*>(&xv0.w));

  if (pos >= 1) {
    df_poll3_u4(in_p0, in_p1, in_p2, prev_u4_off, q0, q1, q2);
    const uint4 xv1 = df_reduce_canon(rk, own_prev, q0, q1, q2);
    acc0 = __hadd2(acc0,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.x), d1),
                           *reinterpret_cast<const half2*>(&xv1.x)));
    acc1 = __hadd2(acc1,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.y), d1),
                           *reinterpret_cast<const half2*>(&xv1.y)));
    acc2 = __hadd2(acc2,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.z), d1),
                           *reinterpret_cast<const half2*>(&xv1.z)));
    acc3 = __hadd2(acc3,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.w), d1),
                           *reinterpret_cast<const half2*>(&xv1.w)));
  }

  // 4. BF16-RNE Residual add + intra-CTA 8-warp SMEM RMSNorm (zero grid bar!).
  const float2 f0 = __half22float2(acc0);
  const float2 f1 = __half22float2(acc1);
  const float2 f2 = __half22float2(acc2);
  const float2 f3 = __half22float2(acc3);

  const float v0 = df_bf16_rne(f0.x * a.residual_scale + r0_f4.x);
  const float v1 = df_bf16_rne(f0.y * a.residual_scale + r0_f4.y);
  const float v2 = df_bf16_rne(f1.x * a.residual_scale + r0_f4.z);
  const float v3 = df_bf16_rne(f1.y * a.residual_scale + r0_f4.w);
  const float v4 = df_bf16_rne(f2.x * a.residual_scale + r1_f4.x);
  const float v5 = df_bf16_rne(f2.y * a.residual_scale + r1_f4.y);
  const float v6 = df_bf16_rne(f3.x * a.residual_scale + r1_f4.z);
  const float v7 = df_bf16_rne(f3.y * a.residual_scale + r1_f4.w);

  float4* const ro_f4 =
      reinterpret_cast<float4*>(out_res_c + static_cast<int64_t>(row) * 2048);
  ro_f4[tid * 2] = make_float4(v0, v1, v2, v3);
  ro_f4[tid * 2 + 1] = make_float4(v4, v5, v6, v7);

  float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
             fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);

  __shared__ float s_wsq[8];
  if (lane == 0) {
    s_wsq[warp] = sq;
  }
  __syncthreads();
  const float total_sq =
      ((((((s_wsq[0] + s_wsq[1]) + s_wsq[2]) + s_wsq[3]) + s_wsq[4]) +
        s_wsq[5]) +
       s_wsq[6]) +
      s_wsq[7];
  const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + a.eps);

  const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wh_u4.x));
  const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wh_u4.y));
  const float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wh_u4.z));
  const float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wh_u4.w));

  const half2 o01 = __floats2half2_rn(
      df_bf16_rne((v0 * inv_rms) * df_bf16_rne(w01.x)),
      df_bf16_rne((v1 * inv_rms) * df_bf16_rne(w01.y)));
  const half2 o23 = __floats2half2_rn(
      df_bf16_rne((v2 * inv_rms) * df_bf16_rne(w23.x)),
      df_bf16_rne((v3 * inv_rms) * df_bf16_rne(w23.y)));
  const half2 o45 = __floats2half2_rn(
      df_bf16_rne((v4 * inv_rms) * df_bf16_rne(w45.x)),
      df_bf16_rne((v5 * inv_rms) * df_bf16_rne(w45.y)));
  const half2 o67 = __floats2half2_rn(
      df_bf16_rne((v6 * inv_rms) * df_bf16_rne(w67.x)),
      df_bf16_rne((v7 * inv_rms) * df_bf16_rne(w67.y)));

  uint4 out_u4;
  out_u4.x = *reinterpret_cast<const uint32_t*>(&o01);
  out_u4.y = *reinterpret_cast<const uint32_t*>(&o23);
  out_u4.z = *reinterpret_cast<const uint32_t*>(&o45);
  out_u4.w = *reinterpret_cast<const uint32_t*>(&o67);
  reinterpret_cast<uint4*>(out_norm_c + static_cast<int64_t>(row) * 2048)[tid] =
      out_u4;

  // 5. Defer 2-ahead sentinel clear off the RMSNorm critical path via
  //    L2-coherent st.cg + lock-free last-CTA epoch commit!
  const uint4 empty_v =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  const size_t clr_base =
      static_cast<size_t>((slot + 2u) & 3u) * kDfPushSlotBytes;
  ll_st_cg_u4(
      reinterpret_cast<uint4*>(self_buf + clr_base +
                               static_cast<size_t>(p0) * kDfPushRankBytes) +
          row_u4_off,
      empty_v);
  ll_st_cg_u4(
      reinterpret_cast<uint4*>(self_buf + clr_base +
                               static_cast<size_t>(p1) * kDfPushRankBytes) +
          row_u4_off,
      empty_v);
  ll_st_cg_u4(
      reinterpret_cast<uint4*>(self_buf + clr_base +
                               static_cast<size_t>(p2) * kDfPushRankBytes) +
          row_u4_off,
      empty_v);

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&ctrl[16], 1u) == 7u) {
      ll_st_vol_u32(&ctrl[16], 0u);
      ll_st_vol_u32(&ctrl[0], (slot + 1u) & 3u);
      __threadfence();
    }
  }
}

}  // namespace

// ============================================================================
// Public C ABI Exports (Temporarily declared in qwen4_moe.rs; Coordinator
// consolidates into comm.h/ffi.rs at merge)
// ============================================================================

namespace onecat::comm {

OnecatStatus p2p_ll_get_top1_bufs(void* handle, void* out_bufs) {
  if (handle == nullptr || out_bufs == nullptr) {
    onecat::detail::set_last_error("p2p_ll_get_top1_bufs: null arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const auto* h = static_cast<const Tp4LlRankHandle*>(handle);
  const auto* g = h->group.get();
  auto* dst = static_cast<Tp4Top1BufsPod*>(out_bufs);
  dst->rank = h->rank;
  dst->device_id = h->device_id;
  for (int r = 0; r < kTp4; ++r) {
    dst->top1[r] = g->top1[r];
  }
  dst->top1_seq = g->top1_seq[h->rank];
  return ONECAT_OK;
}

}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_p2p_ll_init(OnecatComm comm, void** out_handle) {
  if (comm == nullptr || out_handle == nullptr) {
    onecat::detail::set_last_error("onecat_p2p_ll_init: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_handle = nullptr;
  auto* impl = reinterpret_cast<OnecatCommImpl*>(comm);
  if (impl->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      (impl->cap_flags & ONECAT_COMM_CAP_P2P_LL) == 0u ||
      impl->world_size != kTp4 ||
      impl->rank < 0 || impl->rank >= kTp4 || impl->p2p_group == nullptr) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const void* key = impl->p2p_group.get();
  std::shared_ptr<Tp4LlGroup> group;
  {
    std::lock_guard<std::mutex> lk(g_ll_registry_mu);
    auto& slot = g_ll_registry[key];
    if (!slot) {
      slot = std::make_shared<Tp4LlGroup>();
      slot->key = key;
    }
    group = slot;
  }

  const int32_t rk = impl->rank;
  const int32_t dev = impl->device_id;

  // Allocate this rank's own NVLink P2P + scratch buffers on its own device.
  uint4* p_ar = nullptr;
  uint4* p_lora = nullptr;
  uint4* p_hb = nullptr;
  unsigned char* p_df = nullptr;
  uint4* p_top1 = nullptr;
  float* p_sq = nullptr;
  float* p_dpart = nullptr;
  uint32_t* p_bar = nullptr;
  uint32_t* p_seq = nullptr;
  uint32_t* p_tseq = nullptr;

  bool need_alloc = false;
  {
    std::lock_guard<std::mutex> lk(group->mu);
    if (!group->rank_ready[rk]) {
      need_alloc = true;
    }
    group->ref_count += 1;
  }

  if (need_alloc) {
    onecat::detail::ScopedDevice guard(dev);
    if (guard.err != cudaSuccess) {
      return onecat::detail::check_cuda(guard.err, "onecat_p2p_ll_init(dev)");
    }
    auto cleanup_local = [&]() {
      if (p_ar) cudaFree(p_ar);
      if (p_lora) cudaFree(p_lora);
      if (p_hb) cudaFree(p_hb);
      if (p_df) cudaFree(p_df);
      if (p_top1) cudaFree(p_top1);
      if (p_sq) cudaFree(p_sq);
      if (p_dpart) cudaFree(p_dpart);
      if (p_bar) cudaFree(p_bar);
      if (p_seq) cudaFree(p_seq);
      if (p_tseq) cudaFree(p_tseq);
    };
    auto chk = [&](cudaError_t e, const char* ctx) -> bool {
      if (e != cudaSuccess) {
        cleanup_local();
        onecat::detail::check_cuda(e, ctx);
        return false;
      }
      return true;
    };
    if (!chk(cudaMalloc(&p_ar, kArTotalBytes), "ll_alloc(ar)") ||
        !chk(cudaMemset(p_ar, 0x7f, kArTotalBytes), "ll_init(ar)") ||
        !chk(cudaMalloc(&p_lora, kLoraTotalBytes), "ll_alloc(lora)") ||
        !chk(cudaMemset(p_lora, 0x7f, kLoraTotalBytes), "ll_init(lora)") ||
        !chk(cudaMalloc(&p_hb, kHbTotalBytes), "ll_alloc(hb)") ||
        !chk(cudaMemset(p_hb, 0x7f, kHbTotalBytes), "ll_init(hb)") ||
        !chk(cudaMalloc(&p_df, kDfPushTotalBytes), "ll_alloc(dflash_ar)") ||
        !chk(cudaMemset(p_df, 0x7f, kDfPushEpochOff), "ll_init(dflash_ar)") ||
        !chk(cudaMemset(p_df + kDfPushEpochOff, 0, kDfPushCtrlBytes),
             "ll_init(dflash_ctrl)") ||
        !chk(cudaMalloc(&p_top1, kTop1TotalBytes), "ll_alloc(top1)") ||
        !chk(cudaMemset(p_top1, 0, kTop1TotalBytes), "ll_init(top1)") ||
        !chk(cudaMalloc(&p_sq, kSqBytes), "ll_alloc(sq)") ||
        !chk(cudaMemset(p_sq, 0, kSqBytes), "ll_init(sq)") ||
        !chk(cudaMalloc(&p_dpart, kDpartBytes), "ll_alloc(dpart)") ||
        !chk(cudaMemset(p_dpart, 0, kDpartBytes), "ll_init(dpart)") ||
        !chk(cudaMalloc(&p_bar, kBarBytes), "ll_alloc(bar)") ||
        !chk(cudaMemset(p_bar, 0, kBarBytes), "ll_init(bar)") ||
        !chk(cudaMalloc(&p_seq, kSeqBytes), "ll_alloc(seq)") ||
        !chk(cudaMemset(p_seq, 0, kSeqBytes), "ll_init(seq)") ||
        !chk(cudaMalloc(&p_tseq, kSeqBytes), "ll_alloc(top1_seq)") ||
        !chk(cudaMemset(p_tseq, 0, kSeqBytes), "ll_init(top1_seq)") ||
        !chk(cudaDeviceSynchronize(), "ll_init(sync)")) {
      std::lock_guard<std::mutex> lk(group->mu);
      group->ref_count -= 1;
      return ONECAT_ERR_CUDA;
    }

    // Eagerly force-load P2P-LL CUDA kernels on this rank's device so CUDA 12
    // lazy module loading never acquires libcudart's global lock while another
    // concurrent comm group is spin-waiting on NVLink.
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, p2p_ll_top1x_tp4_kernel);
    (void)cudaFuncGetAttributes(&attr, dflash_ar_conv_rmsnorm_h2048_tp4_kernel);
    (void)cudaGetLastError();

    std::unique_lock<std::mutex> lk(group->mu);
    if (!group->rank_ready[rk]) {
      group->device_ids[rk] = dev;
      group->ar[rk] = p_ar;
      group->lora[rk] = p_lora;
      group->hb[rk] = p_hb;
      group->dflash_ar[rk] = p_df;
      group->top1[rk] = p_top1;
      group->sq[rk] = p_sq;
      group->dpart[rk] = p_dpart;
      group->bar[rk] = p_bar;
      group->seq[rk] = p_seq;
      group->top1_seq[rk] = p_tseq;
      group->rank_ready[rk] = true;
      group->ready_count += 1;
      group->cv.notify_all();
    } else {
      lk.unlock();
      cleanup_local();
      lk.lock();
    }
    group->cv.wait(lk, [&]() { return group->ready_count == kTp4; });
  } else {
    std::unique_lock<std::mutex> lk(group->mu);
    group->cv.wait(lk, [&]() { return group->ready_count == kTp4; });
  }

  auto* h = new Tp4LlRankHandle{group, rk, dev};
  *out_handle = h;
  return ONECAT_OK;
}

void onecat_p2p_ll_release(void* handle) {
  if (handle == nullptr) return;
  auto* h = static_cast<Tp4LlRankHandle*>(handle);
  auto group = h->group;
  delete h;
  if (!group) return;

  bool do_free = false;
  const void* key = group->key;
  {
    std::lock_guard<std::mutex> lk(group->mu);
    group->ref_count -= 1;
    if (group->ref_count <= 0) {
      do_free = true;
    }
  }
  if (do_free) {
    {
      std::lock_guard<std::mutex> lk(g_ll_registry_mu);
      auto it = g_ll_registry.find(key);
      if (it != g_ll_registry.end() && it->second.get() == group.get()) {
        g_ll_registry.erase(it);
      }
    }
    std::lock_guard<std::mutex> lk(group->mu);
    group->free_all_locked();
  }
}

OnecatStatus onecat_p2p_ll_get_bufs(void* handle, void* out_bufs) {
  if (handle == nullptr || out_bufs == nullptr) {
    onecat::detail::set_last_error("onecat_p2p_ll_get_bufs: null arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const auto* h = static_cast<const Tp4LlRankHandle*>(handle);
  const auto* g = h->group.get();
  auto* dst = static_cast<Tp4HcxBufsPod*>(out_bufs);
  dst->rank = h->rank;
  dst->device_id = h->device_id;
  for (int r = 0; r < kTp4; ++r) {
    dst->ar[r] = g->ar[r];
    dst->lora[r] = g->lora[r];
    dst->hb[r] = g->hb[r];
  }
  dst->sq = g->sq[h->rank];
  dst->dpart = g->dpart[h->rank];
  dst->bar = g->bar[h->rank];
  dst->seq = g->seq[h->rank];
  return ONECAT_OK;
}

OnecatStatus onecat_p2p_ll_top1x(void* handle,
                                 const void* local_vals_or_packed,
                                 const int32_t* local_ids,
                                 int32_t* out_ids, void* out_gather_packed,
                                 int32_t num_rows, OnecatStream stream) {
  if (handle == nullptr || local_vals_or_packed == nullptr || num_rows < 0 ||
      num_rows > kTop1MaxRows) {
    onecat::detail::set_last_error("onecat_p2p_ll_top1x: invalid argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) return ONECAT_OK;

  const auto* h = static_cast<const Tp4LlRankHandle*>(handle);
  const auto* g = h->group.get();
  onecat::detail::ScopedDevice dev_guard(h->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_p2p_ll_top1x");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int32_t rk = h->rank;
  Top1xArgs args{};
  args.local_vals_or_packed = local_vals_or_packed;
  args.local_ids = local_ids;
  args.out_ids = out_ids;
  args.out_gather_packed = static_cast<uint2*>(out_gather_packed);
  args.buf_self = g->top1[rk];
  args.buf_p0 = g->top1[rk ^ 1];
  args.buf_p1 = g->top1[rk ^ 2];
  args.buf_p2 = g->top1[rk ^ 3];
  args.seq_ptr = g->top1_seq[rk];
  args.rank = rk;
  args.num_rows = num_rows;

  const uint32_t threads =
      (num_rows <= 64) ? 64u : ((num_rows <= 256) ? 256u : 512u);
  p2p_ll_top1x_tp4_kernel<<<1u, threads, 0, cu_stream>>>(args);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_p2p_ll_top1x");
}

OnecatStatus onecat_p2p_ll_ar_conv_rmsnorm(
    void* handle, const OnecatP2pArConvRmsNormDesc* desc, OnecatStream stream) {
  if (handle == nullptr || desc == nullptr || desc->partial == nullptr ||
      desc->delta == nullptr || desc->base == nullptr ||
      desc->residual_f32 == nullptr || desc->norm_weight == nullptr ||
      desc->out_norm == nullptr || desc->out_res_f32 == nullptr ||
      desc->num_tokens < 0 || (desc->num_tokens % 8) != 0 ||
      desc->block_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_p2p_ll_ar_conv_rmsnorm: invalid argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((8 % desc->block_size) != 0) {
    onecat::detail::set_last_error(
        "onecat_p2p_ll_ar_conv_rmsnorm: fast P2P-LL mailbox requires block_size "
        "dividing 8");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  if (hidden_size != 2048) {
    onecat::detail::set_last_error(
        "onecat_p2p_ll_ar_conv_rmsnorm: fast P2P-LL mailbox requires hidden_size==2048");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t num_tokens = desc->num_tokens;
  if (num_tokens == 0) return ONECAT_OK;

  const void* partial = desc->partial;
  const void* delta = desc->delta;
  const void* base = desc->base;
  const void* residual_f32 = desc->residual_f32;
  const void* norm_weight = desc->norm_weight;
  const void* row_scales = desc->row_scales;
  void* out_norm = desc->out_norm;
  void* out_res_f32 = desc->out_res_f32;
  const int32_t block_size = desc->block_size;
  const int32_t d_stride0 = desc->d_stride0;
  const int32_t d_stride1 = desc->d_stride1;
  const float residual_scale = desc->residual_scale;
  const float eps = desc->eps;

  const auto* h = static_cast<const Tp4LlRankHandle*>(handle);
  const auto* g = h->group.get();
  onecat::detail::ScopedDevice dev_guard(h->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_p2p_ll_ar_conv_rmsnorm");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int32_t rk = h->rank;
  const int32_t total_chunks = num_tokens / 8;
  for (int32_t c0 = 0; c0 < total_chunks; c0 += kDfPushMaxChunks) {
    const int32_t cur_chunks =
        (total_chunks - c0 < kDfPushMaxChunks) ? (total_chunks - c0) : kDfPushMaxChunks;
    const int64_t row_off = static_cast<int64_t>(c0) * 8;
    DFlashArConvNormArgs args{};
    args.out_norm = static_cast<half*>(out_norm) + row_off * 2048;
    args.out_res = static_cast<float*>(out_res_f32) + row_off * 2048;
    args.partial = static_cast<const half*>(partial) + row_off * 2048;
    args.delta = static_cast<const half*>(delta) + row_off * d_stride0;
    args.base = static_cast<const half*>(base);
    args.residual = static_cast<const float*>(residual_f32) + row_off * 2048;
    args.norm_weight = static_cast<const half*>(norm_weight);
    args.row_scales = (row_scales != nullptr)
                          ? (static_cast<const float*>(row_scales) + row_off)
                          : nullptr;
    args.ar_self = g->dflash_ar[rk];
    args.ar_p0 = g->dflash_ar[rk ^ 1];
    args.ar_p1 = g->dflash_ar[rk ^ 2];
    args.ar_p2 = g->dflash_ar[rk ^ 3];
    args.rank = rk;
    args.block_size = block_size;
    args.d_stride0 = d_stride0;
    args.d_stride1 = d_stride1;
    args.residual_scale = residual_scale;
    args.inv_residual_scale = (residual_scale != 0.0f) ? (1.0f / residual_scale) : 1.0f;
    args.eps = eps;

    const dim3 grid(8u, static_cast<unsigned int>(cur_chunks), 1u);
    dflash_ar_conv_rmsnorm_h2048_tp4_kernel<<<grid, 256u, 0, cu_stream>>>(args);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_p2p_ll_ar_conv_rmsnorm");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // extern "C"
