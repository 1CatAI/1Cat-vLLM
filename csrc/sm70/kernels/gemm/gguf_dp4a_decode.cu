// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Full 15-Format Native GGUF SM70 Kernels:
//   - onecat_gguf_quantize_q8_1  (FP16 -> 36B Q8_1 activation blocks)
//   - onecat_dequant_gguf_to_fp16 (15-format raw GGML -> FP16)
//   - onecat_gemm_gguf            (M=1 fused SMEM Q8_1 + adaptive Split-K +
//                                  2-group pipelined __dp4a; M<=16 warp __dp4a;
//                                  M>16 tile-dequant cuBLAS)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().
// Zero local/stack memory spill (lmem == 0B), regs <= 128 on all kernels.

#include "../common/sm70_common.cuh"
#include "gguf_blocks_iq.cuh"
#include "gguf_blocks_q.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::gguf::BlockQ8_1;
using onecat::sm70::gguf::GgufFormat;
using onecat::sm70::gguf::apply_sign_mask4;
using onecat::sm70::gguf::expand_parity_sign8;
using onecat::sm70::gguf::ggml_row_bytes;
using onecat::sm70::gguf::ggml_type_block_elems;
using onecat::sm70::gguf::ggml_type_supported;
using onecat::sm70::gguf::iq1s_grid_gpu;
using onecat::sm70::gguf::iq2s_grid;
using onecat::sm70::gguf::iq2xs_grid;
using onecat::sm70::gguf::iq2xxs_grid;
using onecat::sm70::gguf::iq3s_grid;
using onecat::sm70::gguf::iq3xxs_grid;
using onecat::sm70::gguf::iq4nl_lookup_8;
using onecat::sm70::gguf::load_half2_b4;
using onecat::sm70::gguf::load_half_b2;
using onecat::sm70::gguf::load_u16_b2;
using onecat::sm70::gguf::load_u32_b2;
using onecat::sm70::gguf::load_u32_b4;
using onecat::sm70::gguf::unpack_k4_scale_min;
using onecat::sm70::gguf::unpack_q3_scale;

constexpr int kMaxSmemQ8Groups = 256;  // 256 * 36B = 9 KiB per Split-K slice.

// ============================================================================
// 1. Unified FP16 -> Q8_1 Activation Quantizer (32 elems -> 36B BlockQ8_1)
// ============================================================================

static __device__ __forceinline__ void quantize_one_group_q8_1(
    const half* __restrict__ input_fp16, size_t g, BlockQ8_1* dst, int lane) {
  const float val = __half2float(__ldg(input_fp16 + g * 32u + lane));
  const float amax = warp_reduce_max(fabsf(val));
  const float sum = warp_reduce_sum(val);
  const float d = amax / 127.0f;
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int q = (amax > 0.0f) ? __float2int_rn(val * inv_d) : 0;
  q = max(-127, min(127, q));
  dst->qs[lane] = static_cast<int8_t>(q);
  if (lane == 0) dst->ds = __floats2half2_rn(d, sum);
}

template <int kThreads>
__global__ __launch_bounds__(kThreads, 4) void gguf_quantize_q8_1_kernel(
    const half* __restrict__ input_fp16, BlockQ8_1* __restrict__ out_q8_1,
    size_t total_groups) {
  const int lane = threadIdx.x & 31;
  const int warp_in_cta = threadIdx.x >> 5;
  constexpr int kWarpsPerCta = kThreads >> 5;
  const size_t stride = static_cast<size_t>(gridDim.x) * kWarpsPerCta;
  for (size_t g = static_cast<size_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
       g < total_groups; g += stride) {
    quantize_one_group_q8_1(input_fp16, g, out_q8_1 + g, lane);
  }
}

// ============================================================================
// 2. Native 15-Format GGUF -> FP16 Dequantization Kernel
// ============================================================================

template <OnecatGgmlType Type>
__global__ __launch_bounds__(256, 4) void gguf_dequant_to_fp16_kernel(
    const uint8_t* __restrict__ weight, half* __restrict__ out_fp16,
    size_t total_blocks) {
  using Fmt = GgufFormat<Type>;
  const int lane = threadIdx.x & 31;
  const int warp_in_cta = threadIdx.x >> 5;
  const int warps_per_cta = blockDim.x >> 5;
  const size_t stride = static_cast<size_t>(gridDim.x) * warps_per_cta;
  for (size_t blk =
           static_cast<size_t>(blockIdx.x) * warps_per_cta + warp_in_cta;
       blk < total_blocks; blk += stride) {
    Fmt::dequant_block_warp(
        weight + blk * static_cast<size_t>(Fmt::kBlockBytes),
        out_fp16 + blk * static_cast<size_t>(Fmt::kBlockElems), lane);
  }
}

template <OnecatGgmlType Type>
OnecatStatus launch_dequant_typed(const void* weight, void* out_fp16, int32_t n,
                                  int32_t k, cudaStream_t cu_stream) {
  using Fmt = GgufFormat<Type>;
  const size_t total_blocks =
      static_cast<size_t>(n) * static_cast<size_t>(k / Fmt::kBlockElems);
  const int grid = static_cast<int>(
      std::min<size_t>(ceil_div<size_t>(total_blocks, 8u), 65535u));
  gguf_dequant_to_fp16_kernel<Type><<<grid, 256, 0, cu_stream>>>(
      static_cast<const uint8_t*>(weight), static_cast<half*>(out_fp16),
      total_blocks);
  return check_kernel_launch("gguf_dequant_to_fp16_kernel");
}

// ============================================================================
// 3. Fast Vectorized SMEM Codebook Loaders (Zero Barrier; Caller Syncs Once)
// ============================================================================

template <int kEntries>
static __device__ __forceinline__ void copy_u64_book_split(
    const uint64_t* src, uint32_t* s_book) {
  const auto* src2 = reinterpret_cast<const uint2*>(src);
  for (int i = threadIdx.x; i < kEntries; i += blockDim.x) {
    const uint2 g = __ldg(src2 + i);
    s_book[i] = g.x;
    s_book[kEntries + i] = g.y;
  }
}

template <int kWords>
static __device__ __forceinline__ void copy_u32_book_vec4(
    const uint32_t* src, uint32_t* s_book) {
  if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(s_book)) &
       15u) == 0u) {
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    auto* dst4 = reinterpret_cast<uint4*>(s_book);
    for (int i = threadIdx.x; i < (kWords >> 2); i += blockDim.x) {
      dst4[i] = __ldg(src4 + i);
    }
  } else {
    for (int i = threadIdx.x; i < kWords; i += blockDim.x) {
      s_book[i] = __ldg(src + i);
    }
  }
}

template <OnecatGgmlType Type>
static __device__ __forceinline__ void load_smem_book_nosync(uint32_t* s_book) {
  if constexpr (Type == ONECAT_GGML_IQ2_XXS) {
    copy_u64_book_split<256>(iq2xxs_grid, s_book);
  } else if constexpr (Type == ONECAT_GGML_IQ2_XS) {
    copy_u64_book_split<512>(iq2xs_grid, s_book);
  } else if constexpr (Type == ONECAT_GGML_IQ2_S) {
    copy_u64_book_split<1024>(iq2s_grid, s_book);
  } else if constexpr (Type == ONECAT_GGML_IQ3_XXS) {
    copy_u32_book_vec4<256>(iq3xxs_grid, s_book);
  } else if constexpr (Type == ONECAT_GGML_IQ3_S) {
    copy_u32_book_vec4<512>(iq3s_grid, s_book);
  } else if constexpr (Type == ONECAT_GGML_IQ1_M) {
    copy_u32_book_vec4<2048>(iq1s_grid_gpu, s_book);
  } else {
    (void)s_book;
  }
}

// ============================================================================
// 4. M=1 SMEM-Activation __dp4a Decoders (0 Bank Conflicts, 2-Group Prefetch)
// ============================================================================

static __device__ __forceinline__ int smem_q8_word(const BlockQ8_1* x, int i) {
  return reinterpret_cast<const int*>(x->qs)[i];
}

static __device__ __forceinline__ uint32_t load_u32_fast_b2(const uint8_t* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    return __ldg(reinterpret_cast<const uint32_t*>(p));
  }
  return load_u32_b2(p);
}

// Loads 8 contiguous bytes at 2B-aligned `p` where `[p-2, p+10)` is in-block.
static __device__ __forceinline__ void load_u32x2_inblock_b2(
    const uint8_t* p, uint32_t& lo, uint32_t& hi) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    const auto* p4 = reinterpret_cast<const uint32_t*>(p);
    lo = __ldg(p4);
    hi = __ldg(p4 + 1);
  } else {
    const auto* p4 = reinterpret_cast<const uint32_t*>(p - 2);
    const uint32_t w0 = __ldg(p4);
    const uint32_t w1 = __ldg(p4 + 1);
    const uint32_t w2 = __ldg(p4 + 2);
    lo = __funnelshift_r(w0, w1, 16);
    hi = __funnelshift_r(w1, w2, 16);
  }
}

template <OnecatGgmlType Type>
struct IqRawGroup {
  static constexpr bool kPipelined = false;
};

template <>
struct IqRawGroup<ONECAT_GGML_IQ2_XXS> {
  static constexpr bool kPipelined = true;
  uint32_t q_idx, aux32;
  half d;

  static __device__ __forceinline__ IqRawGroup load(const uint8_t* row, int g) {
    const uint8_t* b = row + static_cast<size_t>(g >> 3) * 66u;
    const int sub = g & 7;
    return {load_u32_fast_b2(b + 2 + 8 * sub),
            load_u32_fast_b2(b + 6 + 8 * sub), load_half_b2(b)};
  }

  __device__ __forceinline__ float eval(const BlockQ8_1* x,
                                        const uint32_t* s_book) const {
    int s = 0;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
      const uint32_t idx = (q_idx >> (8 * il)) & 0xFFu;
      const uint32_t sgn = expand_parity_sign8(aux32 >> (7 * il));
      s = __dp4a(static_cast<int>(apply_sign_mask4(s_book[idx], sgn)),
                 smem_q8_word(x, 2 * il), s);
      s = __dp4a(static_cast<int>(apply_sign_mask4(s_book[256 + idx], sgn >> 4)),
                 smem_q8_word(x, 2 * il + 1), s);
    }
    const float d_scale = __half2float(d) *
                          static_cast<float>(1 + 2 * static_cast<int>(aux32 >> 28)) *
                          0.125f;
    return d_scale * __low2float(x->ds) * static_cast<float>(s);
  }
};

template <>
struct IqRawGroup<ONECAT_GGML_IQ2_XS> {
  static constexpr bool kPipelined = true;
  uint32_t q_lo, q_hi;
  uint8_t sc_b;
  half d;

  static __device__ __forceinline__ IqRawGroup load(const uint8_t* row, int g) {
    const uint8_t* b = row + static_cast<size_t>(g >> 3) * 74u;
    const int sub = g & 7;
    uint32_t lo, hi;
    load_u32x2_inblock_b2(b + 2 + 8 * sub, lo, hi);
    return {lo, hi, __ldg(b + 66 + sub), load_half_b2(b)};
  }

  __device__ __forceinline__ float eval(const BlockQ8_1* x,
                                        const uint32_t* s_book) const {
    int tot = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t qw = (h == 0) ? q_lo : q_hi;
      const int mult = 1 + 2 * static_cast<int>((h == 0) ? (sc_b & 0x0Fu) : (sc_b >> 4));
      int s = 0;
#pragma unroll
      for (int il = 0; il < 2; ++il) {
        const uint32_t q16 = (qw >> (16 * il)) & 0xFFFFu;
        const uint32_t idx = q16 & 511u;
        const uint32_t sgn = expand_parity_sign8(q16 >> 9);
        s = __dp4a(static_cast<int>(apply_sign_mask4(s_book[idx], sgn)),
                   smem_q8_word(x, 4 * h + 2 * il), s);
        s = __dp4a(static_cast<int>(apply_sign_mask4(s_book[512 + idx], sgn >> 4)),
                   smem_q8_word(x, 4 * h + 2 * il + 1), s);
      }
      tot += s * mult;
    }
    return (__half2float(d) * 0.125f) * __low2float(x->ds) * static_cast<float>(tot);
  }
};

template <>
struct IqRawGroup<ONECAT_GGML_IQ3_XXS> {
  static constexpr bool kPipelined = true;
  uint32_t q_lo, q_hi, aux32;
  half d;

  static __device__ __forceinline__ IqRawGroup load(const uint8_t* row, int g) {
    const uint8_t* b = row + static_cast<size_t>(g >> 3) * 98u;
    const int sub = g & 7;
    uint32_t lo, hi;
    load_u32x2_inblock_b2(b + 2 + 8 * sub, lo, hi);
    return {lo, hi, load_u32_fast_b2(b + 66 + 4 * sub), load_half_b2(b)};
  }

  __device__ __forceinline__ float eval(const BlockQ8_1* x,
                                        const uint32_t* s_book) const {
    int s = 0;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
      const uint32_t qw = (il < 2) ? q_lo : q_hi;
      const int sh = (il & 1) * 16;
      const uint32_t idx0 = (qw >> sh) & 0xFFu;
      const uint32_t idx1 = (qw >> (sh + 8)) & 0xFFu;
      const uint32_t sgn = expand_parity_sign8(aux32 >> (7 * il));
      s = __dp4a(static_cast<int>(apply_sign_mask4(s_book[idx0], sgn)),
                 smem_q8_word(x, 2 * il), s);
      s = __dp4a(static_cast<int>(apply_sign_mask4(s_book[idx1], sgn >> 4)),
                 smem_q8_word(x, 2 * il + 1), s);
    }
    const float d_scale = __half2float(d) *
                          static_cast<float>(1 + 2 * static_cast<int>(aux32 >> 28)) *
                          0.25f;
    return d_scale * __low2float(x->ds) * static_cast<float>(s);
  }
};

template <>
struct IqRawGroup<ONECAT_GGML_IQ3_S> {
  static constexpr bool kPipelined = true;
  uint32_t q_lo, q_hi, qh, signs;
  uint8_t ls_nib;
  half d;

  static __device__ __forceinline__ IqRawGroup load(const uint8_t* row, int g) {
    const uint8_t* b = row + static_cast<size_t>(g >> 3) * 110u;
    const int sub = g & 7;
    uint32_t lo, hi;
    load_u32x2_inblock_b2(b + 2 + 8 * sub, lo, hi);
    const uint32_t qh_v = static_cast<uint32_t>(__ldg(b + 66 + sub));
    const uint32_t sgn_v = load_u32_fast_b2(b + 74 + 4 * sub);
    const uint8_t ls_v = static_cast<uint8_t>(
        (__ldg(b + 106 + (sub >> 1)) >> (4 * (sub & 1))) & 0x0Fu);
    return {lo, hi, qh_v, sgn_v, ls_v, load_half_b2(b)};
  }

  __device__ __forceinline__ float eval(const BlockQ8_1* x,
                                        const uint32_t* s_book) const {
    int s = 0;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
      const uint32_t qw = (il < 2) ? q_lo : q_hi;
      const int sh = (il & 1) * 16;
      const uint32_t idx0 = ((qw >> sh) & 0xFFu) | (((qh >> (2 * il)) & 1u) << 8);
      const uint32_t idx1 =
          ((qw >> (sh + 8)) & 0xFFu) | (((qh >> (2 * il + 1)) & 1u) << 8);
      const uint32_t sgn = (signs >> (8 * il)) & 0xFFu;
      s = __dp4a(static_cast<int>(apply_sign_mask4(s_book[idx0], sgn)),
                 smem_q8_word(x, 2 * il), s);
      s = __dp4a(static_cast<int>(apply_sign_mask4(s_book[idx1], sgn >> 4)),
                 smem_q8_word(x, 2 * il + 1), s);
    }
    const float d_scale =
        __half2float(d) * static_cast<float>(1 + 2 * static_cast<int>(ls_nib));
    return d_scale * __low2float(x->ds) * static_cast<float>(s);
  }
};

template <>
struct IqRawGroup<ONECAT_GGML_IQ2_S> {
  static constexpr bool kPipelined = true;
  uint32_t qs_lo, signs, qh;
  uint8_t sc_b;
  half d;

  static __device__ __forceinline__ IqRawGroup load(const uint8_t* row, int g) {
    const uint8_t* b = row + static_cast<size_t>(g >> 3) * 82u;
    const int sub = g & 7;
    return {load_u32_fast_b2(b + 2 + 4 * sub),
            load_u32_fast_b2(b + 34 + 4 * sub),
            static_cast<uint32_t>(__ldg(b + 66 + sub)), __ldg(b + 74 + sub),
            load_half_b2(b)};
  }

  __device__ __forceinline__ float eval(const BlockQ8_1* x,
                                        const uint32_t* s_book) const {
    int tot = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int mult = 1 + 2 * static_cast<int>((h == 0) ? (sc_b & 0x0Fu) : (sc_b >> 4));
      int s = 0;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int il = 2 * h + k;
        const uint32_t idx =
            ((qs_lo >> (8 * il)) & 0xFFu) | (((qh >> (2 * il)) & 3u) << 8);
        const uint32_t sgn = (signs >> (8 * il)) & 0xFFu;
        s = __dp4a(static_cast<int>(apply_sign_mask4(s_book[idx], sgn)),
                   smem_q8_word(x, 2 * il), s);
        s = __dp4a(
            static_cast<int>(apply_sign_mask4(s_book[1024 + idx], sgn >> 4)),
            smem_q8_word(x, 2 * il + 1), s);
      }
      tot += s * mult;
    }
    return (__half2float(d) * 0.125f) * __low2float(x->ds) * static_cast<float>(tot);
  }
};

template <>
struct IqRawGroup<ONECAT_GGML_IQ1_M> {
  static constexpr bool kPipelined = true;
  uint32_t qs_w, sc01, sc23;
  uint16_t qh_h;
  uint8_t sub;

  static __device__ __forceinline__ IqRawGroup load(const uint8_t* row, int g) {
    const uint8_t* b = row + static_cast<size_t>(g >> 3) * 56u;
    const int s = g & 7;
    return {load_u32_b4(b + 4 * s), load_u32_b4(b + 48), load_u32_b4(b + 52),
            load_u16_b2(b + 32 + 2 * s), static_cast<uint8_t>(s)};
  }

  __device__ __forceinline__ float eval(const BlockQ8_1* x,
                                        const uint32_t* s_book) const {
    const uint16_t sc0 = static_cast<uint16_t>(sc01 & 0xFFFFu);
    const uint16_t sc1 = static_cast<uint16_t>(sc01 >> 16);
    const uint16_t sc2 = static_cast<uint16_t>(sc23 & 0xFFFFu);
    const uint16_t sc3 = static_cast<uint16_t>(sc23 >> 16);
    const uint16_t d_bits = static_cast<uint16_t>(
        (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) |
        (sc3 & 0xF000u));
    const uint16_t sc_pair =
        (sub < 2) ? sc0 : ((sub < 4) ? sc1 : ((sub < 6) ? sc2 : sc3));
    const uint32_t tmp = static_cast<uint32_t>(sc_pair) >> (6 * (sub & 1));
    int tot = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int mult = 2 * static_cast<int>((tmp >> (3 * h)) & 7u) + 1;
      int s = 0;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int il = 2 * h + k;
        const uint32_t qhl = (static_cast<uint32_t>(qh_h) >> (4 * il)) & 0x0Fu;
        const uint32_t idx = ((qs_w >> (8 * il)) & 0xFFu) | ((qhl & 7u) << 8);
        const uint32_t grid = s_book[idx];
        const uint32_t bias = (qhl & 8u) ? 0x09090909u : 0x07070707u;
        s = __dp4a(static_cast<int>(__vsub4((grid & 0x0F0F0F0Fu) << 3, bias)),
                   smem_q8_word(x, 2 * il), s);
        s = __dp4a(
            static_cast<int>(__vsub4(((grid >> 4) & 0x0F0F0F0Fu) << 3, bias)),
            smem_q8_word(x, 2 * il + 1), s);
      }
      tot += s * mult;
    }
    const float d_blk = __half2float(__ushort_as_half(d_bits));
    return (d_blk * 0.125f) * __low2float(x->ds) * static_cast<float>(tot);
  }
};

template <OnecatGgmlType Type>
static __device__ __forceinline__ float dot_group_m1_smem_direct(
    const uint8_t* __restrict__ row, int group, const BlockQ8_1* x) {
  if constexpr (Type == ONECAT_GGML_Q4_0) {
    const uint8_t* b = row + static_cast<size_t>(group) * 18u;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q = load_u32_fast_b2(b + 2 + 4 * i);
      s = __dp4a(static_cast<int>(q & 0x0F0F0F0Fu), smem_q8_word(x, i), s);
      s = __dp4a(static_cast<int>((q >> 4) & 0x0F0F0F0Fu),
                 smem_q8_word(x, i + 4), s);
    }
    const float2 ds = __half22float2(x->ds);
    return __half2float(load_half_b2(b)) *
           (static_cast<float>(s) * ds.x - 8.0f * ds.y);
  } else if constexpr (Type == ONECAT_GGML_Q8_0) {
    const uint8_t* b = row + static_cast<size_t>(group) * 34u;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s = __dp4a(static_cast<int>(load_u32_fast_b2(b + 2 + 4 * i)),
                 smem_q8_word(x, i), s);
    }
    return __half2float(load_half_b2(b)) * __low2float(x->ds) *
           static_cast<float>(s);
  } else if constexpr (Type == ONECAT_GGML_Q2_K) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * 84u;
    const int sub = group & 7;
    const uint8_t* q_ptr = b + 16 + 32 * (sub >> 2);
    const int shift = 2 * (sub & 3);
    int sd = 0, sm = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint8_t sb = __ldg(b + 2 * sub + h);
      int d0 = 0, m0 = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int vi = static_cast<int>(
            (load_u32_b4(q_ptr + 4 * (4 * h + i)) >> shift) & 0x03030303u);
        const int u = smem_q8_word(x, 4 * h + i);
        d0 = __dp4a(vi, u, d0);
        m0 = __dp4a(0x01010101, u, m0);
      }
      sd += d0 * static_cast<int>(sb & 0x0Fu);
      sm += m0 * static_cast<int>(sb >> 4);
    }
    const float2 dmf = __half22float2(load_half2_b4(b + 80));
    return __low2float(x->ds) *
           (dmf.x * static_cast<float>(sd) - dmf.y * static_cast<float>(sm));
  } else if constexpr (Type == ONECAT_GGML_Q3_K) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * 110u;
    const int sub = group & 7;
    const uint8_t* q_ptr = b + 32 + 32 * (sub >> 2);
    const int shift = 2 * (sub & 3);
    int tot = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int d0 = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = 4 * h + i;
        const uint32_t vl =
            (load_u32_fast_b2(q_ptr + 4 * idx) >> shift) & 0x03030303u;
        const uint32_t hm =
            ((~load_u32_fast_b2(b + 4 * idx)) >> sub) & 0x01010101u;
        d0 = __dp4a(static_cast<int>(__vsubss4(vl, hm << 2)),
                    smem_q8_word(x, idx), d0);
      }
      tot += d0 * unpack_q3_scale(b + 96, 2 * sub + h);
    }
    return __half2float(load_half_b2(b + 108)) * __low2float(x->ds) *
           static_cast<float>(tot);
  } else if constexpr (Type == ONECAT_GGML_Q4_K || Type == ONECAT_GGML_Q5_K) {
    constexpr size_t kBlk = (Type == ONECAT_GGML_Q4_K) ? 144u : 176u;
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * kBlk;
    const int sub = group & 7;
    const uint8_t* qs_ptr =
        b + ((Type == ONECAT_GGML_Q4_K) ? 16 : 48) + 32 * (sub >> 1);
    const int shift = 4 * (sub & 1);
    int sc = 0, mn = 0;
    unpack_k4_scale_min(sub, b + 4, sc, mn);
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t vi = (load_u32_b4(qs_ptr + 4 * i) >> shift) & 0x0F0F0F0Fu;
      if constexpr (Type == ONECAT_GGML_Q5_K) {
        vi |= ((load_u32_b4(b + 16 + 4 * i) >> sub) & 0x01010101u) << 4;
      }
      s = __dp4a(static_cast<int>(vi), smem_q8_word(x, i), s);
    }
    const float2 dmf = __half22float2(load_half2_b4(b));
    const float2 ds = __half22float2(x->ds);
    return (dmf.x * static_cast<float>(sc)) * ds.x * static_cast<float>(s) -
           (dmf.y * static_cast<float>(mn)) * ds.y;
  } else if constexpr (Type == ONECAT_GGML_Q6_K) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * 210u;
    const int sub = group & 7;
    const int ip = sub >> 2;
    const int qtr = sub & 3;
    const uint8_t* ql_ptr = b + 64 * ip + 32 * (qtr & 1);
    const uint8_t* qh_ptr = b + 128 + 32 * ip;
    const int ql_shift = 4 * (qtr >> 1);
    const int qh_shift = 2 * qtr;
    int tot = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int d0 = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = 4 * h + i;
        const uint32_t vl =
            (load_u32_fast_b2(ql_ptr + 4 * idx) >> ql_shift) & 0x0F0F0F0Fu;
        const uint32_t vh =
            ((load_u32_fast_b2(qh_ptr + 4 * idx) >> qh_shift) & 0x03030303u)
            << 4;
        d0 = __dp4a(static_cast<int>(__vsubss4(vl | vh, 0x20202020u)),
                    smem_q8_word(x, idx), d0);
      }
      tot += d0 * static_cast<int>(
                      static_cast<int8_t>(__ldg(b + 192 + 2 * sub + h)));
    }
    return __half2float(load_half_b2(b + 208)) * __low2float(x->ds) *
           static_cast<float>(tot);
  } else if constexpr (Type == ONECAT_GGML_IQ4_NL) {
    const uint8_t* b = row + static_cast<size_t>(group) * 18u;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int2 v = iq4nl_lookup_8(load_u32_fast_b2(b + 2 + 4 * i));
      s = __dp4a(v.x, smem_q8_word(x, i), s);
      s = __dp4a(v.y, smem_q8_word(x, i + 4), s);
    }
    return __half2float(load_half_b2(b)) * __low2float(x->ds) *
           static_cast<float>(s);
  } else {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * 136u;
    const int sub = group & 7;
    const uint16_t sc_h = load_u16_b2(b + 2);
    const int ls =
        static_cast<int>((__ldg(b + 4 + (sub >> 1)) >> (4 * (sub & 1))) &
                         0x0Fu) |
        static_cast<int>(((sc_h >> (2 * sub)) & 3u) << 4);
    const uint8_t* q_ptr = b + 8 + 16 * sub;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int2 v = iq4nl_lookup_8(load_u32_b4(q_ptr + 4 * i));
      s = __dp4a(v.x, smem_q8_word(x, i), s);
      s = __dp4a(v.y, smem_q8_word(x, i + 4), s);
    }
    return __half2float(load_half_b2(b)) * static_cast<float>(ls - 32) *
           __low2float(x->ds) * static_cast<float>(s);
  }
}

template <OnecatGgmlType Type>
static __device__ __forceinline__ float warp_dot_row_m1_smem(
    const uint8_t* __restrict__ w_row, int g_warp_begin, int g_warp_end,
    int g_cta_begin, const BlockQ8_1* s_x, const uint32_t* s_book, int lane) {
  float acc = 0.0f;
  if constexpr (IqRawGroup<Type>::kPipelined) {
    using Raw = IqRawGroup<Type>;
    int g = g_warp_begin + lane;
    if (g < g_warp_end) {
      Raw cur = Raw::load(w_row, g);
      for (; g + 32 < g_warp_end; g += 32) {
        Raw nxt = Raw::load(w_row, g + 32);
        acc += cur.eval(s_x + (g - g_cta_begin), s_book);
        cur = nxt;
      }
      acc += cur.eval(s_x + (g - g_cta_begin), s_book);
    }
  } else {
    (void)s_book;
#pragma unroll 2
    for (int g = g_warp_begin + lane; g < g_warp_end; g += 32) {
      acc += dot_group_m1_smem_direct<Type>(w_row, g, s_x + (g - g_cta_begin));
    }
  }
  return warp_reduce_sum(acc);
}

// ============================================================================
// 5. M=1 Fused SMEM-Q8_1 + Adaptive Split-K GEMV Kernel (All 15 Formats)
// ============================================================================

template <bool FuseSilu, bool UseSplitK>
static __device__ __forceinline__ void store_m1_result(
    half* __restrict__ out_fp16, float* __restrict__ partials_f32,
    const half* __restrict__ bias, int col, int n_out, int split_id,
    int split_k, float g_val, float u_val) {
  if constexpr (UseSplitK) {
    partials_f32[static_cast<size_t>(split_id) * n_out + col] = g_val;
    if constexpr (FuseSilu) {
      partials_f32[static_cast<size_t>(split_k + split_id) * n_out + col] =
          u_val;
    }
  } else {
    const float b0 = (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;
    if constexpr (!FuseSilu) {
      out_fp16[col] = __float2half_rn(g_val + b0);
    } else {
      const float b1 =
          (bias != nullptr) ? __half2float(__ldg(bias + n_out + col)) : 0.0f;
      out_fp16[col] = __float2half_rn(silu_f32(g_val + b0) * (u_val + b1));
    }
  }
}

template <OnecatGgmlType Type, int kThreads, int kWarpsPerRow, bool FuseSilu,
          bool InputIsQ8, bool UseSplitK>
__global__ __launch_bounds__(kThreads, (kThreads == 512) ? 1 : 2)
void gguf_dp4a_gemv_m1_smem_kernel(
    const void* __restrict__ input, const uint8_t* __restrict__ weight,
    const half* __restrict__ bias, half* __restrict__ out_fp16,
    float* __restrict__ partials_f32, int n_out, int num_blocks,
    size_t row_bytes, int split_k) {
  using Fmt = GgufFormat<Type>;
  constexpr int kWarpsPerCta = kThreads >> 5;
  constexpr int kRowsPerCta = kWarpsPerCta / kWarpsPerRow;
  constexpr int kBookWords = Fmt::kSmemBookWords;
  constexpr int kRedRows = (kWarpsPerRow > 1) ? kRowsPerCta : 1;

  extern __shared__ uint32_t s_dyn[];
  uint32_t* s_book = s_dyn;
  auto* s_x = reinterpret_cast<BlockQ8_1*>(s_dyn + kBookWords);
  __shared__ float s_red[FuseSilu ? 2 : 1][kRedRows][kWarpsPerRow];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int split_id = UseSplitK ? static_cast<int>(blockIdx.y) : 0;

  const int blk_begin = UseSplitK ? ((split_id * num_blocks) / split_k) : 0;
  const int blk_end =
      UseSplitK ? (((split_id + 1) * num_blocks) / split_k) : num_blocks;
  const int g_cta_begin = blk_begin * Fmt::kGroupsPerBlock;
  const int g_cta_end = blk_end * Fmt::kGroupsPerBlock;
  const int slice_groups = g_cta_end - g_cta_begin;

  load_smem_book_nosync<Type>(s_book);
  if constexpr (!InputIsQ8) {
    const auto* in_fp16 = static_cast<const half*>(input);
    for (int lg = warp; lg < slice_groups; lg += kWarpsPerCta) {
      quantize_one_group_q8_1(in_fp16, static_cast<size_t>(g_cta_begin + lg),
                              s_x + lg, lane);
    }
  } else {
    const auto* in_u32 = reinterpret_cast<const uint32_t*>(
        static_cast<const BlockQ8_1*>(input) + g_cta_begin);
    auto* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
    const int total_u32 = slice_groups * 9;
    for (int i = threadIdx.x; i < total_u32; i += kThreads) {
      dst_u32[i] = __ldg(in_u32 + i);
    }
  }
  __syncthreads();

  const int row_in_cta = warp / kWarpsPerRow;
  const int k_sub = warp - row_in_cta * kWarpsPerRow;
  const int col = static_cast<int>(blockIdx.x) * kRowsPerCta + row_in_cta;

  int g_w_begin = g_cta_begin;
  int g_w_end = g_cta_end;
  if constexpr (kWarpsPerRow > 1) {
    g_w_begin = g_cta_begin + (k_sub * slice_groups) / kWarpsPerRow;
    g_w_end = g_cta_begin + ((k_sub + 1) * slice_groups) / kWarpsPerRow;
  }

  float g_val = 0.0f;
  float u_val = 0.0f;
  if (col < n_out) {
    g_val = warp_dot_row_m1_smem<Type>(
        weight + static_cast<size_t>(col) * row_bytes, g_w_begin, g_w_end,
        g_cta_begin, s_x, s_book, lane);
    if constexpr (FuseSilu) {
      u_val = warp_dot_row_m1_smem<Type>(
          weight + static_cast<size_t>(n_out + col) * row_bytes, g_w_begin,
          g_w_end, g_cta_begin, s_x, s_book, lane);
    }
  }

  if constexpr (kWarpsPerRow == 1) {
    if (lane == 0 && col < n_out) {
      store_m1_result<FuseSilu, UseSplitK>(out_fp16, partials_f32, bias, col,
                                           n_out, split_id, split_k, g_val,
                                           u_val);
    }
  } else {
    if (lane == 0) {
      s_red[0][row_in_cta][k_sub] = g_val;
      if constexpr (FuseSilu) s_red[1][row_in_cta][k_sub] = u_val;
    }
    __syncthreads();
    if (threadIdx.x < kRowsPerCta) {
      const int r = threadIdx.x;
      const int out_col = static_cast<int>(blockIdx.x) * kRowsPerCta + r;
      if (out_col < n_out) {
        float g_tot = 0.0f, u_tot = 0.0f;
#pragma unroll
        for (int s = 0; s < kWarpsPerRow; ++s) {
          g_tot += s_red[0][r][s];
          if constexpr (FuseSilu) u_tot += s_red[1][r][s];
        }
        store_m1_result<FuseSilu, UseSplitK>(out_fp16, partials_f32, bias,
                                             out_col, n_out, split_id, split_k,
                                             g_tot, u_tot);
      }
    }
  }
}

template <bool FuseSilu>
__global__ __launch_bounds__(256, 4) void gguf_splitk_reduce_m1_kernel(
    const float* __restrict__ partials_f32, const half* __restrict__ bias,
    half* __restrict__ output, int n_out, int split_k) {
  const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= n_out) return;
  float g = 0.0f, u = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    g += partials_f32[static_cast<size_t>(s) * n_out + col];
    if constexpr (FuseSilu) {
      u += partials_f32[static_cast<size_t>(split_k + s) * n_out + col];
    }
  }
  if (bias != nullptr) {
    g += __half2float(__ldg(bias + col));
    if constexpr (FuseSilu) u += __half2float(__ldg(bias + n_out + col));
  }
  output[col] = __float2half_rn(FuseSilu ? (silu_f32(g) * u) : g);
}

// ============================================================================
// 6. General Multi-M (2 <= M <= 16 & Huge-K Fallback) Warp __dp4a GEMM Kernel
// ============================================================================

template <OnecatGgmlType Type, int kTileM, bool FuseSilu>
__global__ __launch_bounds__(128, 4) void gguf_dp4a_gemv_kernel(
    const BlockQ8_1* __restrict__ x_q8, const uint8_t* __restrict__ weight,
    const half* __restrict__ bias, half* __restrict__ output, int m, int n_out,
    int num_groups, size_t row_bytes) {
  using Fmt = GgufFormat<Type>;
  constexpr int kAllocWords = (Fmt::kSmemBookWords > 0) ? Fmt::kSmemBookWords : 1;
  __shared__ __align__(16) uint32_t s_book[kAllocWords];
  load_smem_book_nosync<Type>(s_book);
  if constexpr (Fmt::kSmemBookWords > 0) __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col = blockIdx.x * 4 + warp;
  if (col >= n_out) return;

  const uint8_t* w_row0 = weight + static_cast<size_t>(col) * row_bytes;
  const uint8_t* w_row1 =
      FuseSilu ? (weight + static_cast<size_t>(n_out + col) * row_bytes)
               : nullptr;
  const float b0 = (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;
  const float b1 = (FuseSilu && bias != nullptr)
                       ? __half2float(__ldg(bias + n_out + col))
                       : 0.0f;

  for (int m_base = blockIdx.y * kTileM; m_base < m;
       m_base += gridDim.y * kTileM) {
    const BlockQ8_1* x0 = x_q8 + static_cast<size_t>(m_base) * num_groups;
    const BlockQ8_1* x1 =
        (kTileM >= 2 && (m_base + 1) < m) ? (x0 + num_groups) : nullptr;
    const BlockQ8_1* x2 =
        (kTileM >= 3 && (m_base + 2) < m) ? (x0 + 2 * num_groups) : nullptr;
    const BlockQ8_1* x3 =
        (kTileM >= 4 && (m_base + 3) < m) ? (x0 + 3 * num_groups) : nullptr;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
      Fmt::template dot_group_multi<kTileM>(
          w_row0, g, x0 + g, x1 ? (x1 + g) : nullptr, x2 ? (x2 + g) : nullptr,
          x3 ? (x3 + g) : nullptr, s_book, g0, g1, g2, g3);
    }
    g0 = warp_reduce_sum(g0);
    if constexpr (kTileM >= 2) g1 = warp_reduce_sum(g1);
    if constexpr (kTileM >= 3) g2 = warp_reduce_sum(g2);
    if constexpr (kTileM >= 4) g3 = warp_reduce_sum(g3);

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if constexpr (FuseSilu) {
      for (int g = lane; g < num_groups; g += 32) {
        Fmt::template dot_group_multi<kTileM>(
            w_row1, g, x0 + g, x1 ? (x1 + g) : nullptr, x2 ? (x2 + g) : nullptr,
            x3 ? (x3 + g) : nullptr, s_book, u0, u1, u2, u3);
      }
      u0 = warp_reduce_sum(u0);
      if constexpr (kTileM >= 2) u1 = warp_reduce_sum(u1);
      if constexpr (kTileM >= 3) u2 = warp_reduce_sum(u2);
      if constexpr (kTileM >= 4) u3 = warp_reduce_sum(u3);
    }

    if (lane == 0) {
      auto fin = [&](float gv, float uv) -> half {
        return FuseSilu ? __float2half_rn(silu_f32(gv + b0) * (uv + b1))
                        : __float2half_rn(gv + b0);
      };
      output[static_cast<size_t>(m_base) * n_out + col] = fin(g0, u0);
      if constexpr (kTileM >= 2) {
        if (x1) output[static_cast<size_t>(m_base + 1) * n_out + col] = fin(g1, u1);
      }
      if constexpr (kTileM >= 3) {
        if (x2) output[static_cast<size_t>(m_base + 2) * n_out + col] = fin(g2, u2);
      }
      if constexpr (kTileM >= 4) {
        if (x3) output[static_cast<size_t>(m_base + 3) * n_out + col] = fin(g3, u3);
      }
    }
  }
}

template <OnecatGgmlType Type, int kThreads, int kWpr, bool FuseSilu,
          bool InputIsQ8>
OnecatStatus launch_m1_smem_impl(const void* input, const void* weight,
                                 const void* bias, void* output,
                                 float* partials_f32, int n_out, int num_blocks,
                                 size_t row_bytes, int split_k,
                                 size_t dyn_smem_bytes,
                                 cudaStream_t cu_stream) {
  constexpr int kRowsPerCta = (kThreads >> 5) / kWpr;
  const int grid_x = ceil_div(n_out, kRowsPerCta);
  if (split_k <= 1) {
    gguf_dp4a_gemv_m1_smem_kernel<Type, kThreads, kWpr, FuseSilu, InputIsQ8,
                                  false>
        <<<dim3(grid_x, 1, 1), kThreads, dyn_smem_bytes, cu_stream>>>(
            input, static_cast<const uint8_t*>(weight),
            static_cast<const half*>(bias), static_cast<half*>(output), nullptr,
            n_out, num_blocks, row_bytes, 1);
    return check_kernel_launch("gguf_dp4a_gemv_m1_smem_kernel");
  }
  gguf_dp4a_gemv_m1_smem_kernel<Type, kThreads, kWpr, FuseSilu, InputIsQ8, true>
      <<<dim3(grid_x, split_k, 1), kThreads, dyn_smem_bytes, cu_stream>>>(
          input, static_cast<const uint8_t*>(weight),
          static_cast<const half*>(bias), static_cast<half*>(output),
          partials_f32, n_out, num_blocks, row_bytes, split_k);
  OnecatStatus st = check_kernel_launch("gguf_dp4a_gemv_m1_smem_kernel");
  if (st != ONECAT_OK) return st;
  gguf_splitk_reduce_m1_kernel<FuseSilu>
      <<<ceil_div(n_out, 256), 256, 0, cu_stream>>>(
          partials_f32, static_cast<const half*>(bias),
          static_cast<half*>(output), n_out, split_k);
  return check_kernel_launch("gguf_splitk_reduce_m1_kernel");
}

template <OnecatGgmlType Type, int kThreads, int kWpr>
OnecatStatus launch_m1_smem_dispatch_bools(
    const void* input, const void* weight, const void* bias, void* output,
    float* partials_f32, int n_out, int num_blocks, size_t row_bytes,
    int split_k, size_t dyn_smem_bytes, bool fuse_silu_mul, bool input_is_q8_1,
    cudaStream_t cu_stream) {
  if (!fuse_silu_mul && !input_is_q8_1) {
    return launch_m1_smem_impl<Type, kThreads, kWpr, false, false>(
        input, weight, bias, output, partials_f32, n_out, num_blocks, row_bytes,
        split_k, dyn_smem_bytes, cu_stream);
  }
  if (!fuse_silu_mul && input_is_q8_1) {
    return launch_m1_smem_impl<Type, kThreads, kWpr, false, true>(
        input, weight, bias, output, partials_f32, n_out, num_blocks, row_bytes,
        split_k, dyn_smem_bytes, cu_stream);
  }
  if (fuse_silu_mul && !input_is_q8_1) {
    return launch_m1_smem_impl<Type, kThreads, kWpr, true, false>(
        input, weight, bias, output, partials_f32, n_out, num_blocks, row_bytes,
        split_k, dyn_smem_bytes, cu_stream);
  }
  return launch_m1_smem_impl<Type, kThreads, kWpr, true, true>(
      input, weight, bias, output, partials_f32, n_out, num_blocks, row_bytes,
      split_k, dyn_smem_bytes, cu_stream);
}

template <OnecatGgmlType Type>
OnecatStatus launch_m1_adaptive_typed(const void* input, const void* weight,
                                      const void* bias, void* output,
                                      void* scratch, size_t scratch_bytes,
                                      int n_out, int k, bool fuse_silu_mul,
                                      bool input_is_q8_1,
                                      cudaStream_t cu_stream,
                                      bool* out_handled) {
  using Fmt = GgufFormat<Type>;
  const int num_groups = k / 32;
  const int num_blocks = k / Fmt::kBlockElems;
  const size_t row_bytes = ggml_row_bytes(Type, k);

  constexpr bool kLargeBook = (Fmt::kSmemBookWords >= 1024);
  constexpr int kThreads = kLargeBook ? 512 : 256;
  const bool use_2wpr = kLargeBook && (num_groups >= 64);
  const int rows_per_cta = (kThreads >> 5) / (use_2wpr ? 2 : 1);
  const int base_ctas = ceil_div(n_out, rows_per_cta);
  const int target_ctas = kLargeBook ? 240 : 320;

  const int min_splits_smem = ceil_div(num_groups, kMaxSmemQ8Groups);
  const int min_grp = std::max<int>(32, Fmt::kGroupsPerBlock * 4);
  const int max_splits_k = std::max<int>(1, std::min<int>(8, num_groups / min_grp));
  int split_k = (base_ctas < target_ctas) ? ceil_div(target_ctas, base_ctas) : 1;
  split_k = std::max<int>(min_splits_smem, std::min<int>(split_k, max_splits_k));
  split_k = std::min<int>(split_k, std::min<int>(8, std::max<int>(1, num_blocks)));

  if (split_k > 1) {
    const size_t need_bytes = static_cast<size_t>(split_k) *
                              (fuse_silu_mul ? 2u : 1u) *
                              static_cast<size_t>(n_out) * sizeof(float);
    if (scratch == nullptr || scratch_bytes < need_bytes) split_k = 1;
  }

  const int max_slice_groups =
      ceil_div(num_blocks, split_k) * Fmt::kGroupsPerBlock;
  if (max_slice_groups > kMaxSmemQ8Groups) {
    *out_handled = false;
    return ONECAT_OK;
  }
  *out_handled = true;

  const size_t dyn_smem_bytes =
      static_cast<size_t>(Fmt::kSmemBookWords) * sizeof(uint32_t) +
      static_cast<size_t>(max_slice_groups) * sizeof(BlockQ8_1);
  auto* partials_f32 = static_cast<float*>(scratch);

  if constexpr (kLargeBook) {
    if (use_2wpr) {
      return launch_m1_smem_dispatch_bools<Type, kThreads, 2>(
          input, weight, bias, output, partials_f32, n_out, num_blocks,
          row_bytes, split_k, dyn_smem_bytes, fuse_silu_mul, input_is_q8_1,
          cu_stream);
    }
  }
  return launch_m1_smem_dispatch_bools<Type, kThreads, 1>(
      input, weight, bias, output, partials_f32, n_out, num_blocks, row_bytes,
      split_k, dyn_smem_bytes, fuse_silu_mul, input_is_q8_1, cu_stream);
}

template <OnecatGgmlType Type>
OnecatStatus launch_dp4a_gemv_typed(const BlockQ8_1* x_q8, const void* weight,
                                    const void* bias, void* output, int m,
                                    int n_out, int k, bool fuse_silu_mul,
                                    cudaStream_t cu_stream) {
  const int num_groups = k / 32;
  const size_t row_bytes = ggml_row_bytes(Type, k);
  const int grid_x = ceil_div(n_out, 4);
  const auto* w_u8 = static_cast<const uint8_t*>(weight);
  const auto* b_h = static_cast<const half*>(bias);
  auto* out_h = static_cast<half*>(output);

  if (m == 1) {
    if (!fuse_silu_mul) {
      gguf_dp4a_gemv_kernel<Type, 1, false><<<dim3(grid_x, 1, 1), 128, 0, cu_stream>>>(
          x_q8, w_u8, b_h, out_h, m, n_out, num_groups, row_bytes);
    } else {
      gguf_dp4a_gemv_kernel<Type, 1, true><<<dim3(grid_x, 1, 1), 128, 0, cu_stream>>>(
          x_q8, w_u8, b_h, out_h, m, n_out, num_groups, row_bytes);
    }
  } else {
    const dim3 grid(grid_x, std::min<int>(ceil_div(m, 4), 65535), 1);
    if (!fuse_silu_mul) {
      gguf_dp4a_gemv_kernel<Type, 4, false><<<grid, 128, 0, cu_stream>>>(
          x_q8, w_u8, b_h, out_h, m, n_out, num_groups, row_bytes);
    } else {
      gguf_dp4a_gemv_kernel<Type, 4, true><<<grid, 128, 0, cu_stream>>>(
          x_q8, w_u8, b_h, out_h, m, n_out, num_groups, row_bytes);
    }
  }
  return check_kernel_launch("gguf_dp4a_gemv_kernel");
}

// ============================================================================
// 7. Prefill Epilogue Helpers (Bias Add & Fused SiLU*Mul for Tiled cuBLAS)
// ============================================================================

__global__ __launch_bounds__(256, 4) void gguf_add_bias_slice_kernel(
    half* __restrict__ out, const half* __restrict__ bias, int m, int n_total,
    int n_offset, int n_count) {
  const size_t total = static_cast<size_t>(m) * n_count;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / static_cast<size_t>(n_count));
    const int col = static_cast<int>(idx - static_cast<size_t>(row) * n_count);
    const size_t out_idx = static_cast<size_t>(row) * n_total + n_offset + col;
    out[out_idx] = __float2half_rn(__half2float(out[out_idx]) +
                                   __half2float(__ldg(bias + n_offset + col)));
  }
}

__global__ __launch_bounds__(256, 4) void gguf_silu_mul_slice_kernel(
    const half* __restrict__ gu_buf, const half* __restrict__ bias,
    half* __restrict__ out, int m, int n_out, int n_offset, int n_count) {
  const size_t total = static_cast<size_t>(m) * n_count;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t gu_stride = static_cast<size_t>(2 * n_count);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / static_cast<size_t>(n_count));
    const int col = static_cast<int>(idx - static_cast<size_t>(row) * n_count);
    const size_t gu_row = static_cast<size_t>(row) * gu_stride;
    float g = __half2float(gu_buf[gu_row + col]);
    float u = __half2float(gu_buf[gu_row + n_count + col]);
    if (bias != nullptr) {
      g += __half2float(__ldg(bias + n_offset + col));
      u += __half2float(__ldg(bias + n_out + n_offset + col));
    }
    out[static_cast<size_t>(row) * n_out + n_offset + col] =
        __float2half_rn(silu_f32(g) * u);
  }
}

// ============================================================================
// 8. Exhaustive 15-Format Dispatch Helper
// ============================================================================

#define ONECAT_DISPATCH_GGML_TYPE(GGML_TYPE, FUNC, ...)                  \
  [&]() -> OnecatStatus {                                                \
    switch (GGML_TYPE) {                                                 \
      case ONECAT_GGML_Q4_0: return FUNC<ONECAT_GGML_Q4_0>(__VA_ARGS__); \
      case ONECAT_GGML_Q8_0: return FUNC<ONECAT_GGML_Q8_0>(__VA_ARGS__); \
      case ONECAT_GGML_Q2_K: return FUNC<ONECAT_GGML_Q2_K>(__VA_ARGS__); \
      case ONECAT_GGML_Q3_K: return FUNC<ONECAT_GGML_Q3_K>(__VA_ARGS__); \
      case ONECAT_GGML_Q4_K: return FUNC<ONECAT_GGML_Q4_K>(__VA_ARGS__); \
      case ONECAT_GGML_Q5_K: return FUNC<ONECAT_GGML_Q5_K>(__VA_ARGS__); \
      case ONECAT_GGML_Q6_K: return FUNC<ONECAT_GGML_Q6_K>(__VA_ARGS__); \
      case ONECAT_GGML_IQ2_XXS: return FUNC<ONECAT_GGML_IQ2_XXS>(__VA_ARGS__); \
      case ONECAT_GGML_IQ2_XS: return FUNC<ONECAT_GGML_IQ2_XS>(__VA_ARGS__);   \
      case ONECAT_GGML_IQ3_XXS: return FUNC<ONECAT_GGML_IQ3_XXS>(__VA_ARGS__); \
      case ONECAT_GGML_IQ4_NL: return FUNC<ONECAT_GGML_IQ4_NL>(__VA_ARGS__);   \
      case ONECAT_GGML_IQ3_S: return FUNC<ONECAT_GGML_IQ3_S>(__VA_ARGS__);     \
      case ONECAT_GGML_IQ2_S: return FUNC<ONECAT_GGML_IQ2_S>(__VA_ARGS__);     \
      case ONECAT_GGML_IQ4_XS: return FUNC<ONECAT_GGML_IQ4_XS>(__VA_ARGS__);   \
      case ONECAT_GGML_IQ1_M: return FUNC<ONECAT_GGML_IQ1_M>(__VA_ARGS__);     \
      default:                                                           \
        onecat::detail::set_last_error("GGUF: unsupported ggml_type=%d", \
                                       static_cast<int>(GGML_TYPE));     \
        return ONECAT_ERR_UNSUPPORTED;                                   \
    }                                                                    \
  }()

OnecatStatus run_gguf_dp4a_path(OnecatSession sess,
                                const OnecatGemmGgufDesc* desc,
                                OnecatStream stream, cudaStream_t cu_stream) {
  const int m = desc->m;
  const int n_out = desc->fuse_silu_mul ? (desc->n >> 1) : desc->n;
  const int k = desc->k;

  // Never overwrite a non-null caller-supplied workspace with sess->cublas_workspace;
  // only fall back to session scratch when workspace == nullptr and not capturing a CUDA Graph.
  void* scratch = desc->workspace;
  size_t scratch_cap = desc->workspace_bytes;
  if (scratch == nullptr) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone) {
      size_t sess_ws_bytes = 0;
      void* sess_ws = onecat::detail::unwrap_cublas_ws(sess, &sess_ws_bytes);
      if (sess_ws != nullptr && sess_ws_bytes > 0) {
        scratch = sess_ws;
        scratch_cap = sess_ws_bytes;
      }
    }
  }

  // Use Split-K SMEM kernel when N is small (under-saturates 80 SMs with 4 rows/CTA);
  // for N >= 1024 the L2-cached Q8_1 GEMV already launches >= 256 CTAs with higher occupancy.
  if (m == 1 && n_out < 1024) {
    bool handled = false;
    OnecatStatus st = ONECAT_DISPATCH_GGML_TYPE(
        desc->ggml_type, launch_m1_adaptive_typed, desc->input, desc->weight,
        desc->bias, desc->output, scratch, scratch_cap, n_out, k,
        desc->fuse_silu_mul, desc->input_is_q8_1, cu_stream, &handled);
    if (st != ONECAT_OK || handled) return st;
  }

  if (desc->input_is_q8_1) {
    return ONECAT_DISPATCH_GGML_TYPE(
        desc->ggml_type, launch_dp4a_gemv_typed,
        static_cast<const BlockQ8_1*>(desc->input), desc->weight, desc->bias,
        desc->output, m, n_out, k, desc->fuse_silu_mul, cu_stream);
  }

  const size_t q8_row_bytes = static_cast<size_t>(k / 32) * sizeof(BlockQ8_1);
  if (scratch == nullptr || scratch_cap < q8_row_bytes) {
    onecat::detail::set_last_error(
        "onecat_gemm_gguf: workspace too small for Q8_1 activations "
        "(need >= %zu B)",
        q8_row_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }

  const int chunk_m = static_cast<int>(
      std::min<size_t>(static_cast<size_t>(m), scratch_cap / q8_row_bytes));
  const auto* in_fp16 = static_cast<const half*>(desc->input);
  auto* out_fp16 = static_cast<half*>(desc->output);
  for (int m0 = 0; m0 < m; m0 += chunk_m) {
    const int cur_m = std::min<int>(chunk_m, m - m0);
    OnecatStatus st = onecat_gguf_quantize_q8_1(
        in_fp16 + static_cast<size_t>(m0) * k, scratch, cur_m, k, stream);
    if (st != ONECAT_OK) return st;
    st = ONECAT_DISPATCH_GGML_TYPE(
        desc->ggml_type, launch_dp4a_gemv_typed,
        static_cast<const BlockQ8_1*>(scratch), desc->weight, desc->bias,
        out_fp16 + static_cast<size_t>(m0) * n_out, cur_m, n_out, k,
        desc->fuse_silu_mul, cu_stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace

// ============================================================================
// Public C ABI Implementations
// ============================================================================

extern "C" OnecatStatus onecat_gguf_quantize_q8_1(const void* input_fp16,
                                                  void* out_q8_1, int32_t m,
                                                  int32_t k,
                                                  OnecatStream stream) {
  if (m < 0 || k < 0) {
    onecat::detail::set_last_error("onecat_gguf_quantize_q8_1: negative dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (m == 0 || k == 0) return ONECAT_OK;
  if ((k % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_gguf_quantize_q8_1: k (%d) must be a multiple of 32", k);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (input_fp16 == nullptr || out_q8_1 == nullptr) {
    onecat::detail::set_last_error("onecat_gguf_quantize_q8_1: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gguf_quantize_q8_1");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const size_t total_groups = static_cast<size_t>(m) * (k / 32);
  if (total_groups <= 256u) {
    const int grid = static_cast<int>(ceil_div<size_t>(total_groups, 2u));
    gguf_quantize_q8_1_kernel<64><<<grid, 64, 0, cu_stream>>>(
        static_cast<const half*>(input_fp16),
        static_cast<BlockQ8_1*>(out_q8_1), total_groups);
  } else {
    const int grid = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total_groups, 8u), 65535u));
    gguf_quantize_q8_1_kernel<256><<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(input_fp16),
        static_cast<BlockQ8_1*>(out_q8_1), total_groups);
  }
  return check_kernel_launch("gguf_quantize_q8_1_kernel");
}

extern "C" OnecatStatus onecat_dequant_gguf_to_fp16(const void* weight,
                                                    void* out_fp16, int32_t n,
                                                    int32_t k,
                                                    OnecatGgmlType ggml_type,
                                                    OnecatStream stream) {
  if (n < 0 || k < 0) {
    onecat::detail::set_last_error("onecat_dequant_gguf_to_fp16: negative dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (n == 0 || k == 0) return ONECAT_OK;
  if (!ggml_type_supported(ggml_type)) {
    onecat::detail::set_last_error(
        "onecat_dequant_gguf_to_fp16: unsupported ggml_type=%d",
        static_cast<int>(ggml_type));
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int qk = ggml_type_block_elems(ggml_type);
  if ((k % qk) != 0) {
    onecat::detail::set_last_error(
        "onecat_dequant_gguf_to_fp16: k (%d) must be a multiple of %d", k, qk);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (weight == nullptr || out_fp16 == nullptr) {
    onecat::detail::set_last_error("onecat_dequant_gguf_to_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_dequant_gguf_to_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  return ONECAT_DISPATCH_GGML_TYPE(ggml_type, launch_dequant_typed, weight,
                                   out_fp16, n, k, cu_stream);
}

extern "C" OnecatStatus onecat_gemm_gguf(OnecatSession sess,
                                         const OnecatGemmGgufDesc* desc,
                                         OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_gguf: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error("onecat_gemm_gguf: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) return ONECAT_OK;
  if (desc->k == 0 || desc->input == nullptr || desc->weight == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_gguf: invalid k or null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!ggml_type_supported(desc->ggml_type)) {
    onecat::detail::set_last_error("onecat_gemm_gguf: unsupported ggml_type=%d",
                                   static_cast<int>(desc->ggml_type));
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int qk = ggml_type_block_elems(desc->ggml_type);
  if ((desc->k % qk) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_gguf: k (%d) must be a multiple of %d", desc->k, qk);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->fuse_silu_mul && (desc->n & 1) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_gguf: fuse_silu_mul requires even n (2 * N_out)");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_gguf");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if (desc->m <= 16 || desc->input_is_q8_1 || desc->workspace == nullptr ||
      desc->workspace_bytes == 0) {
    return run_gguf_dp4a_path(sess, desc, stream, cu_stream);
  }

  const int m = desc->m;
  const int n = desc->n;
  const int k = desc->k;
  const size_t row_bytes = ggml_row_bytes(desc->ggml_type, k);
  const auto* weight_u8 = static_cast<const uint8_t*>(desc->weight);
  auto* out_ptr = static_cast<half*>(desc->output);

  if (!desc->fuse_silu_mul) {
    const size_t bytes_per_row_fp16 = static_cast<size_t>(k) * sizeof(half);
    size_t chunk_n = desc->workspace_bytes / bytes_per_row_fp16;
    if (chunk_n == 0) return run_gguf_dp4a_path(sess, desc, stream, cu_stream);
    if (chunk_n > static_cast<size_t>(n)) chunk_n = static_cast<size_t>(n);
    auto* w_buf = static_cast<half*>(desc->workspace);

    if (chunk_n == static_cast<size_t>(n)) {
      OnecatStatus st = onecat_dequant_gguf_to_fp16(desc->weight, w_buf, n, k,
                                                    desc->ggml_type, stream);
      if (st != ONECAT_OK) return st;
      OnecatGemmFp16Desc fp16_desc{desc->input, w_buf, desc->bias, desc->output,
                                   m, n, k, 1.0f, 0.0f, false, true};
      return onecat_gemm_fp16(sess, &fp16_desc, stream);
    }

    cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
    OnecatStatus st = check_cublas(cublasSetStream(cublas, cu_stream),
                                   "onecat_gemm_gguf cublasSetStream");
    if (st != ONECAT_OK) return st;
    const float alpha = 1.0f, beta = 0.0f;

    for (int n0 = 0; n0 < n; n0 += static_cast<int>(chunk_n)) {
      const int cur = std::min<int>(static_cast<int>(chunk_n), n - n0);
      st = onecat_dequant_gguf_to_fp16(
          weight_u8 + static_cast<size_t>(n0) * row_bytes, w_buf, cur, k,
          desc->ggml_type, stream);
      if (st != ONECAT_OK) return st;
      st = check_cublas(
          cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, cur, m, k, &alpha,
                       w_buf, CUDA_R_16F, k, desc->input, CUDA_R_16F, k, &beta,
                       out_ptr + n0, CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "onecat_gemm_gguf prefill cublasGemmEx");
      if (st != ONECAT_OK) return st;
      if (desc->bias != nullptr) {
        const int blocks = static_cast<int>(std::min<size_t>(
            ceil_div<size_t>(static_cast<size_t>(m) * cur, 256u), 65535u));
        gguf_add_bias_slice_kernel<<<blocks, 256, 0, cu_stream>>>(
            out_ptr, static_cast<const half*>(desc->bias), m, n, n0, cur);
        st = check_kernel_launch("gguf_add_bias_slice_kernel");
        if (st != ONECAT_OK) return st;
      }
    }
    return ONECAT_OK;
  }

  const int n_out = n >> 1;
  const size_t per_col_bytes =
      2u * (static_cast<size_t>(k) + static_cast<size_t>(m)) * sizeof(half);
  if (desc->workspace_bytes <= 256u) {
    return run_gguf_dp4a_path(sess, desc, stream, cu_stream);
  }
  size_t chunk_n = (desc->workspace_bytes - 256u) / per_col_bytes;
  if (chunk_n == 0) return run_gguf_dp4a_path(sess, desc, stream, cu_stream);
  if (chunk_n > static_cast<size_t>(n_out)) chunk_n = static_cast<size_t>(n_out);

  auto* ws_bytes = static_cast<uint8_t*>(desc->workspace);
  for (int n0 = 0; n0 < n_out; n0 += static_cast<int>(chunk_n)) {
    const int cur = std::min<int>(static_cast<int>(chunk_n), n_out - n0);
    const size_t w_bytes =
        align_up_size(static_cast<size_t>(2 * cur) * k * sizeof(half), 256u);
    auto* w_buf = reinterpret_cast<half*>(ws_bytes);
    auto* gu_buf = reinterpret_cast<half*>(ws_bytes + w_bytes);

    OnecatStatus st = ONECAT_OK;
    if (n0 == 0 && cur == n_out) {
      st = onecat_dequant_gguf_to_fp16(weight_u8, w_buf, 2 * n_out, k,
                                       desc->ggml_type, stream);
    } else {
      st = onecat_dequant_gguf_to_fp16(
          weight_u8 + static_cast<size_t>(n0) * row_bytes, w_buf, cur, k,
          desc->ggml_type, stream);
      if (st == ONECAT_OK) {
        st = onecat_dequant_gguf_to_fp16(
            weight_u8 + static_cast<size_t>(n_out + n0) * row_bytes,
            w_buf + static_cast<size_t>(cur) * k, cur, k, desc->ggml_type,
            stream);
      }
    }
    if (st != ONECAT_OK) return st;

    OnecatGemmFp16Desc fp16_desc{desc->input, w_buf, nullptr, gu_buf,
                                 m, 2 * cur, k, 1.0f, 0.0f, false, true};
    st = onecat_gemm_fp16(sess, &fp16_desc, stream);
    if (st != ONECAT_OK) return st;

    const int blocks = static_cast<int>(std::min<size_t>(
        ceil_div<size_t>(static_cast<size_t>(m) * cur, 256u), 65535u));
    gguf_silu_mul_slice_kernel<<<blocks, 256, 0, cu_stream>>>(
        gu_buf, static_cast<const half*>(desc->bias), out_ptr, m, n_out, n0,
        cur);
    st = check_kernel_launch("gguf_silu_mul_slice_kernel");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}
