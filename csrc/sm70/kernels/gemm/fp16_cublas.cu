// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 FP16 cuBLAS/cuBLASLt GEMM, Quant/Remap & MTP Helpers (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "fp16_gemm_common.cuh"

#include <cublasLt.h>

#include <mutex>
#include <unordered_map>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp16_detail::bounded_warp_argmax;
using onecat::sm70::fp16_detail::kNegInfF32;
using onecat::sm70::fp16_detail::try_launch_fp16_decode;
using onecat::sm70::fp16_detail::write_gemv_elem;

template <bool OutFp32>
__global__ void fp16_gemm_add_bias_kernel(void* __restrict__ c,
                                          const half* __restrict__ bias, int m,
                                          int n) {
  const size_t total = static_cast<size_t>(m) * n;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int col = static_cast<int>(idx % static_cast<size_t>(n));
    const float bval = __half2float(__ldg(bias + col));
    if constexpr (OutFp32) {
      static_cast<float*>(c)[idx] += bval;
    } else {
      half* out = static_cast<half*>(c);
      out[idx] = __float2half_rn(__half2float(out[idx]) + bval);
    }
  }
}

template <bool OutFp32>
__global__ void fp16_gemm_k0_kernel(void* __restrict__ c,
                                    const half* __restrict__ bias, int m, int n,
                                    float beta) {
  const size_t total = static_cast<size_t>(m) * n;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int col = static_cast<int>(idx % static_cast<size_t>(n));
    const float bval =
        (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;
    write_gemv_elem<OutFp32>(c, idx, 0.0f, 0.0f, beta, bval);
  }
}

// 2D (N, M) multi-CTA vectorized FP16 GEMV for tiny-N multi-token decode
// (e.g., GDN in_proj_ba N=24, K=5120, M=2..8 -> 24*5=120 CTAs across 80 SMs!).
// B (245 KB) broadcasts through V100's 6 MiB L2 while every CTA does 1 exact
// dot product with 4 warps (128 threads, 5 uint4/thread, zero tail, lmem == 0).

// ============================================================================
// Boot-Time FP16 -> NVFP4 (Group-16 E2M1 + FP8 E4M3FN) Quantizer & MTP Helpers
// STRICT HYGIENE: Zero local memory spill (lmem == 0), regs <= 64.
// ============================================================================

__device__ __forceinline__ uint8_t float_pos_to_fp8_e4m3fn_rn(float x) {
  if (!(x > 0.0f)) {
    return 0u;
  }
  if (x >= 448.0f) {
    return 0x7Eu;  // max finite E4M3FN = 448.0 (never NaN 0x7F)
  }
  if (x < 0.015625f) {
    // Subnormal range [0, 2^-6): mantissa step = 2^-9 (= 1/512)
    int m = __float2int_rn(x * 512.0f);
    if (m <= 0) return 0u;
    if (m >= 8) return 0x08u;  // exact 2^-6 normal
    return static_cast<uint8_t>(m);
  }
  const uint32_t u = __float_as_uint(x);
  int exp8 = static_cast<int>((u >> 23) & 0xFFu) - 120;  // exp32 - 127 + 7
  const uint32_t mant = u & 0x7FFFFFu;
  uint32_t top3 = mant >> 20;
  const uint32_t rem = mant & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (top3 & 1u))) {
    ++top3;
    if (top3 == 8u) {
      top3 = 0u;
      ++exp8;
    }
  }
  if (exp8 >= 15 && top3 >= 7u) {
    return 0x7Eu;
  }
  return static_cast<uint8_t>((exp8 << 3) | static_cast<int>(top3));
}

__device__ __forceinline__ uint32_t quant_e2m1_nibble(float v, float inv_eff) {
  const uint32_t sign = (v < 0.0f) ? 8u : 0u;
  const float a = fabsf(v) * inv_eff;
  uint32_t mag = 0u;
  if (a >= 5.0f) {
    mag = 7u;
  } else if (a >= 3.5f) {
    mag = 6u;
  } else if (a >= 2.5f) {
    mag = 5u;
  } else if (a >= 1.75f) {
    mag = 4u;
  } else if (a >= 1.25f) {
    mag = 3u;
  } else if (a >= 0.75f) {
    mag = 2u;
  } else if (a >= 0.25f) {
    mag = 1u;
  }
  return sign | mag;
}

__global__ __launch_bounds__(256, 4) void fp16_absmax_kernel(
    const half* __restrict__ data, int64_t numel, float* __restrict__ out_max) {
  __shared__ float s_warp[8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float mx = 0.0f;

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(data) & 15u) == 0u);
  const int64_t vec_n = aligned16 ? (numel >> 3) : 0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if (vec_n > 0) {
    const uint4* vptr = reinterpret_cast<const uint4*>(data);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
         i < vec_n; i += stride) {
      const uint4 raw = __ldcs(vptr + i);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
      mx = fmaxf(mx, fmaxf(fabsf(f0.x), fabsf(f0.y)));
      mx = fmaxf(mx, fmaxf(fabsf(f1.x), fabsf(f1.y)));
      mx = fmaxf(mx, fmaxf(fabsf(f2.x), fabsf(f2.y)));
      mx = fmaxf(mx, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
  }
  for (int64_t i =
           (vec_n << 3) + static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
       i < numel; i += stride) {
    mx = fmaxf(mx, fabsf(__half2float(__ldg(data + i))));
  }

  mx = onecat::sm70::warp_reduce_max(mx);
  if (lane == 0) s_warp[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_warp[lane] : 0.0f;
    v = onecat::sm70::warp_reduce_max(v);
    if (lane == 0 && v > 0.0f) {
      // Positive IEEE FP32 bit patterns are monotonically ordered as uint32_t.
      atomicMax(reinterpret_cast<unsigned int*>(out_max), __float_as_uint(v));
    }
  }
}

__global__ __launch_bounds__(256, 4) void quantize_fp16_to_nvfp4_raw_kernel(
    const half* __restrict__ src_fp16, const int32_t* __restrict__ row_indices,
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
    int32_t num_rows, int32_t k, float global_scale) {
  const int32_t groups_k16 = k >> 4;
  const size_t total = static_cast<size_t>(num_rows) * groups_k16;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const float inv_6gs = 1.0f / (6.0f * fmaxf(global_scale, 1e-12f));

  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t dst_row =
        static_cast<int32_t>(idx / static_cast<size_t>(groups_k16));
    const int32_t g =
        static_cast<int32_t>(idx - static_cast<size_t>(dst_row) * groups_k16);
    const int32_t src_row =
        (row_indices != nullptr) ? __ldg(row_indices + dst_row) : dst_row;

    const half* row_ptr = src_fp16 + static_cast<size_t>(src_row) * k +
                          static_cast<size_t>(g) * 16;
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(row_ptr));
    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(row_ptr + 8));

    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&r0.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&r0.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&r0.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&r0.w));
    const float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&r1.x));
    const float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&r1.y));
    const float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&r1.z));
    const float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&r1.w));

    float amax =
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                             fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)),
                             fmaxf(fabsf(f5.x), fabsf(f5.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)),
                             fmaxf(fabsf(f7.x), fabsf(f7.y))));

    const uint8_t sb = float_pos_to_fp8_e4m3fn_rn(amax * inv_6gs);
    const float eff =
        fmaxf(onecat::sm70::fp8_e4m3_to_f32(sb) * global_scale, 1e-12f);
    const float inv_eff = 1.0f / eff;

    const uint32_t b0 = quant_e2m1_nibble(f0.x, inv_eff) |
                        (quant_e2m1_nibble(f0.y, inv_eff) << 4);
    const uint32_t b1 = quant_e2m1_nibble(f1.x, inv_eff) |
                        (quant_e2m1_nibble(f1.y, inv_eff) << 4);
    const uint32_t b2 = quant_e2m1_nibble(f2.x, inv_eff) |
                        (quant_e2m1_nibble(f2.y, inv_eff) << 4);
    const uint32_t b3 = quant_e2m1_nibble(f3.x, inv_eff) |
                        (quant_e2m1_nibble(f3.y, inv_eff) << 4);
    const uint32_t b4 = quant_e2m1_nibble(f4.x, inv_eff) |
                        (quant_e2m1_nibble(f4.y, inv_eff) << 4);
    const uint32_t b5 = quant_e2m1_nibble(f5.x, inv_eff) |
                        (quant_e2m1_nibble(f5.y, inv_eff) << 4);
    const uint32_t b6 = quant_e2m1_nibble(f6.x, inv_eff) |
                        (quant_e2m1_nibble(f6.y, inv_eff) << 4);
    const uint32_t b7 = quant_e2m1_nibble(f7.x, inv_eff) |
                        (quant_e2m1_nibble(f7.y, inv_eff) << 4);

    const uint2 packed = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                    b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    reinterpret_cast<uint2*>(out_codes)[idx] = packed;
    out_scales[idx] = sb;
  }
}

__global__ __launch_bounds__(256, 4) void gather_rows_fp16_kernel(
    const half* __restrict__ src, const int32_t* __restrict__ indices,
    half* __restrict__ dst, int32_t num_seqs, int32_t stride_rows,
    int32_t hidden_size) {
  const int32_t b = blockIdx.x;
  if (b >= num_seqs) return;
  const int32_t local_idx = __ldg(indices + b);
  const int32_t src_row = b * stride_rows + local_idx;
  const int32_t h_vec = hidden_size >> 3;
  const uint4* src_v = reinterpret_cast<const uint4*>(
      src + static_cast<size_t>(src_row) * hidden_size);
  uint4* dst_v =
      reinterpret_cast<uint4*>(dst + static_cast<size_t>(b) * hidden_size);
  for (int32_t i = threadIdx.x; i < h_vec; i += blockDim.x) {
    dst_v[i] = __ldg(src_v + i);
  }
}

__global__ __launch_bounds__(64, 4) void remap_ids_i32_kernel(
    int32_t* __restrict__ ids, const int32_t* __restrict__ vocab_map,
    int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const int32_t local_id = ids[i];
    ids[i] = __ldg(vocab_map + local_id);
  }
}

// ============================================================================
// Autotuned cuBLASLt FP32-Accumulation GEMM for Large-N FP16 (lm_head M>16 &
// Prefill). Zero Torch, zero getenv, graph-capture safe: autotunes during eager
// warmup before CUDA Graph capture and caches optimal algo by (dev, m_bucket,
// k, n).
// ============================================================================

struct Fp16LtAlgoKey {
  int dev;
  int m_bucket;
  int k;
  int n;
  int has_beta;
  bool operator==(const Fp16LtAlgoKey& o) const {
    return dev == o.dev && m_bucket == o.m_bucket && k == o.k && n == o.n &&
           has_beta == o.has_beta;
  }
};
struct Fp16LtAlgoKeyHash {
  size_t operator()(const Fp16LtAlgoKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.dev);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.m_bucket);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.k);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.n);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.has_beta);
    return h;
  }
};

struct Fp16LtDescKey {
  int dev;
  int m;
  int k;
  int n;
  bool operator==(const Fp16LtDescKey& o) const {
    return dev == o.dev && m == o.m && k == o.k && n == o.n;
  }
};
struct Fp16LtDescKeyHash {
  size_t operator()(const Fp16LtDescKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.dev);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.m);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.k);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.n);
    return h;
  }
};

struct Fp16LtCachedAlgo {
  cublasLtMatmulAlgo_t algo;
  bool valid = false;
};

struct Fp16LtCachedDescs {
  cublasLtMatmulDesc_t opDesc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr;
  cublasLtMatrixLayout_t layB = nullptr;
  cublasLtMatrixLayout_t layC = nullptr;
};

static std::mutex g_fp16_lt_mu;
static std::unordered_map<Fp16LtAlgoKey, Fp16LtCachedAlgo, Fp16LtAlgoKeyHash>
    g_fp16_lt_algo_cache;
static std::unordered_map<Fp16LtDescKey, Fp16LtCachedDescs, Fp16LtDescKeyHash>
    g_fp16_lt_desc_cache;

static void destroy_fp16_lt_descs(Fp16LtCachedDescs& d) {
  if (d.layA) cublasLtMatrixLayoutDestroy(d.layA);
  if (d.layB) cublasLtMatrixLayoutDestroy(d.layB);
  if (d.layC) cublasLtMatrixLayoutDestroy(d.layC);
  if (d.opDesc) cublasLtMatmulDescDestroy(d.opDesc);
  d = Fp16LtCachedDescs{};
}

static bool create_fp16_lt_descs(int m, int k, int n, Fp16LtCachedDescs& d) {
  d = Fp16LtCachedDescs{};
  if (cublasLtMatmulDescCreate(&d.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
      CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cublasOperation_t opT = CUBLAS_OP_T;
  cublasOperation_t opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(d.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  if (cublasLtMatrixLayoutCreate(&d.layA, CUDA_R_16F, k, n, k) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&d.layB, CUDA_R_16F, k, m, k) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&d.layC, CUDA_R_16F, n, m, n) !=
          CUBLAS_STATUS_SUCCESS) {
    destroy_fp16_lt_descs(d);
    return false;
  }
  return true;
}

static bool get_fp16_lt_descs_locked(int dev, int m, int k, int n,
                                     Fp16LtCachedDescs& out, bool& transient) {
  const Fp16LtDescKey key{dev, m, k, n};
  auto it = g_fp16_lt_desc_cache.find(key);
  if (it != g_fp16_lt_desc_cache.end()) {
    out = it->second;
    transient = false;
    return true;
  }
  Fp16LtCachedDescs d{};
  if (!create_fp16_lt_descs(m, k, n, d)) {
    return false;
  }
  if (g_fp16_lt_desc_cache.size() >= 512) {
    // Never destroy cached descriptors while sibling TP threads may still use
    // them; return caller-owned transient descriptors instead.
    out = d;
    transient = true;
    return true;
  }
  g_fp16_lt_desc_cache[key] = d;
  out = d;
  transient = false;
  return true;
}

struct Fp16LtTransientDescGuard {
  Fp16LtCachedDescs* descs;
  bool active;
  ~Fp16LtTransientDescGuard() {
    if (active && descs != nullptr) {
      destroy_fp16_lt_descs(*descs);
    }
  }
};

struct Fp16LtTileCand {
  int tile_id;
  int stages_id;
};

// Selects an M-invariant Volta SM70 HMMA884 (`algo_id = 21`) configuration whose
// K-reduction order (`split_k` fixed by `(n, k)`) is identical across all tile
// shapes (`tile_id` 5/11/15/17/18/20), guaranteeing 0-bit-diff row invariance
// across `M = 9..65536` (eliminating prefix-chunk divergence) while preserving
// peak V100 TensorCore latency at every batch width.
static bool try_init_batch_invariant_lt_algo(
    cublasLtHandle_t lt, const Fp16LtCachedDescs& d, int n, int m, int k,
    size_t ws_bytes, cublasLtMatmulAlgo_t* out_algo) {
  const int want_sk =
      (n >= 256 && n <= 384 && k >= 4096 && ws_bytes >= 16ULL * 1024ULL * 1024ULL)
          ? 2
          : 1;
  const uint32_t red_scheme = (want_sk > 1)
                                  ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                                  : CUBLASLT_REDUCTION_SCHEME_NONE;

  static constexpr Fp16LtTileCand kSmallM[] = {
      {5, 14}, {11, 14}, {15, 0}, {17, 0}, {20, 0}};
  static constexpr Fp16LtTileCand kMidM[] = {
      {11, 14}, {15, 0}, {17, 0}, {20, 0}};
  static constexpr Fp16LtTileCand kMedM[] = {{15, 0}, {17, 0}, {20, 0}};
  static constexpr Fp16LtTileCand kLargeM[] = {
      {20, 0}, {18, 0}, {17, 0}, {15, 0}};

  const Fp16LtTileCand* cands = kLargeM;
  int num_cands = 4;
  if (m <= 16) {
    cands = kSmallM;
    num_cands = 5;
  } else if (m <= 64 && n < 16384) {
    cands = kMidM;
    num_cands = 4;
  } else if (m <= 128 || n <= 512) {
    cands = kMedM;
    num_cands = 3;
  }

  cublasLtMatmulAlgo_t base{};
  if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
                             CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 21,
                             &base) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  for (int i = 0; i < num_cands; ++i) {
    cublasLtMatmulAlgo_t cand = base;
    int tile_id = cands[i].tile_id;
    int stages_id = cands[i].stages_id;
    int sk = want_sk;
    if (cublasLtMatmulAlgoConfigSetAttribute(
            &cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id, sizeof(tile_id)) !=
        CUBLAS_STATUS_SUCCESS) {
      continue;
    }
    if (stages_id > 0) {
      cublasLtMatmulAlgoConfigSetAttribute(
          &cand, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages_id, sizeof(stages_id));
    }
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoConfigSetAttribute(
            &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoConfigSetAttribute(
            &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme,
            sizeof(red_scheme)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoCheck(lt, d.opDesc, d.layA, d.layB, d.layC, d.layC,
                                &cand, &chk) == CUBLAS_STATUS_SUCCESS &&
        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
      *out_algo = cand;
      return true;
    }
  }
  return false;
}

static bool try_fp16_cublaslt_tn(OnecatSession sess, int dev, int n, int m,
                                 int k, float alpha, float beta,
                                 const void* b_ptr, const void* a_ptr,
                                 void* c_ptr, cudaStream_t stream) {
  cublasLtHandle_t lt = onecat::detail::unwrap_cublaslt(sess);
  size_t raw_ws_bytes = 0;
  void* ws = onecat::detail::unwrap_cublas_ws(sess, &raw_ws_bytes);
  if (lt == nullptr) {
    return false;
  }
  const size_t ws_bytes =
      std::min<size_t>(raw_ws_bytes, 16ULL * 1024ULL * 1024ULL);

  Fp16LtCachedDescs d{};
  bool transient_descs = false;
  Fp16LtCachedAlgo cached{};
  bool from_cache = false;
  const int has_beta = (beta != 0.0f) ? 1 : 0;
  const int m_bucket = (m <= 16)    ? 16
                       : (m <= 64)  ? 64
                       : (m <= 128) ? 128
                       : (m <= 512) ? 512
                                    : 1024;
  const Fp16LtAlgoKey algo_key{dev, m_bucket, k, n, has_beta};
  {
    std::lock_guard<std::mutex> lk(g_fp16_lt_mu);
    if (!get_fp16_lt_descs_locked(dev, m, k, n, d, transient_descs)) {
      return false;
    }
    auto it = g_fp16_lt_algo_cache.find(algo_key);
    if (it != g_fp16_lt_algo_cache.end()) {
      cached = it->second;
      from_cache = cached.valid;
    }
  }
  Fp16LtTransientDescGuard desc_guard{&d, transient_descs};

  if (!cached.valid &&
      try_init_batch_invariant_lt_algo(lt, d, n, m, k, ws_bytes,
                                       &cached.algo)) {
    cached.valid = true;
  }

  if (!cached.valid) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
        sizeof(ws_bytes));
    const uint32_t red_mask =
        CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
        sizeof(red_mask));
    constexpr int kMax = 64;
    cublasLtMatmulHeuristicResult_t res[kMax];
    int nFound = 0;
    if ((cublasLtMatmulAlgoGetHeuristic(lt, d.opDesc, d.layA, d.layB, d.layC,
                                        d.layC, pref, kMax, res, &nFound) !=
             CUBLAS_STATUS_SUCCESS ||
         nFound <= 0) &&
        has_beta == 0) {
      const uint32_t all_red = CUBLASLT_REDUCTION_SCHEME_MASK;
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &all_red,
          sizeof(all_red));
      nFound = 0;
      cublasLtMatmulAlgoGetHeuristic(lt, d.opDesc, d.layA, d.layB, d.layC,
                                     d.layC, pref, kMax, res, &nFound);
    }
    cublasLtMatmulPreferenceDestroy(pref);

    if (nFound > 0) {
      // Deterministic SM70 TN tile selection with ZERO runtime
      // cudaEventSynchronize autotuning (safe for concurrent Green Context
      // streams & CUDA Graph capture, zero cold-start stall).
      int picked = -1;
      int best_sk = 1 << 30;
      int picked_alt = -1;
      int best_alt_sk = 1 << 30;
      int first_valid = -1;
      for (int i = 0; i < nFound; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS ||
            res[i].workspaceSize > ws_bytes) {
          continue;
        }
        if (has_beta != 0) {
          uint32_t rscheme = CUBLASLT_REDUCTION_SCHEME_NONE;
          size_t rsz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rscheme,
              sizeof(rscheme), &rsz);
          if (rscheme == CUBLASLT_REDUCTION_SCHEME_INPLACE) {
            continue;
          }
        }
        if (first_valid < 0) first_valid = i;
        if (m > 128 && n >= 512) {
          int algo_id = 0, tile_id = 0, split_k = 1;
          size_t sz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id),
              &sz);
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id,
              sizeof(tile_id), &sz);
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
              sizeof(split_k), &sz);
          if (algo_id == 21 && tile_id == 20 && split_k < best_sk) {
            picked = i;
            best_sk = split_k;
          } else if (algo_id == 21 && (tile_id == 19 || tile_id == 18) &&
                     split_k < best_alt_sk) {
            picked_alt = i;
            best_alt_sk = split_k;
          }
        } else if (m >= 256 && n >= 256 && n < 512 && k >= 4096) {
          // Tall-K skinny-N (e.g. HC down M=512..1024, N=256..320, K=8192..10240):
          // split_k=1 under-populates V100's 80 SMs (~24-40 CTAs); prefer split_k in [2, 4].
          int algo_id = 0, split_k = 1;
          size_t sz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id),
              &sz);
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
              sizeof(split_k), &sz);
          if (algo_id == 21 && split_k >= 2 && split_k <= 4 &&
              (picked < 0 || split_k > best_sk)) {
            picked = i;
            best_sk = split_k;
          } else if (split_k >= 2 && split_k <= 4 &&
                     (picked_alt < 0 || split_k > best_alt_sk)) {
            picked_alt = i;
            best_alt_sk = split_k;
          }
        }
      }
      if (picked < 0) picked = (picked_alt >= 0) ? picked_alt : first_valid;
      if (picked >= 0) {
        cached.algo = res[picked].algo;
        // If heuristic returned split_k=1 for tall-K skinny-N, promote split_k=4 when supported.
        if (m >= 256 && n >= 256 && n < 512 && k >= 4096 && ws != nullptr &&
            ws_bytes >= static_cast<size_t>(m) * n * 4u) {
          int cur_sk = 1;
          size_t sz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &cached.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &cur_sk,
              sizeof(cur_sk), &sz);
          if (cur_sk < 2) {
            for (int try_sk : {4, 3, 2}) {
              cublasLtMatmulAlgo_t cand = cached.algo;
              uint32_t red_scheme = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
              cublasLtMatmulHeuristicResult_t chk{};
              if (cublasLtMatmulAlgoConfigSetAttribute(
                      &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &try_sk,
                      sizeof(try_sk)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulAlgoConfigSetAttribute(
                      &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme,
                      sizeof(red_scheme)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulAlgoCheck(lt, d.opDesc, d.layA, d.layB, d.layC,
                                          d.layC, &cand, &chk) ==
                      CUBLAS_STATUS_SUCCESS &&
                  chk.state == CUBLAS_STATUS_SUCCESS &&
                  chk.workspaceSize <= ws_bytes) {
                cached.algo = cand;
                break;
              }
            }
          }
        }
        cached.valid = true;
      }
    }
  }

  if (has_beta != 0 && !cached.valid) {
    return false;
  }

  cublasStatus_t status = cublasLtMatmul(
      lt, d.opDesc, &alpha, b_ptr, d.layA, a_ptr, d.layB, &beta, c_ptr, d.layC,
      c_ptr, d.layC, cached.valid ? &cached.algo : nullptr, ws, ws_bytes,
      stream);
  if (status == CUBLAS_STATUS_SUCCESS && cached.valid && !from_cache) {
    std::lock_guard<std::mutex> lk(g_fp16_lt_mu);
    if (g_fp16_lt_algo_cache.size() < 512) {
      g_fp16_lt_algo_cache[algo_key] = cached;
    }
  }
  if (status != CUBLAS_STATUS_SUCCESS && cached.valid && has_beta == 0) {
    status = cublasLtMatmul(lt, d.opDesc, &alpha, b_ptr, d.layA, a_ptr, d.layB,
                            &beta, c_ptr, d.layC, c_ptr, d.layC, nullptr, ws,
                            ws_bytes, stream);
  }
  return status == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

extern "C" OnecatStatus onecat_gemm_fp16(OnecatSession sess,
                                         const OnecatGemmFp16Desc* desc,
                                         OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error("onecat_gemm_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) {
    return ONECAT_OK;
  }
  if (desc->c == nullptr ||
      (desc->k > 0 && (desc->a == nullptr || desc->b == nullptr))) {
    onecat::detail::set_last_error("onecat_gemm_fp16: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if (desc->k == 0) {
    const size_t total = static_cast<size_t>(desc->m) * desc->n;
    const int threads = 256;
    const int blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
    if (desc->out_fp32) {
      fp16_gemm_k0_kernel<true><<<blocks, threads, 0, cu_stream>>>(
          desc->c, static_cast<const half*>(desc->bias), desc->m, desc->n,
          desc->beta);
    } else {
      fp16_gemm_k0_kernel<false><<<blocks, threads, 0, cu_stream>>>(
          desc->c, static_cast<const half*>(desc->bias), desc->m, desc->n,
          desc->beta);
    }
    return check_kernel_launch("fp16_gemm_k0_kernel");
  }

  {
    bool decode_handled = false;
    OnecatStatus dec_st =
        try_launch_fp16_decode(sess, desc, cu_stream, &decode_handled);
    if (decode_handled) {
      return dec_st;
    }
  }

  // General / Prefill path: cuBLAS TensorCore GEMM.
  // Row-major C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
  // <=> Col-major C^T[N, M] = alpha * (B^T[K, N])^T @ A^T[K, M] + beta * C^T[N,
  // M]
  // => transa = OP_T (B_cm[K,N], lda=K), transb = OP_N (A_cm[K,M], ldb=K),
  //    m_bl = N, n_bl = M, k_bl = K, ldc = N.
  cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
  OnecatStatus st = check_cublas(cublasSetStream(cublas, cu_stream),
                                 "onecat_gemm_fp16 cublasSetStream");
  if (st != ONECAT_OK) {
    return st;
  }

  const bool use_fp32_accum = desc->out_fp32 || desc->accumulate_fp32;
  const cudaDataType_t c_type = desc->out_fp32 ? CUDA_R_32F : CUDA_R_16F;

  if (use_fp32_accum) {
    const float alpha = desc->alpha;
    const float beta = desc->beta;
    const int cur_dev = onecat::sm70::resolve_device(sess, stream);
    const bool use_lt = !desc->out_fp32 && (beta == 0.0f || beta == 1.0f) &&
                        desc->m >= 9 && desc->n >= 8 && desc->k >= 64 &&
                        (desc->n & 7) == 0 && (desc->k & 7) == 0;
    if (!(use_lt &&
          try_fp16_cublaslt_tn(sess, cur_dev, desc->n, desc->m, desc->k, alpha,
                               beta, desc->b, desc->a, desc->c, cu_stream))) {
      cublasStatus_t cb_st =
          cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m,
                       desc->k, &alpha, desc->b, CUDA_R_16F, desc->k, desc->a,
                       CUDA_R_16F, desc->k, &beta, desc->c, c_type, desc->n,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
        cb_st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m,
                             desc->k, &alpha, desc->b, CUDA_R_16F, desc->k,
                             desc->a, CUDA_R_16F, desc->k, &beta, desc->c,
                             c_type, desc->n, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT);
      }
      st = check_cublas(cb_st, "onecat_gemm_fp16 cublasGemmEx(FP32)");
    }
  } else {
    const __half alpha_h = __float2half(desc->alpha);
    const __half beta_h = __float2half(desc->beta);
    cublasStatus_t cb_st =
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m,
                     desc->k, &alpha_h, desc->b, CUDA_R_16F, desc->k, desc->a,
                     CUDA_R_16F, desc->k, &beta_h, desc->c, CUDA_R_16F, desc->n,
                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb_st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m,
                           desc->k, &alpha_h, desc->b, CUDA_R_16F, desc->k,
                           desc->a, CUDA_R_16F, desc->k, &beta_h, desc->c,
                           CUDA_R_16F, desc->n, CUBLAS_COMPUTE_16F,
                           CUBLAS_GEMM_DEFAULT);
    }
    st = check_cublas(cb_st, "onecat_gemm_fp16 cublasGemmEx(FP16)");
  }
  if (st != ONECAT_OK) {
    return st;
  }

  if (desc->bias != nullptr) {
    const size_t total = static_cast<size_t>(desc->m) * desc->n;
    const int threads = 256;
    const int blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
    if (desc->out_fp32) {
      fp16_gemm_add_bias_kernel<true><<<blocks, threads, 0, cu_stream>>>(
          desc->c, static_cast<const half*>(desc->bias), desc->m, desc->n);
    } else {
      fp16_gemm_add_bias_kernel<false><<<blocks, threads, 0, cu_stream>>>(
          desc->c, static_cast<const half*>(desc->bias), desc->m, desc->n);
    }
    return check_kernel_launch("fp16_gemm_add_bias_kernel");
  }

  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_fp16_absmax(const void* data, int64_t numel,
                                           float* dev_out_max,
                                           OnecatStream stream) {
  if (data == nullptr || dev_out_max == nullptr || numel < 0) {
    onecat::detail::set_last_error("onecat_fp16_absmax: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_fp16_absmax");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  cudaError_t err = cudaMemsetAsync(dev_out_max, 0, sizeof(float), cu_stream);
  if (err != cudaSuccess) {
    return onecat::detail::check_cuda(err, "onecat_fp16_absmax memset");
  }
  if (numel == 0) {
    return ONECAT_OK;
  }
  const int threads = 256;
  const int64_t work = (numel + 7) >> 3;
  const int blocks = static_cast<int>(
      std::min<int64_t>(ceil_div<int64_t>(work, threads), 1024));
  fp16_absmax_kernel<<<blocks, threads, 0, cu_stream>>>(
      static_cast<const half*>(data), numel, dev_out_max);
  return check_kernel_launch("fp16_absmax_kernel");
}

extern "C" OnecatStatus onecat_quantize_fp16_to_nvfp4_raw(
    const OnecatQuantizeNvfp4Desc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->src_fp16 == nullptr ||
      desc->out_codes == nullptr || desc->out_scales == nullptr ||
      desc->num_rows < 0 || desc->k <= 0 || (desc->k & 15) != 0) {
    onecat::detail::set_last_error(
        "onecat_quantize_fp16_to_nvfp4_raw: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_quantize_fp16_to_nvfp4_raw");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const size_t total =
      static_cast<size_t>(desc->num_rows) * static_cast<size_t>(desc->k >> 4);
  const int threads = 256;
  const int blocks = static_cast<int>(
      std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
  quantize_fp16_to_nvfp4_raw_kernel<<<blocks, threads, 0, cu_stream>>>(
      static_cast<const half*>(desc->src_fp16), desc->row_indices,
      static_cast<uint8_t*>(desc->out_codes),
      static_cast<uint8_t*>(desc->out_scales), desc->num_rows, desc->k,
      desc->global_scale);
  return check_kernel_launch("quantize_fp16_to_nvfp4_raw_kernel");
}

extern "C" OnecatStatus onecat_gather_rows_fp16(
    const void* src, const int32_t* indices, void* dst, int32_t num_seqs,
    int32_t stride_rows, int32_t hidden_size, OnecatStream stream) {
  if (src == nullptr || indices == nullptr || dst == nullptr || num_seqs < 0 ||
      stride_rows <= 0 || hidden_size <= 0 || (hidden_size & 7) != 0) {
    onecat::detail::set_last_error(
        "onecat_gather_rows_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_seqs == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gather_rows_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  gather_rows_fp16_kernel<<<num_seqs, 256, 0, cu_stream>>>(
      static_cast<const half*>(src), indices, static_cast<half*>(dst), num_seqs,
      stride_rows, hidden_size);
  return check_kernel_launch("gather_rows_fp16_kernel");
}

extern "C" OnecatStatus onecat_remap_ids_i32(int32_t* ids,
                                             const int32_t* vocab_map,
                                             int32_t count,
                                             OnecatStream stream) {
  if (ids == nullptr || vocab_map == nullptr || count < 0) {
    onecat::detail::set_last_error("onecat_remap_ids_i32: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (count == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_remap_ids_i32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int threads = 64;
  const int blocks = ceil_div(count, threads);
  remap_ids_i32_kernel<<<blocks, threads, 0, cu_stream>>>(ids, vocab_map,
                                                          count);
  return check_kernel_launch("remap_ids_i32_kernel");
}

namespace {

__global__ __launch_bounds__(1024, 1) void local_argmax_remap_fp16_kernel(
    const half* __restrict__ logits, const int32_t* __restrict__ vocab_map,
    uint2* __restrict__ out_packed, int32_t vocab_local) {
  __shared__ float s_wv[32];
  __shared__ int32_t s_wi[32];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const half* row_ptr = logits + static_cast<size_t>(row) * vocab_local;

  float bv = kNegInfF32;
  int32_t bi = 0;

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  const int32_t v8 = aligned16 ? (vocab_local >> 3) : 0;
  if (v8 > 0) {
    const uint4* u4_ptr = reinterpret_cast<const uint4*>(row_ptr);
    for (int32_t i = tid; i < v8; i += 1024) {
      const uint4 raw = __ldg(u4_ptr + i);
      const int32_t base = i << 3;
      const float2 f0 =
          __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      const float2 f1 =
          __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      const float2 f2 =
          __half22float2(*reinterpret_cast<const half2*>(&raw.z));
      const float2 f3 =
          __half22float2(*reinterpret_cast<const half2*>(&raw.w));
      if (f0.x > bv) {
        bv = f0.x;
        bi = base + 0;
      }
      if (f0.y > bv) {
        bv = f0.y;
        bi = base + 1;
      }
      if (f1.x > bv) {
        bv = f1.x;
        bi = base + 2;
      }
      if (f1.y > bv) {
        bv = f1.y;
        bi = base + 3;
      }
      if (f2.x > bv) {
        bv = f2.x;
        bi = base + 4;
      }
      if (f2.y > bv) {
        bv = f2.y;
        bi = base + 5;
      }
      if (f3.x > bv) {
        bv = f3.x;
        bi = base + 6;
      }
      if (f3.y > bv) {
        bv = f3.y;
        bi = base + 7;
      }
    }
  }
  const int32_t tail = v8 << 3;
  for (int32_t i = tail + tid; i < vocab_local; i += 1024) {
    const float v = __half2float(__ldg(row_ptr + i));
    if (v > bv) {
      bv = v;
      bi = i;
    }
  }

  bounded_warp_argmax(bv, bi);
  if (lane == 0) {
    s_wv[warp] = bv;
    s_wi[warp] = bi;
  }
  __syncthreads();

  if (warp == 0) {
    float fv = s_wv[lane];
    int32_t fi = s_wi[lane];
    bounded_warp_argmax(fv, fi);
    if (lane == 0) {
      const int32_t gid = (vocab_map != nullptr) ? __ldg(vocab_map + fi) : fi;
      out_packed[row] =
          make_uint2(__float_as_uint(fv), static_cast<uint32_t>(gid));
    }
  }
}

__global__ __launch_bounds__(64, 4) void reduce_packed_argmax_kernel(
    const uint2* __restrict__ gather_packed, int32_t* __restrict__ out_ids,
    int32_t tp_size, int32_t num_rows) {
  const int32_t row =
      static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_rows) {
    return;
  }
  float bv = kNegInfF32;
  int32_t bi = 0;
  for (int32_t r = 0; r < tp_size; ++r) {
    const uint2 p = __ldg(gather_packed + r * num_rows + row);
    const float v = __uint_as_float(p.x);
    const int32_t id = static_cast<int32_t>(p.y);
    if (v > bv || (v == bv && id < bi)) {
      bv = v;
      bi = id;
    }
  }
  out_ids[row] = bi;
}

// Coalesced single-kernel MTP round metadata scatter + Step C hidden/draft0
// seed (replaces 16 serial H2D/D2D cudaMemcpyAsync calls with 1 H2D + 1 3-us
// launch).
__global__ __launch_bounds__(256, 2) void mtp_prep_round_kernel(
    const int32_t* __restrict__ meta, int32_t* __restrict__ d_token_ids,
    int32_t* __restrict__ d_positions, int32_t* __restrict__ d_slot_mapping,
    int32_t* __restrict__ d_seq_lens, int32_t* __restrict__ d_query_start_loc,
    int32_t* __restrict__ d_state_slots,
    int32_t* __restrict__ mtp_d_out_state_slots,
    int32_t* __restrict__ mtp_d_token_ids,
    int32_t* __restrict__ mtp_d_positions,
    int32_t* __restrict__ mtp_d_slot_mapping,
    int32_t* __restrict__ mtp_d_seq_lens,
    int32_t* __restrict__ mtp_d_query_start_loc,
    int32_t* __restrict__ mtp_d_draft_out,
    const half* __restrict__ mtp_d_seq_hidden,
    const int32_t* __restrict__ mtp_d_seq_draft0,
    half* __restrict__ mtp_d_in_hidden, int32_t actual_b, int32_t eff_b,
    int32_t k, int32_t hidden_size) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t k1 = k + 1;
  const int32_t verify_toks = eff_b * k1;
  const int32_t off_v_tok = 0;
  const int32_t off_v_pos = verify_toks;
  const int32_t off_v_slot = 2 * verify_toks;
  const int32_t off_v_out_ss = 3 * verify_toks;
  const int32_t off_v_seq = 4 * verify_toks;
  const int32_t off_v_qs = off_v_seq + eff_b;
  const int32_t off_v_ss = off_v_qs + eff_b + 1;
  const int32_t off_seq_slots = off_v_ss + eff_b;
  const int32_t draft_stride = (k > 1) ? (k - 1) * eff_b : 0;
  const int32_t off_d_pos = off_seq_slots + eff_b;
  const int32_t off_d_slot = off_d_pos + draft_stride;
  const int32_t off_d_seq = off_d_slot + draft_stride;

  for (int32_t i = tid; i < verify_toks; i += 256) {
    d_token_ids[i] = meta[off_v_tok + i];
    d_positions[i] = meta[off_v_pos + i];
    d_slot_mapping[i] = meta[off_v_slot + i];
    mtp_d_out_state_slots[i] = meta[off_v_out_ss + i];
  }
  for (int32_t i = tid; i < eff_b; i += 256) {
    d_seq_lens[i] = meta[off_v_seq + i];
    d_state_slots[i] = meta[off_v_ss + i];
    if (k > 1) {
      mtp_d_positions[i] = meta[off_d_pos + i];
      mtp_d_slot_mapping[i] = meta[off_d_slot + i];
      mtp_d_seq_lens[i] = meta[off_d_seq + i];
    }
  }
  for (int32_t i = tid; i <= eff_b; i += 256) {
    d_query_start_loc[i] = meta[off_v_qs + i];
    mtp_d_query_start_loc[i] = i;
  }
  __syncthreads();

  // Step C: seed d_in_hidden, mtp_d_token_ids, d_token_ids[b*k1+1],
  // mtp_d_draft_out[b*k]
  const int32_t h_vec = hidden_size >> 3;
  for (int32_t b = 0; b < actual_b; ++b) {
    const int32_t slot = meta[off_seq_slots + b];
    if (slot < 0) {
      continue;
    }
    const uint4* src_v = reinterpret_cast<const uint4*>(
        mtp_d_seq_hidden + static_cast<size_t>(slot) * hidden_size);
    uint4* dst_v = reinterpret_cast<uint4*>(
        mtp_d_in_hidden + static_cast<size_t>(b) * hidden_size);
    for (int32_t i = tid; i < h_vec; i += 256) {
      dst_v[i] = __ldg(src_v + i);
    }
  }
  for (int32_t i = tid; i < eff_b; i += static_cast<int32_t>(blockDim.x)) {
    if (i < actual_b) {
      const int32_t slot = meta[off_seq_slots + i];
      if (slot >= 0) {
        const int32_t tok0 = mtp_d_seq_draft0[slot];
        mtp_d_token_ids[i] = tok0;
        d_token_ids[i * k1 + 1] = tok0;
        mtp_d_draft_out[i * k] = tok0;
      } else {
        mtp_d_token_ids[i] = 0;
      }
    } else {
      mtp_d_token_ids[i] = 0;
    }
  }
}

// Single-kernel draft step transition (replaces 6 serial H2D/D2D memcpys per
// step).
__global__ __launch_bounds__(128, 4) void mtp_advance_draft_kernel(
    const int32_t* __restrict__ meta,
    const int32_t* __restrict__ mtp_d_draft_next_tok,
    int32_t* __restrict__ mtp_d_token_ids, int32_t* __restrict__ d_token_ids,
    int32_t* __restrict__ mtp_d_draft_out,
    int32_t* __restrict__ mtp_d_positions,
    int32_t* __restrict__ mtp_d_slot_mapping,
    int32_t* __restrict__ mtp_d_seq_lens, int32_t actual_b, int32_t eff_b,
    int32_t k, int32_t step_s) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t k1 = k + 1;
  const int32_t verify_toks = eff_b * k1;
  const int32_t off_seq_slots = 4 * verify_toks + 3 * eff_b + 1;
  for (int32_t i = tid; i < actual_b; i += static_cast<int32_t>(blockDim.x)) {
    if (meta[off_seq_slots + i] >= 0) {
      const int32_t tok = mtp_d_draft_next_tok[i];
      if (step_s + 1 < k) {
        mtp_d_token_ids[i] = tok;
      }
      d_token_ids[i * k1 + 1 + step_s] = tok;
      mtp_d_draft_out[i * k + step_s] = tok;
    }
  }
  if (step_s + 1 < k) {
    const int32_t off_d_pos = off_seq_slots + eff_b;
    const int32_t draft_stride = (k - 1) * eff_b;
    for (int32_t i = tid; i < eff_b; i += static_cast<int32_t>(blockDim.x)) {
      const int32_t step_off = step_s * eff_b + i;  // step_s=1 -> idx 1 (s=2)
      mtp_d_positions[i] = meta[off_d_pos + step_off];
      mtp_d_slot_mapping[i] = meta[off_d_pos + draft_stride + step_off];
      mtp_d_seq_lens[i] = meta[off_d_pos + 2 * draft_stride + step_off];
    }
  }
}

__global__ __launch_bounds__(128, 4) void mtp_prep_sync_kernel(
    const int32_t* __restrict__ sync_meta,
    int32_t* __restrict__ mtp_d_token_ids,
    int32_t* __restrict__ mtp_d_accept_indices, int32_t total_toks,
    int32_t eff_b) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t i = tid; i < total_toks; i += 128) {
    mtp_d_token_ids[i] = sync_meta[i];
  }
  for (int32_t i = tid; i < eff_b; i += 128) {
    mtp_d_accept_indices[i] = sync_meta[total_toks + i];
  }
}

__global__ __launch_bounds__(256, 2) void mtp_commit_sync_kernel(
    const int32_t* __restrict__ sync_meta,
    const half* __restrict__ d_last_hidden,
    const int32_t* __restrict__ mtp_d_draft_next_tok,
    half* __restrict__ mtp_d_seq_hidden, int32_t* __restrict__ mtp_d_seq_draft0,
    int32_t slots_offset, int32_t actual_b, int32_t hidden_size) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= actual_b) {
    return;
  }
  const int32_t slot = sync_meta[slots_offset + b];
  if (slot < 0) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t h_vec = hidden_size >> 3;
  const uint4* src_v = reinterpret_cast<const uint4*>(
      d_last_hidden + static_cast<size_t>(b) * hidden_size);
  uint4* dst_v = reinterpret_cast<uint4*>(
      mtp_d_seq_hidden + static_cast<size_t>(slot) * hidden_size);
  for (int32_t i = tid; i < h_vec; i += 256) {
    dst_v[i] = __ldg(src_v + i);
  }
  if (tid == 0) {
    mtp_d_seq_draft0[slot] = mtp_d_draft_next_tok[b];
  }
}

}  // namespace

extern "C" OnecatStatus onecat_local_argmax_remap_fp16(
    const void* logits, const int32_t* vocab_map, void* out_packed,
    int32_t num_rows, int32_t vocab_local, OnecatStream stream) {
  if (logits == nullptr || out_packed == nullptr || num_rows < 0 ||
      vocab_local <= 0) {
    onecat::detail::set_last_error(
        "onecat_local_argmax_remap_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_local_argmax_remap_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  local_argmax_remap_fp16_kernel<<<num_rows, 1024, 0, cu_stream>>>(
      static_cast<const half*>(logits), vocab_map,
      static_cast<uint2*>(out_packed), vocab_local);
  return check_kernel_launch("local_argmax_remap_fp16_kernel");
}

extern "C" OnecatStatus onecat_reduce_packed_argmax(const void* gather_packed,
                                                    int32_t* out_ids,
                                                    int32_t tp_size,
                                                    int32_t num_rows,
                                                    OnecatStream stream) {
  if (gather_packed == nullptr || out_ids == nullptr || tp_size <= 0 ||
      num_rows < 0) {
    onecat::detail::set_last_error(
        "onecat_reduce_packed_argmax: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_reduce_packed_argmax");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int blocks = ceil_div(num_rows, 64);
  reduce_packed_argmax_kernel<<<blocks, 64, 0, cu_stream>>>(
      static_cast<const uint2*>(gather_packed), out_ids, tp_size, num_rows);
  return check_kernel_launch("reduce_packed_argmax_kernel");
}

extern "C" OnecatStatus onecat_mtp_prep_round(
    const OnecatMtpPrepRoundDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->meta == nullptr || desc->actual_b < 0 ||
      desc->eff_b <= 0 || desc->actual_b > desc->eff_b || desc->k <= 0 ||
      (desc->hidden_size & 7) != 0) {
    onecat::detail::set_last_error("onecat_mtp_prep_round: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_mtp_prep_round");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_prep_round_kernel<<<1, 256, 0, cu_stream>>>(
      desc->meta, desc->d_token_ids, desc->d_positions, desc->d_slot_mapping,
      desc->d_seq_lens, desc->d_query_start_loc, desc->d_state_slots,
      desc->mtp_d_out_state_slots, desc->mtp_d_token_ids, desc->mtp_d_positions,
      desc->mtp_d_slot_mapping, desc->mtp_d_seq_lens,
      desc->mtp_d_query_start_loc, desc->mtp_d_draft_out,
      static_cast<const half*>(desc->mtp_d_seq_hidden), desc->mtp_d_seq_draft0,
      static_cast<half*>(desc->mtp_d_in_hidden), desc->actual_b, desc->eff_b,
      desc->k, desc->hidden_size);
  return check_kernel_launch("mtp_prep_round_kernel");
}

extern "C" OnecatStatus onecat_mtp_advance_draft(
    const OnecatMtpAdvanceDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->meta == nullptr ||
      desc->mtp_d_draft_next_tok == nullptr || desc->actual_b < 0 ||
      desc->eff_b <= 0 || desc->actual_b > desc->eff_b || desc->k <= 0 ||
      desc->step_s < 0 || desc->step_s >= desc->k) {
    onecat::detail::set_last_error(
        "onecat_mtp_advance_draft: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_mtp_advance_draft");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_advance_draft_kernel<<<1, 128, 0, cu_stream>>>(
      desc->meta, desc->mtp_d_draft_next_tok, desc->mtp_d_token_ids,
      desc->d_token_ids, desc->mtp_d_draft_out, desc->mtp_d_positions,
      desc->mtp_d_slot_mapping, desc->mtp_d_seq_lens, desc->actual_b,
      desc->eff_b, desc->k, desc->step_s);
  return check_kernel_launch("mtp_advance_draft_kernel");
}

extern "C" OnecatStatus onecat_mtp_prep_sync(const int32_t* sync_meta,
                                             int32_t* mtp_d_token_ids,
                                             int32_t* mtp_d_accept_indices,
                                             int32_t total_toks, int32_t eff_b,
                                             OnecatStream stream) {
  if (sync_meta == nullptr || mtp_d_token_ids == nullptr ||
      mtp_d_accept_indices == nullptr || total_toks < 0 || eff_b < 0) {
    onecat::detail::set_last_error("onecat_mtp_prep_sync: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_mtp_prep_sync");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_prep_sync_kernel<<<1, 128, 0, cu_stream>>>(
      sync_meta, mtp_d_token_ids, mtp_d_accept_indices, total_toks, eff_b);
  return check_kernel_launch("mtp_prep_sync_kernel");
}

extern "C" OnecatStatus onecat_mtp_commit_sync(
    const OnecatMtpCommitSyncDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->sync_meta == nullptr ||
      desc->d_last_hidden == nullptr || desc->mtp_d_draft_next_tok == nullptr ||
      desc->mtp_d_seq_hidden == nullptr || desc->mtp_d_seq_draft0 == nullptr ||
      desc->actual_b < 0 || (desc->hidden_size & 7) != 0) {
    onecat::detail::set_last_error("onecat_mtp_commit_sync: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->actual_b == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_mtp_commit_sync");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_commit_sync_kernel<<<desc->actual_b, 256, 0, cu_stream>>>(
      desc->sync_meta, static_cast<const half*>(desc->d_last_hidden),
      desc->mtp_d_draft_next_tok, static_cast<half*>(desc->mtp_d_seq_hidden),
      desc->mtp_d_seq_draft0, desc->slots_offset, desc->actual_b,
      desc->hidden_size);
  return check_kernel_launch("mtp_commit_sync_kernel");
}

// ============================================================================
// Page-Locked (Pinned) Host Helpers for Zero-Bubble Async MTP Metadata H2D/D2H
// ============================================================================

extern "C" OnecatStatus onecat_pinned_alloc(void** out_ptr, size_t bytes) {
  if (out_ptr == nullptr) {
    onecat::detail::set_last_error("onecat_pinned_alloc: null out_ptr");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;
  if (bytes == 0) {
    return ONECAT_OK;
  }
  return onecat::detail::check_cuda(
      cudaHostAlloc(out_ptr, bytes, cudaHostAllocPortable),
      "onecat_pinned_alloc");
}

extern "C" OnecatStatus onecat_pinned_alloc_mapped(void** out_host, void** out_dev,
                                                   size_t bytes) {
  if (out_host == nullptr || out_dev == nullptr) {
    onecat::detail::set_last_error("onecat_pinned_alloc_mapped: null out pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_host = nullptr;
  *out_dev = nullptr;
  if (bytes == 0) {
    return ONECAT_OK;
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaHostAlloc(out_host, bytes, cudaHostAllocMapped | cudaHostAllocPortable),
      "onecat_pinned_alloc_mapped");
  if (st != ONECAT_OK) {
    *out_host = nullptr;
    return st;
  }
  st = onecat::detail::check_cuda(cudaHostGetDevicePointer(out_dev, *out_host, 0),
                                  "onecat_pinned_alloc_mapped: device pointer");
  if (st != ONECAT_OK) {
    cudaFreeHost(*out_host);
    *out_host = nullptr;
    *out_dev = nullptr;
  }
  return st;
}

extern "C" OnecatStatus onecat_pinned_free(void* ptr) {
  if (ptr == nullptr) {
    return ONECAT_OK;
  }
  return onecat::detail::check_cuda(cudaFreeHost(ptr), "onecat_pinned_free");
}
