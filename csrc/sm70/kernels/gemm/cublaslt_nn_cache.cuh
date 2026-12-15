// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Shared Per-Device Cached cuBLASLt(OP_N, OP_N, FP32-accum)
// Volta SM70 Prefill GEMM Engine (shared by NVFP4 QPN2 & FP8 QPN8 prefill).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace onecat::sm70::gemm_detail {

struct LtNnKey {
  int32_t m_lt;
  int32_t n_lt;
  int32_t k_lt;
  int32_t lda;
  int32_t ldb;
  int32_t ldc;
  bool operator==(const LtNnKey& o) const {
    return m_lt == o.m_lt && n_lt == o.n_lt && k_lt == o.k_lt &&
           lda == o.lda && ldb == o.ldb && ldc == o.ldc;
  }
};

struct LtNnKeyHash {
  size_t operator()(const LtNnKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.m_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.n_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.k_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.lda);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.ldb);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.ldc);
    return h;
  }
};

struct LtNnPlan {
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t lay_a = nullptr;
  cublasLtMatrixLayout_t lay_b = nullptr;
  cublasLtMatrixLayout_t lay_c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool has_algo = false;
};

struct LtNnDevState {
  std::mutex mu;
  std::unordered_map<LtNnKey, LtNnPlan, LtNnKeyHash> plans;
};

inline LtNnDevState g_lt_nn_devs[16];

inline LtNnPlan build_lt_nn_plan(cublasLtHandle_t lt, size_t ws_bytes,
                                 int32_t m_lt, int32_t n_lt, int32_t k_lt,
                                 int32_t lda, int32_t ldb, int32_t ldc) {
  LtNnPlan plan{};
  cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t op_n = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                 &op_n, sizeof(op_n));
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                 &op_n, sizeof(op_n));
  cublasLtMatrixLayoutCreate(&plan.lay_a, CUDA_R_16F,
                             static_cast<uint64_t>(m_lt),
                             static_cast<uint64_t>(k_lt), lda);
  cublasLtMatrixLayoutCreate(&plan.lay_b, CUDA_R_16F,
                             static_cast<uint64_t>(k_lt),
                             static_cast<uint64_t>(n_lt), ldb);
  cublasLtMatrixLayoutCreate(&plan.lay_c, CUDA_R_16F,
                             static_cast<uint64_t>(m_lt),
                             static_cast<uint64_t>(n_lt), ldc);

  // Deterministically construct Volta's fastest batch-invariant FP32-accum NN
  // kernel (s884gemm id=21, splitK=1, red=NONE). Never allow
  // CUBLASLT_REDUCTION_SCHEME_INPLACE: on TP4 shapes (e.g. N=4096/3584, K=5120
  // or o_proj N=5120, K=1536, M=1072), unmasked cuBLASLt heuristics pick
  // splitK=2..3 with INPLACE FP16 reduction, rounding every K-slice to FP16
  // before non-associative accumulation (~100x worse relL2 vs FP32 accum).
  static constexpr int kTilesBig[4] = {24, 20, 18, 17};
  static constexpr int kTilesMid[4] = {20, 17, 18, 24};
  static constexpr int kTilesSmall[4] = {18, 17, 20, 24};
  const int* tile_order =
      (m_lt >= 256 && n_lt >= 128)
          ? kTilesBig
          : ((n_lt >= 128) ? kTilesMid : kTilesSmall);
  for (int ti = 0; ti < 4; ++ti) {
    const int tile_id = tile_order[ti];
    cublasLtMatmulAlgo_t cand{};
    if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
                               CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 21,
                               &cand) != CUBLAS_STATUS_SUCCESS) {
      continue;
    }
    const uint32_t tile_u32 = static_cast<uint32_t>(tile_id);
    const int32_t sk_one = 1;
    const uint32_t red_none = CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                         &tile_u32, sizeof(tile_u32));
    cublasLtMatmulAlgoConfigSetAttribute(
        &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk_one, sizeof(sk_one));
    cublasLtMatmulAlgoConfigSetAttribute(
        &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_none,
        sizeof(red_none));
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoCheck(lt, plan.op_desc, plan.lay_a, plan.lay_b,
                                plan.lay_c, plan.lay_c, &cand, &chk) ==
            CUBLAS_STATUS_SUCCESS &&
        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
      plan.algo = cand;
      plan.has_algo = true;
      break;
    }
  }
  if (!plan.has_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
        sizeof(ws_bytes));
    const uint32_t red_mask =
        CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
        sizeof(red_mask));
    constexpr int kMaxHeur = 64;
    cublasLtMatmulHeuristicResult_t heur[kMaxHeur];
    int n_found = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, plan.op_desc, plan.lay_a, plan.lay_b,
                                       plan.lay_c, plan.lay_c, pref, kMaxHeur,
                                       heur, &n_found) != CUBLAS_STATUS_SUCCESS ||
        n_found <= 0) {
      const uint32_t all_red = CUBLASLT_REDUCTION_SCHEME_MASK;
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &all_red,
          sizeof(all_red));
      n_found = 0;
      cublasLtMatmulAlgoGetHeuristic(lt, plan.op_desc, plan.lay_a, plan.lay_b,
                                     plan.lay_c, plan.lay_c, pref, kMaxHeur,
                                     heur, &n_found);
    }
    if (n_found > 0) {
      int best_idx = -1;
      int best_splitk = 1 << 30;
      int alt_idx = -1;
      int alt_splitk = 1 << 30;
      for (int i = 0; i < n_found; ++i) {
        if (heur[i].state != CUBLAS_STATUS_SUCCESS ||
            heur[i].workspaceSize > ws_bytes) {
          continue;
        }
        int algo_id = 0, tile_id = 0, split_k = 1;
        size_t sz = 0;
        cublasLtMatmulAlgoConfigGetAttribute(
            &heur[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id),
            &sz);
        cublasLtMatmulAlgoConfigGetAttribute(
            &heur[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id,
            sizeof(tile_id), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(
            &heur[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
            sizeof(split_k), &sz);
        if (algo_id == 21 && tile_id == 24 && split_k < best_splitk) {
          best_idx = i;
          best_splitk = split_k;
        } else if (algo_id == 21 && tile_id == 20 && split_k < alt_splitk) {
          alt_idx = i;
          alt_splitk = split_k;
        }
      }
      if (best_idx < 0) best_idx = alt_idx;
      if (best_idx < 0) {
        for (int i = 0; i < n_found; ++i) {
          if (heur[i].state == CUBLAS_STATUS_SUCCESS &&
              heur[i].workspaceSize <= ws_bytes) {
            best_idx = i;
            break;
          }
        }
      }
      if (best_idx >= 0) {
        plan.algo = heur[best_idx].algo;
        plan.has_algo = true;
      }
    }
    cublasLtMatmulPreferenceDestroy(pref);
  }
  return plan;
}

inline void destroy_lt_nn_plan(const LtNnPlan& plan) {
  if (plan.lay_c) cublasLtMatrixLayoutDestroy(plan.lay_c);
  if (plan.lay_b) cublasLtMatrixLayoutDestroy(plan.lay_b);
  if (plan.lay_a) cublasLtMatrixLayoutDestroy(plan.lay_a);
  if (plan.op_desc) cublasLtMatmulDescDestroy(plan.op_desc);
}

inline OnecatStatus cublaslt_nn_f16_f32acc(
    OnecatSession sess, int dev, int32_t m_lt, int32_t n_lt, int32_t k_lt,
    float alpha, const half* a_ptr, int32_t lda, const half* b_ptr, int32_t ldb,
    half* c_ptr, int32_t ldc, cudaStream_t cu_stream) {
  cublasLtHandle_t lt = onecat::detail::unwrap_cublaslt(sess);
  size_t raw_ws_bytes = 0;
  void* ws = onecat::detail::unwrap_cublas_ws(sess, &raw_ws_bytes);
  if (lt == nullptr) {
    onecat::detail::set_last_error(
        "cublaslt_nn_f16_f32acc: null session cublasLt handle");
    return ONECAT_ERR_CUDA;
  }
  const size_t ws_bytes =
      std::min<size_t>(raw_ws_bytes, 8ULL * 1024ULL * 1024ULL);

  auto& st = g_lt_nn_devs[dev & 15];
  LtNnPlan plan{};
  bool transient = false;
  const LtNnKey key{m_lt, n_lt, k_lt, lda, ldb, ldc};
  {
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.plans.find(key);
    if (it != st.plans.end()) {
      plan = it->second;
    } else if (st.plans.size() < 512u) {
      plan = build_lt_nn_plan(lt, ws_bytes, m_lt, n_lt, k_lt, lda, ldb, ldc);
      st.plans.emplace(key, plan);
    } else {
      transient = true;
    }
  }
  if (transient) {
    plan = build_lt_nn_plan(lt, ws_bytes, m_lt, n_lt, k_lt, lda, ldb, ldc);
  }

  const float beta = 0.0f;
  cublasStatus_t status = cublasLtMatmul(
      lt, plan.op_desc, &alpha, a_ptr, plan.lay_a, b_ptr, plan.lay_b, &beta,
      c_ptr, plan.lay_c, c_ptr, plan.lay_c,
      plan.has_algo ? &plan.algo : nullptr, ws, ws_bytes, cu_stream);
  if (status != CUBLAS_STATUS_SUCCESS && plan.has_algo) {
    status = cublasLtMatmul(lt, plan.op_desc, &alpha, a_ptr, plan.lay_a, b_ptr,
                            plan.lay_b, &beta, c_ptr, plan.lay_c, c_ptr,
                            plan.lay_c, nullptr, ws, ws_bytes, cu_stream);
  }
  if (transient) {
    destroy_lt_nn_plan(plan);
  }
  if (status != CUBLAS_STATUS_SUCCESS) {
    onecat::detail::set_last_error(
        "cublaslt_nn_f16_f32acc: cublasLtMatmul(NN) failed");
    return ONECAT_ERR_CUDA;
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70::gemm_detail
