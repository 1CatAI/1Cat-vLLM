// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — L2 SpecDecode SM70 MTP Sync Orchestration Kernels.
// Implements:
//   - onecat_mtp_greedy_prep_sync: 1-CTA GPU greedy draft-vs-verify match that
//     populates d_sync_meta directly on GPU so MTP_SYNC_GRAPH chains immediately
//     behind MTP_VERIFY_GRAPH with zero host round-trip bubble.
//   - onecat_mtp_compact_sync_rows: 1-CTA alias-free in-place compaction of
//     accepted Q / output-gate / residual rows from [eff_b*(k+1), D] -> [eff_b, D]
//     plus per-sequence causal sync_seq_lens = max(1, verify_seq_lens - (k - j))
//     and sync_query_start_loc = [0..=eff_b], enabling M=eff_b MTP sync attention
//     + O-proj + FFN without gather_rows_fp16.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().
// Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.

#include "../common/sm70_common.cuh"

#include <cstddef>
#include <cstdint>

namespace {

using onecat::sm70::check_kernel_launch;

// Populates `sync_meta` directly on GPU from `round_meta` and `round_out`:
//   sync_meta[0 .. eff_b*(k+1))                  = sync_tokens ((t <= j) ? verify : 0)
//   sync_meta[eff_b*(k+1) .. eff_b*(k+1)+eff_b)  = accept_indices (j in 0..=k)
//   sync_meta[eff_b*(k+1)+eff_b .. +2*eff_b)     = seq_slots (-1 for padded rows)
__global__ __launch_bounds__(128, 4) void mtp_greedy_prep_sync_kernel(
    const int32_t* __restrict__ round_meta,
    const int32_t* __restrict__ round_out, int32_t* __restrict__ sync_meta,
    int32_t draft_out_cap, int32_t eff_b, int32_t k) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t k1 = k + 1;
  const int32_t total_toks = eff_b * k1;
  const int32_t off_seq_slots = 4 * total_toks + 3 * eff_b + 1;
  const int32_t slots_off = total_toks + eff_b;
  const int32_t* drafts = round_out;
  const int32_t* verify = round_out + draft_out_cap;

  for (int32_t b = tid; b < eff_b; b += 128) {
    const int32_t slot = round_meta[off_seq_slots + b];
    sync_meta[slots_off + b] = slot;
    const int32_t v_base = b * k1;
    if (slot < 0) {
      for (int32_t t = 0; t < k1; ++t) {
        sync_meta[v_base + t] = 0;
      }
      sync_meta[total_toks + b] = 0;
    } else {
      const int32_t d_base = b * k;
      int32_t j = 0;
      while (j < k && drafts[d_base + j] == verify[v_base + j]) {
        ++j;
      }
      for (int32_t t = 0; t < k1; ++t) {
        sync_meta[v_base + t] = (t <= j) ? verify[v_base + t] : 0;
      }
      sync_meta[total_toks + b] = j;
    }
  }
}

// Compacts accepted rows (b*(k+1) + j -> b) in-place across Q, optional output
// gate, and pre-attention residual while computing exact causal M=1 sync
// metadata (`out_sync_seq_lens[b] = max(1, verify_seq_lens[b] - (k - j))`,
// `out_sync_q_start[i] = i`).
//
// Alias-safety invariant (for all k >= 1, so k1 = k + 1 >= 2):
//   Iterating strictly ascending b = 0, 1, ..., eff_b - 1 guarantees that
//   every later source row satisfies src_row(b') = b'*k1 + j' >= 2*b' > b
//   (never reading any previously written destination row 0..=b), and for
//   b == 0 either j == 0 (skipped) or src_row >= 1 > 0 (disjoint).
__global__ __launch_bounds__(256, 2) void mtp_compact_sync_rows_kernel(
    uint4* q_inout, uint4* gate_inout, uint4* residual_inout,
    const int32_t* __restrict__ verify_seq_lens,
    const int32_t* __restrict__ accept_indices,
    int32_t* __restrict__ out_sync_seq_lens,
    int32_t* __restrict__ out_sync_q_start, int32_t eff_b, int32_t k,
    int32_t q_vec, int32_t h_vec) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t k1 = k + 1;

  for (int32_t b = tid; b < eff_b; b += 256) {
    int32_t j = accept_indices[b];
    if (j < 0) {
      j = 0;
    } else if (j > k) {
      j = k;
    }
    const int32_t sl = verify_seq_lens[b] - (k - j);
    out_sync_seq_lens[b] = (sl > 1) ? sl : 1;
  }
  for (int32_t i = tid; i <= eff_b; i += 256) {
    out_sync_q_start[i] = i;
  }

  for (int32_t b = 0; b < eff_b; ++b) {
    int32_t j = accept_indices[b];
    if (j < 0) {
      j = 0;
    } else if (j > k) {
      j = k;
    }
    const int32_t src_row = b * k1 + j;
    if (src_row != b) {
      const size_t q_src_off = static_cast<size_t>(src_row) * q_vec;
      const size_t q_dst_off = static_cast<size_t>(b) * q_vec;
      for (int32_t i = tid; i < q_vec; i += 256) {
        q_inout[q_dst_off + i] = q_inout[q_src_off + i];
      }
      if (gate_inout != nullptr) {
        for (int32_t i = tid; i < q_vec; i += 256) {
          gate_inout[q_dst_off + i] = gate_inout[q_src_off + i];
        }
      }
      const size_t h_src_off = static_cast<size_t>(src_row) * h_vec;
      const size_t h_dst_off = static_cast<size_t>(b) * h_vec;
      for (int32_t i = tid; i < h_vec; i += 256) {
        residual_inout[h_dst_off + i] = residual_inout[h_src_off + i];
      }
      __syncthreads();
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_mtp_greedy_prep_sync(
    const int32_t* round_meta, const int32_t* round_out, int32_t* sync_meta,
    int32_t draft_out_cap, int32_t eff_b, int32_t k, OnecatStream stream) {
  if (round_meta == nullptr || round_out == nullptr || sync_meta == nullptr ||
      eff_b <= 0 || k <= 0 || draft_out_cap < eff_b * k) {
    onecat::detail::set_last_error(
        "onecat_mtp_greedy_prep_sync: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_mtp_greedy_prep_sync");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_greedy_prep_sync_kernel<<<1, 128, 0, cu_stream>>>(
      round_meta, round_out, sync_meta, draft_out_cap, eff_b, k);
  return check_kernel_launch("mtp_greedy_prep_sync_kernel");
}

extern "C" OnecatStatus onecat_mtp_compact_sync_rows(
    void* q_inout, void* gate_inout, void* residual_inout,
    const int32_t* verify_seq_lens, const int32_t* accept_indices,
    int32_t* out_sync_seq_lens, int32_t* out_sync_q_start, int32_t eff_b,
    int32_t k, int32_t q_dim, int32_t hidden_size, OnecatStream stream) {
  if (q_inout == nullptr || residual_inout == nullptr ||
      verify_seq_lens == nullptr || accept_indices == nullptr ||
      out_sync_seq_lens == nullptr || out_sync_q_start == nullptr ||
      eff_b <= 0 || k <= 0 || q_dim <= 0 || (q_dim & 7) != 0 ||
      hidden_size <= 0 || (hidden_size & 7) != 0) {
    onecat::detail::set_last_error(
        "onecat_mtp_compact_sync_rows: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_mtp_compact_sync_rows");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_compact_sync_rows_kernel<<<1, 256, 0, cu_stream>>>(
      static_cast<uint4*>(q_inout), static_cast<uint4*>(gate_inout),
      static_cast<uint4*>(residual_inout), verify_seq_lens, accept_indices,
      out_sync_seq_lens, out_sync_q_start, eff_b, k, q_dim >> 3,
      hidden_size >> 3);
  return check_kernel_launch("mtp_compact_sync_rows_kernel");
}
