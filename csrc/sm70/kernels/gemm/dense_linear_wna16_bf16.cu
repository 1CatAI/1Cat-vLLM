// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Unified SM70 Tiled HMMA884 Instantiations for
// W4A16/W8A16 (AWQ/GPTQ QPN) & FP16/BF16 Dense Projections (M = 17..512).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "dense_tiled_hmma.cuh"

namespace onecat::sm70::dense_detail {

OnecatStatus launch_wna16_bf16_tiled_hmma(
    OnecatDtype weight_dtype, int32_t wna_bits, const half* a_fp16,
    const MultiWeightPod& mw, const MultiOutPod& mo, half* out_k16,
    void* workspace, size_t workspace_bytes, DirectPushMailbox mb,
    int32_t push_world, bool fuse_silu_mul, int32_t m, int32_t n_out, int32_t k,
    cudaStream_t cu_stream) {
  if (weight_dtype == ONECAT_DTYPE_INT4_AWQ ||
      weight_dtype == ONECAT_DTYPE_INT4_GPTQ ||
      (weight_dtype == ONECAT_DTYPE_W8A16 && wna_bits == 4)) {
    return launch_dense_tiled_hmma_typed<wload::W4a16Tag>(
        a_fp16, mw, mo, out_k16, workspace, workspace_bytes, mb, push_world,
        fuse_silu_mul, m, n_out, k, cu_stream);
  }
  if (weight_dtype == ONECAT_DTYPE_W8A16 ||
      weight_dtype == ONECAT_DTYPE_UINT8 ||
      weight_dtype == ONECAT_DTYPE_INT8) {
    return launch_dense_tiled_hmma_typed<W8a16QpnTag>(
        a_fp16, mw, mo, out_k16, workspace, workspace_bytes, mb, push_world,
        fuse_silu_mul, m, n_out, k, cu_stream);
  }
  if (weight_dtype == ONECAT_DTYPE_BF16) {
    return launch_dense_tiled_hmma_typed<wload::Bf16Tag>(
        a_fp16, mw, mo, out_k16, workspace, workspace_bytes, mb, push_world,
        fuse_silu_mul, m, n_out, k, cu_stream);
  }
  if (weight_dtype == ONECAT_DTYPE_FP16) {
    return launch_dense_tiled_hmma_typed<wload::Fp16Tag>(
        a_fp16, mw, mo, out_k16, workspace, workspace_bytes, mb, push_world,
        fuse_silu_mul, m, n_out, k, cu_stream);
  }
  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace onecat::sm70::dense_detail
