// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: DeepSeek-V4.1 Engram GGUF IQ4_NL 144B Row Decode
// (rows read in place from the Engram .gguf). Zero getenv, lmem == 0.

#include "mla_common.cuh"

namespace {

// ggml `kvalues_iq4nl` (kernels/gemm/gguf_codebooks.cuh).
__constant__ int8_t kV41EngramIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                          1,    13,   25,  38,  53,  69,  89,  113};

// GGUF IQ4_NL rows read in place from the Engram .gguf: 8 blocks of 32 values,
// each an fp16 scale `d` then 16 bytes whose low nibbles are values 0..15 and
// high nibbles 16..31 (ggml `dequantize_row_iq4_nl`).
__global__ __launch_bounds__(256, 4) void v41_engram_decode_rows_iq4nl_fp16_kernel(
    const uint8_t* __restrict__ raw_rows, __half* __restrict__ out_fp16,
    int32_t num_rows) {
  __shared__ float s_kv[16];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (lane < 16) {
    s_kv[lane] = static_cast<float>(kV41EngramIq4nl[lane]);
  }
  __syncthreads();
  if (row >= num_rows) {
    return;
  }
  const uint8_t* blk = raw_rows + static_cast<int64_t>(row) * 144 + (lane >> 5) * 18;
  const int32_t j = lane & 31;
  const uint32_t d_bits = static_cast<uint32_t>(__ldg(blk)) |
                          (static_cast<uint32_t>(__ldg(blk + 1)) << 8);
  const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(d_bits)));
  const uint32_t q = static_cast<uint32_t>(__ldg(blk + 2 + (j & 15)));
  const uint32_t nib = (j < 16) ? (q & 0xFu) : (q >> 4);
  out_fp16[static_cast<int64_t>(row) * 256 + lane] = __float2half_rn(d * s_kv[nib]);
}

}  // namespace

OnecatStatus onecat_ngram_embed_decode_rows_iq4nl_fp16(const uint8_t* raw_rows,
                                                       void* out_fp16,
                                                       int32_t num_rows,
                                                       OnecatStream stream) {
  if (num_rows <= 0) {
    return ONECAT_OK;
  }
  if (!raw_rows || !out_fp16) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_decode_rows_iq4nl_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_ngram_embed_decode_rows_iq4nl_fp16");
  }
  v41_engram_decode_rows_iq4nl_fp16_kernel<<<
      static_cast<unsigned int>(num_rows), 256, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      raw_rows, static_cast<__half*>(out_fp16), num_rows);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_ngram_embed_decode_rows_iq4nl_fp16");
}
