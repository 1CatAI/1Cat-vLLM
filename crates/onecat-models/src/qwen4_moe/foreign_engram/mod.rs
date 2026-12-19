// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Cross-Model Foreign Engram Bridge for Qwen4-MoE (DeepSeek-V4.1-Flash-1214 L1 & L14).
//
// Zero offline table translation & zero new CUDA kernels:
//   - Key-space bridge: causal W=24 rolling Qwen4->DeepSeek dual-tokenizer aligner (`tokenizers`)
//     matching `engram_bridge/key_bridge.py` bit-for-bit, with per-slot DFlash2 rollback semantics.
//   - Disk streaming: reuses `deepseek_v41::engram_io::{EngramPreadPool, EngramRowRamCache,
//     open_engram_rows, fill_engram_rows_cached}` directly from `--foreign-engram-dir`.
//   - GPU execution: reuses existing SM70 kernels `ops_mhc::ngram_embed_decode_rows_fp16` (264B -> 6144 FP16),
//     `linear_forward_fast` / `gemm_int8_qpn8_sm70`, `ops_hc::ngram_embed_gate_norm_fp16` (H=2048, HC=4),
//     and `ops_hc::ngram_embed_dilated_conv_add_fp16` (d=3, k=4) into `self.scratch.d_hyper`.

mod bridge;
mod forward;
mod init;
mod state;

pub use self::init::set_foreign_engram_config;
pub(super) use self::init::{foreign_engram_vram_reserve_bytes, init_foreign_engram_state};
pub(super) use self::state::{ForeignEngramScratch, ForeignEngramShared};

#[cfg(test)]
mod tests;
