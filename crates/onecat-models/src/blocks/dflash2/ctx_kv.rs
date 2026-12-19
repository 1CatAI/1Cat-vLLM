// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Shared DFlash2 multi-codec context KV cache population (safe Rust).

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::linear as ops_linear;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatConcat5WayDesc, OnecatGemmFp16MultiDesc,
    OnecatGemmInt8Qpn8Desc, OnecatKvCodec, OnecatQkNormRopeKvDesc, OnecatSliceCopyDesc,
    OnecatSpecCtxKvWriteDesc, OnecatSpecRmsNormResDesc, OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::dense_ops::{DenseLinearExCall, try_forward_dense_linear_ex};

use super::weights::{linear_forward_fast, linear_forward_m8_or_fast};
use super::{DFlash2CtxScratchRef, DFlash2Shared, SharedDFlash2Engine};

/// Returns `true` when `gemm_int8_qpn8_sm70` can execute without cross-stream global BSS
/// contention (`g_qpn8_ctask_*` for `m <= 8` and `g_qpn8_wmma_*` for `9 <= m <= 64`).
/// For `65..=512`, `onecat_gemm_int8_qpn8_sm70` dispatches the zero-BSS `dense_tiled_hmma` path.
#[inline]
pub(super) fn dflash2_allow_qpn8_ctx_gemm(allow_global_bss: bool, num_tokens: i32) -> bool {
    allow_global_bss || num_tokens > 64
}

impl DFlash2Shared {
    /// Populates DFlash2's context KV caches across all draft layers from caller-owned
    /// `scratch.d_aux_taps` using private projection buffers (`scratch`). Safe for concurrent
    /// Main Path and Prefill Lane execution on disjoint `slot_mapping` slots.
    ///
    /// Supports:
    /// - Automatic sub-chunking by `scratch.ctx_chunk_cap` (1 pass on Main Path; compact VRAM on Lane)
    /// - 5-way single-launch `concat_5way_fp16` AND arbitrary `1..=8` target counts via slice copy
    /// - Fused 2-launch QPN8 + `spec_ctx_kv_norm_rope_write` fast path when `kv_codec == FP16`
    /// - Full `FP16`, `FP8_E4M3`, and `INT8_PER_TOKEN_HEAD` KV cache codecs with 256B-aligned scales
    #[allow(clippy::too_many_arguments)]
    pub fn populate_context_kv_with_scratch(
        &self,
        sess: &Session,
        scratch: &DFlash2CtxScratchRef<'_>,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let num_targets = scratch.d_aux_taps.len();
        if num_tokens <= 0 || num_targets == 0 {
            return Ok(());
        }
        if num_targets != self.target_layer_ids.len() {
            bail!(
                "DFlash2 populate_context_kv_with_scratch: tap count {} != expected {}",
                num_targets,
                self.target_layer_ids.len()
            );
        }
        let h = self.hidden_size;
        let tap_row_bytes = (h as usize) * 2;
        let ws_ptr = DeviceMutPtr::from_buf(d_workspace);
        let ws_bytes = d_workspace.len();
        let has_scales = self.host.kv_codec.has_scales();
        let total = num_tokens as usize;
        let chunk_cap = scratch.ctx_chunk_cap.max(1);

        let mut tok_off = 0usize;
        while tok_off < total {
            let rem = total - tok_off;
            // Balance the penultimate sub-chunk when a tiny tail (`< 65` tokens) would remain so
            // concurrent Prefill Lane chunks stay out of decode-only global-BSS GEMM kernels.
            let cur_toks = if chunk_cap >= 128 && rem > chunk_cap && rem - chunk_cap < 65 {
                rem / 2
            } else {
                rem.min(chunk_cap)
            };
            let cur_toks_i32 = cur_toks as i32;
            let tap_byte_off = tok_off * tap_row_bytes;
            let pos_chunk_ptr = positions_ptr.byte_add(tok_off * 4);
            let slot_chunk_ptr = slot_mapping_ptr.byte_add(tok_off * 4);

            // 1. Concatenate tapped target hidden states [cur_toks, H] x N -> d_aux_cat on GPU.
            if num_targets == 5 {
                ops_tensor::concat_5way_fp16(
                    &OnecatConcat5WayDesc {
                        src0: DevicePtr::from_buf_offset(&scratch.d_aux_taps[0], tap_byte_off)
                            .as_ptr(),
                        src1: DevicePtr::from_buf_offset(&scratch.d_aux_taps[1], tap_byte_off)
                            .as_ptr(),
                        src2: DevicePtr::from_buf_offset(&scratch.d_aux_taps[2], tap_byte_off)
                            .as_ptr(),
                        src3: DevicePtr::from_buf_offset(&scratch.d_aux_taps[3], tap_byte_off)
                            .as_ptr(),
                        src4: DevicePtr::from_buf_offset(&scratch.d_aux_taps[4], tap_byte_off)
                            .as_ptr(),
                        dst: scratch.d_aux_cat.as_mut_ptr(),
                        num_rows: cur_toks_i32,
                        cols_per_src: h,
                    },
                    stream,
                )?;
            } else {
                let dst_stride = (num_targets as i32) * h;
                for (slot, tap) in scratch.d_aux_taps.iter().enumerate() {
                    ops_tensor::tensor_slice_copy_fp16(
                        &OnecatSliceCopyDesc {
                            src: DevicePtr::from_buf_offset(tap, tap_byte_off).as_ptr(),
                            dst: scratch.d_aux_cat.as_mut_ptr(),
                            num_rows: cur_toks_i32,
                            copy_cols: h,
                            src_stride: h,
                            src_col_off: 0,
                            dst_stride,
                            dst_col_off: (slot as i32) * h,
                        },
                        stream,
                    )?;
                }
            }

            // 2. Project `fc` [H, N * H] + BF16-RNE RMSNorm(`hidden_norm`) -> `d_ctx_hidden`.
            let m8_fc = if scratch.allow_global_bss {
                self.m8_fc.as_ref()
            } else {
                None
            };
            linear_forward_m8_or_fast(
                &self.fc,
                m8_fc,
                sess,
                DevicePtr::from_buf(scratch.d_aux_cat),
                DeviceMutPtr::from_buf(scratch.d_ctx_hidden),
                cur_toks_i32,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            ops_spec::spec_rmsnorm_f32_res(
                &OnecatSpecRmsNormResDesc {
                    x: scratch.d_ctx_hidden.as_ptr(),
                    residual_f32: ptr::null_mut(),
                    weight: self.hidden_norm.as_ptr(),
                    out: scratch.d_ctx_hidden.as_mut_ptr(),
                    num_tokens: cur_toks_i32,
                    hidden_size: h,
                    eps: self.host.rms_eps,
                    residual_scale: 1.0,
                    has_residual: false,
                },
                stream,
            )?;

            // 3. Fast 2-launch fused all-layer context KV path for FP16 batches (`cur_toks <= 128`).
            if self.kv_codec == OnecatKvCodec::ONECAT_KV_FP16
                && cur_toks_i32 <= 128
                && dflash2_allow_qpn8_ctx_gemm(scratch.allow_global_bss, cur_toks_i32)
                && cur_toks <= self.max_df_toks
                && self.head_dim == 128
                && let (Some(pw), Some(d_ctx_kv_all)) =
                    (self.m8_all_ctx_kv.as_ref(), scratch.d_ctx_kv_all)
            {
                let outs_arr = [DeviceMutPtr::from_buf(d_ctx_kv_all)];
                let ns_arr = [pw.n];
                ops_linear::gemm_int8_qpn8_sm70(
                    &OnecatGemmInt8Qpn8Desc {
                        a: scratch.d_ctx_hidden.as_ptr(),
                        codes: pw.codes.as_ptr(),
                        scales_f16: pw.scales_f16.as_ptr(),
                        outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                        n_list: ns_arr.as_ptr(),
                        num_outs: ns_arr.len() as i32,
                        ba_weight: ptr::null(),
                        b_out: ptr::null_mut(),
                        a_out: ptr::null_mut(),
                        ba_n: 0,
                        m: cur_toks_i32,
                        k: pw.k,
                        alpha: 1.0,
                    },
                    stream,
                )?;

                if self.num_layers <= 16 {
                    let mut k_norm_ptrs = [DevicePtr::null(); 16];
                    let mut k_cache_ptrs = [DeviceMutPtr::null(); 16];
                    let mut v_cache_ptrs = [DeviceMutPtr::null(); 16];
                    for d in 0..self.num_layers {
                        k_norm_ptrs[d] = self.layers[d].k_norm_w;
                        k_cache_ptrs[d] = DeviceMutPtr::from_buf(&self.k_caches[d]);
                        v_cache_ptrs[d] = DeviceMutPtr::from_buf(&self.v_caches[d]);
                    }
                    ops_attn::spec_ctx_kv_norm_rope_write(
                        &OnecatSpecCtxKvWriteDesc {
                            ctx_kv_all: d_ctx_kv_all.as_ptr(),
                            k_norm_ptrs: DevicePtr::slice_as_raw_ptrs(
                                &k_norm_ptrs[..self.num_layers],
                            ),
                            k_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(
                                &k_cache_ptrs[..self.num_layers],
                            ),
                            v_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(
                                &v_cache_ptrs[..self.num_layers],
                            ),
                            cos_sin_cache: self.cos_sin_cache.as_ptr(),
                            positions: pos_chunk_ptr.as_typed_ptr::<i32>(),
                            slot_mapping: slot_chunk_ptr.as_typed_ptr::<i32>(),
                            num_layers: self.num_layers as i32,
                            num_tokens: cur_toks_i32,
                            num_kv_heads: self.local_kv_heads,
                            rms_eps: self.host.rms_eps,
                        },
                        stream,
                    )?;
                } else {
                    let k_norm_ptrs: Vec<DevicePtr> =
                        self.layers.iter().map(|l| l.k_norm_w).collect();
                    let k_cache_ptrs: Vec<DeviceMutPtr> =
                        self.k_caches.iter().map(DeviceMutPtr::from_buf).collect();
                    let v_cache_ptrs: Vec<DeviceMutPtr> =
                        self.v_caches.iter().map(DeviceMutPtr::from_buf).collect();
                    ops_attn::spec_ctx_kv_norm_rope_write(
                        &OnecatSpecCtxKvWriteDesc {
                            ctx_kv_all: d_ctx_kv_all.as_ptr(),
                            k_norm_ptrs: DevicePtr::slice_as_raw_ptrs(&k_norm_ptrs),
                            k_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(&k_cache_ptrs),
                            v_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(&v_cache_ptrs),
                            cos_sin_cache: self.cos_sin_cache.as_ptr(),
                            positions: pos_chunk_ptr.as_typed_ptr::<i32>(),
                            slot_mapping: slot_chunk_ptr.as_typed_ptr::<i32>(),
                            num_layers: self.num_layers as i32,
                            num_tokens: cur_toks_i32,
                            num_kv_heads: self.local_kv_heads,
                            rms_eps: self.host.rms_eps,
                        },
                        stream,
                    )?;
                }
                tok_off += cur_toks;
                continue;
            }

            // 4. General per-layer context KV path supporting FP16, FP8_E4M3, and INT8_PER_TOKEN_HEAD
            //    for arbitrary `cur_toks` (including long prefill chunks!).
            for (d, l) in self.layers.iter().enumerate() {
                let mut kv_fused = false;
                if dflash2_allow_qpn8_ctx_gemm(scratch.allow_global_bss, cur_toks_i32)
                    && let Some(ref pw) = l.m8_kv_ctx
                    && (cur_toks_i32 <= 40 || (cur_toks_i32 <= 128 && pw.n >= 4096))
                {
                    let outs_arr = [
                        DeviceMutPtr::from_buf(scratch.d_draft_k),
                        DeviceMutPtr::from_buf(scratch.d_draft_v),
                    ];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: scratch.d_ctx_hidden.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: l.m8_kv_ctx_ns.as_ptr(),
                            num_outs: l.m8_kv_ctx_ns.len() as i32,
                            ba_weight: ptr::null(),
                            b_out: ptr::null_mut(),
                            a_out: ptr::null_mut(),
                            ba_n: 0,
                            m: cur_toks_i32,
                            k: pw.k,
                            alpha: 1.0,
                        },
                        stream,
                    )?;
                    kv_fused = true;
                }
                if !kv_fused
                    && cur_toks_i32 <= 8
                    && let (
                        LinearWeight::Fp16 {
                            weight: kw,
                            n: kn,
                            k: kk,
                        },
                        LinearWeight::Fp16 {
                            weight: vw,
                            n: vn,
                            k: vk,
                        },
                    ) = (&l.k_proj, &l.v_proj)
                    && *kk == *vk
                    && (*kk % 64) == 0
                    && (*kn % 16) == 0
                    && (*vn % 16) == 0
                {
                    let ws_arr = [*kw, *vw];
                    let outs_arr = [
                        DeviceMutPtr::from_buf(scratch.d_draft_k),
                        DeviceMutPtr::from_buf(scratch.d_draft_v),
                    ];
                    let ns_arr = [*kn, *vn];
                    ops_linear::gemm_fp16_multi5_sm70(
                        &OnecatGemmFp16MultiDesc {
                            a: scratch.d_ctx_hidden.as_ptr(),
                            weights: DevicePtr::slice_as_raw_ptrs(&ws_arr),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: ns_arr.as_ptr(),
                            num_outs: ns_arr.len() as i32,
                            w_tail16: ptr::null(),
                            out_tail16: ptr::null_mut(),
                            m: cur_toks_i32,
                            k: *kk,
                        },
                        stream,
                    )?;
                    kv_fused = true;
                }
                if !kv_fused && (16..=512).contains(&cur_toks_i32) {
                    let ws = [&l.k_proj, &l.v_proj];
                    let outs = [
                        (
                            DeviceMutPtr::from_buf(scratch.d_draft_k),
                            l.k_proj.out_features(),
                        ),
                        (
                            DeviceMutPtr::from_buf(scratch.d_draft_v),
                            l.v_proj.out_features(),
                        ),
                    ];
                    let (ran, _) = try_forward_dense_linear_ex(
                        sess,
                        &DenseLinearExCall {
                            a_fp16: DevicePtr::from_buf(scratch.d_ctx_hidden),
                            a_k16: DevicePtr::null(),
                            weights: &ws,
                            outputs: &outs,
                            out_k16: DeviceMutPtr::null(),
                            ba_tail: None,
                            dp: None,
                            num_tokens: cur_toks_i32,
                            fuse_silu_mul: false,
                            ws_ptr,
                            ws_bytes,
                        },
                        stream,
                    )?;
                    kv_fused = ran;
                }
                if !kv_fused {
                    linear_forward_fast(
                        &l.k_proj,
                        sess,
                        DevicePtr::from_buf(scratch.d_ctx_hidden),
                        DeviceMutPtr::from_buf(scratch.d_draft_k),
                        cur_toks_i32,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    linear_forward_fast(
                        &l.v_proj,
                        sess,
                        DevicePtr::from_buf(scratch.d_ctx_hidden),
                        DeviceMutPtr::from_buf(scratch.d_draft_v),
                        cur_toks_i32,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }

                let (k_scales, v_scales) = if has_scales {
                    if self.k_caches[d].len() < self.df_kv_bytes
                        || self.v_caches[d].len() < self.df_kv_bytes
                    {
                        bail!(
                            "DFlash2 layer {d} quantized KV buffer ({} B) smaller than expected layout ({} B)",
                            self.k_caches[d].len(),
                            self.df_kv_bytes
                        );
                    }
                    (
                        DeviceMutPtr::from_buf_offset(&self.k_caches[d], self.df_scale_off)
                            .as_mut_ptr(),
                        DeviceMutPtr::from_buf_offset(&self.v_caches[d], self.df_scale_off)
                            .as_mut_ptr(),
                    )
                } else {
                    (ptr::null_mut(), ptr::null_mut())
                };

                let qk_desc = OnecatQkNormRopeKvDesc {
                    q: ptr::null_mut(),
                    k: scratch.d_draft_k.as_mut_ptr(),
                    v: scratch.d_draft_v.as_ptr(),
                    q_norm_w: ptr::null(),
                    k_norm_w: l.k_norm_w.as_ptr(),
                    cos_sin_cache: self.cos_sin_cache.as_ptr(),
                    positions: pos_chunk_ptr.as_typed_ptr::<i32>(),
                    slot_mapping: slot_chunk_ptr.as_typed_ptr::<i32>(),
                    k_cache: self.k_caches[d].as_mut_ptr(),
                    v_cache: self.v_caches[d].as_mut_ptr(),
                    k_scales,
                    v_scales,
                    num_tokens: cur_toks_i32,
                    num_q_heads: 0,
                    num_kv_heads: self.local_kv_heads,
                    head_dim: self.head_dim,
                    rotary_dim: self.head_dim,
                    block_size: self.host.block_size,
                    rms_eps: self.host.rms_eps,
                    gemma_norm: false,
                    neox_style: true,
                    kv_codec: self.kv_codec,
                };
                ops_attn::qk_norm_rope_kv_write(&qk_desc, stream)?;
            }
            tok_off += cur_toks;
        }
        Ok(())
    }
}

impl SharedDFlash2Engine {
    /// Populates DFlash2's context KV caches across all draft layers from Main Path's `d_aux_taps`.
    #[allow(clippy::too_many_arguments)]
    pub fn populate_context_kv(
        &self,
        sess: &Session,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let scratch = self.ctx_scratch_ref();
        self.shared.populate_context_kv_with_scratch(
            sess,
            &scratch,
            num_tokens,
            positions_ptr,
            slot_mapping_ptr,
            d_workspace,
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::dflash2_allow_qpn8_ctx_gemm;

    #[test]
    fn dflash2_qpn8_ctx_gemm_isolates_prefill_lane_small_chunks() {
        for m in [1, 8, 16, 32, 64, 65, 128] {
            assert!(dflash2_allow_qpn8_ctx_gemm(true, m));
        }
        for m in [1, 8, 9, 16, 32, 64] {
            assert!(
                !dflash2_allow_qpn8_ctx_gemm(false, m),
                "Prefill Lane DFlash2 ctx KV must skip global-BSS QPN8 at m={m}"
            );
        }
        for m in [65, 96, 128] {
            assert!(
                dflash2_allow_qpn8_ctx_gemm(false, m),
                "Prefill Lane DFlash2 ctx KV keeps zero-BSS tiled QPN8 at m={m}"
            );
        }
    }
}
