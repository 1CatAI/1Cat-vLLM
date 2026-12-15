// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DFlash2 5-layer context KV cache population (safe Rust).

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatConcat5WayDesc, OnecatDtype,
    OnecatGemmFp16MultiDesc, OnecatGemmInt8Qpn8Desc, OnecatQkNormRopeKvDesc,
    OnecatSpecCtxKvWriteDesc, OnecatSpecRmsNormResDesc, OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::{PagedKvArena, require_comm};

use super::Qwen4MoeRank;
use super::linear::{linear_forward_fast, linear_forward_m8_or_fast};
use super::shared::{Qwen4ExecView, qwen4_allow_qpn8_ctx_gemm};
use super::types::{Qwen4DFlash2CtxScratchRef, Qwen4DFlash2Shared};

impl Qwen4DFlash2Shared {
    /// Populates DFlash2's 5-layer context KV caches from tapped aux hidden states in `scratch`,
    /// sub-chunking cleanly by `scratch.ctx_chunk_cap` so Prefill Lane keeps tiny scratch VRAM
    /// while Main Path runs in a single iteration (preserving exact CUDA Graph capture).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn populate_context_kv_with_scratch(
        &self,
        sess: &Session,
        scratch: &Qwen4DFlash2CtxScratchRef<'_>,
        kv_arena: &PagedKvArena,
        rms_eps: f32,
        d_workspace: &DeviceBuffer,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 || scratch.d_aux_taps.len() != 5 {
            return Ok(());
        }
        let h = self.hidden_size;
        let row_bytes = (h as usize) * 2;
        let ws_ptr = DeviceMutPtr::from_buf(d_workspace);
        let ws_bytes = d_workspace.len();
        let kv_codec_kind = kv_arena.kv_codec_kind;
        let kv_codec = kv_arena.kv_codec;
        let (df_kv_bytes, df_scale_off, _) = super::buffers::df_kv_buffer_layout(
            kv_arena.total_blocks,
            kv_arena.block_size as usize,
            self.local_kv_heads as usize,
            self.head_dim as usize,
            kv_codec_kind,
        );
        let total_tokens = num_tokens as usize;
        let chunk_cap = scratch.ctx_chunk_cap.max(1);
        let mut tok_off = 0usize;

        while tok_off < total_tokens {
            let rem = total_tokens - tok_off;
            // Balance the penultimate sub-chunk when a tiny tail (`< 65` tokens) would remain so
            // concurrent Prefill Lane chunks stay out of decode-only global-BSS GEMM kernels.
            let sub_t_usize = if chunk_cap >= 128 && rem > chunk_cap && rem - chunk_cap < 65 {
                rem / 2
            } else {
                rem.min(chunk_cap)
            };
            let sub_t = sub_t_usize as i32;
            let tap_byte_off = tok_off * row_bytes;
            let sub_pos = positions_ptr.elem_add::<i32>(tok_off);
            let sub_slot = slot_mapping_ptr.elem_add::<i32>(tok_off);

            // Single-launch 5-way concat [sub_t, H] x 5 -> d_aux_cat [sub_t, 5*H] on GPU!
            ops_tensor::concat_5way_fp16(
                &OnecatConcat5WayDesc {
                    src0: DevicePtr::from_buf_offset(&scratch.d_aux_taps[0], tap_byte_off).as_ptr(),
                    src1: DevicePtr::from_buf_offset(&scratch.d_aux_taps[1], tap_byte_off).as_ptr(),
                    src2: DevicePtr::from_buf_offset(&scratch.d_aux_taps[2], tap_byte_off).as_ptr(),
                    src3: DevicePtr::from_buf_offset(&scratch.d_aux_taps[3], tap_byte_off).as_ptr(),
                    src4: DevicePtr::from_buf_offset(&scratch.d_aux_taps[4], tap_byte_off).as_ptr(),
                    dst: scratch.d_aux_cat.as_mut_ptr(),
                    num_rows: sub_t,
                    cols_per_src: h,
                },
                stream,
            )?;

            // Project fc [2048, 10240] + BF16-RNE RMSNorm(hidden_norm) -> d_ctx_hidden [sub_t, 2048]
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
                sub_t,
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
                    num_tokens: sub_t,
                    hidden_size: h,
                    eps: rms_eps,
                    residual_scale: 1.0,
                    has_residual: false,
                },
                stream,
            )?;

            // Fast 2-launch fused 5-layer context KV path for unscaled FP16 MTP_SYNC:
            //   1) Single 80-CTA QPN8 GEMM [sub_t, H] -> [sub_t, 5 * 2 * kv_dim]
            //   2) Single 5-layer K-Norm + NeoX RoPE + KV cache write
            // Uses `d_ctx_kv_all` when sized (preserving exact CUDA Graph pointers) and falls
            // back to idle `ws_ptr` for larger prefill chunks (`sub_t <= 512`) or Prefill Lane.
            if !kv_codec_kind.has_scales()
                && sub_t <= 512
                && qwen4_allow_qpn8_ctx_gemm(scratch.allow_global_bss, sub_t)
                && self.num_layers == 5
                && self.head_dim == 128
                && let Some(pw) = self.m8_all_ctx_kv.as_ref()
            {
                let need_bytes = sub_t_usize.saturating_mul(pw.n as usize).saturating_mul(2);
                let ctx_kv_out = match scratch.d_ctx_kv_all {
                    Some(buf) if buf.len() >= need_bytes => Some(DeviceMutPtr::from_buf(buf)),
                    _ if ws_bytes >= need_bytes => Some(ws_ptr),
                    _ => None,
                };
                if let Some(ctx_kv_out) = ctx_kv_out {
                    let outs_arr = [ctx_kv_out];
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
                            m: sub_t,
                            k: pw.k,
                            alpha: 1.0,
                        },
                        stream,
                    )?;
                    let k_norm_ptrs = [
                        self.layers[0].k_norm_w,
                        self.layers[1].k_norm_w,
                        self.layers[2].k_norm_w,
                        self.layers[3].k_norm_w,
                        self.layers[4].k_norm_w,
                    ];
                    let k_cache_ptrs = [
                        DeviceMutPtr::from_buf(&self.k_caches[0]),
                        DeviceMutPtr::from_buf(&self.k_caches[1]),
                        DeviceMutPtr::from_buf(&self.k_caches[2]),
                        DeviceMutPtr::from_buf(&self.k_caches[3]),
                        DeviceMutPtr::from_buf(&self.k_caches[4]),
                    ];
                    let v_cache_ptrs = [
                        DeviceMutPtr::from_buf(&self.v_caches[0]),
                        DeviceMutPtr::from_buf(&self.v_caches[1]),
                        DeviceMutPtr::from_buf(&self.v_caches[2]),
                        DeviceMutPtr::from_buf(&self.v_caches[3]),
                        DeviceMutPtr::from_buf(&self.v_caches[4]),
                    ];
                    ops_attn::spec_ctx_kv_norm_rope_write(
                        &OnecatSpecCtxKvWriteDesc {
                            ctx_kv_all: ctx_kv_out.as_const().as_ptr(),
                            k_norm_ptrs: DevicePtr::slice_as_raw_ptrs(&k_norm_ptrs),
                            k_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(&k_cache_ptrs),
                            v_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(&v_cache_ptrs),
                            cos_sin_cache: self.cos_sin_cache.as_ptr(),
                            positions: sub_pos.as_typed_ptr::<i32>(),
                            slot_mapping: sub_slot.as_typed_ptr::<i32>(),
                            num_layers: 5,
                            num_tokens: sub_t,
                            num_kv_heads: self.local_kv_heads,
                            rms_eps,
                        },
                        stream,
                    )?;
                    tok_off += sub_t_usize;
                    continue;
                }
            }

            // Write context K/V for each of the 5 DFlash2 layers into self.k_caches/v_caches.
            for d in 0..self.num_layers {
                let l = &self.layers[d];
                let mut kv_fused = false;
                if sub_t <= 512
                    && qwen4_allow_qpn8_ctx_gemm(scratch.allow_global_bss, sub_t)
                    && let Some(ref pw) = l.m8_kv_ctx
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
                            m: sub_t,
                            k: pw.k,
                            alpha: 1.0,
                        },
                        stream,
                    )?;
                    kv_fused = true;
                }
                if !kv_fused
                    && sub_t <= 8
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
                            m: sub_t,
                            k: *kk,
                        },
                        stream,
                    )?;
                    kv_fused = true;
                }
                if !kv_fused {
                    linear_forward_fast(
                        &l.k_proj,
                        sess,
                        DevicePtr::from_buf(scratch.d_ctx_hidden),
                        DeviceMutPtr::from_buf(scratch.d_draft_k),
                        sub_t,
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
                        sub_t,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
                let (k_scales, v_scales) = if kv_codec_kind.has_scales() {
                    if self.k_caches[d].len() < df_kv_bytes || self.v_caches[d].len() < df_kv_bytes
                    {
                        bail!(
                            "DFlash2 layer {d} quantized KV buffer ({} B) smaller than expected layout ({df_kv_bytes} B)",
                            self.k_caches[d].len()
                        );
                    }
                    (
                        DeviceMutPtr::from_buf_offset(&self.k_caches[d], df_scale_off).as_mut_ptr(),
                        DeviceMutPtr::from_buf_offset(&self.v_caches[d], df_scale_off).as_mut_ptr(),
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
                    positions: sub_pos.as_typed_ptr::<i32>(),
                    slot_mapping: sub_slot.as_typed_ptr::<i32>(),
                    k_cache: self.k_caches[d].as_mut_ptr(),
                    v_cache: self.v_caches[d].as_mut_ptr(),
                    k_scales,
                    v_scales,
                    num_tokens: sub_t,
                    num_q_heads: 0,
                    num_kv_heads: self.local_kv_heads,
                    head_dim: self.head_dim,
                    rotary_dim: self.head_dim,
                    block_size: kv_arena.block_size,
                    rms_eps,
                    gemma_norm: false,
                    neox_style: true,
                    kv_codec,
                };
                ops_attn::qk_norm_rope_kv_write(&qk_desc, stream)?;
            }
            tok_off += sub_t_usize;
        }
        Ok(())
    }
}

impl Qwen4MoeRank {
    /// Populates DFlash2's 5-layer context KV caches from the tapped target aux hidden states.
    pub(super) fn populate_dflash2_context_kv(
        &self,
        sess: &Session,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref df) = self.dflash2 else {
            return Ok(());
        };
        let scratch = df.ctx_scratch_ref();
        df.shared.populate_context_kv_with_scratch(
            sess,
            &scratch,
            &self.shared.kv_arena,
            self.shared.rms_eps,
            &self.scratch.d_workspace,
            num_tokens,
            positions_ptr,
            slot_mapping_ptr,
            stream,
        )
    }
}

impl Qwen4ExecView<'_> {
    /// Captures the arithmetic mean of `hc_count` post-combine hyper-connection streams from
    /// `self.scratch.d_hyper` into `tap_buf` for bidirectional DFlash2 (`is_causal == false`),
    /// gathering across TP4 ranks when sequence-parallel HC (`sp_hc_active`) is active.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture_dflash2_hyper_mean_tap(
        &self,
        comm: Option<&Comm>,
        tap_buf: &DeviceBuffer,
        sp_hc_active: bool,
        sp_row_start: usize,
        sp_my_rows: i32,
        sp_lt: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        if sp_hc_active {
            let hyper_row_bytes = (sh.hyper_dim as usize) * 2;
            let hidden_row_bytes = (sh.hidden_size as usize) * 2;
            if sp_my_rows > 0 {
                ops_hc::hc_stream_mean_fp16(
                    DevicePtr::from_buf_offset(&sc.d_hyper, sp_row_start * hyper_row_bytes),
                    DeviceMutPtr::from_buf_offset(tap_buf, sp_row_start * hidden_row_bytes),
                    sp_my_rows,
                    sh.hc_count,
                    sh.hidden_size,
                    stream,
                )?;
            }
            ops_comm::all_gather(
                require_comm(comm, "TP4 SP-HC DFlash2 hyper-mean gather")?,
                DevicePtr::from_buf_offset(tap_buf, sp_row_start * hidden_row_bytes),
                DeviceMutPtr::from_buf(tap_buf),
                sp_lt * (sh.hidden_size as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        } else {
            ops_hc::hc_stream_mean_fp16(
                DevicePtr::from_buf(&sc.d_hyper),
                DeviceMutPtr::from_buf(tap_buf),
                num_tokens,
                sh.hc_count,
                sh.hidden_size,
                stream,
            )?;
        }
        Ok(())
    }
}
