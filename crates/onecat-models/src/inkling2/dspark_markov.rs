// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2-Mini DSpark-7 Recurrent (`rnn_hidden`) Markov Head.
//
// Exact `v1.6.1:vllm/models/inkling2/sm70/dspark.py::Inkling2MarkovHead` & `ops/dspark_markov.py`:
//   - Load-time fold of `hidden_out` into TP-local `lm_head`:
//       `fold_weight = lm_head @ hidden_out.weight` (`[vocab_local, rank]` FP16)
//       `fold_bias   = lm_head @ hidden_out.bias`   (`[vocab_local]` FP32)
//   - Load-time split of `rnn_proj.weight` (`[3r, 2r + 2H]`) into `w_state [3r, 2r]` and `w_ctx [3r, 2H]`.
//   - Per-sequence `f_rnn` (`[max_batch, H]` FP16) updated via `spec_mix_rmsnorm_fp16` on the last
//     committed token's tapped target features using `fuse_alpha[num_draft_layers]` + `dflare_norm`.
//   - Per-round sampling over MASK rows `1..k1` (`sample_from_anchor = false`):
//       1) `base_logits = hidden_mask @ lm_head^T` (FP32)
//       2) Recurrence step `s = 0..k`:
//            `ctx = [hidden_mask[b, s], f_rnn[b]] @ w_ctx^T + rnn_bias` (FP32)
//            `spec_markov_rnn_step` -> updates FP32 `state`, emits FP16 `latent = tanh(out)`
//            `spec_markov_vocab_argmax` -> `softcap(base_logits + latent @ fold_weight^T + fold_bias)`
//            TP argmax reduction -> `prev_tokens` & draft output token `s`!

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc,
    OnecatSliceCopyDesc, OnecatSpecMixRmsNormDesc, OnecatSpecRnnMarkovDesc, OnecatStream, Session,
};
use onecat_weights::WeightArena;

use crate::MtpRoundInput;

use super::Inkling2Rank;

/// IEEE-754 FP32 -> FP16 round-to-nearest-even (used once at startup for tiny bias vectors).
#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7C00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - exp16);
        let round = (m + 1) >> 1;
        return sign | (round as u16);
    }
    let half_m = mant >> 13;
    let rem = mant & 0x1FFF;
    let carry = u32::from(rem > 0x1000 || (rem == 0x1000 && (half_m & 1) != 0));
    let out_m = half_m + carry;
    if out_m >= 0x400 {
        let next_exp = exp16 + 1;
        if next_exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((next_exp as u16) << 10)
        }
    } else {
        sign | ((exp16 as u16) << 10) | (out_m as u16)
    }
}

fn load_bias_as_fp16(
    sess: &Session,
    arena: &WeightArena,
    key: &str,
    expected_len: usize,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let Some((meta, ptr)) = arena.get_opt(key) else {
        return Ok(sess.alloc_zeroed(expected_len * 2, stream)?);
    };
    let len: usize = meta.shape.iter().copied().product::<i64>().max(0) as usize;
    if len != expected_len {
        bail!("DSpark bias '{key}' len {len} != expected {expected_len}");
    }
    let buf = sess.alloc_buffer(expected_len * 2)?;
    if meta.dtype == OnecatDtype::ONECAT_DTYPE_FP16 {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&buf),
            DevicePtr::from_raw(ptr),
            expected_len * 2,
            stream,
        )?;
    } else {
        let vals = ops_mem::read_device_vec::<f32>(DevicePtr::from_raw(ptr), len, stream)?;
        let f16s: Vec<u16> = vals.into_iter().map(f32_to_f16).collect();
        buf.copy_from_host_slice(&f16s, stream)?;
    }
    Ok(buf)
}

pub(super) struct RnnMarkovHead {
    pub(super) markov_w1: DevicePtr,
    pub(super) dflare_norm: DevicePtr,
    pub(super) rank: i32,
    pub(super) max_batch: usize,
    pub(super) d_w_state: DeviceBuffer,
    pub(super) d_w_ctx: DeviceBuffer,
    pub(super) d_rnn_bias_fp16: DeviceBuffer,
    pub(super) d_fold_weight: DeviceBuffer,
    pub(super) d_fold_bias: DeviceBuffer,
    pub(super) d_seq_f_rnn: DeviceBuffer,
    pub(super) d_batch_f_rnn: DeviceBuffer,
    pub(super) d_mask_hidden: DeviceBuffer,
    pub(super) d_ctx_in: DeviceBuffer,
    pub(super) d_ctx_f32: DeviceBuffer,
    pub(super) d_base_logits_f32: DeviceBuffer,
    pub(super) d_state_f32: DeviceBuffer,
    pub(super) d_latent_f16: DeviceBuffer,
    pub(super) d_prev_tokens: DeviceBuffer,
    pub(super) d_row_indices: DeviceBuffer,
}

impl RnnMarkovHead {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_build(
        sess: &Session,
        arena: &WeightArena,
        markov_rank_cfg: i32,
        hidden_size: i32,
        max_batch: usize,
        num_spec: usize,
        lm_head_fp16: Option<DevicePtr>,
        vocab_local: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let (
            Some((_, w1_ptr)),
            Some((rp_meta, rp_ptr)),
            Some((ho_meta, ho_ptr)),
            Some((_, dn_ptr)),
            Some(lm_head_ptr),
        ) = (
            arena.get_opt("dspark.markov_head.markov_w1.weight"),
            arena.get_opt("dspark.markov_head.rnn_proj.weight"),
            arena.get_opt("dspark.markov_head.hidden_out.weight"),
            arena.get_opt("dspark.markov_head.dflare_norm.weight"),
            lm_head_fp16,
        )
        else {
            return Ok(None);
        };
        if rp_meta.shape.len() != 2 || ho_meta.shape.len() != 2 {
            bail!(
                "invalid DSpark rnn_hidden Markov shapes: rnn_proj={:?}, hidden_out={:?}",
                rp_meta.shape,
                ho_meta.shape
            );
        }
        let h = hidden_size as usize;
        let rank = if ho_meta.shape[1] > 0 {
            ho_meta.shape[1] as i32
        } else {
            markov_rank_cfg
        };
        let r = rank as usize;
        if rank <= 0
            || rp_meta.shape[0] as usize != 3 * r
            || rp_meta.shape[1] as usize != 2 * r + 2 * h
            || ho_meta.shape[0] as usize != h
        {
            bail!(
                "DSpark rnn_hidden Markov shape mismatch: rank={rank}, H={h}, rnn_proj={:?}, hidden_out={:?}",
                rp_meta.shape,
                ho_meta.shape
            );
        }

        // 1. Split `rnn_proj.weight [3r, 2r + 2H]` into contiguous `w_state [3r, 2r]` and `w_ctx [3r, 2H]`.
        let total_cols = (2 * r + 2 * h) as i32;
        let d_w_state = sess.alloc_buffer(3 * r * 2 * r * 2)?;
        let d_w_ctx = sess.alloc_buffer(3 * r * 2 * h * 2)?;
        ops_tensor::tensor_slice_copy_fp16(
            &OnecatSliceCopyDesc {
                src: rp_ptr,
                dst: d_w_state.as_mut_ptr(),
                num_rows: 3 * rank,
                copy_cols: 2 * rank,
                src_stride: total_cols,
                src_col_off: 0,
                dst_stride: 2 * rank,
                dst_col_off: 0,
            },
            stream,
        )?;
        ops_tensor::tensor_slice_copy_fp16(
            &OnecatSliceCopyDesc {
                src: rp_ptr,
                dst: d_w_ctx.as_mut_ptr(),
                num_rows: 3 * rank,
                copy_cols: 2 * hidden_size,
                src_stride: total_cols,
                src_col_off: 2 * rank,
                dst_stride: 2 * hidden_size,
                dst_col_off: 0,
            },
            stream,
        )?;
        let d_rnn_bias_fp16 = load_bias_as_fp16(
            sess,
            arena,
            "dspark.markov_head.rnn_proj.bias",
            3 * r,
            stream,
        )?;

        // 2. Fold `hidden_out` into TP-local `lm_head`:
        //    `fold_weight [vocab_local, rank] = lm_head [vocab_local, H] @ hidden_out.weight [H, rank]`
        //    `fold_bias   [vocab_local]       = lm_head [vocab_local, H] @ hidden_out.bias   [H]`
        let ho_host = ops_mem::read_device_vec::<u16>(DevicePtr::from_raw(ho_ptr), h * r, stream)?;
        let mut ho_t = vec![0u16; r * h];
        for row in 0..h {
            for col in 0..r {
                ho_t[col * h + row] = ho_host[row * r + col];
            }
        }
        let d_ho_t = sess.alloc_buffer(r * h * 2)?;
        d_ho_t.copy_from_host_slice(&ho_t, stream)?;
        let d_ho_bias_f16 =
            load_bias_as_fp16(sess, arena, "dspark.markov_head.hidden_out.bias", h, stream)?;

        let vl = vocab_local as usize;
        let d_fold_weight = sess.alloc_buffer(vl * r * 2)?;
        let d_fold_bias = sess.alloc_buffer(vl * 4)?;
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: lm_head_ptr.as_ptr(),
                b: d_ho_t.as_ptr(),
                bias: std::ptr::null(),
                c: d_fold_weight.as_mut_ptr(),
                m: vocab_local,
                n: rank,
                k: hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            },
            stream,
        )?;
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: lm_head_ptr.as_ptr(),
                b: d_ho_bias_f16.as_ptr(),
                bias: std::ptr::null(),
                c: d_fold_bias.as_mut_ptr(),
                m: vocab_local,
                n: 1,
                k: hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
            },
            stream,
        )?;
        ops_mem::stream_sync(stream)?;

        let d_seq_f_rnn = sess.alloc_zeroed(max_batch * h * 2, stream)?;
        let d_batch_f_rnn = sess.alloc_buffer(max_batch * h * 2)?;
        let d_mask_hidden = sess.alloc_buffer(max_batch * num_spec.max(1) * h * 2)?;
        let d_ctx_in = sess.alloc_buffer(max_batch * 2 * h * 2)?;
        let d_ctx_f32 = sess.alloc_buffer(max_batch * 3 * r * 4)?;
        let d_base_logits_f32 = sess.alloc_buffer(max_batch * num_spec.max(1) * vl * 4)?;
        let d_state_f32 = sess.alloc_zeroed(max_batch * r * 4, stream)?;
        let d_latent_f16 = sess.alloc_buffer(max_batch * r * 2)?;
        let d_prev_tokens = sess.alloc_zeroed(max_batch * 4, stream)?;
        let d_row_indices = sess.alloc_zeroed(max_batch * 4, stream)?;

        Ok(Some(Self {
            markov_w1: DevicePtr::from_raw(w1_ptr),
            dflare_norm: DevicePtr::from_raw(dn_ptr),
            rank,
            max_batch,
            d_w_state,
            d_w_ctx,
            d_rnn_bias_fp16,
            d_fold_weight,
            d_fold_bias,
            d_seq_f_rnn,
            d_batch_f_rnn,
            d_mask_hidden,
            d_ctx_in,
            d_ctx_f32,
            d_base_logits_f32,
            d_state_f32,
            d_latent_f16,
            d_prev_tokens,
            d_row_indices,
        }))
    }

    /// Updates persistent per-`mtp_slot` `f_rnn` from tapped target features at `src_rows`
    /// using `fuse_alpha[num_draft_layers]` + `dflare_norm`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_seq_f_rnn(
        &self,
        taps_ptr: DevicePtr,
        tap_stride_tokens: i32,
        num_taps: i32,
        alpha_last_row: DevicePtr,
        src_rows: &[i32],
        mtp_slots: &[i32],
        hidden_size: i32,
        rms_eps: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut valid_rows = Vec::with_capacity(src_rows.len());
        let mut valid_slots = Vec::with_capacity(src_rows.len());
        for (&r, &s) in src_rows.iter().zip(mtp_slots.iter()) {
            if r >= 0 && s >= 0 && (s as usize) < self.max_batch {
                valid_rows.push(r);
                valid_slots.push(s as usize);
            }
        }
        if valid_rows.is_empty() {
            return Ok(());
        }
        self.d_row_indices
            .copy_from_host_slice(&valid_rows, stream)?;
        ops_spec::spec_mix_rmsnorm_fp16(
            &OnecatSpecMixRmsNormDesc {
                taps: taps_ptr.as_ptr(),
                row_indices: self.d_row_indices.as_ptr() as *const i32,
                alpha_fp32: alpha_last_row.as_typed_ptr::<f32>(),
                norm_weight: self.dflare_norm.as_ptr(),
                output: self.d_batch_f_rnn.as_mut_ptr(),
                num_rows: valid_rows.len() as i32,
                num_taps,
                tap_stride_tokens,
                hidden_size,
                eps: rms_eps,
            },
            stream,
        )?;
        let row_bytes = (hidden_size as usize) * 2;
        for (j, &slot) in valid_slots.iter().enumerate() {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&self.d_seq_f_rnn, slot * row_bytes),
                DevicePtr::from_buf_offset(&self.d_batch_f_rnn, j * row_bytes),
                row_bytes,
                stream,
            )?;
        }
        Ok(())
    }
}

impl Inkling2Rank {
    /// Samples `k` draft tokens per sequence from DSpark mask rows `1..k1` (`sample_from_anchor = false`)
    /// using the exact `v1.6.1` folded `rnn_hidden` Markov head.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sample_rnn_markov_drafts(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        actual_b: usize,
        k: usize,
        k1: usize,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let ds = self
            .dspark
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
        let mk = ds
            .rnn_markov
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DSpark rnn_hidden Markov head missing"))?;
        let lm_head_fp16 = self
            .lm_head
            .weight
            .as_fp16_ptr()
            .ok_or_else(|| anyhow::anyhow!("DSpark rnn_hidden Markov requires FP16 lm_head"))?;
        let h = self.hidden_size;
        let h_usize = h as usize;
        let row_bytes = h_usize * 2;
        let vl = self.lm_head.vocab_local;

        // 1. Extract MASK rows `1..k1` from `ds.d_hidden [actual_b, k1, H]` -> `mk.d_mask_hidden [actual_b, k, H]`.
        for b in 0..actual_b {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&mk.d_mask_hidden, b * k * row_bytes),
                DevicePtr::from_buf_offset(&ds.d_hidden, (b * k1 + 1) * row_bytes),
                k * row_bytes,
                stream,
            )?;
            let slot = round
                .mtp_seq_slots
                .get(b)
                .copied()
                .unwrap_or(0)
                .clamp(0, (mk.max_batch - 1) as i32) as usize;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&mk.d_batch_f_rnn, b * row_bytes),
                DevicePtr::from_buf_offset(&mk.d_seq_f_rnn, slot * row_bytes),
                row_bytes,
                stream,
            )?;
        }

        // 2. FP32 base logits over all `actual_b * k` mask rows: `[B * k, H] @ [vocab_local, H]^T`.
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: mk.d_mask_hidden.as_ptr(),
                b: lm_head_fp16.as_ptr(),
                bias: std::ptr::null(),
                c: mk.d_base_logits_f32.as_mut_ptr(),
                m: (actual_b * k) as i32,
                n: vl,
                k: h,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
            },
            stream,
        )?;

        // 3. Zero recurrent state and seed `prev_tokens = last_accepted_tokens`.
        ops_mem::memset_async(
            DeviceMutPtr::from_buf(&mk.d_state_f32),
            0,
            actual_b * (mk.rank as usize) * 4,
            stream,
        )?;
        mk.d_prev_tokens
            .copy_from_host_slice(&round.last_accepted_tokens[..actual_b], stream)?;

        // 4. Autoregressive Markov loop over draft steps `0..k`.
        let b_i32 = actual_b as i32;
        for step in 0..k {
            ops_tensor::tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: mk.d_mask_hidden.as_ptr(),
                    dst: mk.d_ctx_in.as_mut_ptr(),
                    num_rows: b_i32,
                    copy_cols: h,
                    src_stride: (k as i32) * h,
                    src_col_off: (step as i32) * h,
                    dst_stride: 2 * h,
                    dst_col_off: 0,
                },
                stream,
            )?;
            ops_tensor::tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: mk.d_batch_f_rnn.as_ptr(),
                    dst: mk.d_ctx_in.as_mut_ptr(),
                    num_rows: b_i32,
                    copy_cols: h,
                    src_stride: h,
                    src_col_off: 0,
                    dst_stride: 2 * h,
                    dst_col_off: h,
                },
                stream,
            )?;
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: mk.d_ctx_in.as_ptr(),
                    b: mk.d_w_ctx.as_ptr(),
                    bias: mk.d_rnn_bias_fp16.as_ptr(),
                    c: mk.d_ctx_f32.as_mut_ptr(),
                    m: b_i32,
                    n: 3 * mk.rank,
                    k: 2 * h,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: true,
                    accumulate_fp32: true,
                },
                stream,
            )?;
            ops_spec::spec_markov_rnn_step(
                &OnecatSpecRnnMarkovDesc {
                    ctx_fp32: mk.d_ctx_f32.as_ptr() as *const f32,
                    w_state_fp16: mk.d_w_state.as_ptr(),
                    markov_w1_fp16: mk.markov_w1.as_ptr(),
                    prev_tokens: mk.d_prev_tokens.as_ptr() as *const i32,
                    state_inout_fp32: mk.d_state_f32.as_mut_ptr() as *mut f32,
                    latent_out_fp16: mk.d_latent_f16.as_mut_ptr(),
                    num_seqs: b_i32,
                    rank_dim: mk.rank,
                    ..Default::default()
                },
                stream,
            )?;
            let base_off = step * (vl as usize) * 4;
            ops_spec::spec_markov_vocab_argmax(
                &OnecatSpecRnnMarkovDesc {
                    latent_out_fp16: mk.d_latent_f16.as_mut_ptr(),
                    base_logits: DevicePtr::from_buf_offset(&mk.d_base_logits_f32, base_off)
                        .as_ptr(),
                    fold_weight_fp16: mk.d_fold_weight.as_ptr(),
                    fold_bias_fp32: mk.d_fold_bias.as_ptr() as *const f32,
                    out_max_vals: self.lm_head.d_local_max_vals.as_mut_ptr() as *mut f32,
                    out_max_ids: self.lm_head.d_local_max_ids.as_mut_ptr() as *mut i32,
                    workspace: self.d_workspace.as_mut_ptr(),
                    workspace_bytes: self.d_workspace.len(),
                    num_seqs: b_i32,
                    rank_dim: mk.rank,
                    local_vocab_size: vl,
                    vocab_offset: if self.lm_head.is_sharded() {
                        self.lm_head.vocab_offset
                    } else {
                        0
                    },
                    unpadded_vocab_size: self.unpadded_vocab_size,
                    base_row_stride: (k as i32) * vl,
                    softcap: self.final_logit_softcapping,
                    base_logits_fp32: true,
                    ..Default::default()
                },
                stream,
            )?;
            if self.tp_size > 1 && self.lm_head.is_sharded() {
                self.lm_head.finish_greedy_argmax(
                    comm,
                    b_i32,
                    DeviceMutPtr::from_buf(&mk.d_prev_tokens),
                    true,
                    true,
                    false,
                    stream,
                )?;
            } else {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&mk.d_prev_tokens),
                    DevicePtr::from_buf(&self.lm_head.d_local_max_ids),
                    actual_b * 4,
                    stream,
                )?;
            }
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&ds.d_draft_out, step * actual_b * 4),
                DevicePtr::from_buf(&mk.d_prev_tokens),
                actual_b * 4,
                stream,
            )?;
        }

        let mut step_major = vec![0i32; k * actual_b];
        ds.d_draft_out.copy_to_host_slice(&mut step_major, stream)?;
        ops_mem::stream_sync(stream)?;
        let mut drafts = vec![0i32; actual_b * k];
        for step in 0..k {
            for b in 0..actual_b {
                drafts[b * k + step] = step_major[step * actual_b + b];
            }
        }
        Ok(drafts)
    }
}
