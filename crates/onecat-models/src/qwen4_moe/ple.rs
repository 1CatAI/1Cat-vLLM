// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4 Layer-1 PLE N-gram table, async DMA, and dilated conv layer (safe Rust).

use std::sync::Arc;
use std::sync::atomic::AtomicI64;

use anyhow::{Context, Result};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mem::{MmapReadOnly, decode_fp8_row_lut};
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatGemmFp16MultiDesc, OnecatGemmInt8Qpn8Desc, OnecatHcNormDesc,
    OnecatNgramDilatedConvDesc, OnecatNgramGateDesc, OnecatStream, Session,
};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;

use super::linear::{linear_forward_fast, pack_m8_concat};
use super::shared::Qwen4ExecView;
use super::types::{PleScratch, PleShared, PleTable};
use super::{
    PlePrefetchYieldGuard, decode_ple_rows_parallel, decode_ple_rows_serial, ple_ram_mode_is_anon,
    prefetch_ple_row, record_already_warm, start_ple_prefetch_if_cold,
};

// ============================================================================
// Exact OCP FP8 E4M3FN -> IEEE FP16 Conversion for Precomputed PLE LUT
// (reuses `onecat_weights` shared FP8/FP16 helpers with exact NaN->0 & +-65504 clamp)
// ============================================================================

fn build_ple_fp8_to_fp16_lut(weight_scale: f32) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for (b, slot) in lut.iter_mut().enumerate() {
        let raw = onecat_weights::pack_ops::fp8_e4m3_to_f32(b as u8);
        let scaled = if raw.is_nan() {
            0.0f32
        } else {
            (raw * weight_scale).clamp(-65504.0, 65504.0)
        };
        *slot = onecat_weights::f32_to_f16(scaled);
    }
    lut
}

#[allow(clippy::too_many_arguments)]
pub(super) fn init_ple_state(
    sess: &Session,
    arena: &WeightArena,
    num_layers: usize,
    rank: usize,
    hidden_size: i32,
    hyper_dim: i32,
    max_step_tokens: usize,
    total_gdn_slots: usize,
    stream: OnecatStream,
) -> Result<Option<(Arc<PleShared>, PleScratch)>> {
    if std::env::var("ONECAT_DISABLE_NATIVE_PLE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        if rank == 0 {
            info!("native Qwen4 Layer-1 PLE disabled via ONECAT_DISABLE_NATIVE_PLE=1 (0 RAM PLE)");
        }
        return Ok(None);
    }
    // Dynamic PLE discovery across all layers (RAM-mmappable ple_ngram_fp8.bin -> zero VRAM!)
    let mut found_meta = None;
    for li in 0..num_layers.max(2) {
        if let Some(m) = arena.get_opt(&format!("layers.{li}.ple.meta_i64")) {
            found_meta = Some(m);
            break;
        }
    }
    let Some((meta_t, meta_ptr)) = found_meta else {
        return Ok(None);
    };
    let meta_vals: Vec<i64> = ops_mem::read_device_vec(
        DevicePtr::from_raw(meta_ptr),
        meta_t.shape[0] as usize,
        stream,
    )?;
    let ple_layer_idx = meta_vals[0] as usize;
    let ple_num_rows = meta_vals[1] as usize;
    let ple_row_dim = meta_vals[2] as usize;
    let eos_token_id = meta_vals[3];

    let (_, mult_ptr) = arena.get(&format!("layers.{ple_layer_idx}.ple.layer_multipliers"))?;
    let (_, offs_ptr) = arena.get(&format!("layers.{ple_layer_idx}.ple.ngram_heads_offsets"))?;
    let (_, vsiz_ptr) = arena.get(&format!(
        "layers.{ple_layer_idx}.ple.ngram_heads_vocab_sizes"
    ))?;
    let (_, ws_ptr) = arena.get(&format!("layers.{ple_layer_idx}.ple.weight_scale"))?;
    let (path_meta, path_ptr) =
        arena.get(&format!("layers.{ple_layer_idx}.ple.table_path_utf8"))?;

    let mult_v: Vec<i64> = ops_mem::read_device_vec(DevicePtr::from_raw(mult_ptr), 3, stream)?;
    let offs_v: Vec<i64> = ops_mem::read_device_vec(DevicePtr::from_raw(offs_ptr), 16, stream)?;
    let vsiz_v: Vec<i64> = ops_mem::read_device_vec(DevicePtr::from_raw(vsiz_ptr), 16, stream)?;
    let ws_v: Vec<f32> = ops_mem::read_device_vec(DevicePtr::from_raw(ws_ptr), 1, stream)?;
    let path_bytes: Vec<u8> = ops_mem::read_device_vec(
        DevicePtr::from_raw(path_ptr),
        path_meta.shape[0] as usize,
        stream,
    )?;
    let path_str = String::from_utf8(path_bytes)
        .with_context(|| format!("invalid UTF-8 in layers.{ple_layer_idx}.ple.table_path_utf8"))?;
    let table_path = onecat_weights::validate_local_ple_sidecar(
        arena.pack_dir(),
        &path_str,
        ple_num_rows,
        ple_row_dim,
    )?;
    let expected_bytes = ple_num_rows
        .checked_mul(ple_row_dim)
        .filter(|&n| n > 0)
        .ok_or_else(|| anyhow::anyhow!("invalid PLE table shape {ple_num_rows}x{ple_row_dim}"))?;
    let use_anon_ram = ple_ram_mode_is_anon();
    let t_ple = std::time::Instant::now();
    let mmap = if use_anon_ram {
        MmapReadOnly::open_ram_shared(&table_path).with_context(|| {
            format!(
                "failed to load local PLE sidecar '{}' into shared anonymous RAM",
                table_path.display()
            )
        })?
    } else {
        MmapReadOnly::open_random(&table_path).with_context(|| {
            format!(
                "failed to mmap local PLE sidecar '{}'",
                table_path.display()
            )
        })?
    };
    anyhow::ensure!(
        mmap.len() == expected_bytes,
        "local PLE sidecar '{}' mapped {} bytes, expected {} bytes ({} rows x {} dim)",
        table_path.display(),
        mmap.len(),
        expected_bytes,
        ple_num_rows,
        ple_row_dim
    );
    if rank == 0 {
        if use_anon_ram {
            record_already_warm(mmap.len() as u64);
        } else {
            start_ple_prefetch_if_cold(&table_path, &mmap);
        }
    }

    let mut multipliers = [0i64; 3];
    multipliers.copy_from_slice(&mult_v);
    let mut head_offsets = [0i64; 16];
    head_offsets.copy_from_slice(&offs_v);
    let mut head_vocab_sizes = [0i64; 16];
    head_vocab_sizes.copy_from_slice(&vsiz_v);

    let ple_conv_slot_bytes = (hyper_dim as usize) * 9 * 2;
    let conv_state = sess.alloc_zeroed(total_gdn_slots * ple_conv_slot_bytes, stream)?;
    let scratch = PleScratch::alloc(sess, hidden_size, hyper_dim, max_step_tokens, stream)?;

    let key_proj = LinearWeight::resolve(arena, &format!("layers.{ple_layer_idx}.ple.key_proj"))?;
    let value_proj =
        LinearWeight::resolve(arena, &format!("layers.{ple_layer_idx}.ple.value_proj"))?;
    let (_, norm_key) = arena.get(&format!("layers.{ple_layer_idx}.ple.norm_key.weight"))?;
    let (_, norm_query) = arena.get(&format!("layers.{ple_layer_idx}.ple.norm_query.weight"))?;
    let (_, norm_conv) = arena.get(&format!("layers.{ple_layer_idx}.ple.norm_conv.weight"))?;
    let (_, conv_weight) = arena.get(&format!("layers.{ple_layer_idx}.ple.conv1d.weight"))?;

    if rank == 0 {
        if mmap.is_anon_ram() {
            info!(
                ple_layer_idx,
                rows = ple_num_rows,
                row_dim = ple_row_dim,
                weight_scale = ws_v[0],
                gb = format_args!("{:.2}", mmap.len() as f64 / 1e9),
                elapsed_s = format_args!("{:.3}", t_ple.elapsed().as_secs_f64()),
                table = %table_path.display(),
                "loaded dedicated RAM-resident PLE FP8 ngram table (0 VRAM, THP anonymous RAM, non-evictable)"
            );
        } else {
            info!(
                ple_layer_idx,
                rows = ple_num_rows,
                row_dim = ple_row_dim,
                weight_scale = ws_v[0],
                table = %table_path.display(),
                "mapped RAM-resident PLE FP8 ngram table (0 VRAM)"
            );
        }
    }

    let (m8_kv_proj, m8_kv_ns) = if let (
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
    ) = (&key_proj, &value_proj)
    {
        if *kk == *vk {
            (
                pack_m8_concat(sess, &[(*kw, *kn), (*vw, *vn)], *kk, stream)?,
                [*kn, *vn],
            )
        } else {
            (None, [0, 0])
        }
    } else {
        (None, [0, 0])
    };

    let ngram_ctx = (0..total_gdn_slots)
        .map(|_| [AtomicI64::new(eos_token_id), AtomicI64::new(eos_token_id)])
        .collect();
    let shared = Arc::new(PleShared {
        layer_idx: ple_layer_idx,
        key_proj,
        value_proj,
        m8_kv_proj,
        m8_kv_ns,
        norm_key: DevicePtr::from_raw(norm_key),
        norm_query: DevicePtr::from_raw(norm_query),
        norm_conv: DevicePtr::from_raw(norm_conv),
        conv_weight: DevicePtr::from_raw(conv_weight),
        conv_state,
        conv_slot_bytes: ple_conv_slot_bytes,
        table: PleTable {
            mmap,
            num_rows: ple_num_rows,
            row_dim: ple_row_dim,
            eos_token_id,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            fp8_lut: build_ple_fp8_to_fp16_lut(ws_v[0]),
        },
        ngram_ctx,
    });
    Ok(Some((shared, scratch)))
}

impl PleTable {
    #[inline(always)]
    fn compute_token_row_offs(&self, current: i64, prev1: i64, prev2: i64, out_offs: &mut [usize]) {
        let eos = self.eos_token_id;
        let p2 = if prev1 == eos { eos } else { prev2 };
        let mixed2 =
            current.wrapping_mul(self.multipliers[0]) ^ prev1.wrapping_mul(self.multipliers[1]);
        let mixed3 = mixed2 ^ p2.wrapping_mul(self.multipliers[2]);
        let row_dim = self.row_dim;
        let max_rows = self.num_rows;
        for (h, offset) in out_offs.iter_mut().take(16).enumerate() {
            let mixed = if h < 8 { mixed2 } else { mixed3 };
            let row = (mixed.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h]) as usize;
            *offset = row.min(max_rows - 1) * row_dim;
        }
    }

    #[inline]
    fn fill_token_embedding_into(&self, dst: &mut [u16], current: i64, prev1: i64, prev2: i64) {
        let table = self.mmap.as_slice();
        let row_dim = self.row_dim;
        let mut row_offs = [0usize; 16];
        self.compute_token_row_offs(current, prev1, prev2, &mut row_offs);
        for &off in &row_offs {
            prefetch_ple_row(table, off, row_dim);
        }
        for (h, &off) in row_offs.iter().enumerate() {
            let src = &table[off..off + row_dim];
            let out_slice = &mut dst[h * row_dim..(h + 1) * row_dim];
            decode_fp8_row_lut(src, out_slice, &self.fp8_lut);
        }
    }
}

impl PleScratch {
    #[inline]
    fn submit_ple_h2d(
        &self,
        slot_idx: u32,
        nbytes: usize,
        wait_compute_stream: Option<OnecatStream>,
        h2d_stream: OnecatStream,
        overlap_layer0: bool,
    ) -> Result<()> {
        if let Some(comp_stream) = wait_compute_stream
            && comp_stream != h2d_stream
        {
            // Wait on `d_emb_safe` (recorded right after Layer 1 consumes `self.d_emb`
            // in `run_ple_layer`) so back-to-back multi-chunk prefills overlap next-chunk
            // PLE H2D across Layers 2..39 without overwriting live Layer-1 inputs.
            ops_mem::stream_wait_event(h2d_stream, &self.d_emb_safe)?;
        }
        ops_mem::pinned_ring_submit_h2d(
            &self.pinned_ring,
            slot_idx,
            DeviceMutPtr::from_buf(&self.d_emb),
            nbytes,
            h2d_stream,
        )?;
        if overlap_layer0 {
            self.h2d_done.record(h2d_stream)?;
            self.pending_async_wait.set(true);
        } else {
            self.pending_async_wait.set(false);
        }
        Ok(())
    }
}

impl PleShared {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_batch_embeddings(
        &self,
        scratch: &mut PleScratch,
        token_ids: &[i32],
        query_start_loc: &[i32],
        state_slots: &[i32],
        out_state_slots: Option<&[i32]>,
        num_seqs: usize,
        num_tokens: usize,
        compute_stream: OnecatStream,
        h2d_stream: OnecatStream,
        overlap_layer0: bool,
    ) -> Result<()> {
        let emb_dim = 16 * self.table.row_dim;
        let slot_idx = {
            let ple_yield = PlePrefetchYieldGuard::enter();
            let use_parallel = (ple_yield.is_active() && num_tokens > 16) || num_tokens >= 256;
            let (slot_idx, h_buf) = ops_mem::pinned_ring_acquire_slice::<u16>(
                &mut scratch.pinned_ring,
                num_tokens * emb_dim,
            )?;

            let row_dim = self.table.row_dim;
            let total_rows = num_tokens * 16;
            if total_rows > scratch.row_offs.len() {
                scratch.row_offs.resize(total_rows, 0);
            }
            let row_offs = &mut scratch.row_offs[..total_rows];
            for s in 0..num_seqs {
                let start = query_start_loc[s] as usize;
                let end = query_start_loc[s + 1] as usize;
                let mut ctx = self.ctx_at(state_slots[s]);
                for tok in start..end {
                    let cur = token_ids[tok] as i64;
                    let base = tok * 16;
                    self.table.compute_token_row_offs(
                        cur,
                        ctx[1],
                        ctx[0],
                        &mut row_offs[base..base + 16],
                    );
                    ctx = [ctx[1], cur];
                    if let Some(out_slots) = out_state_slots {
                        self.set_ctx(out_slots[tok], ctx);
                    }
                }
                if out_state_slots.is_none() {
                    self.set_ctx(state_slots[s], ctx);
                }
            }

            let table = self.table.mmap.as_slice();
            let lut = &self.table.fp8_lut;
            if use_parallel {
                decode_ple_rows_parallel(table, row_offs, row_dim, lut, h_buf, num_tokens);
            } else {
                decode_ple_rows_serial(table, row_offs, row_dim, lut, h_buf);
            }
            slot_idx
        };

        scratch.submit_ple_h2d(
            slot_idx,
            num_tokens * emb_dim * 2,
            Some(compute_stream),
            h2d_stream,
            overlap_layer0,
        )
    }

    /// Split-Verify zero-bubble PLE preparation: hides yield-guard entry, `pinned_ring.acquire`,
    /// anchor (`j == 0`) tokens, and padded bucket rows inside `MTP_DRAFT_GRAPH` BEFORE
    /// `wait_for_draft_ids()` syncs `copy_stream`, leaving only `actual_b * k` drafted tokens
    /// on the Layer-0 overlap critical path.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_split_verify_embeddings<'a, F>(
        &self,
        scratch: &mut PleScratch,
        anchor_tokens: &[i32],
        state_slots: &[i32],
        out_state_slots: &[i32],
        actual_b: usize,
        eff_b: usize,
        k: usize,
        h2d_stream: OnecatStream,
        wait_for_draft_ids: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<&'a [i32]>,
    {
        let k1 = k + 1;
        let total = eff_b * k1;
        let row_dim = self.table.row_dim;
        let emb_dim = 16 * row_dim;
        let eos = self.table.eos_token_id;
        let slot_idx = {
            let _ple_yield = PlePrefetchYieldGuard::enter();
            let (slot_idx, h_buf) = ops_mem::pinned_ring_acquire_slice::<u16>(
                &mut scratch.pinned_ring,
                total * emb_dim,
            )?;
            let draft_tokens = actual_b * k;
            if actual_b <= 64 && draft_tokens <= 512 {
                let mut anchor_ctx = [[eos, eos]; 64];
                for s in 0..actual_b {
                    let ctx = self.ctx_at(state_slots[s]);
                    let cur = anchor_tokens[s] as i64;
                    let tok = s * k1;
                    self.table.fill_token_embedding_into(
                        &mut h_buf[tok * emb_dim..(tok + 1) * emb_dim],
                        cur,
                        ctx[1],
                        ctx[0],
                    );
                    anchor_ctx[s] = [ctx[1], cur];
                }
                for (s, &ctx) in anchor_ctx.iter().enumerate().take(actual_b) {
                    self.set_ctx(out_state_slots[s * k1], ctx);
                }
                for (s, &slot) in state_slots.iter().enumerate().take(eff_b).skip(actual_b) {
                    let mut ctx = self.ctx_at(slot);
                    for j in 0..k1 {
                        let tok = s * k1 + j;
                        self.table.fill_token_embedding_into(
                            &mut h_buf[tok * emb_dim..(tok + 1) * emb_dim],
                            0,
                            ctx[1],
                            ctx[0],
                        );
                        ctx = [ctx[1], 0];
                        self.set_ctx(out_state_slots[tok], ctx);
                    }
                }

                let draft_ids = wait_for_draft_ids()?;
                for (s, &init_ctx) in anchor_ctx.iter().enumerate().take(actual_b) {
                    let mut ctx = init_ctx;
                    for j in 0..k {
                        let cur = draft_ids[s * k + j] as i64;
                        let base = (s * k + j) * 16;
                        self.table.compute_token_row_offs(
                            cur,
                            ctx[1],
                            ctx[0],
                            &mut scratch.row_offs[base..base + 16],
                        );
                        ctx = [ctx[1], cur];
                        self.set_ctx(out_state_slots[s * k1 + 1 + j], ctx);
                    }
                }

                let table = self.table.mmap.as_slice();
                let total_rows = draft_tokens * 16;
                const PREFETCH_AHEAD: usize = 16;
                for &off in scratch.row_offs.iter().take(total_rows.min(PREFETCH_AHEAD)) {
                    prefetch_ple_row(table, off, row_dim);
                }
                let mut idx = 0usize;
                for s in 0..actual_b {
                    for j in 0..k {
                        let tok_base = (s * k1 + 1 + j) * 16;
                        for h in 0..16usize {
                            if idx + PREFETCH_AHEAD < total_rows {
                                prefetch_ple_row(
                                    table,
                                    scratch.row_offs[idx + PREFETCH_AHEAD],
                                    row_dim,
                                );
                            }
                            let off = scratch.row_offs[idx];
                            let dst_off = (tok_base + h) * row_dim;
                            decode_fp8_row_lut(
                                &table[off..off + row_dim],
                                &mut h_buf[dst_off..dst_off + row_dim],
                                &self.table.fp8_lut,
                            );
                            idx += 1;
                        }
                    }
                }
            } else {
                let draft_ids = wait_for_draft_ids()?;
                for s in 0..eff_b {
                    let mut ctx = self.ctx_at(state_slots[s]);
                    for j in 0..k1 {
                        let tok = s * k1 + j;
                        let cur = if s >= actual_b {
                            0i64
                        } else if j == 0 {
                            anchor_tokens[s] as i64
                        } else {
                            draft_ids[s * k + (j - 1)] as i64
                        };
                        self.table.fill_token_embedding_into(
                            &mut h_buf[tok * emb_dim..(tok + 1) * emb_dim],
                            cur,
                            ctx[1],
                            ctx[0],
                        );
                        ctx = [ctx[1], cur];
                        self.set_ctx(out_state_slots[tok], ctx);
                    }
                }
            }
            slot_idx
        };

        scratch.submit_ple_h2d(slot_idx, total * emb_dim * 2, None, h2d_stream, true)
    }

    pub(super) fn prepare_padded_decode_embeddings(
        &self,
        scratch: &mut PleScratch,
        token_ids: &[i32],
        state_slots: &[i32],
        actual_b: usize,
        bucket_size: usize,
        h2d_stream: OnecatStream,
    ) -> Result<()> {
        let emb_dim = 16 * self.table.row_dim;
        let slot_idx = {
            let _ple_yield = PlePrefetchYieldGuard::enter();
            let (slot_idx, h_buf) = ops_mem::pinned_ring_acquire_slice::<u16>(
                &mut scratch.pinned_ring,
                bucket_size * emb_dim,
            )?;
            for i in 0..actual_b {
                let slot = state_slots[i];
                let cur = token_ids[i] as i64;
                let ctx = self.ctx_at(slot);
                self.table.fill_token_embedding_into(
                    &mut h_buf[i * emb_dim..(i + 1) * emb_dim],
                    cur,
                    ctx[1],
                    ctx[0],
                );
                self.set_ctx(slot, [ctx[1], cur]);
            }
            for i in actual_b..bucket_size {
                h_buf[i * emb_dim..(i + 1) * emb_dim].fill(0);
            }
            slot_idx
        };
        scratch.submit_ple_h2d(slot_idx, bucket_size * emb_dim * 2, None, h2d_stream, false)
    }
}

impl Qwen4ExecView<'_> {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_ple_layer(
        &self,
        sess: &Session,
        ple: &PleShared,
        ple_scratch: &PleScratch,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        state_slots_ptr: DevicePtr,
        out_state_slots: DevicePtr,
        query_start_loc_ptr: DevicePtr,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        // Wait for overlapped async PCIe DMA of PLE embeddings before Layer 1.
        let was_async = ple_scratch.pending_async_wait.replace(false);
        if was_async {
            ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
        }
        // Fused key + value projection (1 INT8 QPN8 launch at 1 <= M <= 32, cuBLAS for M > 32)
        let mut kv_fused = false;
        if self.allow_m8_decode_proj(max_q_len)
            && num_tokens <= 32
            && let Some(ref pw) = ple.m8_kv_proj
        {
            let outs_arr = [
                DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                DeviceMutPtr::from_buf(&self.scratch.d_hidden),
            ];
            ops_linear::gemm_int8_qpn8_sm70(
                &OnecatGemmInt8Qpn8Desc {
                    a: ple_scratch.d_emb.as_ptr(),
                    codes: pw.codes.as_ptr(),
                    scales_f16: pw.scales_f16.as_ptr(),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                    n_list: ple.m8_kv_ns.as_ptr(),
                    num_outs: ple.m8_kv_ns.len() as i32,
                    m: num_tokens,
                    k: pw.k,
                    alpha: 1.0,
                    ..Default::default()
                },
                stream,
            )?;
            kv_fused = true;
        }
        if !kv_fused
            && num_tokens <= 8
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
            ) = (&ple.key_proj, &ple.value_proj)
            && *kk == *vk
            && (*kk % 64) == 0
            && (*kn % 16) == 0
            && (*vn % 16) == 0
        {
            let ws_arr = [*kw, *vw];
            let outs_arr = [
                DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                DeviceMutPtr::from_buf(&self.scratch.d_hidden),
            ];
            let ns_arr = [*kn, *vn];
            ops_linear::gemm_fp16_multi5_sm70(
                &OnecatGemmFp16MultiDesc {
                    a: ple_scratch.d_emb.as_ptr(),
                    weights: DevicePtr::slice_as_raw_ptrs(&ws_arr),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                    n_list: ns_arr.as_ptr(),
                    num_outs: ns_arr.len() as i32,
                    m: num_tokens,
                    k: *kk,
                    ..Default::default()
                },
                stream,
            )?;
            kv_fused = true;
        }
        if !kv_fused {
            linear_forward_fast(
                &ple.key_proj,
                sess,
                DevicePtr::from_buf(&ple_scratch.d_emb),
                DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            linear_forward_fast(
                &ple.value_proj,
                sess,
                DevicePtr::from_buf(&ple_scratch.d_emb),
                DeviceMutPtr::from_buf(&self.scratch.d_hidden),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        if was_async {
            // Layer 1's key/value projections are the sole consumer of `d_emb`;
            // release it now so next-chunk PLE H2D overlaps Layers 2..39.
            ple_scratch.d_emb_safe.record(stream)?;
        }
        // Fused norm_key + norm_query + ple_gate_mul + norm_conv (1 pass, H=2048 HC=4)
        if self.shared.hidden_size == 2048 && self.shared.hc_count == 4 {
            ops_hc::ngram_embed_gate_norm_fp16(
                &OnecatNgramGateDesc {
                    key: self.scratch.d_hc_gate_logits.as_ptr(),
                    query: self.scratch.d_hyper.as_ptr(),
                    value: self.scratch.d_hidden.as_ptr(),
                    norm_key_w: ple.norm_key.as_ptr(),
                    norm_query_w: ple.norm_query.as_ptr(),
                    norm_conv_w: ple.norm_conv.as_ptr(),
                    out_gated: ple_scratch.d_gated_val.as_mut_ptr(),
                    out_normalized: self.scratch.d_hc_normed.as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    eps: self.shared.rms_eps,
                    ..Default::default()
                },
                stream,
            )?;
        } else {
            ops_hc::hc_rms_norm_fp16(
                &OnecatHcNormDesc {
                    x: self.scratch.d_hc_gate_logits.as_ptr(),
                    weight: ple.norm_key.as_ptr(),
                    output: self.scratch.d_hc_gate_logits.as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    eps: self.shared.rms_eps,
                    per_branch_weight: true,
                    ..Default::default()
                },
                stream,
            )?;
            ops_hc::hc_rms_norm_fp16(
                &OnecatHcNormDesc {
                    x: self.scratch.d_hyper.as_ptr(),
                    weight: ple.norm_query.as_ptr(),
                    output: self.scratch.d_hc_normed.as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    eps: self.shared.rms_eps,
                    per_branch_weight: true,
                    ..Default::default()
                },
                stream,
            )?;
            ops_hc::ngram_embed_gate_mul_fp16(
                &OnecatNgramGateDesc {
                    key: self.scratch.d_hc_gate_logits.as_ptr(),
                    query: self.scratch.d_hc_normed.as_ptr(),
                    value: self.scratch.d_hidden.as_ptr(),
                    out_gated: ple_scratch.d_gated_val.as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    ..Default::default()
                },
                stream,
            )?;
            ops_hc::hc_rms_norm_fp16(
                &OnecatHcNormDesc {
                    x: ple_scratch.d_gated_val.as_ptr(),
                    weight: ple.norm_conv.as_ptr(),
                    output: self.scratch.d_hc_normed.as_mut_ptr(),
                    num_tokens,
                    hc_count: self.shared.hc_count,
                    hidden_size: self.shared.hidden_size,
                    eps: self.shared.rms_eps,
                    per_branch_weight: true,
                    ..Default::default()
                },
                stream,
            )?;
        }
        // Dilated causal Conv1D (d=3, k=4, state=9) + SiLU + hyper += gated_val + conv_out
        ops_hc::ngram_embed_dilated_conv_add_fp16(
            &OnecatNgramDilatedConvDesc {
                conv_in: self.scratch.d_hc_normed.as_ptr(),
                gated_value: ple_scratch.d_gated_val.as_ptr(),
                conv_weight: ple.conv_weight.as_ptr(),
                conv_state: ple.conv_state.as_mut_ptr(),
                state_slots: state_slots_ptr.as_typed_ptr::<i32>(),
                out_state_slots: out_state_slots.as_typed_ptr::<i32>(),
                query_start_loc: query_start_loc_ptr.as_typed_ptr::<i32>(),
                hyper_inout: self.scratch.d_hyper.as_mut_ptr(),
                num_seqs,
                num_tokens,
                channels: self.shared.hyper_dim,
            },
            stream,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_parallel_ple_decode_matches_serial_and_direct_bit_for_bit() {
        let (num_rows, row_dim, eos, n) = (512usize, 128usize, 151_645i64, 2071usize);
        let bytes: Vec<u8> = (0..512 * 128).map(|i| (i % 251) as u8).collect();
        let name = format!("onecat_ple_par_{}.bin", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, &bytes).unwrap();
        let mmap = MmapReadOnly::open_random(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let table = PleTable {
            mmap,
            num_rows,
            row_dim,
            eos_token_id: eos,
            multipliers: [1_000_003, 1_000_033, 1_000_037],
            head_offsets: std::array::from_fn(|h| (h as i64) * 32),
            head_vocab_sizes: [32i64; 16],
            fp8_lut: build_ple_fp8_to_fp16_lut(0.5),
        };
        let (emb_dim, qsl) = (16 * row_dim, [0usize, 36, 548, n]);
        let (mut row_offs, mut direct) = (vec![0usize; n * 16], vec![0u16; n * emb_dim]);
        for win in qsl.windows(2) {
            let mut ctx = [eos, eos];
            for tok in win[0]..win[1] {
                let is_eos = tok.is_multiple_of(101);
                let cur = if is_eos { eos } else { tok as i64 + 7 };
                let out = &mut row_offs[tok * 16..(tok + 1) * 16];
                table.compute_token_row_offs(cur, ctx[1], ctx[0], out);
                let dst = &mut direct[tok * emb_dim..(tok + 1) * emb_dim];
                table.fill_token_embedding_into(dst, cur, ctx[1], ctx[0]);
                ctx = [ctx[1], cur];
            }
        }
        let (mut serial, mut par) = (vec![0u16; n * emb_dim], vec![0u16; n * emb_dim]);
        let raw = table.mmap.as_slice();
        decode_ple_rows_serial(raw, &row_offs, row_dim, &table.fp8_lut, &mut serial);
        decode_ple_rows_parallel(raw, &row_offs, row_dim, &table.fp8_lut, &mut par, n);
        assert!(par.iter().any(|&v| v != 0));
        assert_eq!(par, serial);
        assert_eq!(par, direct);
    }
}
