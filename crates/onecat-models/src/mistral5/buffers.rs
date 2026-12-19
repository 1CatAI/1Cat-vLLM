// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) runtime scratch, GDP pool, DCP-DSA KV & MTP3 allocator.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatKvCodec, OnecatStream,
    PinnedBuf, Session, device_query,
};
use onecat_plan::{KvCodecKind, ModelConfig, SM70ExecutionPlan, VramBudget};
use tracing::{info, warn};

use crate::blocks::gdn_pool::compute_dynamic_prefix_gdn_slots_with_kv_floor;
use crate::blocks::{
    GdnPoolConfig, HybridGdnPool, LmHeadConfig, StepDeviceStaging, StepStagingConfig,
    UnifiedLmHead, resolve_max_batch,
};

use super::moe::moe_normed_scratch_bytes;
use super::types::{
    Mistral5DsaKvLayer, Mistral5DsaKvPool, Mistral5MtpState, Mistral5RuntimeAlloc, Mistral5Scratch,
    Mistral5ScratchCfg, Mistral5Weights,
};
use super::vision::MISTRAL5_VISION_SCRATCH_RESERVE_BYTES;
use super::{compute_warmup_vram_reserve, qpn8_qpn4_bytes};

pub(super) const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * 1024 * 1024;
const GIB_U64: u64 = 1024 * 1024 * 1024;
const KV_SAFETY_MARGIN_BYTES: usize = 512 * MIB;
pub(super) const IDX_SCORE_BUF_BASE_ROWS: usize = 64;
pub(super) const IDX_SCORE_CHUNK_ROWS: usize = 256;

/// Inputs for pure DCP-sharded DSA KV + INT8 indexer + MTP FP16 KV block sizing.
#[derive(Debug, Clone, Copy)]
pub(super) struct DsaKvLayoutArgs {
    pub(super) free_vram_bytes: usize,
    pub(super) safety_margin_bytes: usize,
    pub(super) kv_codec_kind: KvCodecKind,
    pub(super) num_dsa_layers: usize,
    pub(super) has_mtp: bool,
    pub(super) block_size: usize,
    pub(super) local_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) dsa_head_dim: usize,
    pub(super) dcp_size: usize,
    pub(super) max_context: usize,
    pub(super) plan_kv_capacity_tokens: usize,
}

/// Per-physical-block byte strides for trunk DSA KV + optional FP16 MTP KV + INT8 indexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DsaKvBlockBytes {
    pub(super) kv_bytes_per_block: usize,
    pub(super) kv_scale_bytes_per_block: usize,
    pub(super) mtp_kv_bytes_per_block: usize,
    pub(super) idx_k_bytes_per_block: usize,
    pub(super) idx_s_bytes_per_block: usize,
    pub(super) bytes_per_phys_block: usize,
}

/// Resolved per-block byte strides and virtual/physical DCP block counts for Mistral 5 DSA KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DsaKvBlockLayout {
    pub(super) kv_codec: OnecatKvCodec,
    pub(super) block_size: usize,
    pub(super) dcp_size: usize,
    pub(super) blk: DsaKvBlockBytes,
    pub(super) usable_virtual_blocks: usize,
    pub(super) phys_blocks: usize,
    pub(super) virtual_dummy_block: i32,
    pub(super) phys_dummy_block: i32,
}

#[inline]
pub(super) fn resolve_dsa_kv_codec(kind: KvCodecKind) -> OnecatKvCodec {
    match kind {
        KvCodecKind::Fp8E4m3 => OnecatKvCodec::ONECAT_KV_FP8_E4M3,
        KvCodecKind::Int8PerTokenHead => OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD,
        KvCodecKind::Fp16 | KvCodecKind::Nvfp4Planar | KvCodecKind::Tq4Nc => {
            OnecatKvCodec::ONECAT_KV_FP16
        }
    }
}

#[inline]
pub(super) fn compute_idx_score_stride(graph_max_kv_len: usize, dcp_size: usize) -> usize {
    let max_kv = graph_max_kv_len.max(64).next_multiple_of(64);
    if max_kv <= 262_144 || dcp_size <= 1 {
        return max_kv;
    }
    ((max_kv / dcp_size) + (max_kv / 4) + 2048)
        .max(262_144)
        .min(max_kv)
        .next_multiple_of(64)
}

#[inline]
pub(super) fn dcp_virtual_to_phys_block(
    block_id: usize,
    usable_virtual_blocks: usize,
    dcp_size: usize,
    dcp_rank: usize,
) -> Option<usize> {
    let dcp = dcp_size.max(1);
    (block_id < usable_virtual_blocks && (dcp <= 1 || block_id % dcp == dcp_rank))
        .then_some(block_id / dcp)
}

pub(super) fn dsa_kv_per_block_bytes(
    kv_codec: OnecatKvCodec,
    num_dsa_layers: usize,
    has_mtp: bool,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    dsa_head_dim: usize,
) -> DsaKvBlockBytes {
    let is_fp16 = kv_codec == OnecatKvCodec::ONECAT_KV_FP16;
    let kv_b = block_size * local_kv_heads * head_dim * if is_fp16 { 2 } else { 1 };
    let sc_b = if is_fp16 {
        0
    } else {
        block_size * local_kv_heads * 4
    };
    // Official `mtp.dsa.fp8_kv_cache: false`: MTP KV stays FP16 with zero KV scales.
    let mtp_b = block_size * local_kv_heads * head_dim * 2;
    let (idx_k, idx_s) = (
        block_size * dsa_head_dim,
        block_size * (dsa_head_dim / 64).max(1) * 4,
    );
    let idx = idx_k + idx_s;
    let bytes_per_phys_block =
        num_dsa_layers * (2 * (kv_b + sc_b) + idx) + if has_mtp { 2 * mtp_b + idx } else { 0 };
    DsaKvBlockBytes {
        kv_bytes_per_block: kv_b,
        kv_scale_bytes_per_block: sc_b,
        mtp_kv_bytes_per_block: mtp_b,
        idx_k_bytes_per_block: idx_k,
        idx_s_bytes_per_block: idx_s,
        bytes_per_phys_block,
    }
}

pub(super) fn compute_dsa_kv_block_layout(args: DsaKvLayoutArgs) -> Result<DsaKvBlockLayout> {
    let (block_size, dcp_size) = (args.block_size.max(1), args.dcp_size.max(1));
    let kv_codec = resolve_dsa_kv_codec(args.kv_codec_kind);
    let blk = dsa_kv_per_block_bytes(
        kv_codec,
        args.num_dsa_layers,
        args.has_mtp,
        block_size,
        args.local_kv_heads.max(1),
        args.head_dim.max(1),
        args.dsa_head_dim.max(64),
    );
    let min_ctx = args
        .max_context
        .max(block_size)
        .div_ceil(block_size)
        .next_multiple_of(dcp_size)
        .max(dcp_size);
    let max_i32 = (i32::MAX as usize / block_size).saturating_sub(1);
    let avail = args
        .free_vram_bytes
        .saturating_sub(args.safety_margin_bytes);
    let usable_virtual_blocks = match avail.checked_div(blk.bytes_per_phys_block) {
        None => min_ctx.min(max_i32),
        Some(phys_cap) => {
            let max_virt = phys_cap.saturating_sub(1).saturating_mul(dcp_size);
            let plan_cap = if args.plan_kv_capacity_tokens > 0 {
                (args.plan_kv_capacity_tokens / block_size).max(min_ctx)
            } else {
                usize::MAX
            };
            let aligned = (max_virt.min(plan_cap).min(max_i32) / dcp_size) * dcp_size;
            VramBudget::require_blocks(aligned + 1, (dcp_size + 1).max(16))?;
            aligned
        }
    };
    let phys_usable = usable_virtual_blocks / dcp_size;
    Ok(DsaKvBlockLayout {
        kv_codec,
        block_size,
        dcp_size,
        blk,
        usable_virtual_blocks,
        phys_blocks: phys_usable + 1,
        virtual_dummy_block: usable_virtual_blocks as i32,
        phys_dummy_block: phys_usable as i32,
    })
}

impl Mistral5DsaKvPool {
    #[inline]
    fn mtp_kv_bytes(&self) -> usize {
        self.kv_bytes_per_block
            * if self.kv_codec == OnecatKvCodec::ONECAT_KV_FP16 {
                1
            } else {
                2
            }
    }

    fn visit_all_slices(
        &self,
        mtp_layer: Option<&Mistral5DsaKvLayer>,
        mut f: impl FnMut(&DeviceBuffer, usize) -> Result<()>,
    ) -> Result<()> {
        let mut visit = |l: &Mistral5DsaKvLayer, kv_b: usize, sc_b: usize| -> Result<()> {
            f(&l.k_cache, kv_b)?;
            f(&l.v_cache, kv_b)?;
            if sc_b > 0 {
                if let Some(ref ks) = l.k_scales {
                    f(ks, sc_b)?;
                }
                if let Some(ref vs) = l.v_scales {
                    f(vs, sc_b)?;
                }
            }
            f(&l.idx_k_cache_i8, self.idx_k_bytes_per_block)?;
            f(&l.idx_k_scales_fp32, self.idx_s_bytes_per_block)
        };
        for l in &self.layers {
            visit(l, self.kv_bytes_per_block, self.kv_scale_bytes_per_block)?;
        }
        if let Some(mtp) = mtp_layer {
            let sc = if mtp.k_scales.is_some() {
                self.kv_scale_bytes_per_block
            } else {
                0
            };
            visit(mtp, self.mtp_kv_bytes(), sc)?;
        }
        Ok(())
    }

    pub(super) fn copy_blocks(
        &self,
        src_blocks: DevicePtr,
        dst_blocks: DevicePtr,
        num_pairs: i32,
        mtp_layer: Option<&Mistral5DsaKvLayer>,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_pairs <= 0 {
            return Ok(());
        }
        self.visit_all_slices(mtp_layer, |buf, bytes| {
            if bytes == 0 || buf.is_empty() {
                return Ok(());
            }
            ops_mla::kv_block_copy_bytes(
                &ops_mla::KvBlockCopyBytesArgs {
                    cache_bytes: DeviceMutPtr::from_buf(buf),
                    src_vblocks: src_blocks,
                    dst_vblocks: dst_blocks,
                    num_pairs,
                    bytes_per_block: bytes as i32,
                    dcp_size: self.dcp_size as i32,
                    dcp_rank: self.dcp_rank as i32,
                    virtual_dummy_block: self.virtual_dummy_block,
                    phys_dummy_block: self.phys_dummy_block,
                },
                stream,
            )
        })
    }

    #[inline]
    pub(super) fn host_bytes_per_block(&self, has_mtp: bool) -> usize {
        let idx = self.idx_k_bytes_per_block + self.idx_s_bytes_per_block;
        let trunk = 2 * (self.kv_bytes_per_block + self.kv_scale_bytes_per_block) + idx;
        let mtp = 2 * self.mtp_kv_bytes() + idx;
        self.layers.len() * trunk + if has_mtp { mtp } else { 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn transfer_block_host(
        &self,
        block_id: usize,
        mtp_layer: Option<&Mistral5DsaKvLayer>,
        dma_stream: OnecatStream,
        done_event: &Event,
        op: &str,
        mut xfer: impl FnMut(&DeviceBuffer, usize, usize, usize) -> Result<()>,
    ) -> Result<usize> {
        if block_id >= self.usable_virtual_blocks {
            bail!(
                "Mistral5DsaKvPool::{op}: block_id {block_id} >= {}",
                self.usable_virtual_blocks
            );
        }
        let Some(phys) = dcp_virtual_to_phys_block(
            block_id,
            self.usable_virtual_blocks,
            self.dcp_size,
            self.dcp_rank,
        ) else {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        };
        let mut host_off = 0usize;
        self.visit_all_slices(mtp_layer, |buf, nb| {
            xfer(buf, phys * nb, host_off, nb)?;
            host_off += nb;
            Ok(())
        })?;
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(host_off)
    }

    pub(super) fn evict_block_to_host_async(
        &self,
        block_id: usize,
        dst: HostMutPtr,
        mtp_layer: Option<&Mistral5DsaKvLayer>,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if dst.is_null() {
            bail!("Mistral5DsaKvPool::evict_block_to_host_async: dst host pointer is null");
        }
        let d2h = |b: &DeviceBuffer, d: usize, h: usize, n: usize| {
            let src = DevicePtr::from_buf_offset(b, d);
            ops_mem::memcpy_d2h_host_async(dst.byte_add(h), src, n, dma_stream)
        };
        self.transfer_block_host(block_id, mtp_layer, dma_stream, done_event, "evict", d2h)
    }

    pub(super) fn prefetch_block_from_host_async(
        &self,
        src: HostPtr,
        block_id: usize,
        mtp_layer: Option<&Mistral5DsaKvLayer>,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if src.is_null() {
            bail!("Mistral5DsaKvPool::prefetch_block_from_host_async: src host pointer is null");
        }
        let h2d = |b: &DeviceBuffer, d: usize, h: usize, n: usize| {
            let dst = DeviceMutPtr::from_buf_offset(b, d);
            ops_mem::memcpy_h2d_host_async(dst, src.byte_add(h), n, dma_stream)
        };
        self.transfer_block_host(block_id, mtp_layer, dma_stream, done_event, "prefetch", h2d)
    }
}

fn alloc_dsa_kv_layer(
    sess: &Session,
    l: &DsaKvBlockLayout,
    is_mtp: bool,
    stream: OnecatStream,
) -> Result<Mistral5DsaKvLayer> {
    let (kv_b, sc_b) = if is_mtp {
        (l.blk.mtp_kv_bytes_per_block, 0)
    } else {
        (l.blk.kv_bytes_per_block, l.blk.kv_scale_bytes_per_block)
    };
    let z = |b: usize| sess.alloc_zeroed(l.phys_blocks * b, stream);
    let (k_scales, v_scales) = if sc_b > 0 {
        (Some(z(sc_b)?), Some(z(sc_b)?))
    } else {
        (None, None)
    };
    Ok(Mistral5DsaKvLayer {
        k_cache: z(kv_b)?,
        v_cache: z(kv_b)?,
        k_scales,
        v_scales,
        idx_k_cache_i8: z(l.blk.idx_k_bytes_per_block)?,
        idx_k_scales_fp32: z(l.blk.idx_s_bytes_per_block)?,
    })
}

#[inline]
fn resolve_local_kv_heads(cfg: &ModelConfig, tp: usize) -> usize {
    let kv = cfg.num_key_value_heads;
    if kv >= tp { kv / tp } else { kv }.max(1)
}

pub(super) fn alloc_mistral5_scratch(
    sess: &Session,
    c: &Mistral5ScratchCfg,
    stream: OnecatStream,
) -> Result<Mistral5Scratch> {
    let (tp, dcp, mt, max_batch, max_bt, idx_stride, gdp_conv_dim) = (
        c.tp,
        c.dcp,
        c.max_tokens,
        c.max_batch,
        c.max_bt,
        c.idx_stride,
        c.gdp_conv_dim,
    );
    let (h, ws, lq, hd) = (c.hidden_size, c.wide_streams, c.local_q_heads, c.head_dim);
    let (q_dim, kv_dim) = (lq * hd, c.local_kv_heads * hd);
    let (lv, gdp_out, gdp_r) = (c.local_v_heads, c.local_v_heads * c.gdp_v_dim, c.gdp_rank);
    let (idx_h, idx_d, topk) = (c.dsa_heads, c.dsa_head_dim, c.dsa_topk);
    let (n_exp, k_tok, lat, lat_loc) =
        (c.num_experts, c.top_k, c.moe_latent_dim, c.moe_latent_local);
    let (moe_inter, ffn_inter) = (c.moe_inter_local, c.ffn_inter_local);
    let ws_bytes = ((mt * k_tok * (moe_inter + lat) * 2) + 8 * MIB).clamp(64 * MIB, 192 * MIB);
    let b = |n: usize| sess.alloc_buffer(n);
    let z = |n: usize| sess.alloc_zeroed(n, stream);
    let opt = |on: bool, n: usize| b(if on { n } else { 0 });
    let dm = dcp > 1;
    let dsa_peer_bytes = (mt * q_dim * 2).next_multiple_of(16) + (mt * lq * 4).next_multiple_of(16);
    Ok(Mistral5Scratch {
        d_hidden: b(mt * h * 2)?,
        d_streams: z(mt * ws * h * 2)?,
        d_norm1: b(mt * h * 2)?,
        d_norm2: b(mt * h * 2)?,
        d_update: b(mt * h * 2)?,
        d_update_tmp: b(mt * h * 2)?,
        d_qkv_gate: b(mt * (gdp_conv_dim + gdp_out + lv * (1 + gdp_r)).next_multiple_of(32) * 2)?,
        d_conv_scratch: b(mt * gdp_conv_dim * 2)?,
        d_gdp_out: b(mt * gdp_out * 2)?,
        d_o_f32: b(mt * gdp_out.max(q_dim) * 4)?,
        d_dsa_qkv: b(mt * (q_dim + 2 * kv_dim) * 2)?,
        d_dsa_q_ag: opt(dm, tp * mt * q_dim * 2)?,
        d_dsa_out_local: b(dcp * dsa_peer_bytes)?,
        d_dsa_out_ag: opt(dm, dcp * dsa_peer_bytes)?,
        d_dsa_out: b(mt * q_dim * 2)?,
        d_idx_q_in: b(mt * h * 2)?,
        d_idx_q: b(mt * idx_h * idx_d * 2)?,
        d_idx_kw: b(mt * (idx_d + idx_h) * 2)?,
        d_idx_q_weights: b(mt * idx_h * 4)?,
        d_idx_scores: b(IDX_SCORE_BUF_BASE_ROWS * idx_stride * 2)?,
        d_idx_owned_lb: z(max_batch * max_bt * 4)?,
        d_idx_owned_counts: z(max_batch * 4)?,
        d_idx_pairs_local: opt(dm, IDX_SCORE_CHUNK_ROWS * topk * 8)?,
        d_idx_pairs_ag: opt(dm, tp * IDX_SCORE_CHUNK_ROWS * topk * 8)?,
        d_idx_topk: z(mt * topk * 4)?,
        idx_score_chunk_rows: IDX_SCORE_CHUNK_ROWS,
        idx_max_owned_blocks: max_bt,
        d_ffn_inter: b(mt * ffn_inter * 2)?,
        d_latent_local: b(mt * lat_loc * 2)?,
        d_latent_full: b(mt * lat * 2)?,
        d_moe_out: b(mt * lat * 2)?,
        d_moe_normed: b(moe_normed_scratch_bytes(mt, k_tok, lat))?,
        d_router_logits: b(mt * n_exp * 4)?,
        d_topk_ids: b(mt * k_tok * 4)?,
        d_topk_weights: b(mt * k_tok * 4)?,
        d_workspace: b(ws_bytes)?,
    })
}

fn alloc_mtp_state(
    sess: &Session,
    dims: [usize; 6],
    stream: OnecatStream,
) -> Result<Mistral5MtpState> {
    let [h, mt, usable_gdn, steps, mb, bt_rows] = dims;
    let (slots, v_toks) = (usable_gdn + 2, mb * (steps + 1));
    let draft_out_cap = (mb * steps).max(1);
    let round_out_len = draft_out_cap + v_toks;
    let (r_cap, s_cap) = (v_toks * 8 + mb * 8 + 16, v_toks * 2 + mb * 4 + 16);
    let b = |n: usize| sess.alloc_buffer(n);
    let z = |n: usize| sess.alloc_zeroed(n, stream);
    Ok(Mistral5MtpState {
        steps,
        max_batch: mb,
        capture_k: steps,
        d_hidden_slots: z(slots * h * 2)?,
        d_draft0_tokens: z(slots * 4)?,
        d_eh_cat: b(mt * 2 * h * 2)?,
        d_x: b(mt * h * 2)?,
        d_res: b(mt * h * 2)?,
        d_draft_h_in: z(mb * h * 2)?,
        d_draft_h_out: z(mb * h * 2)?,
        d_verify_hidden: b(v_toks * h * 2)?,
        d_draft_tokens_in: z(mb * 4)?,
        draft_out_cap,
        d_round_out: z(round_out_len * 4)?,
        h_round_out: PinnedBuf::filled(round_out_len, 0i32)?,
        d_round_meta: z(r_cap * 4)?,
        h_round_meta: PinnedBuf::filled(r_cap, 0i32)?,
        d_sync_meta: z(s_cap * 4)?,
        h_sync_meta: PinnedBuf::filled(s_cap, 0i32)?,
        verify_lm_done_ev: Event::new(sess, false)?,
        verify_done_ev: Event::new(sess, false)?,
        draft_done_ev: Event::new(sess, false)?,
        draft_d2h_done_ev: Event::new(sess, false)?,
        draft_d2h_inflight: false,
        sync_launched_in_round: false,
        bt_dirty_cols: vec![0; bt_rows],
        bt_shadow: vec![Vec::new(); bt_rows],
        bt_shadow_valid: vec![false; bt_rows],
        last_t2s_key: None,
        stochastic: None,
        last_draft_dist: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn alloc_mistral5_runtime(
    sess: &Session,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    weights: &Mistral5Weights,
    num_gdp_layers: usize,
    num_dsa_layers: usize,
    has_vision: bool,
    rank: usize,
    stream: OnecatStream,
) -> Result<Mistral5RuntimeAlloc> {
    let (tp_size, hidden, has_mtp, max_batch) = (
        plan.tp_size.max(1),
        model_cfg.hidden_size.max(1),
        weights.mtp.is_some(),
        resolve_max_batch(plan),
    );
    let (dcp_size, dcp_rank) = (plan.dcp_size.max(1).min(tp_size), plan.dcp_rank(rank));
    let total_vram = device_query(sess.device_id())?.total_vram_bytes;
    let mtp_steps = if has_mtp {
        plan.mtp_steps.clamp(1, 3)
    } else {
        0
    };
    let mtp_cap = if total_vram >= 24 * GIB_U64 { 64 } else { 32 };
    let mtp_mb = if has_mtp {
        max_batch.min(mtp_cap).max(1)
    } else {
        0
    };
    let max_logit_rows = max_batch.saturating_mul(mtp_steps + 1).max(max_batch);
    let max_step_tokens = plan.prefill_chunk.max(max_logit_rows).max(512);
    let block_size = plan.block_size.max(1);
    let graph_max_kv_len = plan.max_context.max(block_size) as i32;
    let max_bt = plan.max_context.div_ceil(block_size) + 1;
    let idx_stride = compute_idx_score_stride(graph_max_kv_len as usize, dcp_size);
    let lk = (model_cfg.linear_num_key_heads / tp_size).max(1);
    let lv = (model_cfg.linear_num_value_heads / tp_size).max(1);
    let gdp_kd = model_cfg.linear_key_head_dim.max(1);
    let gdp_vd = model_cfg.linear_value_head_dim.max(1);
    let gdp_r = model_cfg.gdp_householder_rank.max(1);
    let gdp_k = model_cfg.linear_conv_kernel_dim.max(1);
    let gdp_conv_dim = lk * gdp_kd * (1 + gdp_r) + lv * gdp_r * gdp_vd;
    let lkv = resolve_local_kv_heads(model_cfg, tp_size);
    let (head_dim, dsa_hd) = (model_cfg.head_dim.max(1), model_cfg.dsa_head_dim.max(64));

    let mut lm_head = UnifiedLmHead::new(
        sess,
        LmHeadConfig {
            rank,
            tp_size,
            vocab_size: model_cfg.vocab_size as i32,
            hidden_size: hidden as i32,
            vocab_local: weights.vocab_local,
            vocab_offset: weights.vocab_offset,
            sharded: weights.lm_head_sharded,
            max_logit_rows,
            max_full_logit_rows: max_logit_rows,
            max_last_hidden_rows: max_logit_rows,
            alloc_packed_argmax: tp_size > 1,
            alloc_verify_tokens: max_logit_rows.max(64),
            lm_head_policy: plan.accel.lm_head.policy,
            top1_policy: plan.accel.lm_head_top1.policy,
            weight: weights.lm_head_weight,
        },
        stream,
    )?;
    // TP=1 initializes QPN8/QPN4 immediately; TP>1 defers to `warmup_comm` with cross-rank VRAM sync.
    if tp_size <= 1 && lm_head.is_active() {
        let lm_free = device_query(sess.device_id())?.free_vram_bytes as usize;
        let (qpn8, qpn4) = qpn8_qpn4_bytes(weights.vocab_local, hidden as i32);
        if qpn8 > 0 && lm_free >= qpn8.saturating_add(2 * GIB) {
            lm_head.init_qpn8_qpn4_heads(sess, lm_free >= qpn8 + qpn4 + 2 * GIB, stream)?;
        }
    }

    let sc_cfg = Mistral5ScratchCfg::from_model_cfg(
        model_cfg,
        [
            tp_size,
            dcp_size,
            max_step_tokens,
            max_batch,
            max_bt,
            idx_stride,
            gdp_conv_dim,
        ],
        lkv,
    );
    let scratch = alloc_mistral5_scratch(sess, &sc_cfg, stream)?;

    let lane_extra_gdn = if plan.prefill_lane.enabled {
        plan.prefill_lane.max_concurrent_jobs
    } else {
        0
    };
    let prefill_lane_res = if plan.prefill_lane.enabled {
        plan.prefill_lane.estimated_vram_reserve_bytes
    } else {
        0
    };
    let usable_gdn =
        max_batch + 4 + lane_extra_gdn + if has_mtp { mtp_mb * (mtp_steps + 1) } else { 0 };
    let (conv_sb, ssm_sb) = (
        gdp_conv_dim * gdp_k.saturating_sub(1) * 2,
        lv * gdp_kd * gdp_vd * 4,
    );
    let step_io_res = (max_step_tokens * 4 + max_logit_rows * 12 + max_batch * (max_bt + 6) * 4)
        .next_multiple_of(MIB);
    let mtp_res = if has_mtp {
        ((max_step_tokens * 4 + usable_gdn + 2 + mtp_mb * (mtp_steps + 3)) * hidden * 2)
            .next_multiple_of(MIB)
    } else {
        0
    };
    let kv_codec = resolve_dsa_kv_codec(plan.kv_codec);
    let codec_fallback =
        kv_codec == OnecatKvCodec::ONECAT_KV_FP16 && plan.kv_codec != KvCodecKind::Fp16;
    if rank == 0 && codec_fallback {
        warn!(
            requested = plan.kv_codec.as_str(),
            "Mistral5 DSA KV falling back to fp16"
        );
    }
    let blk_b = dsa_kv_per_block_bytes(
        kv_codec,
        num_dsa_layers,
        has_mtp,
        block_size,
        lkv,
        head_dim,
        dsa_hd,
    );
    let min_kv_b = (plan.max_context.div_ceil(block_size).div_ceil(dcp_size) + 1)
        .saturating_mul(blk_b.bytes_per_phys_block);
    // Reserve deferred `warmup_comm` allocations (`down_rep`, static M8, QPN8/QPN4) BEFORE both
    // GDP prefix-slot sizing AND DSA KV sizing so neither steals warmup headroom.
    let pre_kv_free = device_query(sess.device_id())?.free_vram_bytes as usize;
    let warmup_res = compute_warmup_vram_reserve(
        weights,
        model_cfg,
        tp_size,
        rank,
        has_mtp,
        lm_head.is_active(),
        pre_kv_free,
    );
    let base_gdn_b = num_gdp_layers * (usable_gdn + 1) * (conv_sb + ssm_sb);
    let free_after = pre_kv_free.saturating_sub(
        base_gdn_b + mtp_res + step_io_res + prefill_lane_res + warmup_res + KV_SAFETY_MARGIN_BYTES,
    );
    let (_, prefix_budget_bytes) = compute_dynamic_prefix_gdn_slots_with_kv_floor(
        plan.enable_prefix_cache,
        num_gdp_layers,
        conv_sb,
        ssm_sb,
        free_after,
        max_batch,
        min_kv_b,
    );
    let gdn_pool = HybridGdnPool::alloc_with_conv_dim(
        sess,
        &GdnPoolConfig {
            num_layers: num_gdp_layers,
            k_heads_local: lk as i32,
            v_heads_local: lv as i32,
            k_head_dim: gdp_kd as i32,
            v_head_dim: gdp_vd as i32,
            conv_kernel: gdp_k as i32,
            usable_slots: usable_gdn,
            phys_usable_slots: usable_gdn,
            enable_prefix_cache: plan.enable_prefix_cache,
            prefix_budget_bytes,
        },
        gdp_conv_dim as i32,
        stream,
    )?;

    let verify_out_cap = max_logit_rows.max(max_batch);
    let d_gdn_state_slots = sess.alloc_zeroed(max_batch * 4, stream)?;
    let h_gdn_state_slots = PinnedBuf::filled(max_batch, gdn_pool.phys_dummy_slot)?;
    let d_verify_out_gdn_slots = sess.alloc_zeroed(verify_out_cap * 4, stream)?;

    let vision_res = usize::from(has_vision) * MISTRAL5_VISION_SCRATCH_RESERVE_BYTES;
    let kv_layout = compute_dsa_kv_block_layout(DsaKvLayoutArgs {
        free_vram_bytes: device_query(sess.device_id())?.free_vram_bytes as usize,
        safety_margin_bytes: KV_SAFETY_MARGIN_BYTES
            + step_io_res
            + mtp_res
            + warmup_res
            + prefill_lane_res
            + vision_res,
        kv_codec_kind: plan.kv_codec,
        num_dsa_layers,
        has_mtp,
        block_size,
        local_kv_heads: lkv,
        head_dim,
        dsa_head_dim: dsa_hd,
        dcp_size,
        max_context: plan.max_context,
        plan_kv_capacity_tokens: plan.vram.kv_capacity_tokens,
    })?;
    if rank == 0 && kv_layout.usable_virtual_blocks.saturating_mul(block_size) < plan.max_context {
        warn!(
            kv_tokens = kv_layout.usable_virtual_blocks * block_size,
            max_context = plan.max_context,
            "Mistral5 KV capacity below plan.max_context due to live GPU VRAM"
        );
    }

    let step_io = StepDeviceStaging::alloc(
        sess,
        &StepStagingConfig {
            max_step_tokens,
            max_batch,
            max_pad_tokens: verify_out_cap,
            max_blocks_per_seq_cap: max_bt,
            dummy_kv_block: kv_layout.virtual_dummy_block,
            dummy_state_slot: gdn_pool.dummy_slot,
            has_slot_mapping: true,
            has_state_slots: true,
            has_token_to_seq: true,
            has_mrope_positions: false,
        },
        stream,
    )?;
    let dsa_kv = Mistral5DsaKvPool {
        kv_codec: kv_layout.kv_codec,
        block_size: kv_layout.block_size as i32,
        dcp_size: kv_layout.dcp_size,
        dcp_rank,
        usable_virtual_blocks: kv_layout.usable_virtual_blocks,
        virtual_dummy_block: kv_layout.virtual_dummy_block,
        phys_blocks: kv_layout.phys_blocks,
        phys_dummy_block: kv_layout.phys_dummy_block,
        kv_bytes_per_block: kv_layout.blk.kv_bytes_per_block,
        kv_scale_bytes_per_block: kv_layout.blk.kv_scale_bytes_per_block,
        idx_k_bytes_per_block: kv_layout.blk.idx_k_bytes_per_block,
        idx_s_bytes_per_block: kv_layout.blk.idx_s_bytes_per_block,
        layers: (0..num_dsa_layers)
            .map(|_| alloc_dsa_kv_layer(sess, &kv_layout, false, stream))
            .collect::<Result<Vec<_>>>()?,
    };
    let mtp_kv_layer = has_mtp
        .then(|| alloc_dsa_kv_layer(sess, &kv_layout, true, stream))
        .transpose()?;
    let mtp_dims = [
        hidden,
        max_step_tokens,
        usable_gdn,
        mtp_steps,
        mtp_mb,
        max_batch,
    ];
    let mtp = has_mtp
        .then(|| alloc_mtp_state(sess, mtp_dims, stream))
        .transpose()?;

    ops_mem::stream_sync(stream)?;
    if rank == 0 {
        info!(
            dcp_size,
            kv_codec = plan.kv_codec.as_str(),
            vblocks = dsa_kv.usable_virtual_blocks,
            phys_blocks = dsa_kv.phys_blocks,
            b_per_phys = kv_layout.blk.bytes_per_phys_block,
            kv_tokens = dsa_kv.usable_virtual_blocks * block_size,
            gdp_layers = num_gdp_layers,
            gdp_slots = gdn_pool.usable_slots,
            gdp_prefix = gdn_pool.prefix_slots,
            prefill_lane_res_mb = prefill_lane_res / MIB,
            idx_stride,
            ws_mb = scratch.d_workspace.len() / MIB,
            has_mtp = mtp.is_some(),
            "allocated Mistral 5 runtime buffers, GDP pool & DCP-DSA KV cache"
        );
    }
    Ok(Mistral5RuntimeAlloc {
        gdn_pool,
        dsa_kv,
        mtp_kv_layer,
        lm_head,
        step_io,
        scratch,
        mtp,
        local_kv_heads: lkv,
        graph_max_kv_len,
        max_blocks_per_seq_cap: max_bt,
        idx_score_stride: idx_stride,
        max_step_tokens,
        max_batch,
        d_gdn_state_slots,
        h_gdn_state_slots,
        d_verify_out_gdn_slots,
        pre_kv_free_bytes: pre_kv_free,
        warmup_floor_bytes: prefill_lane_res.saturating_add(256 * MIB),
    })
}
