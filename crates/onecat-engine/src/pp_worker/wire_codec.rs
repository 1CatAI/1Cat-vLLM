// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Binary Wire Codec (WireWriter/WireReader & PP Frame/Reply Serialization).

use anyhow::{Result, bail};
use onecat_models::StepInput;

use crate::request::{MAX_TOP_LOGPROBS, TokenLogprobInfo};

use super::block_table_sync::BlockTableDelta;
use super::wire::{
    REPLY_STATUS_ERR, REPLY_STATUS_OK, REPLY_STATUS_PREFILL_DSPARK, REPLY_STATUS_VERIFY6_DSPARK,
};
use super::wire_ext::{
    decode_logprobs, decode_step_extensions, encode_logprobs, encode_step_extensions,
    logprobs_bits_eq, logprobs_wire_capacity, step_extensions_wire_capacity,
};

pub(super) struct WireWriter {
    pub(super) buf: Vec<u8>,
}

impl WireWriter {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    pub(super) fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub(super) fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    pub(super) fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn vec_i32(&mut self, xs: &[i32]) {
        self.u32(xs.len() as u32);
        for &x in xs {
            self.i32(x);
        }
    }

    pub(super) fn vec_u32(&mut self, xs: &[u32]) {
        self.u32(xs.len() as u32);
        for &x in xs {
            self.u32(x);
        }
    }

    pub(super) fn vec_f32(&mut self, xs: &[f32]) {
        self.u32(xs.len() as u32);
        for &x in xs {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }
}

pub(super) struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub(super) fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!(
                "wire frame truncated at offset {} (need {n} bytes, len {})",
                self.pos,
                self.buf.len()
            );
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub(super) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn i32(&mut self) -> Result<i32> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(super) fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(super) fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub(super) fn f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
    }

    pub(super) fn f64(&mut self) -> Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub(super) fn vec_i32(&mut self) -> Result<Vec<i32>> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.i32()?);
        }
        Ok(out)
    }

    pub(super) fn vec_u32(&mut self) -> Result<Vec<u32>> {
        let n = self.u32()? as usize;
        if n > self.remaining() / 4 {
            bail!(
                "wire frame truncated for vec_u32 (count {n}, remaining {} bytes)",
                self.remaining()
            );
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u32()?);
        }
        Ok(out)
    }

    pub(super) fn vec_f32(&mut self) -> Result<Vec<f32>> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let b = self.take(4)?;
            out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        Ok(out)
    }
}

// ============================================================================
// Wire Step Payload & Stage Init Report
// ============================================================================

#[derive(Debug, Clone)]
pub(crate) struct PpStepWire {
    pub input: StepInput,
    pub graph_bucket: Option<usize>,
    pub temperatures: Vec<f32>,
    pub top_ps: Vec<f32>,
    pub top_ks: Vec<i32>,
    pub min_ps: Vec<f32>,
    pub repetition_penalties: Vec<f32>,
    pub presence_penalties: Vec<f32>,
    pub frequency_penalties: Vec<f32>,
    pub logit_bias: Vec<Vec<(i32, f32)>>,
    pub token_mask_bitmasks: Vec<Option<Vec<u32>>>,
    pub want_logprobs: Vec<bool>,
    pub top_logprobs: Vec<usize>,
    pub restore_state_copies: Vec<(i32, i32)>,
    pub save_state_copies: Vec<(i32, i32)>,
    pub penalty_history_seeds: Vec<(i32, Vec<(i32, i32)>)>,
    pub all_greedy: bool,
    pub seeds: Vec<u64>,
    pub step_offset: u64,
}

impl PpStepWire {
    #[inline]
    pub(super) fn has_penalties(&self) -> bool {
        self.repetition_penalties
            .iter()
            .any(|&r| r != 1.0 && r > 0.0)
            || self.presence_penalties.iter().any(|&p| p != 0.0)
            || self.frequency_penalties.iter().any(|&f| f != 0.0)
    }

    #[inline]
    pub(super) fn has_logit_bias(&self) -> bool {
        self.logit_bias.iter().any(|b| !b.is_empty())
    }

    #[inline]
    pub(super) fn has_token_masks(&self) -> bool {
        self.token_mask_bitmasks.iter().any(Option::is_some)
    }

    #[inline]
    pub(super) fn requests_logprobs(&self) -> bool {
        self.want_logprobs.iter().any(|&w| w) || self.top_logprobs.iter().any(|&k| k > 0)
    }

    #[inline]
    pub(super) fn max_top_logprobs(&self) -> usize {
        self.top_logprobs
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .min(MAX_TOP_LOGPROBS)
    }

    #[inline]
    pub(super) fn has_penalties_bias_or_mask(&self) -> bool {
        self.has_penalties() || self.has_logit_bias() || self.has_token_masks()
    }

    #[inline]
    pub(super) fn is_pure_greedy(&self) -> bool {
        self.all_greedy && !self.has_penalties_bias_or_mask() && !self.requests_logprobs()
    }
}

const PREFIX_DELTA_ALLOC: u8 = 0;
const PREFIX_DELTA_PIN: u8 = 1;
const PREFIX_DELTA_EVICT: u8 = 2;
const PREFIX_DELTA_RELEASE_SEQ: u8 = 3;
const PREFIX_DELTA_RELEASE_SLOT: u8 = 4;

/// Compact prefix-cache control delta piggybacked inside `PpWireFrame` (zero extra network RTT)
/// so PP Stages 1..P-1 maintain exact lockstep KV/MLA block state with Stage 0's `RadixCache`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PrefixControlDelta {
    AllocateBlocks {
        seq_id: u64,
        block_ids: Vec<i32>,
    },
    PinPrefixHit {
        seq_id: u64,
        cached_block_ids: Vec<i32>,
        cached_tokens: u32,
        engram_seeds: [i32; 3],
    },
    EvictBlocks {
        block_ids: Vec<i32>,
    },
    ReleaseSeq {
        seq_id: u64,
    },
    /// Clears Stage-3 per-slot penalty history when a slot finishes, cancels, or is preempted.
    ReleaseSlot {
        slot: i32,
    },
}

impl PrefixControlDelta {
    fn encode_into(&self, w: &mut WireWriter) {
        match self {
            Self::AllocateBlocks { seq_id, block_ids } => {
                w.u8(PREFIX_DELTA_ALLOC);
                w.u64(*seq_id);
                w.vec_i32(block_ids);
            }
            Self::PinPrefixHit {
                seq_id,
                cached_block_ids,
                cached_tokens,
                engram_seeds,
            } => {
                w.u8(PREFIX_DELTA_PIN);
                w.u64(*seq_id);
                w.vec_i32(cached_block_ids);
                w.u32(*cached_tokens);
                w.i32(engram_seeds[0]);
                w.i32(engram_seeds[1]);
                w.i32(engram_seeds[2]);
            }
            Self::EvictBlocks { block_ids } => {
                w.u8(PREFIX_DELTA_EVICT);
                w.vec_i32(block_ids);
            }
            Self::ReleaseSeq { seq_id } => {
                w.u8(PREFIX_DELTA_RELEASE_SEQ);
                w.u64(*seq_id);
            }
            Self::ReleaseSlot { slot } => {
                w.u8(PREFIX_DELTA_RELEASE_SLOT);
                w.i32(*slot);
            }
        }
    }

    fn decode_from(r: &mut WireReader<'_>) -> Result<Self> {
        match r.u8()? {
            PREFIX_DELTA_ALLOC => {
                let seq_id = r.u64()?;
                let block_ids = r.vec_i32()?;
                Ok(Self::AllocateBlocks { seq_id, block_ids })
            }
            PREFIX_DELTA_PIN => {
                let seq_id = r.u64()?;
                let cached_block_ids = r.vec_i32()?;
                let cached_tokens = r.u32()?;
                let engram_seeds = [r.i32()?, r.i32()?, r.i32()?];
                Ok(Self::PinPrefixHit {
                    seq_id,
                    cached_block_ids,
                    cached_tokens,
                    engram_seeds,
                })
            }
            PREFIX_DELTA_EVICT => {
                let block_ids = r.vec_i32()?;
                Ok(Self::EvictBlocks { block_ids })
            }
            PREFIX_DELTA_RELEASE_SEQ => {
                let seq_id = r.u64()?;
                Ok(Self::ReleaseSeq { seq_id })
            }
            PREFIX_DELTA_RELEASE_SLOT => {
                let slot = r.i32()?;
                Ok(Self::ReleaseSlot { slot })
            }
            other => bail!("unexpected PrefixControlDelta tag {other}"),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct PpWireFrame {
    pub(super) step: PpStepWire,
    pub(super) mode: u8,
    pub(super) micro_batch_id: u32,
    pub(super) commit_slots: Vec<i32>,
    pub(super) commit_accept_idx: Vec<i32>,
    pub(super) kv_copy_src: Vec<i32>,
    pub(super) kv_copy_dst: Vec<i32>,
    pub(super) prefix_deltas: Vec<PrefixControlDelta>,
}

impl PpWireFrame {
    #[allow(dead_code)]
    pub(super) fn encode(&self) -> Vec<u8> {
        self.encode_with_bt_deltas(None)
    }

    pub(super) fn encode_with_bt_deltas(&self, bt_deltas: Option<&[BlockTableDelta]>) -> Vec<u8> {
        let s = &self.step;
        let bt_elems = if bt_deltas.is_some() {
            0
        } else {
            s.input.block_table.len()
        };
        let mut w = WireWriter::with_capacity(
            112 + (s.input.token_ids.len() * 3
                + bt_elems
                + self.commit_slots.len() * 2
                + self.kv_copy_src.len() * 2
                + self.prefix_deltas.len() * 8)
                * 4
                + step_extensions_wire_capacity(s, bt_deltas),
        );
        w.u8(self.mode);
        w.u32(self.micro_batch_id);
        w.vec_i32(&self.commit_slots);
        w.vec_i32(&self.commit_accept_idx);
        w.vec_i32(&self.kv_copy_src);
        w.vec_i32(&self.kv_copy_dst);
        w.i32(s.graph_bucket.map_or(-1, |b| b as i32));
        w.u8(u8::from(s.all_greedy));
        w.u32(s.seeds.len() as u32);
        for &seed in &s.seeds {
            w.u64(seed);
        }
        w.u64(s.step_offset);
        w.i32(s.input.num_seqs);
        w.i32(s.input.num_tokens);
        w.i32(s.input.max_q_len);
        w.i32(s.input.max_kv_len);
        w.i32(s.input.max_blocks_per_seq);
        w.u8(u8::from(s.input.is_pure_decode));
        w.vec_i32(&s.input.token_ids);
        w.vec_i32(&s.input.positions);
        if bt_deltas.is_some() {
            w.u32(0);
        } else {
            w.vec_i32(&s.input.block_table);
        }
        w.vec_i32(&s.input.seq_lens);
        w.vec_i32(&s.input.query_start_loc);
        w.vec_i32(&s.input.state_slots);
        w.vec_i32(&s.input.reset_state_slots);
        w.vec_i32(&s.input.logit_token_indices);
        w.vec_i32(&s.input.rope_pos_deltas);
        w.u32(s.input.engram_prefix_seeds.len() as u32);
        for seed3 in &s.input.engram_prefix_seeds {
            w.i32(seed3[0]);
            w.i32(seed3[1]);
            w.i32(seed3[2]);
        }
        if s.is_pure_greedy() {
            for _ in 0..7 {
                w.u32(0);
            }
        } else {
            w.vec_f32(&s.temperatures);
            w.vec_f32(&s.top_ps);
            w.vec_i32(&s.top_ks);
            w.vec_f32(&s.min_ps);
            w.vec_f32(&s.repetition_penalties);
            w.vec_f32(&s.presence_penalties);
            w.vec_f32(&s.frequency_penalties);
        }
        w.u32(self.prefix_deltas.len() as u32);
        for delta in &self.prefix_deltas {
            delta.encode_into(&mut w);
        }
        encode_step_extensions(&mut w, s, bt_deltas);
        w.buf
    }

    #[allow(dead_code)]
    pub(super) fn decode(buf: &[u8]) -> Result<Self> {
        Self::decode_with_bt_deltas(buf).map(|(frame, _)| frame)
    }

    pub(super) fn decode_with_bt_deltas(buf: &[u8]) -> Result<(Self, Vec<BlockTableDelta>)> {
        let mut r = WireReader::new(buf);
        let mode = r.u8()?;
        let micro_batch_id = r.u32()?;
        let commit_slots = r.vec_i32()?;
        let commit_accept_idx = r.vec_i32()?;
        let kv_copy_src = r.vec_i32()?;
        let kv_copy_dst = r.vec_i32()?;
        let gb = r.i32()?;
        let graph_bucket = if gb >= 0 { Some(gb as usize) } else { None };
        let all_greedy = r.u8()? != 0;
        let seed_count = r.u32()? as usize;
        if seed_count > buf.len() / 8 {
            bail!("invalid PP seed count");
        }
        let seeds = (0..seed_count)
            .map(|_| r.u64())
            .collect::<Result<Vec<_>>>()?;
        let step_offset = r.u64()?;
        let num_seqs = r.i32()?;
        if num_seqs < 0 || seeds.len() != num_seqs as usize {
            bail!("PP seeds must match sequence count");
        }
        let num_tokens = r.i32()?;
        let max_q_len = r.i32()?;
        let max_kv_len = r.i32()?;
        let max_blocks_per_seq = r.i32()?;
        let is_pure_decode = r.u8()? != 0;
        let token_ids = r.vec_i32()?;
        let positions = r.vec_i32()?;
        let block_table = r.vec_i32()?;
        let seq_lens = r.vec_i32()?;
        let query_start_loc = r.vec_i32()?;
        let state_slots = r.vec_i32()?;
        let reset_state_slots = r.vec_i32()?;
        let logit_token_indices = r.vec_i32()?;
        let rope_pos_deltas = r.vec_i32()?;
        let n_seeds = r.u32()? as usize;
        let mut engram_prefix_seeds = Vec::with_capacity(n_seeds);
        for _ in 0..n_seeds {
            engram_prefix_seeds.push([r.i32()?, r.i32()?, r.i32()?]);
        }
        let temperatures = r.vec_f32()?;
        let top_ps = r.vec_f32()?;
        let top_ks = r.vec_i32()?;
        let min_ps = r.vec_f32()?;
        let repetition_penalties = r.vec_f32()?;
        let presence_penalties = r.vec_f32()?;
        let frequency_penalties = r.vec_f32()?;
        let n_deltas = r.u32()? as usize;
        let mut prefix_deltas = Vec::with_capacity(n_deltas);
        for _ in 0..n_deltas {
            prefix_deltas.push(PrefixControlDelta::decode_from(&mut r)?);
        }
        let ext = decode_step_extensions(&mut r)?;
        let bt_deltas = ext.block_table_deltas;
        Ok((
            Self {
                step: PpStepWire {
                    input: StepInput {
                        lora_adapter_ids: Vec::new(),
                        token_ids,
                        positions,
                        slot_mapping: Vec::new(),
                        block_table,
                        max_blocks_per_seq,
                        seq_lens,
                        query_start_loc,
                        state_slots,
                        reset_state_slots,
                        logit_token_indices,
                        num_seqs,
                        num_tokens,
                        max_q_len,
                        max_kv_len,
                        is_pure_decode,
                        mtp_shifted_tokens: Vec::new(),
                        mtp_seq_slots: Vec::new(),
                        mtp_produces_output: Vec::new(),
                        engram_prefix_seeds,
                        vision_inputs: Vec::new(),
                        mrope_positions: None,
                        rope_pos_deltas,
                    },
                    graph_bucket,
                    temperatures,
                    top_ps,
                    top_ks,
                    min_ps,
                    repetition_penalties,
                    presence_penalties,
                    frequency_penalties,
                    logit_bias: ext.logit_bias,
                    token_mask_bitmasks: ext.token_mask_bitmasks,
                    want_logprobs: ext.want_logprobs,
                    top_logprobs: ext.top_logprobs,
                    restore_state_copies: ext.restore_state_copies,
                    save_state_copies: ext.save_state_copies,
                    penalty_history_seeds: ext.penalty_history_seeds,
                    all_greedy,
                    seeds,
                    step_offset,
                },
                mode,
                micro_batch_id,
                commit_slots,
                commit_accept_idx,
                kv_copy_src,
                kv_copy_dst,
                prefix_deltas,
            },
            bt_deltas,
        ))
    }
}

#[derive(Debug, Clone)]
pub(super) enum StageStepReply {
    Empty,
    Standard {
        tokens: Vec<i32>,
        logprobs: Vec<Option<TokenLogprobInfo>>,
    },
    PrefillDspark {
        tokens: Vec<i32>,
        drafts: Vec<i32>,
        logprobs: Vec<Option<TokenLogprobInfo>>,
    },
    Verify6Dspark {
        accepted_counts: Vec<i32>,
        accepted_tokens: Vec<i32>,
        new_drafts: Vec<i32>,
        logprobs: Vec<Option<TokenLogprobInfo>>,
    },
}

impl PartialEq for StageStepReply {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Empty, Self::Empty) => true,
            (
                Self::Standard {
                    tokens: t1,
                    logprobs: l1,
                },
                Self::Standard {
                    tokens: t2,
                    logprobs: l2,
                },
            ) => t1 == t2 && logprobs_bits_eq(l1, l2),
            (
                Self::PrefillDspark {
                    tokens: t1,
                    drafts: d1,
                    logprobs: l1,
                },
                Self::PrefillDspark {
                    tokens: t2,
                    drafts: d2,
                    logprobs: l2,
                },
            ) => t1 == t2 && d1 == d2 && logprobs_bits_eq(l1, l2),
            (
                Self::Verify6Dspark {
                    accepted_counts: c1,
                    accepted_tokens: t1,
                    new_drafts: d1,
                    logprobs: l1,
                },
                Self::Verify6Dspark {
                    accepted_counts: c2,
                    accepted_tokens: t2,
                    new_drafts: d2,
                    logprobs: l2,
                },
            ) => c1 == c2 && t1 == t2 && d1 == d2 && logprobs_bits_eq(l1, l2),
            _ => false,
        }
    }
}

impl StageStepReply {
    #[allow(dead_code)]
    pub(super) fn encode(&self) -> Vec<u8> {
        self.encode_tagged(0)
    }

    pub(super) fn encode_tagged(&self, micro_batch_id: u32) -> Vec<u8> {
        match self {
            Self::Empty => {
                let mut w = WireWriter::with_capacity(12);
                w.u8(REPLY_STATUS_OK);
                w.u32(micro_batch_id);
                w.u32(0);
                w.buf
            }
            Self::Standard { tokens, logprobs } => {
                let mut w = WireWriter::with_capacity(
                    12 + tokens.len() * 4 + logprobs_wire_capacity(logprobs),
                );
                w.u8(REPLY_STATUS_OK);
                w.u32(micro_batch_id);
                w.vec_i32(tokens);
                encode_logprobs(&mut w, logprobs);
                w.buf
            }
            Self::PrefillDspark {
                tokens,
                drafts,
                logprobs,
            } => {
                let mut w = WireWriter::with_capacity(
                    20 + (tokens.len() + drafts.len()) * 4 + logprobs_wire_capacity(logprobs),
                );
                w.u8(REPLY_STATUS_PREFILL_DSPARK);
                w.u32(micro_batch_id);
                w.vec_i32(tokens);
                w.vec_i32(drafts);
                encode_logprobs(&mut w, logprobs);
                w.buf
            }
            Self::Verify6Dspark {
                accepted_counts,
                accepted_tokens,
                new_drafts,
                logprobs,
            } => {
                let mut w = WireWriter::with_capacity(
                    28 + (accepted_counts.len() + accepted_tokens.len() + new_drafts.len()) * 4
                        + logprobs_wire_capacity(logprobs),
                );
                w.u8(REPLY_STATUS_VERIFY6_DSPARK);
                w.u32(micro_batch_id);
                w.vec_i32(accepted_counts);
                w.vec_i32(accepted_tokens);
                w.vec_i32(new_drafts);
                encode_logprobs(&mut w, logprobs);
                w.buf
            }
        }
    }

    pub(super) fn decode(buf: &[u8]) -> Result<Self> {
        Self::decode_tagged(buf).map(|(_, reply)| reply)
    }

    pub(super) fn decode_tagged(buf: &[u8]) -> Result<(u32, Self)> {
        let mut r = WireReader::new(buf);
        let status = r.u8()?;
        if status == REPLY_STATUS_ERR {
            let err_len = r.u32()? as usize;
            let err_bytes = r.take(err_len)?;
            let msg = String::from_utf8_lossy(err_bytes);
            bail!("final PP stage step failed: {msg}");
        }
        let micro_batch_id = r.u32()?;
        let reply = match status {
            REPLY_STATUS_OK => {
                let tokens = r.vec_i32()?;
                let logprobs = decode_logprobs(&mut r)?;
                Self::Standard { tokens, logprobs }
            }
            REPLY_STATUS_PREFILL_DSPARK => {
                let tokens = r.vec_i32()?;
                let drafts = r.vec_i32()?;
                let logprobs = decode_logprobs(&mut r)?;
                Self::PrefillDspark {
                    tokens,
                    drafts,
                    logprobs,
                }
            }
            REPLY_STATUS_VERIFY6_DSPARK => {
                let accepted_counts = r.vec_i32()?;
                let accepted_tokens = r.vec_i32()?;
                let new_drafts = r.vec_i32()?;
                let logprobs = decode_logprobs(&mut r)?;
                Self::Verify6Dspark {
                    accepted_counts,
                    accepted_tokens,
                    new_drafts,
                    logprobs,
                }
            }
            other => bail!("unexpected TAG_TOKENS status {other}"),
        };
        Ok((micro_batch_id, reply))
    }
}
