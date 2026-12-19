// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Backwards-Clean PP Wire Extensions (Logit Bias, Token Bitmasks & Logprobs).

use anyhow::{Result, bail};

use crate::request::TokenLogprobInfo;

use super::block_table_sync::BlockTableDelta;
use super::wire_codec::{PpStepWire, WireReader, WireWriter};

const EXT_LOGIT_BIAS: u8 = 1 << 0;
const EXT_TOKEN_MASK: u8 = 1 << 1;
const EXT_LOGPROBS: u8 = 1 << 2;
const EXT_STATE_COPIES: u8 = 1 << 3;
const EXT_BLOCK_TABLE_DELTA: u8 = 1 << 4;
const EXT_PENALTY_SEEDS: u8 = 1 << 5;
const EXT_KNOWN_MASK: u8 = EXT_LOGIT_BIAS
    | EXT_TOKEN_MASK
    | EXT_LOGPROBS
    | EXT_STATE_COPIES
    | EXT_BLOCK_TABLE_DELTA
    | EXT_PENALTY_SEEDS;

/// Result of one coordinated PP step (standard prefill/decode, Jump-Forward, or DSpark5 verify).
#[derive(Debug, Clone)]
pub(crate) struct PpStepResult {
    pub accepted_per_seq: Vec<Vec<i32>>,
    pub logprobs: Option<Vec<Option<TokenLogprobInfo>>>,
    pub is_dspark_round: bool,
}

#[derive(Debug, Default)]
pub(super) struct StepWireExtensions {
    pub(super) logit_bias: Vec<Vec<(i32, f32)>>,
    pub(super) token_mask_bitmasks: Vec<Option<Vec<u32>>>,
    pub(super) want_logprobs: Vec<bool>,
    pub(super) top_logprobs: Vec<usize>,
    pub(super) restore_state_copies: Vec<(i32, i32)>,
    pub(super) save_state_copies: Vec<(i32, i32)>,
    pub(super) block_table_deltas: Vec<BlockTableDelta>,
    pub(super) penalty_history_seeds: Vec<(i32, Vec<(i32, i32)>)>,
}

pub(super) fn step_extensions_wire_capacity(
    s: &PpStepWire,
    bt_deltas: Option<&[BlockTableDelta]>,
) -> usize {
    let mut cap = 0usize;
    if !s.logit_bias.is_empty() {
        cap += 4 + s.logit_bias.iter().map(|b| 4 + b.len() * 8).sum::<usize>();
    }
    if !s.token_mask_bitmasks.is_empty() {
        cap += 4 + s
            .token_mask_bitmasks
            .iter()
            .map(|m| m.as_ref().map_or(1, |w| 5 + w.len() * 4))
            .sum::<usize>();
    }
    if !s.want_logprobs.is_empty() || !s.top_logprobs.is_empty() {
        cap += 8 + s.want_logprobs.len() + s.top_logprobs.len() * 4;
    }
    if !s.restore_state_copies.is_empty() || !s.save_state_copies.is_empty() {
        cap += 8 + (s.restore_state_copies.len() + s.save_state_copies.len()) * 8;
    }
    if let Some(deltas) = bt_deltas
        && !deltas.is_empty()
    {
        cap += 4 + deltas
            .iter()
            .map(|d| 16 + d.changed.len() * 4)
            .sum::<usize>();
    }
    if !s.penalty_history_seeds.is_empty() {
        cap += 4 + s
            .penalty_history_seeds
            .iter()
            .map(|(_, entries)| 8 + entries.len() * 8)
            .sum::<usize>();
    }
    if cap > 0 { cap + 1 } else { 0 }
}

/// Appends optional trailing `PpStepWire` extension sections (`logit_bias`, `token_mask_bitmasks`,
/// `want_logprobs`/`top_logprobs`, `restore_state_copies`/`save_state_copies`, `block_table_deltas`).
/// Writes 0 extra bytes when all extension vectors are empty.
pub(super) fn encode_step_extensions(
    w: &mut WireWriter,
    s: &PpStepWire,
    bt_deltas: Option<&[BlockTableDelta]>,
) {
    let mut flags = 0u8;
    if !s.logit_bias.is_empty() {
        flags |= EXT_LOGIT_BIAS;
    }
    if !s.token_mask_bitmasks.is_empty() {
        flags |= EXT_TOKEN_MASK;
    }
    if !s.want_logprobs.is_empty() || !s.top_logprobs.is_empty() {
        flags |= EXT_LOGPROBS;
    }
    if !s.restore_state_copies.is_empty() || !s.save_state_copies.is_empty() {
        flags |= EXT_STATE_COPIES;
    }
    if bt_deltas.is_some_and(|d| !d.is_empty()) {
        flags |= EXT_BLOCK_TABLE_DELTA;
    }
    if !s.penalty_history_seeds.is_empty() {
        flags |= EXT_PENALTY_SEEDS;
    }
    if flags == 0 {
        return;
    }
    w.u8(flags);
    if flags & EXT_LOGIT_BIAS != 0 {
        w.u32(s.logit_bias.len() as u32);
        for biases in &s.logit_bias {
            w.u32(biases.len() as u32);
            for &(tok_id, bias) in biases {
                w.i32(tok_id);
                w.f32(bias);
            }
        }
    }
    if flags & EXT_TOKEN_MASK != 0 {
        w.u32(s.token_mask_bitmasks.len() as u32);
        for opt_mask in &s.token_mask_bitmasks {
            match opt_mask {
                None => w.u8(0),
                Some(words) => {
                    w.u8(1);
                    w.vec_u32(words);
                }
            }
        }
    }
    if flags & EXT_LOGPROBS != 0 {
        w.u32(s.want_logprobs.len() as u32);
        for &want in &s.want_logprobs {
            w.u8(u8::from(want));
        }
        w.u32(s.top_logprobs.len() as u32);
        for &top_k in &s.top_logprobs {
            w.u32(top_k as u32);
        }
    }
    if flags & EXT_STATE_COPIES != 0 {
        w.u32(s.restore_state_copies.len() as u32);
        for &(src, dst) in &s.restore_state_copies {
            w.i32(src);
            w.i32(dst);
        }
        w.u32(s.save_state_copies.len() as u32);
        for &(src, dst) in &s.save_state_copies {
            w.i32(src);
            w.i32(dst);
        }
    }
    if flags & EXT_BLOCK_TABLE_DELTA != 0
        && let Some(deltas) = bt_deltas
    {
        w.u32(deltas.len() as u32);
        for d in deltas {
            w.i32(d.slot);
            w.u32(d.total_len);
            w.u32(d.diff_start);
            w.vec_i32(&d.changed);
        }
    }
    if flags & EXT_PENALTY_SEEDS != 0 {
        w.u32(s.penalty_history_seeds.len() as u32);
        for (slot, entries) in &s.penalty_history_seeds {
            w.i32(*slot);
            w.u32(entries.len() as u32);
            for &(tok_id, cnt) in entries {
                w.i32(tok_id);
                w.i32(cnt);
            }
        }
    }
}

/// Decodes optional trailing `PpStepWire` extensions. Backwards-clean: returns empty vectors
/// when the frame ends immediately after `prefix_deltas` (`remaining == 0`).
pub(super) fn decode_step_extensions(r: &mut WireReader<'_>) -> Result<StepWireExtensions> {
    if r.remaining() == 0 {
        return Ok(StepWireExtensions::default());
    }
    let flags = r.u8()?;
    if flags & !EXT_KNOWN_MASK != 0 {
        bail!("unexpected PpWireFrame extension flags 0x{flags:02x}");
    }

    let mut ext = StepWireExtensions::default();
    if flags & EXT_LOGIT_BIAS != 0 {
        let n_seqs = r.u32()? as usize;
        if n_seqs > r.remaining() / 4 {
            bail!(
                "wire frame truncated for logit_bias outer len {n_seqs} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut logit_bias = Vec::with_capacity(n_seqs);
        for _ in 0..n_seqs {
            let count = r.u32()? as usize;
            if count > r.remaining() / 8 {
                bail!(
                    "wire frame truncated for logit_bias inner len {count} (remaining {} bytes)",
                    r.remaining()
                );
            }
            let mut entries = Vec::with_capacity(count);
            for _ in 0..count {
                let tok_id = r.i32()?;
                let bias = r.f32()?;
                entries.push((tok_id, bias));
            }
            logit_bias.push(entries);
        }
        ext.logit_bias = logit_bias;
    }

    if flags & EXT_TOKEN_MASK != 0 {
        let n_seqs = r.u32()? as usize;
        if n_seqs > r.remaining() {
            bail!(
                "wire frame truncated for token_mask_bitmasks len {n_seqs} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut masks = Vec::with_capacity(n_seqs);
        for _ in 0..n_seqs {
            match r.u8()? {
                0 => masks.push(None),
                1 => masks.push(Some(r.vec_u32()?)),
                other => bail!("unexpected token_mask presence tag {other}"),
            }
        }
        ext.token_mask_bitmasks = masks;
    }

    if flags & EXT_LOGPROBS != 0 {
        let n_want = r.u32()? as usize;
        if n_want > r.remaining() {
            bail!(
                "wire frame truncated for want_logprobs len {n_want} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut want = Vec::with_capacity(n_want);
        for _ in 0..n_want {
            want.push(r.u8()? != 0);
        }
        let n_top = r.u32()? as usize;
        if n_top > r.remaining() / 4 {
            bail!(
                "wire frame truncated for top_logprobs len {n_top} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut top = Vec::with_capacity(n_top);
        for _ in 0..n_top {
            top.push(r.u32()? as usize);
        }
        ext.want_logprobs = want;
        ext.top_logprobs = top;
    }

    if flags & EXT_STATE_COPIES != 0 {
        let n_restore = r.u32()? as usize;
        if n_restore > r.remaining() / 8 {
            bail!(
                "wire frame truncated for restore_state_copies len {n_restore} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut restore = Vec::with_capacity(n_restore);
        for _ in 0..n_restore {
            restore.push((r.i32()?, r.i32()?));
        }
        let n_save = r.u32()? as usize;
        if n_save > r.remaining() / 8 {
            bail!(
                "wire frame truncated for save_state_copies len {n_save} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut save = Vec::with_capacity(n_save);
        for _ in 0..n_save {
            save.push((r.i32()?, r.i32()?));
        }
        ext.restore_state_copies = restore;
        ext.save_state_copies = save;
    }

    if flags & EXT_BLOCK_TABLE_DELTA != 0 {
        let n_bt = r.u32()? as usize;
        if n_bt > r.remaining() / 16 {
            bail!(
                "wire frame truncated for block_table_deltas len {n_bt} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut deltas = Vec::with_capacity(n_bt);
        for _ in 0..n_bt {
            let slot = r.i32()?;
            let total_len = r.u32()?;
            let diff_start = r.u32()?;
            let changed = r.vec_i32()?;
            deltas.push(BlockTableDelta {
                slot,
                total_len,
                diff_start,
                changed,
            });
        }
        ext.block_table_deltas = deltas;
    }

    if flags & EXT_PENALTY_SEEDS != 0 {
        let n_slots = r.u32()? as usize;
        if n_slots > r.remaining() / 8 {
            bail!(
                "wire frame truncated for penalty_history_seeds len {n_slots} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut seeds = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let slot = r.i32()?;
            let n_entries = r.u32()? as usize;
            if n_entries > r.remaining() / 8 {
                bail!(
                    "wire frame truncated for penalty_history_seeds entries {n_entries} (remaining {} bytes)",
                    r.remaining()
                );
            }
            let mut entries = Vec::with_capacity(n_entries);
            for _ in 0..n_entries {
                entries.push((r.i32()?, r.i32()?));
            }
            seeds.push((slot, entries));
        }
        ext.penalty_history_seeds = seeds;
    }

    Ok(ext)
}

pub(super) fn logprobs_wire_capacity(logprobs: &[Option<TokenLogprobInfo>]) -> usize {
    if logprobs.is_empty() {
        return 0;
    }
    4 + logprobs
        .iter()
        .map(|opt| opt.as_ref().map_or(1, |lp| 9 + lp.top_logprobs.len() * 8))
        .sum::<usize>()
}

/// Appends optional per-token `TokenLogprobInfo` entries onto a `StageStepReply`.
/// Writes 0 extra bytes when `logprobs` is empty.
pub(super) fn encode_logprobs(w: &mut WireWriter, logprobs: &[Option<TokenLogprobInfo>]) {
    if logprobs.is_empty() {
        return;
    }
    w.u32(logprobs.len() as u32);
    for opt in logprobs {
        match opt {
            None => w.u8(0),
            Some(info) => {
                w.u8(1);
                w.f32(info.logprob);
                w.u32(info.top_logprobs.len() as u32);
                for &(tok_id, lp) in &info.top_logprobs {
                    w.i32(tok_id);
                    w.f32(lp);
                }
            }
        }
    }
}

/// Decodes optional trailing `StageStepReply` logprobs. Returns empty `Vec` when absent.
pub(super) fn decode_logprobs(r: &mut WireReader<'_>) -> Result<Vec<Option<TokenLogprobInfo>>> {
    if r.remaining() == 0 {
        return Ok(Vec::new());
    }
    let n = r.u32()? as usize;
    if n > r.remaining() {
        bail!(
            "wire reply truncated for logprobs len {n} (remaining {} bytes)",
            r.remaining()
        );
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        match r.u8()? {
            0 => out.push(None),
            1 => {
                let logprob = r.f32()?;
                let k = r.u32()? as usize;
                if k > r.remaining() / 8 {
                    bail!(
                        "wire reply truncated for top_logprobs len {k} (remaining {} bytes)",
                        r.remaining()
                    );
                }
                let mut top_logprobs = Vec::with_capacity(k);
                for _ in 0..k {
                    let tok_id = r.i32()?;
                    let lp = r.f32()?;
                    top_logprobs.push((tok_id, lp));
                }
                out.push(Some(TokenLogprobInfo {
                    logprob,
                    top_logprobs,
                }));
            }
            other => bail!("unexpected StageStepReply logprob presence tag {other}"),
        }
    }
    Ok(out)
}

/// Exact bit-level equality for `TokenLogprobInfo` slices (handles `-0.0` and `NaN` identically).
pub(super) fn logprobs_bits_eq(
    a: &[Option<TokenLogprobInfo>],
    b: &[Option<TokenLogprobInfo>],
) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(lhs, rhs)| match (lhs, rhs) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.logprob.to_bits() == y.logprob.to_bits()
                    && x.top_logprobs.len() == y.top_logprobs.len()
                    && x.top_logprobs
                        .iter()
                        .zip(y.top_logprobs.iter())
                        .all(|(&(id1, v1), &(id2, v2))| id1 == id2 && v1.to_bits() == v2.to_bits())
            }
            _ => false,
        })
}

#[derive(Debug, Clone)]
pub(super) struct StageReadyReport {
    pub(super) usable_kv_blocks: usize,
    pub(super) usable_gdn_slots: usize,
    pub(super) num_prefix_slots: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) captured_verify_buckets: Vec<usize>,
    pub(super) captured_verify_shapes: Vec<(usize, usize)>,
    pub(super) has_dspark: bool,
    pub(super) boot_s: f64,
    pub(super) pread_h2d_s: f64,
    pub(super) broadcast_s: f64,
    pub(super) repack_s: f64,
    pub(super) graph_s: f64,
    pub(super) total_file_bytes: u64,
}

impl StageReadyReport {
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut w = WireWriter::with_capacity(232);
        w.u64(self.usable_kv_blocks as u64);
        w.u64(self.usable_gdn_slots as u64);
        w.i32(self.graph_max_kv_len);
        w.u32(self.captured_buckets.len() as u32);
        for &b in &self.captured_buckets {
            w.u32(b as u32);
        }
        w.u32(self.captured_verify_buckets.len() as u32);
        for &b in &self.captured_verify_buckets {
            w.u32(b as u32);
        }
        w.u32(self.captured_verify_shapes.len() as u32);
        for &(vb, vk) in &self.captured_verify_shapes {
            w.u32(vb as u32);
            w.u32(vk as u32);
        }
        w.u8(u8::from(self.has_dspark));
        w.f64(self.boot_s);
        w.f64(self.pread_h2d_s);
        w.f64(self.broadcast_s);
        w.f64(self.repack_s);
        w.f64(self.graph_s);
        w.u64(self.total_file_bytes);
        w.u32(self.num_prefix_slots as u32);
        w.buf
    }

    pub(super) fn decode(buf: &[u8]) -> Result<Self> {
        let mut r = WireReader::new(buf);
        let usable_kv_blocks = r.u64()? as usize;
        let usable_gdn_slots = r.u64()? as usize;
        let graph_max_kv_len = r.i32()?;
        let nb = r.u32()? as usize;
        let mut captured_buckets = Vec::with_capacity(nb);
        for _ in 0..nb {
            captured_buckets.push(r.u32()? as usize);
        }
        let nvb = r.u32()? as usize;
        let mut captured_verify_buckets = Vec::with_capacity(nvb);
        for _ in 0..nvb {
            captured_verify_buckets.push(r.u32()? as usize);
        }
        let nvs = r.u32()? as usize;
        let mut captured_verify_shapes = Vec::with_capacity(nvs);
        for _ in 0..nvs {
            let vb = r.u32()? as usize;
            let vk = r.u32()? as usize;
            captured_verify_shapes.push((vb, vk));
        }
        let has_dspark = r.u8()? != 0;
        let boot_s = r.f64()?;
        let pread_h2d_s = r.f64()?;
        let broadcast_s = r.f64()?;
        let repack_s = r.f64()?;
        let graph_s = r.f64()?;
        let total_file_bytes = r.u64()?;
        let num_prefix_slots = if r.remaining() >= 4 {
            r.u32()? as usize
        } else {
            0
        };
        Ok(Self {
            usable_kv_blocks,
            usable_gdn_slots,
            num_prefix_slots,
            graph_max_kv_len,
            captured_buckets,
            captured_verify_buckets,
            captured_verify_shapes,
            has_dspark,
            boot_s,
            pread_h2d_s,
            broadcast_s,
            repack_s,
            graph_s,
            total_file_bytes,
        })
    }
}
