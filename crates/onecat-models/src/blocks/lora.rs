// SPDX-License-Identifier: Apache-2.0
//! Rank-local PEFT weights. Each active adapter has its own compact matrices and a
//! token mask. This avoids reserving rank-128 slabs for unused slots and layers.
use crate::{LoraAdapterSummary, StepInput};
use anyhow::{Result, bail, ensure};
use onecat_ops::linear::{OnecatLoraBgmvDesc, lora_bgmv_add_fp16};
use onecat_ops::{DeviceBuffer, OnecatStream, Session, stream_sync};
use onecat_weights::lora::{PeftLoraTarget as Target, load_peft_lora_dir};
use std::collections::BTreeMap;
use std::path::Path;

const CAPACITY: usize = 16;

pub(crate) struct Geometry {
    pub hidden: usize,
    pub head_dim: usize,
    pub q: usize,
    pub kv: usize,
    pub intermediate: usize,
    pub max_tokens: usize,
    /// None for recurrent layers, otherwise whether Q includes an interleaved gate.
    pub attention: Vec<Option<bool>>,
}

struct Pair {
    a: DeviceBuffer,
    b: DeviceBuffer,
    input: usize,
    output: usize,
}

struct Adapter {
    info: LoraAdapterSummary,
    weights: BTreeMap<(usize, Target), Pair>,
    gates: BTreeMap<usize, DeviceBuffer>,
    scale: DeviceBuffer,
    rank: DeviceBuffer,
    mask: DeviceBuffer,
    scratch: DeviceBuffer,
}

#[derive(Default)]
pub(crate) struct LoraPool {
    adapters: BTreeMap<i32, Adapter>,
    active: Vec<i32>,
    tokens: usize,
    gate_up: Option<DeviceBuffer>,
}

fn upload<T: Copy>(sess: &Session, data: &[T], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buffer = sess.alloc_buffer(std::mem::size_of_val(data))?;
    buffer.copy_from_host_slice(data, stream)?;
    Ok(buffer)
}

fn split_gated_b(b: &[u16], head_dim: usize, rank: usize) -> (Vec<u16>, Vec<u16>) {
    let mut q = Vec::with_capacity(b.len() / 2);
    let mut gate = Vec::with_capacity(b.len() / 2);
    for head in b.chunks_exact(2 * head_dim * rank) {
        let (left, right) = head.split_at(head_dim * rank);
        q.extend_from_slice(left);
        gate.extend_from_slice(right);
    }
    (q, gate)
}

fn token_slots(ids: &[i32], offsets: &[i32], tokens: i32) -> Result<Vec<i32>> {
    ensure!(
        offsets.len() == ids.len() + 1
            && offsets.first() == Some(&0)
            && offsets.last() == Some(&tokens)
            && offsets.windows(2).all(|p| p[0] <= p[1]),
        "invalid LoRA sequence offsets"
    );
    let mut slots = Vec::with_capacity(tokens as usize);
    for (&id, span) in ids.iter().zip(offsets.windows(2)) {
        slots.extend(std::iter::repeat_n(id, (span[1] - span[0]) as usize));
    }
    Ok(slots)
}

impl LoraPool {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        &mut self,
        sess: &Session,
        name: &str,
        path: &Path,
        tp: (usize, usize),
        dims: Geometry,
        gate_up_bytes: usize,
        stream: OnecatStream,
    ) -> Result<LoraAdapterSummary> {
        ensure!(
            !self.adapters.values().any(|a| a.info.name == name),
            "duplicate adapter"
        );
        let slot_id = (0..CAPACITY as i32)
            .find(|id| !self.adapters.contains_key(id))
            .ok_or_else(|| anyhow::anyhow!("LoRA capacity exhausted"))?;
        let loaded = load_peft_lora_dir(path, tp.0, tp.1)?;
        let r = loaded.config.rank;
        let info = LoraAdapterSummary {
            name: name.into(),
            slot_id,
            rank: r,
            alpha: loaded.config.lora_alpha,
            path: path.display().to_string(),
        };
        let mut weights = BTreeMap::new();
        let mut gates = BTreeMap::new();
        let mut needs_gate_up = false;
        for module in loaded.modules {
            let layer = module.layer_idx;
            let target = module.target;
            let attention = dims
                .attention
                .get(layer)
                .ok_or_else(|| anyhow::anyhow!("adapter layer {layer} outside model"))?;
            let mut b = module.lora_b_fp16;
            let mut output = module.out_features;
            let (expected_in, expected_out) = match target {
                Target::GateProj | Target::UpProj => (dims.hidden, dims.intermediate),
                Target::DownProj => (dims.intermediate, dims.hidden),
                _ if attention.is_none() => bail!("layer {layer} has no full attention"),
                Target::QProj => (
                    dims.hidden,
                    if *attention == Some(true) {
                        2 * dims.q
                    } else {
                        dims.q
                    },
                ),
                Target::KProj | Target::VProj => (dims.hidden, dims.kv),
                Target::OProj => (dims.q, dims.hidden),
            };
            ensure!(
                (module.in_features, output) == (expected_in, expected_out),
                "incompatible layer {layer} {} dimensions, expected {expected_in} -> {expected_out}, got {} -> {output}",
                target.as_str(),
                module.in_features
            );
            if target == Target::QProj && *attention == Some(true) {
                let (q, gate) = split_gated_b(&b, dims.head_dim, r);
                gates.insert(layer, upload(sess, &gate, stream)?);
                b = q;
                output = dims.q;
            }
            // Both fused and separate MLPs expose [T, gate | up] before SiLU.
            if matches!(target, Target::GateProj | Target::UpProj) {
                needs_gate_up = true;
                let n = b.len();
                b.resize(2 * n, 0);
                if target == Target::UpProj {
                    b.rotate_right(n);
                }
                output *= 2;
            }
            let pair = Pair {
                a: upload(sess, &module.lora_a_fp16, stream)?,
                b: upload(sess, &b, stream)?,
                input: expected_in,
                output,
            };
            weights.insert((layer, target), pair);
        }
        let adapter = Adapter {
            info: info.clone(),
            weights,
            gates,
            rank: upload(sess, &[r as i32], stream)?,
            scale: upload(sess, &[loaded.config.scale], stream)?,
            mask: sess.alloc_buffer(dims.max_tokens * 4)?,
            scratch: sess.alloc_buffer(dims.max_tokens * r * 4)?,
        };
        let bytes = dims.max_tokens * dims.intermediate * 4;
        if needs_gate_up && gate_up_bytes < bytes && self.gate_up.is_none() {
            self.gate_up = Some(sess.alloc_buffer(bytes)?);
        }
        stream_sync(stream)?;
        self.adapters.insert(slot_id, adapter);
        Ok(info)
    }

    pub(crate) fn unload(&mut self, name: &str) -> bool {
        let Some(slot) = self
            .adapters
            .iter()
            .find(|(_, a)| a.info.name == name)
            .map(|(&i, _)| i)
        else {
            return false;
        };
        self.adapters.remove(&slot);
        self.active.retain(|id| *id != slot);
        if self.adapters.is_empty() {
            self.gate_up = None;
        }
        true
    }

    pub(crate) fn list(&self) -> Vec<LoraAdapterSummary> {
        self.adapters.values().map(|a| a.info.clone()).collect()
    }

    pub(crate) fn clear(&mut self) {
        self.active.clear();
        self.tokens = 0;
    }

    pub(crate) fn prepare(&mut self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        self.clear();
        if input.lora_adapter_ids.is_empty() {
            return Ok(());
        }
        ensure!(
            input.lora_adapter_ids.len() == input.num_seqs as usize,
            "invalid LoRA sequence count"
        );
        let slots = token_slots(
            &input.lora_adapter_ids,
            &input.query_start_loc,
            input.num_tokens,
        )?;
        self.tokens = slots.len();
        for &slot in &input.lora_adapter_ids {
            if slot == -1 || self.active.contains(&slot) {
                continue;
            }
            let a = self
                .adapters
                .get(&slot)
                .ok_or_else(|| anyhow::anyhow!("invalid adapter slot {slot}"))?;
            let mask: Vec<i32> = slots
                .iter()
                .map(|&v| if v == slot { 0 } else { -1 })
                .collect();
            a.mask.copy_from_host_slice(&mask, stream)?;
            self.active.push(slot);
        }
        Ok(())
    }

    pub(crate) fn layer(&self, idx: usize) -> LayerLora<'_> {
        if self.active.is_empty() {
            return LayerLora::default();
        }
        LayerLora {
            pool: Some(self),
            idx,
        }
    }
    pub(crate) fn gate_up<'a>(&'a self, fallback: &'a DeviceBuffer) -> &'a DeviceBuffer {
        self.gate_up.as_ref().unwrap_or(fallback)
    }
}

/// Projection hooks take a view of this step only. The default view never launches a kernel.
#[derive(Clone, Copy, Default)]
pub struct LayerLora<'a> {
    pool: Option<&'a LoraPool>,
    idx: usize,
}
impl LayerLora<'_> {
    pub(crate) fn has(self, target: Target) -> bool {
        self.pool.is_some_and(|p| {
            p.active
                .iter()
                .any(|id| p.adapters[id].weights.contains_key(&(self.idx, target)))
        })
    }
    pub(crate) fn gate_up_active(self) -> bool {
        self.has(Target::GateProj) || self.has(Target::UpProj)
    }
    pub(crate) fn apply(
        self,
        target: Target,
        input: &DeviceBuffer,
        output: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.project(target, input, output, false, stream)
    }
    fn project(
        self,
        target: Target,
        input: &DeviceBuffer,
        output: &DeviceBuffer,
        gate: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(pool) = self.pool else { return Ok(()) };
        for id in &pool.active {
            let a = &pool.adapters[id];
            let Some(w) = a.weights.get(&(self.idx, target)) else {
                continue;
            };
            let b = if gate {
                let Some(g) = a.gates.get(&self.idx) else {
                    continue;
                };
                g
            } else {
                &w.b
            };
            ensure!(
                input.len() >= pool.tokens * w.input * 2
                    && output.len() >= pool.tokens * w.output * 2,
                "LoRA activation buffer too small"
            );
            lora_bgmv_add_fp16(
                &OnecatLoraBgmvDesc {
                    input: input.as_ptr(),
                    output: output.as_mut_ptr(),
                    lora_a: w.a.as_ptr(),
                    lora_b: b.as_ptr(),
                    adapter_scales: a.scale.as_ptr().cast(),
                    adapter_ranks: a.rank.as_ptr().cast(),
                    token_adapters: a.mask.as_ptr().cast(),
                    scratch: a.scratch.as_mut_ptr(),
                    num_tokens: pool.tokens as i32,
                    in_features: w.input as i32,
                    out_features: w.output as i32,
                    num_adapters: 1,
                    max_rank: a.info.rank as i32,
                },
                stream,
            )?;
        }
        Ok(())
    }
    pub(crate) fn qkv(
        self,
        hidden: &DeviceBuffer,
        q: &DeviceBuffer,
        gate: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.apply(Target::QProj, hidden, q, stream)?;
        self.project(Target::QProj, hidden, gate, true, stream)?;
        self.apply(Target::KProj, hidden, k, stream)?;
        self.apply(Target::VProj, hidden, v, stream)
    }
    pub(crate) fn gate_up(
        self,
        hidden: &DeviceBuffer,
        output: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.apply(Target::GateProj, hidden, output, stream)?;
        self.apply(Target::UpProj, hidden, output, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_prefill_decode_expands_slots_by_token() {
        assert_eq!(
            token_slots(&[0, -1, 3, 0], &[0, 3, 4, 6, 7], 7).unwrap(),
            [0, 0, 0, -1, 3, 3, 0]
        );
        for offsets in [&[1, 2, 3][..], &[0, 2, 1], &[0, 2, 4], &[0, 3], &[0, -1, 3]] {
            assert!(token_slots(&[0, 1], offsets, 3).is_err());
        }
    }

    #[test]
    fn split_interleaved_query_and_gate_by_head() {
        let rows: Vec<u16> = (0..16).collect();
        let (q, g) = split_gated_b(&rows, 2, 2);
        assert_eq!(q, [0, 1, 2, 3, 8, 9, 10, 11]);
        assert_eq!(g, [4, 5, 6, 7, 12, 13, 14, 15]);
    }
}
