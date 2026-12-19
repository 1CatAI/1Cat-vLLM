// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Routed-expert host offload for GGUF packs: a static per-layer split of each
// layer's experts into a device bank (hot) and device-mapped pinned host memory (cold).
//
// The GGUF MoE kernels read expert `e` through a per-layer table of expert bases, so hot and
// cold experts are addressed alike and cold weights are read in place over PCIe (no copies,
// no host sync: CUDA-graph safe). Which experts stay hot: the most routed ones when a routing
// profile is given, else the lowest ids (DeepSeek's V1 expert cache made the same choice).
// The device arena is the pack's arena with each offloaded tensor's cold part cut out: every
// tensor keeps its 256-byte alignment and moves down by the bytes removed before it.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::format::{OnecwManifest, OnecwTensorMeta};

const ALIGN: u64 = 256;

/// What to offload: `fraction` of every layer's routed experts go to host memory.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExpertOffloadConfig {
    /// Share of each layer's experts kept in pinned host memory, `0.0..=1.0` (0 = off).
    pub fraction: f64,
    /// Optional JSON routing profile: per layer (the `L` of `layers.L.` in tensor names), one
    /// count per expert, as `[[...], ...]` (row = layer) or `{"L": [...]}`.
    pub profile: Option<PathBuf>,
}

impl ExpertOffloadConfig {
    pub fn enabled(&self) -> bool {
        self.fraction > 0.0
    }
}

/// Cold experts of a layer with `num_experts` experts at `fraction`.
pub fn cold_expert_count(num_experts: usize, fraction: f64) -> Result<usize> {
    if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
        bail!("expert offload fraction {fraction} is not in 0..=1");
    }
    Ok(((fraction * num_experts as f64).round() as usize).min(num_experts))
}

/// One routed-expert tensor `[E, ...]` of raw GGML blocks with each expert contiguous.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertTensor {
    pub name: String,
    pub layer: usize,
    pub num_experts: usize,
    pub expert_bytes: u64,
}

/// The pack's offloadable tensors: `layers.L.ffn.experts.{w13,w2}.weight` stored as GGML blocks.
pub fn expert_tensors(metas: &[OnecwTensorMeta]) -> Result<Vec<ExpertTensor>> {
    let mut out = Vec::new();
    for tm in metas {
        let is_expert = tm.name.ends_with(".ffn.experts.w13.weight")
            || tm.name.ends_with(".ffn.experts.w2.weight");
        if !is_expert || tm.parse_ggml_type().is_none() {
            continue;
        }
        let Some(layer) = tm
            .name
            .strip_prefix("layers.")
            .and_then(|r| r.split('.').next())
            .and_then(|l| l.parse::<usize>().ok())
        else {
            continue;
        };
        let e = tm.shape.first().copied().unwrap_or(0);
        if e <= 0 || tm.nbytes % (e as u64) != 0 {
            bail!(
                "'{}': {} bytes do not split into {e} experts",
                tm.name,
                tm.nbytes
            );
        }
        out.push(ExpertTensor {
            name: tm.name.clone(),
            layer,
            num_experts: e as usize,
            expert_bytes: tm.nbytes / e as u64,
        });
    }
    Ok(out)
}

/// Per layer, the routing counts of its experts.
pub type RoutingProfile = HashMap<usize, Vec<f64>>;

/// Reads a JSON routing profile (see `ExpertOffloadConfig::profile`).
pub fn load_routing_profile(path: &Path) -> Result<RoutingProfile> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading expert routing profile {}", path.display()))?;
    parse_routing_profile(&text).with_context(|| format!("routing profile {}", path.display()))
}

pub fn parse_routing_profile(text: &str) -> Result<RoutingProfile> {
    let v: serde_json::Value = serde_json::from_str(text)?;
    let row = |r: &serde_json::Value| -> Result<Vec<f64>> {
        let a = r.as_array().context("a layer's counts must be an array")?;
        a.iter()
            .map(|c| {
                c.as_f64()
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .context("counts must be finite numbers >= 0")
            })
            .collect()
    };
    let mut out = RoutingProfile::new();
    match &v {
        serde_json::Value::Array(rows) => {
            for (l, r) in rows.iter().enumerate() {
                if !r.is_null() {
                    out.insert(l, row(r)?);
                }
            }
        }
        serde_json::Value::Object(map) => {
            for (k, r) in map {
                let l: usize = k.parse().with_context(|| format!("layer key '{k}'"))?;
                out.insert(l, row(r)?);
            }
        }
        _ => bail!("expected an array of layers or an object keyed by layer"),
    }
    Ok(out)
}

/// Experts in the order they stay resident: most routed first (ties: lower id), or by id.
pub fn residency_order(num_experts: usize, counts: Option<&[f64]>) -> Vec<u32> {
    let mut order: Vec<u32> = (0..num_experts as u32).collect();
    if let Some(c) = counts.filter(|c| c.len() == num_experts) {
        order.sort_by(|&a, &b| c[b as usize].total_cmp(&c[a as usize]).then(a.cmp(&b)));
    }
    order
}

/// Hot and cold experts of one tensor, each list ascending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertSplit {
    pub num_experts: usize,
    pub expert_bytes: u64,
    pub hot: Vec<u32>,
    pub cold: Vec<u32>,
}

/// The split of every offloaded tensor, by name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpertOffloadPlan {
    pub splits: BTreeMap<String, ExpertSplit>,
}

impl ExpertOffloadPlan {
    pub fn is_empty(&self) -> bool {
        self.splits.values().all(|s| s.cold.is_empty())
    }

    /// Bytes that move from the device to host memory.
    pub fn host_bytes(&self) -> u64 {
        self.splits
            .values()
            .map(|s| s.cold.len() as u64 * s.expert_bytes)
            .sum()
    }
}

/// Splits every routed-expert tensor of `metas` by `cfg`. A layer's W13 and W2 split alike.
pub fn plan_expert_offload(
    metas: &[OnecwTensorMeta],
    cfg: &ExpertOffloadConfig,
    profile: Option<&RoutingProfile>,
) -> Result<ExpertOffloadPlan> {
    let mut plan = ExpertOffloadPlan::default();
    if !cfg.enabled() {
        return Ok(plan);
    }
    let tensors = expert_tensors(metas)?;
    if tensors.is_empty() {
        bail!(
            "expert offload needs routed experts stored as GGML blocks (a GGUF pack); this pack has none"
        );
    }
    for t in tensors {
        let cold_n = cold_expert_count(t.num_experts, cfg.fraction)?;
        let counts = profile.and_then(|p| p.get(&t.layer)).map(Vec::as_slice);
        let order = residency_order(t.num_experts, counts);
        let (hot, cold) = order.split_at(t.num_experts - cold_n);
        let (mut hot, mut cold) = (hot.to_vec(), cold.to_vec());
        hot.sort_unstable();
        cold.sort_unstable();
        plan.splits.insert(
            t.name,
            ExpertSplit {
                num_experts: t.num_experts,
                expert_bytes: t.expert_bytes,
                hot,
                cold,
            },
        );
    }
    Ok(plan)
}

/// Where an expert lives after the load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertHome {
    /// Byte offset in the device arena.
    Device(u64),
    /// Byte offset in the host arena.
    Host(u64),
}

/// Where a run of the rank file's data bytes goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// Offset in the file's data payload.
    pub file_off: u64,
    pub len: u64,
    pub dest: ExpertHome,
}

/// The device and host arenas of a rank with its experts split.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OffloadLayout {
    pub device_bytes: u64,
    pub host_bytes: u64,
    /// Every tensor's offset in the device arena (the hot bank's start for an offloaded one).
    pub offsets: HashMap<String, u64>,
    /// Per offloaded tensor, the home of each expert.
    pub homes: HashMap<String, Vec<ExpertHome>>,
    /// Per offloaded tensor, its cold experts' contiguous span in the host arena (offset, bytes).
    pub cold_spans: HashMap<String, (u64, u64)>,
    pub segments: Vec<Segment>,
}

/// Lays out the device arena (cold parts cut out) and host arena, and routes the file's bytes.
pub fn offload_layout(
    manifest: &OnecwManifest,
    data_bytes: u64,
    plan: &ExpertOffloadPlan,
) -> Result<OffloadLayout> {
    let fdo = manifest.file_data_offset_in_arena;
    let mut metas: Vec<&OnecwTensorMeta> = manifest.tensors.iter().collect();
    metas.sort_by_key(|t| t.offset);
    // Holes in arena coordinates: (start, len), ascending.
    let mut holes: Vec<(u64, u64)> = Vec::new();
    let mut lay = OffloadLayout::default();
    let mut host_off = 0u64;
    let mut special: Vec<Segment> = Vec::new();
    let mut removed = 0u64;
    for tm in &metas {
        let new_off = tm.offset - removed;
        lay.offsets.insert(tm.name.clone(), new_off);
        let Some(s) = plan.splits.get(&tm.name).filter(|s| !s.cold.is_empty()) else {
            continue;
        };
        let eb = s.expert_bytes;
        if tm.offset < fdo.max(manifest.replicated_bytes) {
            bail!(
                "'{}' lies in the replicated arena prefix; cannot offload it",
                tm.name
            );
        }
        if tm.offset + s.num_experts as u64 * eb > fdo + data_bytes {
            bail!("'{}' runs past the rank file's data", tm.name);
        }
        let mut homes = vec![ExpertHome::Device(0); s.num_experts];
        for (j, &e) in s.hot.iter().enumerate() {
            homes[e as usize] = ExpertHome::Device(new_off + j as u64 * eb);
        }
        host_off = host_off.div_ceil(ALIGN) * ALIGN;
        lay.cold_spans
            .insert(tm.name.clone(), (host_off, s.cold.len() as u64 * eb));
        for (c, &e) in s.cold.iter().enumerate() {
            homes[e as usize] = ExpertHome::Host(host_off + c as u64 * eb);
        }
        host_off += s.cold.len() as u64 * eb;
        let file_base = tm.offset - fdo;
        for (e, home) in homes.iter().enumerate() {
            special.push(Segment {
                file_off: file_base + e as u64 * eb,
                len: eb,
                dest: *home,
            });
        }
        lay.homes.insert(tm.name.clone(), homes);
        // Keep later tensors 256-byte aligned: cut whole alignment units only.
        let cut = s.cold.len() as u64 * eb / ALIGN * ALIGN;
        holes.push((tm.offset + s.hot.len() as u64 * eb, cut));
        removed += cut;
    }
    lay.device_bytes = manifest.arena_bytes - removed;
    lay.host_bytes = host_off;
    // Everything outside the experts moves down by the holes before it.
    let shift = |arena_off: u64| -> u64 {
        holes
            .iter()
            .take_while(|(start, _)| *start < arena_off)
            .map(|(_, len)| len)
            .sum::<u64>()
    };
    let mut pos = 0u64;
    let mut segs: Vec<Segment> = Vec::new();
    let push = |seg: Segment, segs: &mut Vec<Segment>| {
        if seg.len == 0 {
            return;
        }
        if let Some(last) = segs.last_mut() {
            let contiguous = match (last.dest, seg.dest) {
                (ExpertHome::Device(a), ExpertHome::Device(b))
                | (ExpertHome::Host(a), ExpertHome::Host(b)) => a + last.len == b,
                _ => false,
            };
            if contiguous && last.file_off + last.len == seg.file_off {
                last.len += seg.len;
                return;
            }
        }
        segs.push(seg);
    };
    for sp in special {
        if sp.file_off > pos {
            let arena = fdo + pos;
            push(
                Segment {
                    file_off: pos,
                    len: sp.file_off - pos,
                    dest: ExpertHome::Device(arena - shift(arena)),
                },
                &mut segs,
            );
        }
        pos = sp.file_off + sp.len;
        push(sp, &mut segs);
    }
    if data_bytes > pos {
        let arena = fdo + pos;
        push(
            Segment {
                file_off: pos,
                len: data_bytes - pos,
                dest: ExpertHome::Device(arena - shift(arena)),
            },
            &mut segs,
        );
    }
    lay.segments = segs;
    Ok(lay)
}

#[cfg(test)]
#[path = "expert_offload_tests.rs"]
mod tests;
