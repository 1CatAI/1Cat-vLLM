// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust `.1cw` v1 PP4 stage rebalancer (`rebalance_onecw_pp4`).
//
// Streams already-packed 256B-aligned tensor payloads from existing stage `.1cw` files
// (opened & verified via `OnecwFile`) into rebalanced PP stage directories (e.g.,
// 10,10,10,10 -> 8,12,12,8) with zero HuggingFace re-packing and bounded 8 MiB RAM.

use std::collections::HashSet;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::format::ONECW_FLAG_REPLICATED_OMITTED;
use crate::onecw_writer::OnecwFile;
use crate::pack_dsv41::resolve_pp_partition;
use crate::stream_writer::StreamingOnecwWriter;

const STREAM_COPY_BUF: usize = 8 * 1024 * 1024;

/// Resolves per-stage layer counts for `.1cw` PP rebalancing, defaulting 40-layer PP4
/// (DeepSeek-V4.1-Flash) to `[8, 12, 12, 8]` while honoring any explicit `--layer-split`.
pub fn resolve_rebalance_partition(
    num_layers: usize,
    pp_size: usize,
    layer_split: Option<&str>,
) -> Result<Vec<usize>> {
    resolve_pp_partition(num_layers, pp_size, layer_split)
}

/// Builds per-stage `RebalanceStageRequest` plans for all `pp_size` output stages using the
/// resolved PP partition (`[8, 12, 12, 8]` default for 40L PP4, or explicit `layer_split`).
pub fn plan_rebalance_stages(
    sources: &[PathBuf],
    out_dirs: &[PathBuf],
    num_layers: usize,
    tp_size: usize,
    layer_split: Option<&str>,
) -> Result<Vec<RebalanceStageRequest>> {
    if sources.is_empty() {
        bail!("plan_rebalance_stages requires at least one source .1cw directory");
    }
    let pp_size = out_dirs.len();
    let counts = resolve_rebalance_partition(num_layers, pp_size, layer_split)?;
    let mut plans = Vec::with_capacity(pp_size);
    let mut start = 0usize;
    for (stage, (&cnt, out_dir)) in counts.iter().zip(out_dirs.iter()).enumerate() {
        let end = start + cnt;
        let keep_non_layer_from = if stage == 0 {
            Some(0)
        } else if stage + 1 == pp_size {
            Some(sources.len() - 1)
        } else {
            None
        };
        plans.push(RebalanceStageRequest {
            sources: sources.to_vec(),
            out_dir: out_dir.clone(),
            pp_stage: stage,
            start_layer: start,
            end_layer: end,
            tp_size,
            keep_non_layer_from,
        });
        start = end;
    }
    Ok(plans)
}

#[derive(Debug, Clone)]
pub struct RebalanceStageRequest {
    pub sources: Vec<PathBuf>,
    pub out_dir: PathBuf,
    pub pp_stage: usize,
    pub start_layer: usize,
    pub end_layer: usize,
    pub tp_size: usize,
    /// Source index from which non-layer tensors (e.g. embed_tokens, norm, lm_head) are kept;
    /// `None` omits all non-layer tensors (equivalent to `--keep-non-layer-from -1`).
    pub keep_non_layer_from: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct RebalanceRankSummary {
    pub rank: usize,
    pub num_tensors: usize,
    pub arena_bytes: u64,
    pub data_bytes: u64,
    pub replicated_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct RebalanceSummary {
    pub out_dir: PathBuf,
    pub pp_stage: usize,
    pub start_layer: usize,
    pub end_layer: usize,
    pub elapsed_s: f64,
    pub ranks: Vec<RebalanceRankSummary>,
}

/// Extracts the decoder layer index from canonical tensor names matching `(?:^|\.)layers\.(\d+)\.`.
pub fn tensor_layer_idx(name: &str) -> Option<usize> {
    let rest = if let Some(r) = name.strip_prefix("layers.") {
        r
    } else {
        let pos = name.find(".layers.")?;
        &name[pos + ".layers.".len()..]
    };
    let dot = rest.find('.')?;
    if dot == 0 {
        return None;
    }
    rest[..dot].parse::<usize>().ok()
}

/// Repartitions existing PP `.1cw` stage directories into one rebalanced output stage directory.
pub fn rebalance_onecw_pp4(req: &RebalanceStageRequest) -> Result<RebalanceSummary> {
    let t0 = Instant::now();
    if req.sources.is_empty() {
        bail!("rebalance_onecw_pp4 requires at least one source .1cw directory");
    }
    if req.start_layer >= req.end_layer {
        bail!(
            "invalid layer range [{}..{}) for stage {}",
            req.start_layer,
            req.end_layer,
            req.pp_stage
        );
    }
    fs::create_dir_all(&req.out_dir)
        .with_context(|| format!("failed creating '{}'", req.out_dir.display()))?;

    for fname in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ] {
        let src_f = req.sources[0].join(fname);
        if src_f.is_file() {
            let dst_f = req.out_dir.join(fname);
            if src_f != dst_f {
                let bytes = fs::read(&src_f)?;
                fs::write(&dst_f, &bytes)?;
            }
        }
    }

    let mut ranks = Vec::with_capacity(req.tp_size);
    for r in 0..req.tp_size {
        let info = build_stage_rank(r, req)?;
        ranks.push(info);
    }

    Ok(RebalanceSummary {
        out_dir: req.out_dir.clone(),
        pp_stage: req.pp_stage,
        start_layer: req.start_layer,
        end_layer: req.end_layer,
        elapsed_s: t0.elapsed().as_secs_f64(),
        ranks,
    })
}

fn sort_key(name: &str) -> (i64, &str) {
    match tensor_layer_idx(name) {
        None => {
            if name.contains("embed") {
                (-1, name)
            } else {
                (1_000_000, name)
            }
        }
        Some(lidx) => (lidx as i64, name),
    }
}

fn build_stage_rank(rank: usize, req: &RebalanceStageRequest) -> Result<RebalanceRankSummary> {
    let mut src_files = Vec::with_capacity(req.sources.len());
    let mut raw_fds = Vec::with_capacity(req.sources.len());
    for sdir in &req.sources {
        let spath = sdir.join(format!("rank{rank}.1cw"));
        let onecw = OnecwFile::open(&spath)?;
        let raw = File::open(&spath)
            .with_context(|| format!("failed opening '{}' for streaming copy", spath.display()))?;
        src_files.push(onecw);
        raw_fds.push(raw);
    }

    let primary_hdr = *src_files[0].header();
    let primary_man = src_files[0].manifest();
    let tp_size = primary_man.tp_size;
    let pp_size = primary_man.pp_size;
    let world_size = primary_man.world_size;
    let model_arch = primary_man.model_arch.clone();
    let dedup_replicated = (primary_hdr.flags & ONECW_FLAG_REPLICATED_OMITTED) != 0 && tp_size > 1;

    let mut selected_rep: Vec<(usize, usize)> = Vec::new();
    let mut selected_shd: Vec<(usize, usize)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for (sidx, sf) in src_files.iter().enumerate() {
        for (tidx, tm) in sf.manifest().tensors.iter().enumerate() {
            if seen.contains(&tm.name) {
                continue;
            }
            if let Some(lidx) = tensor_layer_idx(&tm.name) {
                if !(req.start_layer..req.end_layer).contains(&lidx) {
                    continue;
                }
            } else if req.keep_non_layer_from != Some(sidx) {
                continue;
            }
            seen.insert(tm.name.clone());
            if tm.replicated {
                selected_rep.push((sidx, tidx));
            } else {
                selected_shd.push((sidx, tidx));
            }
        }
    }

    selected_rep.sort_by(|&(sa, ta), &(sb, tb)| {
        let na = src_files[sa].manifest().tensors[ta].name.as_str();
        let nb = src_files[sb].manifest().tensors[tb].name.as_str();
        sort_key(na).cmp(&sort_key(nb))
    });
    selected_shd.sort_by(|&(sa, ta), &(sb, tb)| {
        let na = src_files[sa].manifest().tensors[ta].name.as_str();
        let nb = src_files[sb].manifest().tensors[tb].name.as_str();
        sort_key(na).cmp(&sort_key(nb))
    });

    let out_path = req.out_dir.join(format!("rank{rank}.1cw"));
    let mut writer = StreamingOnecwWriter::create(
        &out_path,
        rank as u32,
        world_size,
        tp_size,
        pp_size,
        req.pp_stage as u32,
        Some(req.start_layer),
        Some(req.end_layer),
        &model_arch,
        dedup_replicated,
    )?;

    let mut copy_buf = vec![0u8; STREAM_COPY_BUF];

    // Phase 1: Replicated tensors
    for &(sidx, tidx) in &selected_rep {
        let sf = &src_files[sidx];
        let tm = &sf.manifest().tensors[tidx];
        writer.begin_streamed_tensor(
            tm.name.clone(),
            tm.dtype.clone(),
            tm.layout.clone(),
            tm.shape.clone(),
            tm.nbytes,
            true,
            tm.global_scale,
        )?;
        if !writer.omits_replicated_bytes() {
            let src_rel = tm.offset - sf.manifest().file_data_offset_in_arena;
            stream_copy_exact(
                &raw_fds[sidx],
                sf.header().data_offset + src_rel,
                tm.nbytes,
                &mut writer,
                &mut copy_buf,
            )?;
        }
        writer.end_streamed_tensor(tm.fnv64)?;
    }
    writer.finish_replicated_phase()?;

    // Phase 2: Sharded tensors
    for &(sidx, tidx) in &selected_shd {
        let sf = &src_files[sidx];
        let tm = &sf.manifest().tensors[tidx];
        writer.begin_streamed_tensor(
            tm.name.clone(),
            tm.dtype.clone(),
            tm.layout.clone(),
            tm.shape.clone(),
            tm.nbytes,
            false,
            tm.global_scale,
        )?;
        let src_rel = tm.offset - sf.manifest().file_data_offset_in_arena;
        stream_copy_exact(
            &raw_fds[sidx],
            sf.header().data_offset + src_rel,
            tm.nbytes,
            &mut writer,
            &mut copy_buf,
        )?;
        writer.end_streamed_tensor(tm.fnv64)?;
    }

    writer.flush_data()?;
    let stats = writer.finish()?;
    // Verify the rewritten .1cw container immediately via OnecwFile.
    let _verified = OnecwFile::open(&out_path)?;

    Ok(RebalanceRankSummary {
        rank,
        num_tensors: stats.tensor_count,
        arena_bytes: stats.arena_bytes,
        data_bytes: stats.data_bytes,
        replicated_bytes: stats.replicated_bytes,
    })
}

fn stream_copy_exact(
    src: &File,
    mut src_off: u64,
    mut rem: u64,
    dst: &mut StreamingOnecwWriter,
    buf: &mut [u8],
) -> Result<()> {
    while rem > 0 {
        let want = (rem as usize).min(buf.len());
        src.read_exact_at(&mut buf[..want], src_off)?;
        dst.write_streamed_chunk(&buf[..want])?;
        src_off += want as u64;
        rem -= want as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpGuard(PathBuf);
    impl TmpGuard {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "onecat_rebal_{tag}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TmpGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_stage_dir(dir: &Path, stage: u32, layers: &[usize], has_embed: bool, has_head: bool) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("config.json"), br#"{"num_hidden_layers":4}"#).unwrap();
        for rank in 0..2u32 {
            let mut w = StreamingOnecwWriter::create(
                dir.join(format!("rank{rank}.1cw")),
                rank,
                2,
                2,
                2,
                stage,
                layers.first().copied(),
                layers.last().map(|l| l + 1),
                "DeepseekV41ForCausalLM",
                true,
            )
            .unwrap();
            if has_embed {
                let d = vec![0x11u8; 64];
                w.add_tensor(
                    "embed_tokens.weight",
                    (!w.omits_replicated_bytes()).then_some(d.as_slice()),
                    "fp16",
                    "row_major",
                    vec![4, 8],
                    64,
                    true,
                    1.0,
                    true,
                )
                .unwrap();
            }
            if has_head {
                let d = vec![0x22u8; 32];
                w.add_tensor(
                    "norm.weight",
                    (!w.omits_replicated_bytes()).then_some(d.as_slice()),
                    "fp16",
                    "row_major",
                    vec![16],
                    32,
                    true,
                    1.0,
                    true,
                )
                .unwrap();
            }
            for &l in layers {
                let d = vec![(l as u8) + 1; 32];
                w.add_tensor(
                    format!("layers.{l}.attn_norm.weight"),
                    (!w.omits_replicated_bytes()).then_some(d.as_slice()),
                    "fp16",
                    "row_major",
                    vec![16],
                    32,
                    true,
                    1.0,
                    true,
                )
                .unwrap();
            }
            w.finish_replicated_phase().unwrap();
            for &l in layers {
                let d = vec![(l as u8) * 10 + (rank as u8) + 1; 64];
                w.add_tensor(
                    format!("layers.{l}.attn.wq_b.weight"),
                    Some(&d),
                    "fp8_e4m3",
                    "fp8_block32",
                    vec![8, 8],
                    64,
                    false,
                    1.0,
                    true,
                )
                .unwrap();
            }
            if has_head {
                let d = vec![0x55u8 + rank as u8; 64];
                w.add_tensor(
                    "lm_head.weight",
                    Some(&d),
                    "fp16",
                    "row_major",
                    vec![4, 8],
                    64,
                    false,
                    1.0,
                    true,
                )
                .unwrap();
            }
            w.finish().unwrap();
        }
    }

    #[test]
    fn rebalances_stage_layers_bit_exact_with_zero_hf_repack() {
        assert_eq!(tensor_layer_idx("layers.12.attn.wq_b.weight"), Some(12));
        assert_eq!(tensor_layer_idx("model.layers.3.norm.weight"), Some(3));
        assert_eq!(tensor_layer_idx("embed_tokens.weight"), None);

        let tmp = TmpGuard::new("pp");
        let s0 = tmp.0.join("stage0");
        let s1 = tmp.0.join("stage1");
        let out = tmp.0.join("rebalanced_stage1");
        write_stage_dir(&s0, 0, &[0, 1], true, false);
        write_stage_dir(&s1, 1, &[2, 3], false, true);

        // Rebalance layers [1..3) spanning both s0 and s1, omitting non-layer tensors.
        let summary = rebalance_onecw_pp4(&RebalanceStageRequest {
            sources: vec![s0, s1],
            out_dir: out.clone(),
            pp_stage: 1,
            start_layer: 1,
            end_layer: 3,
            tp_size: 2,
            keep_non_layer_from: None,
        })
        .unwrap();
        assert_eq!(summary.ranks.len(), 2);

        let f0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
        let f1 = OnecwFile::open(&out.join("rank1.1cw")).unwrap();
        assert_eq!(f0.header().reserved, 1);
        assert!(!f0.has_tensor("embed_tokens.weight"));
        assert!(!f0.has_tensor("lm_head.weight"));
        assert!(!f0.has_tensor("layers.0.attn_norm.weight"));
        assert!(f0.has_tensor("layers.1.attn_norm.weight"));
        assert!(f0.has_tensor("layers.2.attn_norm.weight"));
        assert!(!f0.has_tensor("layers.3.attn_norm.weight"));
        assert_eq!(
            f0.read_tensor_bytes("layers.1.attn_norm.weight").unwrap(),
            Some(vec![2u8; 32])
        );
        assert_eq!(
            f1.read_tensor_bytes("layers.1.attn_norm.weight").unwrap(),
            None
        );
        assert_eq!(
            f0.read_tensor_bytes("layers.2.attn.wq_b.weight").unwrap(),
            Some(vec![21u8; 64])
        );
        assert_eq!(
            f1.read_tensor_bytes("layers.2.attn.wq_b.weight").unwrap(),
            Some(vec![22u8; 64])
        );
    }

    #[test]
    fn rebalance_plan_defaults_40l_pp4_to_8_12_12_8_and_preserves_override() {
        let sources: Vec<PathBuf> = (0..4)
            .map(|s| PathBuf::from(format!("/src/s{s}")))
            .collect();
        let outs: Vec<PathBuf> = (0..4)
            .map(|s| PathBuf::from(format!("/out/s{s}")))
            .collect();

        let default_plan = plan_rebalance_stages(&sources, &outs, 40, 4, None).unwrap();
        let default_ranges: Vec<(usize, usize, Option<usize>)> = default_plan
            .iter()
            .map(|p| (p.start_layer, p.end_layer, p.keep_non_layer_from))
            .collect();
        assert_eq!(
            default_ranges,
            vec![
                (0, 8, Some(0)),
                (8, 20, None),
                (20, 32, None),
                (32, 40, Some(3)),
            ]
        );

        let override_plan =
            plan_rebalance_stages(&sources, &outs, 40, 4, Some("10,10,10,10")).unwrap();
        let override_ranges: Vec<(usize, usize)> = override_plan
            .iter()
            .map(|p| (p.start_layer, p.end_layer))
            .collect();
        assert_eq!(override_ranges, vec![(0, 10), (10, 20), (20, 30), (30, 40)]);
    }
}
