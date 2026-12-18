// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Bounded-RAM streaming 512E MXFP4/NVFP4 expert packer for Mistral 5.

use anyhow::{Result, bail};
use serde_json::{Value, json};

use crate::pack_qwen4_aux::{
    append_col_split_tp, packer_threads, row_slice_bytes, run_ordered_pipeline,
    write_ranks_parallel,
};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_f32_raw};

const EXPERT_BATCH: usize = 16;

pub(crate) fn set_quant_config(cfg: &mut Value, tag: &str) {
    let Some(obj) = cfg.as_object_mut() else {
        return;
    };
    let qc = match tag {
        "mxfp4" => json!({
            "quant_method": "mxfp4",
            "routed_experts_qformat": "mxfp4",
            "use_ue8m0_for_qscales": true,
        }),
        "nvfp4" => json!({
            "quant_method": "nvfp4",
            "routed_experts_qformat": "nvfp4",
        }),
        "fp8" => json!({
            "quant_method": "fp8",
            "qformat_weight": "fp8_e4m3",
        }),
        _ => return,
    };
    obj.insert("quantization_config".into(), qc);
}

pub(crate) fn detect_params_quant_tag(root: &Value) -> &'static str {
    let (conv, quant, moe) = (
        root.get("converted"),
        root.get("quantization"),
        root.get("moe"),
    );
    let get_b = |v: &Value, k: &str| v.get(k).and_then(Value::as_bool).unwrap_or(false);
    let has = |opt: Option<&Value>, k: &str, needle: &str| {
        opt.and_then(|v| v.get(k))
            .and_then(Value::as_str)
            .is_some_and(|s| s.to_ascii_lowercase().contains(needle))
    };
    let check_fp4 = |flag: &str, needle: &str| {
        conv.is_some_and(|c| get_b(c, flag))
            || has(quant, "routed_experts_qformat", needle)
            || has(moe, "experts_fake_quant", needle)
            || has(quant, "qformat_weight", needle)
    };
    if check_fp4("PackNvfp4RoutedExperts", "nvfp4") {
        "nvfp4"
    } else if check_fp4("PackMxfp4RoutedExperts", "mxfp4") {
        "mxfp4"
    } else if has(quant, "qformat_weight", "fp8") || has(quant, "qformat_weight", "float8") {
        "fp8"
    } else {
        "fp16"
    }
}

fn alloc_ranks(tp: usize, cap: usize) -> Vec<Vec<u8>> {
    (0..tp).map(|_| Vec::with_capacity(cap)).collect()
}

pub(crate) fn emit_mistral5_experts(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    moe_src: &str,
    dst_lp: &str,
    num_experts: usize,
    is_nvfp4: bool,
    checksum: bool,
) -> Result<()> {
    let tp = writers.len();
    if num_experts == 0 {
        bail!("Mistral5 MoE layer '{moe_src}' has num_experts=0");
    }
    let ep0 = format!("{moe_src}.experts.0");
    let code_suf = if store.has(&format!("{ep0}.w1.weight")) {
        "weight"
    } else {
        "weight_packed"
    };
    let scale_suf = if store.has(&format!("{ep0}.w1.weight_scale")) {
        "weight_scale"
    } else {
        "scale"
    };
    let req = |k: String| {
        store
            .meta(&k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))
    };
    let w1m = req(format!("{ep0}.w1.{code_suf}"))?;
    let s1m = req(format!("{ep0}.w1.{scale_suf}"))?;
    let w2m = req(format!("{ep0}.w2.{code_suf}"))?;
    let s2m = req(format!("{ep0}.w2.{scale_suf}"))?;
    if [w1m, s1m, w2m, s2m]
        .iter()
        .any(|m| m.shape.len() != 2 || m.dtype.elem_bytes() != 1)
    {
        bail!("Mistral5 experts under '{moe_src}' must be 2D 1-byte packed/scale tensors");
    }
    let (inter_full, latent_half, latent_groups) = (w1m.shape[0], w1m.shape[1], s1m.shape[1]);
    let (latent, inter_half, inter_groups) = (w2m.shape[0], w2m.shape[1], s2m.shape[1]);
    if s1m.shape[0] != inter_full || s2m.shape[0] != latent {
        bail!("Mistral5 expert scale row count mismatch in '{moe_src}'");
    }
    if !inter_full.is_multiple_of(tp)
        || !inter_half.is_multiple_of(tp)
        || !inter_groups.is_multiple_of(tp)
    {
        bail!(
            "Mistral5 expert dims ({inter_full}, {inter_half}, {inter_groups}) \
             not divisible by tp={tp}"
        );
    }
    let (inter_local, group_size) = (inter_full / tp, if is_nvfp4 { 16 } else { 32 });
    if !inter_local.is_multiple_of(group_size) {
        bail!("Mistral5 inter_local={inter_local} must be divisible by {group_size}");
    }
    let lay = ExpertLayout {
        moe_src,
        dst_lp,
        code_suf,
        scale_suf,
        num_experts,
        is_nvfp4,
        checksum,
    };
    let d1 = (inter_local, latent_half, latent_groups);
    let d2 = (latent, inter_half / tp, inter_groups / tp);
    lay.stream_matrix(writers, store, "w1", false, d1)?;
    lay.stream_matrix(writers, store, "w2", true, d2)
}

struct ExpertBatch {
    w_ranks: Vec<Vec<u8>>,
    s_ranks: Vec<Vec<u8>>,
    gscales: Vec<f32>,
}

struct ExpertLayout<'a> {
    moe_src: &'a str,
    dst_lp: &'a str,
    code_suf: &'static str,
    scale_suf: &'static str,
    num_experts: usize,
    is_nvfp4: bool,
    checksum: bool,
}

fn read_first_f32(store: &RawSafetensorsStore, key: &str) -> Result<f32> {
    let m = store
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    let b = bytes_to_f32_raw(m.dtype, &store.read_tensor(key)?)?;
    let arr: [u8; 4] = b
        .get(..4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| anyhow::anyhow!("scale '{key}' shorter than 4 bytes"))?;
    Ok(f32::from_le_bytes(arr))
}

fn read_expert_gscale_f32(store: &RawSafetensorsStore, prefix: &str) -> Result<f32> {
    let (s2k, gsk) = (
        format!("{prefix}.weight_scale_2"),
        format!("{prefix}.weight_global_scale"),
    );
    if store.has(&s2k) {
        return read_first_f32(store, &s2k);
    }
    if store.has(&gsk) {
        let v = read_first_f32(store, &gsk)?;
        return Ok(if v != 0.0 { 1.0 / v } else { 1.0 });
    }
    Ok(1.0)
}

impl ExpertLayout<'_> {
    fn stream_matrix(
        &self,
        writers: &mut [StreamingOnecwWriter],
        store: &RawSafetensorsStore,
        mat: &'static str,
        col_split: bool,
        dims: (usize, usize, usize),
    ) -> Result<()> {
        let (lr, lc, ls) = dims;
        let (tp, e_cnt) = (writers.len(), self.num_experts);
        let (c_dt, c_lay, s_dt, s_lay) = if self.is_nvfp4 {
            ("nvfp4_e2m1", "nvfp4_raw", "fp8_e4m3", "nvfp4_raw")
        } else {
            ("mxfp4_e2m1", "mxfp4_v41", "uint8", "row_major")
        };
        let mut scales = alloc_ranks(tp, e_cnt * lr * ls);
        let mut gscales: Vec<f32> = Vec::with_capacity(if self.is_nvfp4 { e_cnt } else { 0 });
        let wn = format!("{}.experts.{mat}.weight", self.dst_lp);
        let wsh = vec![e_cnt as i64, lr as i64, lc as i64];
        for w in writers.iter_mut() {
            let nb = (e_cnt * lr * lc) as u64;
            w.begin_streamed_tensor(&wn, c_dt, c_lay, wsh.clone(), nb, false, 1.0)?;
        }
        run_ordered_pipeline(
            e_cnt.div_ceil(EXPERT_BATCH),
            3,
            packer_threads().min(4),
            |b_idx| -> Result<ExpertBatch> {
                let (e0, e1) = (
                    b_idx * EXPERT_BATCH,
                    ((b_idx + 1) * EXPERT_BATCH).min(e_cnt),
                );
                let cnt = e1 - e0;
                let mut w_ranks = alloc_ranks(tp, cnt * lr * lc);
                let mut s_ranks = alloc_ranks(tp, cnt * lr * ls);
                let mut gs = Vec::with_capacity(if self.is_nvfp4 { cnt } else { 0 });
                for e in e0..e1 {
                    let p = format!("{}.experts.{e}.{mat}", self.moe_src);
                    let wk = format!("{p}.{}", self.code_suf);
                    let sk = format!("{p}.{}", self.scale_suf);
                    let mw = store
                        .meta(&wk)
                        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
                    let ms = store
                        .meta(&sk)
                        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
                    let (wr, sr) = (store.read_tensor(&wk)?, store.read_tensor(&sk)?);
                    if col_split {
                        append_col_split_tp(&wr, lr, lc * tp, mw.dtype.elem_bytes(), &mut w_ranks)?;
                        append_col_split_tp(&sr, lr, ls * tp, ms.dtype.elem_bytes(), &mut s_ranks)?;
                    } else {
                        let (web, seb) = (mw.dtype.elem_bytes(), ms.dtype.elem_bytes());
                        for r in 0..tp {
                            let w_sl = row_slice_bytes(&wr, &mw.shape, web, r * lr, lr)?;
                            let s_sl = row_slice_bytes(&sr, &ms.shape, seb, r * lr, lr)?;
                            w_ranks[r].extend_from_slice(w_sl);
                            s_ranks[r].extend_from_slice(s_sl);
                        }
                    }
                    if self.is_nvfp4 {
                        gs.push(read_expert_gscale_f32(store, &p)?);
                    }
                }
                Ok(ExpertBatch {
                    w_ranks,
                    s_ranks,
                    gscales: gs,
                })
            },
            |_b_idx, batch| {
                write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&batch.w_ranks[r]))?;
                for (dst, src) in scales.iter_mut().zip(&batch.s_ranks) {
                    dst.extend_from_slice(src);
                }
                if self.is_nvfp4 {
                    gscales.extend_from_slice(&batch.gscales);
                }
                Ok(())
            },
        )?;
        let gs_bytes: Vec<u8> = gscales.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sn = format!("{}.experts.{mat}.weight_scale", self.dst_lp);
        let gn = format!("{}.experts.{mat}.weight_scale_2", self.dst_lp);
        let ssh = vec![e_cnt as i64, lr as i64, ls as i64];
        write_ranks_parallel(writers, |r, w| {
            w.end_streamed_tensor(0)?;
            let nb = scales[r].len() as u64;
            w.add_tensor(
                &sn,
                Some(&scales[r]),
                s_dt,
                s_lay,
                ssh.clone(),
                nb,
                false,
                1.0,
                self.checksum,
            )?;
            if self.is_nvfp4 {
                let gnb = gs_bytes.len() as u64;
                w.add_tensor(
                    &gn,
                    Some(&gs_bytes),
                    "fp32",
                    "row_major",
                    vec![e_cnt as i64],
                    gnb,
                    false,
                    1.0,
                    self.checksum,
                )?;
            }
            Ok(())
        })
    }
}
