// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — WNA16 per-rank sharded LM head, fused QKV, and fused Gate/Up helpers.

use anyhow::{Result, bail};

use super::{add_fp16_sharded, for_each_rank_parallel, read_fp16_row_slice};
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{bytes_to_fp16, concat_rows, deinterleave_q_and_gate};
use crate::pack_wna16::{Wna16Config, concat_wna16, emit_wna16, extract_wna16_linear};
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

pub(super) fn pack_wna16_sharded_lm_head(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    wna16_cfg: &Wna16Config,
    lp: &str,
    vocab_size: usize,
    hidden_size: usize,
    prepack_qpn: bool,
) -> Result<()> {
    let tp_size = writers.len();
    if let Some(w) = extract_wna16_linear(src, lp, wna16_cfg)? {
        if !w.n.is_multiple_of(tp_size) {
            bail!("WNA16 '{lp}' N={} not divisible by tp={tp_size}", w.n);
        }
        let v_loc = w.n / tp_size;
        return for_each_rank_parallel(writers, |rank, writer| {
            emit_wna16(
                writer,
                "lm_head",
                &w.slice_rows(rank * v_loc, v_loc)?,
                prepack_qpn,
            )
        });
    }
    let k = format!("{lp}.weight");
    let km = src
        .meta(&k)
        .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?;
    if !km.shape[0].is_multiple_of(tp_size) || !vocab_size.is_multiple_of(tp_size) {
        bail!(
            "WNA16 dense '{k}' rows={} (vocab={vocab_size}) not divisible by tp={tp_size}",
            km.shape[0]
        );
    }
    let (v_loc, dtype) = (km.shape[0] / tp_size, km.dtype);
    for_each_rank_parallel(writers, |rank, writer| {
        let fp16 = bytes_to_fp16(dtype, &src.read_row_slice(&k, rank * v_loc, v_loc)?)?;
        add_fp16_sharded(
            writer,
            "lm_head.weight",
            &fp16,
            vec![v_loc as i64, hidden_size as i64],
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_wna16_qkv_bias(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    qp: &str,
    kp: &str,
    vp: &str,
    canon_attn_prefix: &str,
    q_out_rows: usize,
    kv_start: usize,
    kv_loc: usize,
    num_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    rank: usize,
    tp_size: usize,
) -> Result<()> {
    let (qbk, kbk, vbk) = (
        format!("{qp}.bias"),
        format!("{kp}.bias"),
        format!("{vp}.bias"),
    );
    let (has_qb, has_kb, has_vb) = (
        src.meta(&qbk).is_some(),
        src.meta(&kbk).is_some(),
        src.meta(&vbk).is_some(),
    );
    if !has_qb && !has_kb && !has_vb {
        return Ok(());
    }
    let kb = if has_kb {
        read_fp16_row_slice(src, &kbk, kv_start, kv_loc)?
    } else {
        vec![0u8; kv_loc * 2]
    };
    let vb = if has_vb {
        read_fp16_row_slice(src, &vbk, kv_start, kv_loc)?
    } else {
        vec![0u8; kv_loc * 2]
    };
    let (fused, total_rows) = if attn_output_gate {
        let local_heads = num_heads / tp_size;
        let (qb, gb) = if let Some(qm) = src.meta(&qbk) {
            if qm.shape.first().copied() == Some(num_heads * 2 * head_dim) {
                let chunk = local_heads * 2 * head_dim;
                let raw = read_fp16_row_slice(src, &qbk, rank * chunk, chunk)?;
                deinterleave_q_and_gate(&raw, local_heads, head_dim, 2)?
            } else {
                (
                    read_fp16_row_slice(src, &qbk, rank * q_out_rows, q_out_rows)?,
                    vec![0u8; q_out_rows * 2],
                )
            }
        } else {
            (vec![0u8; q_out_rows * 2], vec![0u8; q_out_rows * 2])
        };
        (
            concat_rows(&[&qb, &gb, &kb, &vb]),
            2 * q_out_rows + 2 * kv_loc,
        )
    } else {
        let qb = if has_qb {
            read_fp16_row_slice(src, &qbk, rank * q_out_rows, q_out_rows)?
        } else {
            vec![0u8; q_out_rows * 2]
        };
        (concat_rows(&[&qb, &kb, &vb]), q_out_rows + 2 * kv_loc)
    };
    add_fp16_sharded(
        writer,
        format!("{canon_attn_prefix}.qkv_gate_proj.bias"),
        &fused,
        vec![total_rows as i64],
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_wna16_qkv(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    lp: &str,
    canon_attn_prefix: &str,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    prepack_qpn: bool,
) -> Result<()> {
    let tp_size = writers.len();
    let qp = format!("{lp}.self_attn.q_proj");
    let kp = format!("{lp}.self_attn.k_proj");
    let vp = format!("{lp}.self_attn.v_proj");
    if let (Some(qw), Some(kw), Some(vw)) = (
        extract_wna16_linear(src, &qp, cfg)?,
        extract_wna16_linear(src, &kp, cfg)?,
        extract_wna16_linear(src, &vp, cfg)?,
    ) {
        if !qw.n.is_multiple_of(tp_size) {
            bail!("WNA16 '{qp}' N={} not divisible by tp={tp_size}", qw.n);
        }
        if vw.n != kw.n {
            bail!(
                "WNA16 K/V N mismatch in '{canon_attn_prefix}': {} vs {}",
                kw.n,
                vw.n
            );
        }
        if attn_output_gate
            && (!num_heads.is_multiple_of(tp_size) || qw.n != num_heads * 2 * head_dim)
        {
            bail!(
                "WNA16 gated '{qp}' N={} incompatible with heads={num_heads}, head_dim={head_dim}, tp={tp_size}",
                qw.n
            );
        }
        let q_loc = qw.n / tp_size;
        let q_out_rows = if attn_output_gate {
            (num_heads / tp_size) * head_dim
        } else {
            q_loc
        };
        return for_each_rank_parallel(writers, |rank, writer| {
            let (kv_start, kv_loc) = kv_bounds(kw.n, num_kv_heads, rank, tp_size)?;
            let (q_part, g_part) = if attn_output_gate {
                let chunk = (num_heads / tp_size) * 2 * head_dim;
                let (q, g) = qw
                    .slice_rows(rank * chunk, chunk)?
                    .deinterleave_q_and_gate(num_heads / tp_size, head_dim)?;
                (q, Some(g))
            } else {
                (qw.slice_rows(rank * q_loc, q_loc)?, None)
            };
            let k_part = kw.slice_rows(kv_start, kv_loc)?;
            let v_part = vw.slice_rows(kv_start, kv_loc)?;
            let fused = match g_part.as_ref() {
                Some(g) => concat_wna16(&[&q_part, g, &k_part, &v_part])?,
                None => concat_wna16(&[&q_part, &k_part, &v_part])?,
            };
            emit_wna16(
                writer,
                &format!("{canon_attn_prefix}.qkv_gate_proj"),
                &fused,
                prepack_qpn,
            )?;
            emit_wna16_qkv_bias(
                writer,
                src,
                &qp,
                &kp,
                &vp,
                canon_attn_prefix,
                q_out_rows,
                kv_start,
                kv_loc,
                num_heads,
                head_dim,
                attn_output_gate,
                rank,
                tp_size,
            )
        });
    }
    let (q_key, k_key, v_key) = (
        format!("{qp}.weight"),
        format!("{kp}.weight"),
        format!("{vp}.weight"),
    );
    let qm = src
        .meta(&q_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{qp}'"))?;
    let km = src
        .meta(&k_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{kp}'"))?;
    let vm = src
        .meta(&v_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{vp}'"))?;
    if !qm.shape[0].is_multiple_of(tp_size) {
        bail!(
            "WNA16 dense '{q_key}' rows={} not divisible by tp={tp_size}",
            qm.shape[0]
        );
    }
    if vm.shape[0] != km.shape[0] {
        bail!(
            "WNA16 dense K/V row mismatch in '{canon_attn_prefix}': {} vs {}",
            km.shape[0],
            vm.shape[0]
        );
    }
    if attn_output_gate
        && (!num_heads.is_multiple_of(tp_size) || qm.shape[0] != num_heads * 2 * head_dim)
    {
        bail!(
            "WNA16 dense gated '{q_key}' rows={} incompatible with heads={num_heads}, head_dim={head_dim}, tp={tp_size}",
            qm.shape[0]
        );
    }
    let (q_loc, k_rows, hidden) = (qm.shape[0] / tp_size, km.shape[0], qm.shape[1]);
    let q_out_rows = if attn_output_gate {
        (num_heads / tp_size) * head_dim
    } else {
        q_loc
    };
    for_each_rank_parallel(writers, |rank, writer| {
        let (kv_start, kv_loc) = kv_bounds(k_rows, num_kv_heads, rank, tp_size)?;
        let kb = read_fp16_row_slice(src, &k_key, kv_start, kv_loc)?;
        let vb = read_fp16_row_slice(src, &v_key, kv_start, kv_loc)?;
        let (fused, total_rows) = if attn_output_gate {
            let local_heads = num_heads / tp_size;
            let chunk = local_heads * 2 * head_dim;
            let q_raw = read_fp16_row_slice(src, &q_key, rank * chunk, chunk)?;
            let (qb, gb) = deinterleave_q_and_gate(&q_raw, local_heads, head_dim, hidden * 2)?;
            (
                concat_rows(&[&qb, &gb, &kb, &vb]),
                2 * q_out_rows + 2 * kv_loc,
            )
        } else {
            let qb = read_fp16_row_slice(src, &q_key, rank * q_loc, q_loc)?;
            (concat_rows(&[&qb, &kb, &vb]), q_loc + 2 * kv_loc)
        };
        add_fp16_sharded(
            writer,
            format!("{canon_attn_prefix}.qkv_gate_proj.weight"),
            &fused,
            vec![total_rows as i64, hidden as i64],
        )?;
        emit_wna16_qkv_bias(
            writer,
            src,
            &qp,
            &kp,
            &vp,
            canon_attn_prefix,
            q_out_rows,
            kv_start,
            kv_loc,
            num_heads,
            head_dim,
            attn_output_gate,
            rank,
            tp_size,
        )
    })
}

pub(super) fn pack_wna16_gate_up(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    lp: &str,
    canon_mlp_prefix: &str,
    prepack_qpn: bool,
) -> Result<()> {
    let tp_size = writers.len();
    let (gp, up) = (format!("{lp}.mlp.gate_proj"), format!("{lp}.mlp.up_proj"));
    if let (Some(gw), Some(uw)) = (
        extract_wna16_linear(src, &gp, cfg)?,
        extract_wna16_linear(src, &up, cfg)?,
    ) {
        if !gw.n.is_multiple_of(tp_size) {
            bail!("WNA16 '{gp}' N={} not divisible by tp={tp_size}", gw.n);
        }
        if uw.n != gw.n {
            bail!(
                "WNA16 gate/up N mismatch in '{canon_mlp_prefix}': {} vs {}",
                gw.n,
                uw.n
            );
        }
        let il = gw.n / tp_size;
        return for_each_rank_parallel(writers, |rank, writer| {
            let fused = concat_wna16(&[
                &gw.slice_rows(rank * il, il)?,
                &uw.slice_rows(rank * il, il)?,
            ])?;
            emit_wna16(
                writer,
                &format!("{canon_mlp_prefix}.gate_up_proj"),
                &fused,
                prepack_qpn,
            )
        });
    }
    let (g_key, u_key) = (format!("{gp}.weight"), format!("{up}.weight"));
    let gm = src
        .meta(&g_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{gp}'"))?;
    let um = src
        .meta(&u_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{up}'"))?;
    if !gm.shape[0].is_multiple_of(tp_size) {
        bail!(
            "WNA16 dense '{g_key}' rows={} not divisible by tp={tp_size}",
            gm.shape[0]
        );
    }
    if um.shape[0] != gm.shape[0] {
        bail!(
            "WNA16 dense gate/up row mismatch in '{canon_mlp_prefix}': {} vs {}",
            gm.shape[0],
            um.shape[0]
        );
    }
    let (il, hidden) = (gm.shape[0] / tp_size, gm.shape[1]);
    for_each_rank_parallel(writers, |rank, writer| {
        let gb = read_fp16_row_slice(src, &g_key, rank * il, il)?;
        let ub = read_fp16_row_slice(src, &u_key, rank * il, il)?;
        let fused = concat_rows(&[&gb, &ub]);
        add_fp16_sharded(
            writer,
            format!("{canon_mlp_prefix}.gate_up_proj.weight"),
            &fused,
            vec![(2 * il) as i64, hidden as i64],
        )
    })
}

fn kv_bounds(kv_rows: usize, kv_heads: usize, rank: usize, tp: usize) -> Result<(usize, usize)> {
    if kv_heads > 0 && kv_heads < tp {
        if !tp.is_multiple_of(kv_heads) || !kv_rows.is_multiple_of(kv_heads) {
            bail!("WNA16 KV replication mismatch: rows={kv_rows}, kv_heads={kv_heads}, tp={tp}");
        }
        let chunk = kv_rows / kv_heads;
        return Ok(((rank / (tp / kv_heads)) * chunk, chunk));
    }
    if !kv_rows.is_multiple_of(tp) {
        bail!("WNA16 KV rows={kv_rows} not divisible by tp={tp}");
    }
    let chunk = kv_rows / tp;
    Ok((rank * chunk, chunk))
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::Path;

    use serde_json::{Value, json};

    use crate::onecw_writer::OnecwFile;
    use crate::pack_wna16::{detect_wna16_config, pack_wna16_to_onecw};
    use crate::{HfPackOptions, f16_to_f32, f32_to_f16};

    fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let (mut hdr, mut payload) = (serde_json::Map::new(), Vec::new());
        for (name, dtype, shape, bytes) in tensors {
            let s = payload.len();
            payload.extend_from_slice(bytes);
            hdr.insert(
                (*name).to_string(),
                json!({ "dtype": dtype, "shape": shape, "data_offsets": [s, payload.len()] }),
            );
        }
        let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        f.write_all(&payload).unwrap();
    }

    fn f16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect()
    }

    #[test]
    fn wna16_dense_qkv_deinterleaves_attn_output_gate_and_emits_bias() {
        let root = std::env::temp_dir().join(format!("onecat_wna16_gate_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (mdir, odir) = (root.join("m"), root.join("o"));
        fs::create_dir_all(&mdir).unwrap();
        let cfg = json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 8, "intermediate_size": 8, "vocab_size": 8,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 2, "tie_word_embeddings": true, "attn_output_gate": true,
            "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": true}
        });
        fs::write(mdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let (mut qw, mut qb) = (Vec::new(), Vec::new());
        for h in 0..4 {
            for _ in 0..2 {
                qw.extend_from_slice(&[10.0 * (h + 1) as f32; 8]);
                qb.push(10.0 * (h + 1) as f32);
            }
            for _ in 0..2 {
                qw.extend_from_slice(&[100.0 * (h + 1) as f32; 8]);
                qb.push(100.0 * (h + 1) as f32);
            }
        }
        let f16_t =
            |name: &'static str, shape: Vec<usize>, v: &[f32]| (name, "F16", shape, f16_bytes(v));
        let ones8 = [1.0f32; 8];
        let ones64 = [1.0f32; 64];
        let st = [
            f16_t("model.embed_tokens.weight", vec![8, 8], &ones64),
            f16_t("model.norm.weight", vec![8], &ones8),
            f16_t("model.layers.0.input_layernorm.weight", vec![8], &ones8),
            f16_t(
                "model.layers.0.post_attention_layernorm.weight",
                vec![8],
                &ones8,
            ),
            f16_t("model.layers.0.self_attn.q_proj.weight", vec![16, 8], &qw),
            f16_t("model.layers.0.self_attn.q_proj.bias", vec![16], &qb),
            f16_t(
                "model.layers.0.self_attn.k_proj.weight",
                vec![4, 8],
                &[2.0; 32],
            ),
            f16_t(
                "model.layers.0.self_attn.k_proj.bias",
                vec![4],
                &[2.0, 2.0, 3.0, 3.0],
            ),
            f16_t(
                "model.layers.0.self_attn.v_proj.weight",
                vec![4, 8],
                &[4.0; 32],
            ),
            f16_t(
                "model.layers.0.self_attn.v_proj.bias",
                vec![4],
                &[4.0, 4.0, 5.0, 5.0],
            ),
            f16_t(
                "model.layers.0.self_attn.o_proj.weight",
                vec![8, 8],
                &ones64,
            ),
            f16_t("model.layers.0.mlp.gate_proj.weight", vec![8, 8], &ones64),
            f16_t("model.layers.0.mlp.up_proj.weight", vec![8, 8], &ones64),
            f16_t("model.layers.0.mlp.down_proj.weight", vec![8, 8], &ones64),
        ];
        write_st(&mdir.join("model.safetensors"), &st);
        let wcfg = detect_wna16_config(&mdir).unwrap().unwrap();
        let opts = HfPackOptions {
            tp_size: 2,
            prepack_qpn2: false,
            ..HfPackOptions::default()
        };
        pack_wna16_to_onecw(&mdir, &mdir, &odir, &wcfg, &opts).unwrap();
        let f0 = OnecwFile::open(&odir.join("rank0.1cw")).unwrap();
        let w_b = f0
            .read_tensor_bytes("layers.0.self_attn.qkv_gate_proj.weight")
            .unwrap()
            .unwrap();
        let row0 = |r: usize| f16_to_f32(u16::from_le_bytes([w_b[r * 16], w_b[r * 16 + 1]]));
        assert_eq!(
            (row0(0), row0(2), row0(4), row0(6), row0(8), row0(10)),
            (10.0, 20.0, 100.0, 200.0, 2.0, 4.0)
        );
        let b_b = f0
            .read_tensor_bytes("layers.0.self_attn.qkv_gate_proj.bias")
            .unwrap()
            .unwrap();
        let b_vals: Vec<f32> = b_b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect();
        assert_eq!(
            b_vals,
            vec![
                10.0, 10.0, 20.0, 20.0, 100.0, 100.0, 200.0, 200.0, 2.0, 2.0, 4.0, 4.0
            ]
        );
        let _ = fs::remove_dir_all(&root);
    }
}
