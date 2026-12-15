// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4 / Qwen3.8-Flash-Next / Qwen3.5-3.6-MoE parallel TP-sharded layer
// emission helpers (FP16 / BF16 / FP8 / NVFP4 linear + polymorphic MoE + DFlash2 + MTP).

use anyhow::{Result, bail};
use serde_json::Value;

use crate::pack_ops::{concat_rows, deinterleave_q_and_gate};
use crate::pack_qwen4::pack_qwen4_linear::{
    ShardedTensor, nvfp4_linear_info, prepare_fused_gate_up_linear, prepare_kv_sharded_linear,
    prepare_prefused_gate_up_linear, prepare_sharded_fp16, prepare_sharded_linear,
    read_tensor_fp16_if_fp8, write_rank_tensor,
};
use crate::pack_qwen4::pack_qwen4_moe::{
    PreparedMoePayload, prepare_moe_or_dense_mlp, write_moe_payload_for_rank,
};
use crate::pack_qwen4::pack_qwen4_mtp::{MtpPackSource, emit_mtp_sharded};
use crate::pack_qwen4::{Qwen4Spec, emit_sharded_fp16};
use crate::pack_qwen4_aux::{
    emit_dflash2_sharded, packer_threads, row_slice_bytes, run_ordered_pipeline,
    write_ranks_parallel,
};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw};

struct PreparedQwen4Layer {
    attn_tensors: Vec<ShardedTensor>,
    moe: PreparedMoePayload,
    post_moe_tensors: Vec<ShardedTensor>,
}

fn prepare_qwen4_layer(
    store: &RawSafetensorsStore,
    spec: &Qwen4Spec,
    tp: usize,
    i: usize,
    expert_threads: usize,
) -> Result<PreparedQwen4Layer> {
    let lp = format!("{}.layers.{i}", spec.prefix);
    let q_total = spec.lin_k_heads * spec.lin_k_dim;
    let v_total = spec.lin_v_heads * spec.lin_v_dim;
    let (k_local, v_local) = (q_total / tp, v_total / tp);

    let mut attn_tensors = Vec::with_capacity(12);
    if matches!(spec.layer_types[i].as_str(), "linear_attention" | "gdn") {
        let qkv_pref = format!("{lp}.linear_attn.in_proj_qkv");
        if let Some((ck, sk, eff)) = nvfp4_linear_info(store, &qkv_pref)? {
            let cm = store
                .meta(&ck)
                .ok_or_else(|| anyhow::anyhow!("missing '{ck}'"))?;
            let sm = store
                .meta(&sk)
                .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
            let (c_raw, s_raw) = (store.read_tensor(&ck)?, store.read_tensor(&sk)?);
            let (mut c_ranks, mut s_ranks) = (Vec::with_capacity(tp), Vec::with_capacity(tp));
            for r in 0..tp {
                let qc = row_slice_bytes(&c_raw, &cm.shape, 1, r * k_local, k_local)?;
                let kc = row_slice_bytes(&c_raw, &cm.shape, 1, q_total + r * k_local, k_local)?;
                let vc = row_slice_bytes(&c_raw, &cm.shape, 1, 2 * q_total + r * v_local, v_local)?;
                c_ranks.push(concat_rows(&[qc, kc, vc]));
                let qs = row_slice_bytes(&s_raw, &sm.shape, 1, r * k_local, k_local)?;
                let ks = row_slice_bytes(&s_raw, &sm.shape, 1, q_total + r * k_local, k_local)?;
                let vs = row_slice_bytes(&s_raw, &sm.shape, 1, 2 * q_total + r * v_local, v_local)?;
                s_ranks.push(concat_rows(&[qs, ks, vs]));
            }
            attn_tensors.push(ShardedTensor {
                canon: format!("layers.{i}.linear_attn.in_proj_qkv.weight_packed"),
                dtype: "nvfp4_e2m1",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![(2 * k_local + v_local) as i64, cm.shape[1] as i64],
                per_rank: c_ranks,
            });
            attn_tensors.push(ShardedTensor {
                canon: format!("layers.{i}.linear_attn.in_proj_qkv.weight_scale"),
                dtype: "fp8_e4m3",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![(2 * k_local + v_local) as i64, sm.shape[1] as i64],
                per_rank: s_ranks,
            });
        } else {
            let key = format!("{qkv_pref}.weight");
            let m = store
                .meta(&key)
                .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
            let (dtype, raw) = read_tensor_fp16_if_fp8(store, &key)?;
            let eb = dtype.elem_bytes();
            let mut per_rank = Vec::with_capacity(tp);
            for r in 0..tp {
                let q = bytes_to_fp16_raw(
                    dtype,
                    row_slice_bytes(&raw, &m.shape, eb, r * k_local, k_local)?,
                )?;
                let k = bytes_to_fp16_raw(
                    dtype,
                    row_slice_bytes(&raw, &m.shape, eb, q_total + r * k_local, k_local)?,
                )?;
                let v = bytes_to_fp16_raw(
                    dtype,
                    row_slice_bytes(&raw, &m.shape, eb, 2 * q_total + r * v_local, v_local)?,
                )?;
                per_rank.push(concat_rows(&[&q, &k, &v]));
            }
            attn_tensors.push(ShardedTensor {
                canon: format!("layers.{i}.linear_attn.in_proj_qkv.weight"),
                dtype: "fp16",
                layout: "row_major",
                global_scale: 1.0,
                shape: vec![(2 * k_local + v_local) as i64, m.shape[1] as i64],
                per_rank,
            });
        }

        let ckey = format!("{lp}.linear_attn.conv1d.weight");
        let cm = store
            .meta(&ckey)
            .ok_or_else(|| anyhow::anyhow!("missing '{ckey}'"))?;
        let ccols = if cm.shape.len() == 3 {
            cm.shape[2]
        } else {
            cm.shape[1]
        };
        let craw = store.read_tensor(&ckey)?;
        let ceb = cm.dtype.elem_bytes();
        let mut c_per_rank = Vec::with_capacity(tp);
        for r in 0..tp {
            let q = bytes_to_fp16_raw(
                cm.dtype,
                row_slice_bytes(&craw, &cm.shape, ceb, r * k_local, k_local)?,
            )?;
            let k = bytes_to_fp16_raw(
                cm.dtype,
                row_slice_bytes(&craw, &cm.shape, ceb, q_total + r * k_local, k_local)?,
            )?;
            let v = bytes_to_fp16_raw(
                cm.dtype,
                row_slice_bytes(&craw, &cm.shape, ceb, 2 * q_total + r * v_local, v_local)?,
            )?;
            c_per_rank.push(concat_rows(&[&q, &k, &v]));
        }
        attn_tensors.push(ShardedTensor {
            canon: format!("layers.{i}.linear_attn.conv1d.weight"),
            dtype: "fp16",
            layout: "row_major",
            global_scale: 1.0,
            shape: vec![(2 * k_local + v_local) as i64, ccols as i64],
            per_rank: c_per_rank,
        });

        for sub in ["in_proj_z", "in_proj_a", "in_proj_b"] {
            attn_tensors.extend(prepare_sharded_linear(
                store,
                &format!("{lp}.linear_attn.{sub}"),
                &format!("layers.{i}.linear_attn.{sub}"),
                0,
                tp,
                expert_threads,
            )?);
        }
        let nv_local = spec.lin_v_heads / tp;
        for sub in ["A_log", "dt_bias"] {
            let key = format!("{lp}.linear_attn.{sub}");
            let m = store
                .meta(&key)
                .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
            let raw = store.read_tensor(&key)?;
            let eb = m.dtype.elem_bytes();
            let mut per_rank = Vec::with_capacity(tp);
            for r in 0..tp {
                let sl = row_slice_bytes(&raw, &m.shape, eb, r * nv_local, nv_local)?;
                per_rank.push(bytes_to_f32_raw(m.dtype, sl)?);
            }
            attn_tensors.push(ShardedTensor {
                canon: format!("layers.{i}.linear_attn.{sub}"),
                dtype: "fp32",
                layout: "row_major",
                global_scale: 1.0,
                shape: vec![nv_local as i64],
                per_rank,
            });
        }
        attn_tensors.extend(prepare_sharded_linear(
            store,
            &format!("{lp}.linear_attn.out_proj"),
            &format!("layers.{i}.linear_attn.out_proj"),
            1,
            tp,
            expert_threads,
        )?);
    } else {
        let q_pref = format!("{lp}.self_attn.q_proj");
        let local_qh = spec.num_q_heads / tp;
        if let Some((ck, sk, eff)) = nvfp4_linear_info(store, &q_pref)? {
            let cm = store
                .meta(&ck)
                .ok_or_else(|| anyhow::anyhow!("missing '{ck}'"))?;
            let sm = store
                .meta(&sk)
                .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
            if cm.shape[0] == 2 * spec.num_q_heads * spec.head_dim {
                let chunk_rows = local_qh * 2 * spec.head_dim;
                let (c_raw, s_raw) = (store.read_tensor(&ck)?, store.read_tensor(&sk)?);
                let (mut qc_r, mut gc_r, mut qs_r, mut gs_r) = (
                    Vec::with_capacity(tp),
                    Vec::with_capacity(tp),
                    Vec::with_capacity(tp),
                    Vec::with_capacity(tp),
                );
                for r in 0..tp {
                    let c_sl = row_slice_bytes(&c_raw, &cm.shape, 1, r * chunk_rows, chunk_rows)?;
                    let s_sl = row_slice_bytes(&s_raw, &sm.shape, 1, r * chunk_rows, chunk_rows)?;
                    let (q_c, g_c) =
                        deinterleave_q_and_gate(c_sl, local_qh, spec.head_dim, cm.shape[1])?;
                    let (q_s, g_s) =
                        deinterleave_q_and_gate(s_sl, local_qh, spec.head_dim, sm.shape[1])?;
                    qc_r.push(q_c);
                    gc_r.push(g_c);
                    qs_r.push(q_s);
                    gs_r.push(g_s);
                }
                let q_rows = (local_qh * spec.head_dim) as i64;
                attn_tensors.push(ShardedTensor {
                    canon: format!("layers.{i}.self_attn.q_proj.weight_packed"),
                    dtype: "nvfp4_e2m1",
                    layout: "nvfp4_raw",
                    global_scale: eff,
                    shape: vec![q_rows, cm.shape[1] as i64],
                    per_rank: qc_r,
                });
                attn_tensors.push(ShardedTensor {
                    canon: format!("layers.{i}.self_attn.q_proj.weight_scale"),
                    dtype: "fp8_e4m3",
                    layout: "nvfp4_raw",
                    global_scale: eff,
                    shape: vec![q_rows, sm.shape[1] as i64],
                    per_rank: qs_r,
                });
                attn_tensors.push(ShardedTensor {
                    canon: format!("layers.{i}.self_attn.q_gate_proj.weight_packed"),
                    dtype: "nvfp4_e2m1",
                    layout: "nvfp4_raw",
                    global_scale: eff,
                    shape: vec![q_rows, cm.shape[1] as i64],
                    per_rank: gc_r,
                });
                attn_tensors.push(ShardedTensor {
                    canon: format!("layers.{i}.self_attn.q_gate_proj.weight_scale"),
                    dtype: "fp8_e4m3",
                    layout: "nvfp4_raw",
                    global_scale: eff,
                    shape: vec![q_rows, sm.shape[1] as i64],
                    per_rank: gs_r,
                });
            } else {
                attn_tensors.extend(prepare_sharded_linear(
                    store,
                    &q_pref,
                    &format!("layers.{i}.self_attn.q_proj"),
                    0,
                    tp,
                    expert_threads,
                )?);
            }
        } else {
            let qk = format!("{q_pref}.weight");
            let qm = store
                .meta(&qk)
                .ok_or_else(|| anyhow::anyhow!("missing '{qk}'"))?;
            if qm.shape[0] == 2 * spec.num_q_heads * spec.head_dim {
                let chunk_rows = local_qh * 2 * spec.head_dim;
                let (q_dtype, raw) = read_tensor_fp16_if_fp8(store, &qk)?;
                let eb = q_dtype.elem_bytes();
                let (mut q_per_rank, mut g_per_rank) =
                    (Vec::with_capacity(tp), Vec::with_capacity(tp));
                for r in 0..tp {
                    let sl = row_slice_bytes(&raw, &qm.shape, eb, r * chunk_rows, chunk_rows)?;
                    let fp16 = bytes_to_fp16_raw(q_dtype, sl)?;
                    let (q_only, q_gate) = deinterleave_q_and_gate(
                        &fp16,
                        local_qh,
                        spec.head_dim,
                        spec.hidden_size * 2,
                    )?;
                    q_per_rank.push(q_only);
                    g_per_rank.push(q_gate);
                }
                let sh = vec![(local_qh * spec.head_dim) as i64, spec.hidden_size as i64];
                attn_tensors.push(ShardedTensor {
                    canon: format!("layers.{i}.self_attn.q_proj.weight"),
                    dtype: "fp16",
                    layout: "row_major",
                    global_scale: 1.0,
                    shape: sh.clone(),
                    per_rank: q_per_rank,
                });
                attn_tensors.push(ShardedTensor {
                    canon: format!("layers.{i}.self_attn.q_gate_proj.weight"),
                    dtype: "fp16",
                    layout: "row_major",
                    global_scale: 1.0,
                    shape: sh,
                    per_rank: g_per_rank,
                });
            } else {
                attn_tensors.push(prepare_sharded_fp16(
                    store,
                    &qk,
                    format!("layers.{i}.self_attn.q_proj.weight"),
                    0,
                    tp,
                    expert_threads,
                )?);
            }
        }
        attn_tensors.extend(prepare_kv_sharded_linear(
            store,
            &format!("{lp}.self_attn.k_proj"),
            &format!("layers.{i}.self_attn.k_proj"),
            spec.num_kv_heads,
            spec.head_dim,
            tp,
            expert_threads,
        )?);
        attn_tensors.extend(prepare_kv_sharded_linear(
            store,
            &format!("{lp}.self_attn.v_proj"),
            &format!("layers.{i}.self_attn.v_proj"),
            spec.num_kv_heads,
            spec.head_dim,
            tp,
            expert_threads,
        )?);
        attn_tensors.extend(prepare_sharded_linear(
            store,
            &format!("{lp}.self_attn.o_proj"),
            &format!("layers.{i}.self_attn.o_proj"),
            1,
            tp,
            expert_threads,
        )?);
    }

    let moe = prepare_moe_or_dense_mlp(
        store,
        &format!("{lp}.mlp"),
        &format!("layers.{i}.mlp"),
        spec.num_experts,
        spec.hidden_size,
        spec.moe_inter,
        tp,
        expert_threads,
    )?;

    let mut post_moe_tensors = Vec::new();
    let sh_g = format!("{lp}.mlp.shared_expert.gate_proj");
    let sh_u = format!("{lp}.mlp.shared_expert.up_proj");
    let sh_gu = format!("{lp}.mlp.shared_expert.gate_up_proj");
    let sh_d = format!("{lp}.mlp.shared_expert.down_proj");
    if store.has(&format!("{sh_g}.weight")) || store.has(&format!("{sh_g}.weight_packed")) {
        post_moe_tensors.extend(prepare_fused_gate_up_linear(
            store,
            &sh_g,
            &sh_u,
            &format!("layers.{i}.mlp.shared_expert.gate_up_proj"),
            tp,
        )?);
        post_moe_tensors.extend(prepare_sharded_linear(
            store,
            &sh_d,
            &format!("layers.{i}.mlp.shared_expert.down_proj"),
            1,
            tp,
            expert_threads,
        )?);
    } else if store.has(&format!("{sh_gu}.weight")) || store.has(&format!("{sh_gu}.weight_packed"))
    {
        post_moe_tensors.extend(prepare_prefused_gate_up_linear(
            store,
            &sh_gu,
            &format!("layers.{i}.mlp.shared_expert.gate_up_proj"),
            tp,
        )?);
        post_moe_tensors.extend(prepare_sharded_linear(
            store,
            &sh_d,
            &format!("layers.{i}.mlp.shared_expert.down_proj"),
            1,
            tp,
            expert_threads,
        )?);
    }

    Ok(PreparedQwen4Layer {
        attn_tensors,
        moe,
        post_moe_tensors,
    })
}

fn write_qwen4_layer(
    writers: &mut [StreamingOnecwWriter],
    layer: &PreparedQwen4Layer,
) -> Result<()> {
    write_ranks_parallel(writers, |r, w| {
        for t in &layer.attn_tensors {
            write_rank_tensor(w, t, r)?;
        }
        write_moe_payload_for_rank(w, &layer.moe, r)?;
        for t in &layer.post_moe_tensors {
            write_rank_tensor(w, t, r)?;
        }
        Ok(())
    })
}

pub(crate) fn emit_sharded_phase(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    spec: &Qwen4Spec,
    dflash: Option<&(RawSafetensorsStore, Value)>,
    mtp_src: Option<&MtpPackSource>,
    tp: usize,
) -> Result<()> {
    let lm_pref = format!("{}.lm_head.weight", spec.prefix);
    if let Some(lm_key) = store.resolve_key(&["lm_head.weight", &lm_pref]) {
        emit_sharded_fp16(writers, store, &lm_key, "lm_head.weight", 0)?;
    } else if !spec.tie_word_embeddings {
        bail!("lm_head.weight missing in Qwen4 checkpoint (and tie_word_embeddings=false)");
    }

    let total_threads = packer_threads();
    let est_layer_bytes = spec
        .num_experts
        .saturating_mul(3)
        .saturating_mul(spec.hidden_size)
        .saturating_mul(spec.moe_inter);
    let max_in_flight = (3usize * 1024 * 1024 * 1024)
        .checked_div(est_layer_bytes)
        .map_or(4, |n| n.clamp(2, 4));
    let layer_workers = total_threads.min(max_in_flight).clamp(1, 2);
    let expert_threads = (total_threads / layer_workers).max(1);

    run_ordered_pipeline(
        spec.num_layers,
        max_in_flight,
        layer_workers,
        |i| prepare_qwen4_layer(store, spec, tp, i, expert_threads),
        |_i, layer| write_qwen4_layer(writers, &layer),
    )?;

    if let Some((df_store, df_cfg)) = dflash {
        emit_dflash2_sharded(writers, df_store, df_cfg)?;
    }
    if let Some(mtp) = mtp_src {
        emit_mtp_sharded(writers, mtp, tp)?;
    }
    Ok(())
}
