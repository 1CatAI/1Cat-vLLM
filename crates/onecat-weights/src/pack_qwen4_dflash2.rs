// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4 inline DFlash2 replicated & TP-sharded packing helpers.

use anyhow::Result;
use serde_json::Value;

use crate::pack_qwen4::{
    emit_fused_gate_up_fp16, emit_kv_sharded_fp16, emit_rep_fp16, emit_rep_raw, emit_sharded_fp16,
    opt_u, req_u,
};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::StreamingOnecwWriter;

pub(crate) fn emit_dflash2_replicated(
    writers: &mut [StreamingOnecwWriter],
    df_store: &RawSafetensorsStore,
    df_cfg: &Value,
) -> Result<()> {
    let df_layers = req_u(df_cfg, "num_hidden_layers")?;
    let dcfg = df_cfg.get("dflash_config").unwrap_or(df_cfg);
    let cfg_u = |k: &str| opt_u(dcfg, k).or_else(|| opt_u(df_cfg, k));
    let target_ids: Vec<i32> = dcfg
        .get("target_layer_ids")
        .or_else(|| df_cfg.get("target_layer_ids"))
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_i64().map(|x| x as i32))
                .collect()
        })
        .unwrap_or_else(|| vec![19, 23, 27, 31, 35]);
    let mut meta = vec![
        df_layers as i32,
        req_u(df_cfg, "hidden_size")? as i32,
        req_u(df_cfg, "intermediate_size")? as i32,
        req_u(df_cfg, "num_attention_heads")? as i32,
        req_u(df_cfg, "num_key_value_heads")? as i32,
        req_u(df_cfg, "head_dim")? as i32,
        cfg_u("block_size").unwrap_or(8) as i32,
        cfg_u("mask_token_id").unwrap_or(248077) as i32,
        cfg_u("conv_kernel_size").unwrap_or(2) as i32,
        cfg_u("conv_group_size").unwrap_or(16) as i32,
        cfg_u("sliding_window").unwrap_or(2048) as i32,
        target_ids.len().min(8) as i32,
    ];
    for i in 0..8 {
        meta.push(*target_ids.get(i).unwrap_or(&0));
    }
    let dc = dcfg
        .get("causal")
        .or_else(|| dcfg.get("is_causal"))
        .and_then(Value::as_bool);
    let is_causal = df_cfg
        .get("is_causal")
        .and_then(Value::as_bool)
        .or(dc)
        .unwrap_or_else(|| {
            df_cfg
                .get("layer_types")
                .and_then(Value::as_array)
                .is_none_or(|lt| {
                    !lt.is_empty() && lt.iter().all(|v| v.as_str() == Some("sliding_attention"))
                })
        });
    let rope_theta = df_cfg
        .get("rope_theta")
        .and_then(Value::as_f64)
        .or_else(|| {
            df_cfg
                .get("rope_parameters")
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(Value::as_f64)
        })
        .filter(|t| t.is_finite() && *t > 0.0);
    meta.push(i32::from(is_causal));
    meta.push(rope_theta.map_or(0i32, |t| (t as f32).to_bits() as i32));
    let meta_bytes: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
    emit_rep_raw(
        writers,
        "dflash2.config_meta",
        &meta_bytes,
        "int32",
        vec![meta.len() as i64],
    )?;
    for k in ["fc.weight", "hidden_norm.weight", "norm.weight"] {
        emit_rep_fp16(writers, df_store, k, &format!("dflash2.{k}"))?;
    }
    for d in 0..df_layers {
        let dp = format!("layers.{d}");
        for sub in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "attention_conv.base_kernel",
            "attention_conv.kernel_projection.weight",
            "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight",
        ] {
            emit_rep_fp16(
                writers,
                df_store,
                &format!("{dp}.{sub}"),
                &format!("dflash2.{dp}.{sub}"),
            )?;
        }
    }
    let cs = "candidate_selector.hidden_projection.weight";
    if df_store.has(cs) {
        emit_rep_fp16(writers, df_store, cs, &format!("dflash2.{cs}"))?;
    }
    Ok(())
}

pub(crate) fn emit_dflash2_sharded(
    writers: &mut [StreamingOnecwWriter],
    df_store: &RawSafetensorsStore,
    df_cfg: &Value,
) -> Result<()> {
    let df_layers = req_u(df_cfg, "num_hidden_layers")?;
    let df_kvh = req_u(df_cfg, "num_key_value_heads")?;
    let df_hd = req_u(df_cfg, "head_dim")?;
    for d in 0..df_layers {
        let dp = format!("layers.{d}");
        emit_sharded_fp16(
            writers,
            df_store,
            &format!("{dp}.self_attn.q_proj.weight"),
            &format!("dflash2.{dp}.self_attn.q_proj.weight"),
            0,
        )?;
        emit_kv_sharded_fp16(
            writers,
            df_store,
            &format!("{dp}.self_attn.k_proj.weight"),
            &format!("dflash2.{dp}.self_attn.k_proj.weight"),
            df_kvh,
            df_hd,
        )?;
        emit_kv_sharded_fp16(
            writers,
            df_store,
            &format!("{dp}.self_attn.v_proj.weight"),
            &format!("dflash2.{dp}.self_attn.v_proj.weight"),
            df_kvh,
            df_hd,
        )?;
        emit_sharded_fp16(
            writers,
            df_store,
            &format!("{dp}.self_attn.o_proj.weight"),
            &format!("dflash2.{dp}.self_attn.o_proj.weight"),
            1,
        )?;
        emit_fused_gate_up_fp16(
            writers,
            df_store,
            &format!("{dp}.mlp.gate_proj.weight"),
            &format!("{dp}.mlp.up_proj.weight"),
            &format!("dflash2.{dp}.mlp.gate_up_proj.weight"),
        )?;
        emit_sharded_fp16(
            writers,
            df_store,
            &format!("{dp}.mlp.down_proj.weight"),
            &format!("dflash2.{dp}.mlp.down_proj.weight"),
            1,
        )?;
    }
    for cb in [
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ] {
        if df_store.has(cb) {
            emit_sharded_fp16(writers, df_store, cb, &format!("dflash2.{cb}"), 0)?;
        }
    }
    Ok(())
}
