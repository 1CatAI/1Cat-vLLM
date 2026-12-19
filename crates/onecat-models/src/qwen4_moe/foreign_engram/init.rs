// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Foreign Engram path resolution, VRAM reserve and adapter loading.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream, Session};
use onecat_weights::{SafetensorsSource, WeightArena, WeightSource};
use tracing::info;

use super::super::linear::pack_m8_concat;
use super::bridge::{
    DualTokenizerKeyBridge, FOREIGN_ENGRAM_CONCAT_DIM, MAX_FACTORIZED_RANK, QwenHist,
};
use super::state::{
    ForeignEngramLayerWeights, ForeignEngramProj, ForeignEngramScratch, ForeignEngramShared,
};
use crate::LinearWeight;
use crate::deepseek_v41::engram_io::{EngramPreadPool, EngramRowRamCache, open_engram_rows};
use crate::deepseek_v41::engram_peer::EngramRamPool;
use crate::deepseek_v41::types::{
    DSV41_ENGRAM_HEADS, DSV41_ENGRAM_PREAD_THREADS, DSV41_ENGRAM_ROW_BYTES,
};

fn upload_fp16_tensor(
    sess: &Session,
    sf: &SafetensorsSource,
    name: &str,
    expected_bytes: usize,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let raw = sf.read_tensor_vec(name).with_context(|| {
        format!("missing tensor '{name}' in foreign Engram adapter safetensors")
    })?;
    ensure!(
        raw.len() == expected_bytes,
        "foreign Engram tensor '{name}' has {} bytes, expected {expected_bytes}",
        raw.len()
    );
    let buf = sess.alloc_buffer(expected_bytes)?;
    buf.copy_from_host_slice(&raw, stream)?;
    Ok(buf)
}

static FOREIGN_ENGRAM_CLI_PATHS: OnceLock<(Option<PathBuf>, Option<PathBuf>)> = OnceLock::new();

/// Sets explicit foreign Engram paths from CLI flags (`--foreign-engram-dir`, `--foreign-engram-adapter`)
/// without requiring `unsafe` env mutation. Falls back to `ONECAT_FOREIGN_ENGRAM_{DIR,ADAPTER}` env vars.
pub fn set_foreign_engram_config(engram_dir: Option<PathBuf>, adapter_path: Option<PathBuf>) {
    let _ = FOREIGN_ENGRAM_CLI_PATHS.set((engram_dir, adapter_path));
}

pub(in crate::qwen4_moe) fn resolve_foreign_engram_paths() -> Option<(PathBuf, PathBuf)> {
    let cli = FOREIGN_ENGRAM_CLI_PATHS.get();
    let engram_dir = cli.and_then(|(d, _)| d.clone()).or_else(|| {
        std::env::var_os("ONECAT_FOREIGN_ENGRAM_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    let adapter_path = cli.and_then(|(_, a)| a.clone()).or_else(|| {
        std::env::var_os("ONECAT_FOREIGN_ENGRAM_ADAPTER")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    match (engram_dir, adapter_path) {
        (Some(d), Some(a)) => Some((d, a)),
        _ => None,
    }
}

/// Exact per-rank VRAM reserve for dual-layer DeepSeek-V4.1 foreign Engram adapter weights,
/// packed M8 projections, conv states, and main + optional Mini-PD prefill lane scratch buffers.
/// Returns `0` when foreign Engram is disabled so stock Qwen4 KV budgeting is untouched.
pub(in crate::qwen4_moe) fn foreign_engram_vram_reserve_bytes(
    max_step_tokens: usize,
    has_prefill_lane: bool,
) -> usize {
    let Some((_, adapter_path)) = resolve_foreign_engram_paths() else {
        return 0;
    };
    // Factorized v2 adapters (< 100 MiB on disk) use ~10x less weight+M8 VRAM than folded full-rank (~252 MiB).
    let file_bytes = std::fs::metadata(&adapter_path)
        .map(|m| m.len())
        .unwrap_or(u64::MAX);
    let weights_and_m8: usize = if file_bytes < 100 * 1024 * 1024 {
        96 * 1024 * 1024
    } else {
        442 * 1024 * 1024
    };
    let per_tok_scratch = (2 * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES)
        + (FOREIGN_ENGRAM_CONCAT_DIM * 2)
        + (8192 * 2)
        + (2 * MAX_FACTORIZED_RANK * 2);
    let main_scratch = max_step_tokens.saturating_mul(per_tok_scratch);
    let lane_scratch = if has_prefill_lane { main_scratch } else { 0 };
    weights_and_m8
        .saturating_add(main_scratch)
        .saturating_add(lane_scratch)
        .saturating_add(64 * 1024 * 1024)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::qwen4_moe) fn init_foreign_engram_state(
    sess: &Session,
    arena: &WeightArena,
    rank: usize,
    hidden_size: i32,
    hyper_dim: i32,
    max_step_tokens: usize,
    total_gdn_slots: usize,
    stream: OnecatStream,
) -> Result<Option<(Arc<ForeignEngramShared>, ForeignEngramScratch)>> {
    let Some((engram_dir, adapter_path)) = resolve_foreign_engram_paths() else {
        return Ok(None);
    };

    ensure!(
        hidden_size == 2048 && hyper_dim == 8192,
        "Foreign Engram adapter expects Qwen4 H=2048, HC=4 (hyper_dim=8192), got H={hidden_size}, hyper={hyper_dim}"
    );

    let qwen_tok_path = arena.pack_dir().join("tokenizer.json");
    let bridge = DualTokenizerKeyBridge::load(&qwen_tok_path, &engram_dir)?;
    let pread_pool = Arc::new(EngramPreadPool::new(DSV41_ENGRAM_PREAD_THREADS)?);
    let sf = SafetensorsSource::open(&adapter_path).with_context(|| {
        format!(
            "failed to open foreign Engram adapter {}",
            adapter_path.display()
        )
    })?;

    // Discover which target layers exist in the adapter safetensors (supports L1 only or L1 + L14)
    let mut layers = Vec::new();
    let conv_slot_bytes = (hyper_dim as usize) * 9 * 2;
    let candidates: [(usize, usize); 2] = [(0, 1), (1, 14)];

    for (channel, ds_layer) in candidates {
        let prefix = format!("layers.{ds_layer}.foreign_engram");
        let k_name = format!("{prefix}.key_proj.weight");
        let k_down_name = format!("{prefix}.key_down.weight");
        let is_factorized = sf.read_tensor_vec(&k_down_name).is_ok();
        if !is_factorized && sf.read_tensor_vec(&k_name).is_err() {
            continue;
        }
        let rows = bridge.channel_total_rows(channel)?;
        let row_path = engram_dir.join(format!("engram-{ds_layer:02}.rows"));
        let (row_file, row_bias) = open_engram_rows(&row_path, ds_layer, rows)?;
        let ram_cache = Arc::new(Mutex::new(EngramRowRamCache::new()));
        let ram_pool = Arc::new(EngramRamPool::from_env(ds_layer, &row_path, rows));

        let proj = if is_factorized {
            let raw_kd = sf.read_tensor_vec(&k_down_name)?;
            let row_bytes = FOREIGN_ENGRAM_CONCAT_DIM * 2;
            ensure!(
                raw_kd.len().is_multiple_of(row_bytes) && !raw_kd.is_empty(),
                "invalid factorized tensor '{k_down_name}' byte length {}",
                raw_kd.len()
            );
            let r = raw_kd.len() / row_bytes;
            ensure!(
                r <= MAX_FACTORIZED_RANK,
                "factorized rank {r} exceeds MAX_FACTORIZED_RANK ({MAX_FACTORIZED_RANK})"
            );
            let key_down_buf = upload_fp16_tensor(sess, &sf, &k_down_name, r * row_bytes, stream)?;
            let key_up_buf = upload_fp16_tensor(
                sess,
                &sf,
                &format!("{prefix}.key_up.weight"),
                (hyper_dim as usize) * r * 2,
                stream,
            )?;
            let val_down_buf = upload_fp16_tensor(
                sess,
                &sf,
                &format!("{prefix}.val_down.weight"),
                r * row_bytes,
                stream,
            )?;
            let val_up_buf = upload_fp16_tensor(
                sess,
                &sf,
                &format!("{prefix}.val_up.weight"),
                (hidden_size as usize) * r * 2,
                stream,
            )?;
            let kd_ptr = DevicePtr::from_buf(&key_down_buf);
            let ku_ptr = DevicePtr::from_buf(&key_up_buf);
            let vd_ptr = DevicePtr::from_buf(&val_down_buf);
            let vu_ptr = DevicePtr::from_buf(&val_up_buf);
            let r_i32 = r as i32;
            let m8_down = pack_m8_concat(
                sess,
                &[(kd_ptr, r_i32), (vd_ptr, r_i32)],
                FOREIGN_ENGRAM_CONCAT_DIM as i32,
                stream,
            )?;
            let m8_key_up = pack_m8_concat(sess, &[(ku_ptr, hyper_dim)], r_i32, stream)?;
            let m8_val_up = pack_m8_concat(sess, &[(vu_ptr, hidden_size)], r_i32, stream)?;
            ForeignEngramProj::Factorized {
                _key_down_buf: key_down_buf,
                _key_up_buf: key_up_buf,
                _val_down_buf: val_down_buf,
                _val_up_buf: val_up_buf,
                key_down: LinearWeight::Fp16 {
                    weight: kd_ptr,
                    n: r_i32,
                    k: FOREIGN_ENGRAM_CONCAT_DIM as i32,
                },
                key_up: LinearWeight::Fp16 {
                    weight: ku_ptr,
                    n: hyper_dim,
                    k: r_i32,
                },
                val_down: LinearWeight::Fp16 {
                    weight: vd_ptr,
                    n: r_i32,
                    k: FOREIGN_ENGRAM_CONCAT_DIM as i32,
                },
                val_up: LinearWeight::Fp16 {
                    weight: vu_ptr,
                    n: hidden_size,
                    k: r_i32,
                },
                m8_down,
                m8_down_ns: [r_i32, r_i32],
                m8_key_up,
                m8_key_up_ns: [hyper_dim],
                m8_val_up,
                m8_val_up_ns: [hidden_size],
            }
        } else {
            let key_proj_buf = upload_fp16_tensor(
                sess,
                &sf,
                &k_name,
                (hyper_dim as usize) * FOREIGN_ENGRAM_CONCAT_DIM * 2,
                stream,
            )?;
            let value_proj_buf = upload_fp16_tensor(
                sess,
                &sf,
                &format!("{prefix}.value_proj.weight"),
                (hidden_size as usize) * FOREIGN_ENGRAM_CONCAT_DIM * 2,
                stream,
            )?;
            let key_ptr = DevicePtr::from_buf(&key_proj_buf);
            let val_ptr = DevicePtr::from_buf(&value_proj_buf);
            let m8_kv_proj = pack_m8_concat(
                sess,
                &[(key_ptr, hyper_dim), (val_ptr, hidden_size)],
                FOREIGN_ENGRAM_CONCAT_DIM as i32,
                stream,
            )?;
            ForeignEngramProj::FullRank {
                _key_proj_buf: key_proj_buf,
                _value_proj_buf: value_proj_buf,
                key_proj: LinearWeight::Fp16 {
                    weight: key_ptr,
                    n: hyper_dim,
                    k: FOREIGN_ENGRAM_CONCAT_DIM as i32,
                },
                value_proj: LinearWeight::Fp16 {
                    weight: val_ptr,
                    n: hidden_size,
                    k: FOREIGN_ENGRAM_CONCAT_DIM as i32,
                },
                m8_kv_proj,
                m8_kv_ns: [hyper_dim, hidden_size],
            }
        };

        let norm_key_buf = upload_fp16_tensor(
            sess,
            &sf,
            &format!("{prefix}.norm_key.weight"),
            (hyper_dim as usize) * 2,
            stream,
        )?;
        let norm_query_buf = upload_fp16_tensor(
            sess,
            &sf,
            &format!("{prefix}.norm_query.weight"),
            (hyper_dim as usize) * 2,
            stream,
        )?;
        let norm_conv_buf = upload_fp16_tensor(
            sess,
            &sf,
            &format!("{prefix}.norm_conv.weight"),
            (hyper_dim as usize) * 2,
            stream,
        )?;
        let conv_weight_buf = upload_fp16_tensor(
            sess,
            &sf,
            &format!("{prefix}.conv1d.weight"),
            (hyper_dim as usize) * 4 * 2,
            stream,
        )?;
        let conv_state = sess.alloc_zeroed(total_gdn_slots * conv_slot_bytes, stream)?;

        let norm_key = DevicePtr::from_buf(&norm_key_buf);
        let norm_query = DevicePtr::from_buf(&norm_query_buf);
        let norm_conv = DevicePtr::from_buf(&norm_conv_buf);
        let conv_weight = DevicePtr::from_buf(&conv_weight_buf);

        if rank == 0 {
            info!(
                target_layer = ds_layer,
                channel,
                rows,
                row_bias,
                factorized = is_factorized,
                table = %row_path.display(),
                adapter = %adapter_path.display(),
                "attached disk-streamed DeepSeek-V4.1 foreign Engram adapter to Qwen4"
            );
        }

        layers.push(ForeignEngramLayerWeights {
            target_layer_idx: ds_layer,
            channel,
            row_bias,
            row_file,
            ram_cache,
            ram_pool,
            proj,
            _norm_key_buf: norm_key_buf,
            _norm_query_buf: norm_query_buf,
            _norm_conv_buf: norm_conv_buf,
            _conv_weight_buf: conv_weight_buf,
            norm_key,
            norm_query,
            norm_conv,
            conv_weight,
            conv_state,
            conv_slot_bytes,
        });
    }

    if layers.is_empty() {
        bail!(
            "foreign Engram adapter {} contained neither Layer 1 nor Layer 14 weights",
            adapter_path.display()
        );
    }

    let num_channels = layers.len();
    let scratch =
        ForeignEngramScratch::alloc(sess, num_channels, hyper_dim, max_step_tokens, stream)?;
    let q_hists = (0..total_gdn_slots)
        .map(|_| Mutex::new(QwenHist::default()))
        .collect();

    Ok(Some((
        Arc::new(ForeignEngramShared {
            bridge,
            pread_pool,
            layers,
            q_hists,
        }),
        scratch,
    )))
}
