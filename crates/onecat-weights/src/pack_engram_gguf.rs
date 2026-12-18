// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 Engram sidecars for a GGUF checkpoint: the hash and gate
// tensors copied out of the backbone, and per-layer `engram-XX.json` pointing at the IQ4_NL
// rows inside the Engram .gguf (read in place by the V2 loader; nothing is converted).

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use tracing::info;

use crate::gguf::GgufSource;
use crate::pack_engram::write_safetensors;
use crate::source::{SourceDtype, WeightSource};

/// One IQ4_NL Engram row: 256 values = 8 blocks of (fp16 d + 16 nibble bytes).
pub const ENGRAM_IQ4NL_ROW_BYTES: usize = 144;
const ENGRAM_WIDTH: usize = 256;
const ENGRAM_HEADS: usize = 24;
const ENGRAM_WKV_IN: usize = ENGRAM_HEADS * ENGRAM_WIDTH; // 6144

/// GGUF hash tensors and the names V2's `engram_hash.safetensors` gives them.
const HASH_TENSORS: [(&str, &str, SourceDtype); 4] = [
    (
        "engram_token_map.weight",
        "model.engram_token_map",
        SourceDtype::I32,
    ),
    (
        "engram_primes.weight",
        "model.engram_primes",
        SourceDtype::I64,
    ),
    (
        "engram_offsets.weight",
        "model.engram_offsets",
        SourceDtype::I64,
    ),
    (
        "engram_multipliers.weight",
        "model.engram_multipliers",
        SourceDtype::I64,
    ),
];

/// The backbone's Engram wkv of `layer` under either GGUF name: `blk.L.engram_wkv.weight`
/// (converted "old layout") or `blk.L.engram_kv.weight` (upstream llama.cpp layout).
pub fn dsv41_engram_wkv_gguf_name(src: &GgufSource, layer: usize) -> Option<String> {
    [
        format!("blk.{layer}.engram_wkv.weight"),
        format!("blk.{layer}.engram_kv.weight"),
    ]
    .into_iter()
    .find(|n| src.meta(n).is_some())
}

/// Writes into `out_dir` the Engram sidecar set V2 loads for a GGUF DeepSeek-V4.1 checkpoint:
///
/// - `engram_hash.safetensors`: `model.engram_token_map` (I32), `model.engram_primes`,
///   `model.engram_offsets`, `model.engram_multipliers` (I64), byte-exact copies of the
///   backbone's `engram_*.weight` (else the Engram file's).
/// - `engram_small.safetensors`: `layers.L.engram.q_weight` / `.k_weight`, F32 `[4, H]`, copied
///   from `blk.L.engram_q.weight` / `blk.L.engram_k.weight`; an upstream file's single
///   `blk.L.engram_gate.weight` (q * k) becomes `q_weight` = gate, `k_weight` = 1.0.
///   No wkv here: the loader takes it from the pack (below) and skips the FP8 path.
/// - `engram-LL.json` per Engram layer L (each `blk.L.engram_embd.weight` of `engram_gguf`):
///   `{"layer", "codec": "iq4_nl", "file": <absolute .gguf path>, "offset": <absolute byte
///   offset of the tensor's data>, "rows", "row_bytes": 144, "row_bias": 0, "tensor"}`. There is
///   no `engram-LL.rows`: the rows are `pread` from the .gguf.
///
/// **The wkv, for the packer (P2)**: each rank's `.1cw` must hold
/// `layers.L.engram.wkv.weight` for every Engram layer L of its stage, sharded (not
/// replicated): the raw GGML bytes of rows `[rank * n_local, (rank + 1) * n_local)` of the
/// backbone's wkv (name from [`dsv41_engram_wkv_gguf_name`]; GGUF `ne = [6144, 25600]`, i.e.
/// 25600 output rows of 6144 inputs), `n_local = 25600 / tp_size` (6400 at TP4), with dtype
/// `SourceDtype::onecw_gguf_dtype_str()` of its GGML type (`"gguf_q5_k"` for the 1214 file),
/// layout `"gguf_native"` and shape `[n_local, 6144]`, exactly as `gguf_pack`'s
/// `RankCtx::emit_row_concat` writes a GGUF-native linear. `LinearWeight::resolve` then binds
/// it as `LinearWeight::GgufNative` and the Engram runs it through `gemm_gguf`.
/// `tp_size` here only checks that the wkv splits that way.
pub fn write_dsv41_engram_sidecars_from_gguf(
    backbone: &Path,
    engram_gguf: &Path,
    out_dir: &Path,
    tp_size: usize,
) -> Result<()> {
    let bb = GgufSource::open(backbone)?;
    let eg = GgufSource::open(engram_gguf)?;
    let layers = engram_layers(&eg)?;
    fs::create_dir_all(out_dir).with_context(|| format!("cannot create {}", out_dir.display()))?;

    // engram_hash.safetensors, byte-exact.
    let mut hash = Vec::with_capacity(HASH_TENSORS.len());
    for (gguf_name, hf_name, dtype) in HASH_TENSORS {
        let (src, meta) = [&bb, &eg]
            .into_iter()
            .find_map(|s| Some((s, s.meta(gguf_name)?.clone())))
            .with_context(|| {
                format!(
                    "{gguf_name} is in neither {} nor {}",
                    backbone.display(),
                    engram_gguf.display()
                )
            })?;
        ensure!(
            meta.dtype == dtype,
            "{gguf_name} must be {}, got {}",
            dtype.as_str(),
            meta.dtype.as_str()
        );
        hash.push((hf_name, meta, src.read_tensor_vec(gguf_name)?));
    }
    let rows_needed = |channel: usize| -> Result<u64> {
        let row = |i: usize| -> Result<&[u8]> {
            let (name, meta, bytes) = hash.get(i).context("missing Engram hash tensor")?;
            let width = ENGRAM_HEADS * 8;
            ensure!(
                meta.shape.get(1) == Some(&ENGRAM_HEADS) && meta.shape.len() == 2,
                "{name} must be [channels, {ENGRAM_HEADS}], got {:?}",
                meta.shape
            );
            bytes
                .get(channel * width..(channel + 1) * width)
                .with_context(|| format!("{name} has no row for Engram channel {channel}"))
        };
        let (primes, offsets) = (row(1)?, row(2)?);
        let mut rows = 0i64;
        for (p, o) in primes.chunks(8).zip(offsets.chunks(8)) {
            let (p, o) = (
                i64::from_le_bytes(p.try_into()?),
                i64::from_le_bytes(o.try_into()?),
            );
            ensure!(p > 0 && o >= 0, "invalid Engram prime {p} or offset {o}");
            rows = rows.max(o.checked_add(p).context("Engram row count overflow")?);
        }
        Ok(rows as u64)
    };
    write_tensors(
        &out_dir.join("engram_hash.safetensors"),
        hash.iter()
            .map(|(name, meta, bytes)| (*name, meta.dtype, meta.shape.clone(), bytes.clone()))
            .collect(),
    )?;

    // engram_small.safetensors (F32 gate weights) and the checks the wkv needs.
    let mut small = Vec::with_capacity(2 * layers.len());
    for &layer in &layers {
        let (q, k) = gate_weights(&bb, layer)?;
        let hidden =
            q.1.get(1)
                .copied()
                .context("Engram gate weight has no hidden size")?;
        let wkv = dsv41_engram_wkv_gguf_name(&bb, layer).with_context(|| {
            format!("blk.{layer}.engram_wkv.weight (or engram_kv) not in the backbone")
        })?;
        let meta = bb.meta(&wkv).with_context(|| format!("no {wkv}"))?;
        ensure!(
            meta.shape == [5 * hidden, ENGRAM_WKV_IN]
                && tp_size > 0
                && (5 * hidden).is_multiple_of(tp_size)
                && meta.dtype.onecw_gguf_dtype_str().is_some()
                && ENGRAM_WKV_IN.is_multiple_of(meta.dtype.block_elements()),
            "{wkv} must be a GGUF-native [{}, {ENGRAM_WKV_IN}] that splits over TP {tp_size}, got {} {:?}",
            5 * hidden,
            meta.dtype.as_str(),
            meta.shape
        );
        small.push((format!("layers.{layer}.engram.q_weight"), q));
        small.push((format!("layers.{layer}.engram.k_weight"), k));
    }
    write_tensors(
        &out_dir.join("engram_small.safetensors"),
        small
            .iter()
            .map(|(name, (bytes, shape))| {
                (
                    name.as_str(),
                    SourceDtype::F32,
                    shape.clone(),
                    bytes.clone(),
                )
            })
            .collect(),
    )?;

    // engram-LL.json: where each layer's IQ4_NL rows sit in the Engram .gguf.
    for (channel, &layer) in layers.iter().enumerate() {
        let tensor = format!("blk.{layer}.engram_embd.weight");
        let meta = eg.meta(&tensor).with_context(|| format!("no {tensor}"))?;
        let rows = meta.shape.first().copied().unwrap_or(0) as u64;
        ensure!(
            meta.dtype == SourceDtype::IQ4_NL
                && meta.shape.len() == 2
                && meta.shape.get(1) == Some(&ENGRAM_WIDTH),
            "{tensor} must be IQ4_NL [rows, {ENGRAM_WIDTH}], got {} {:?}",
            meta.dtype.as_str(),
            meta.shape
        );
        let needed = rows_needed(channel)?;
        ensure!(
            rows == needed,
            "{tensor} has {rows} rows, the Engram hash of layer {layer} needs {needed}"
        );
        let (file, offset) = eg
            .tensor_file_offset(&tensor)
            .with_context(|| format!("no {tensor}"))?;
        let file =
            fs::canonicalize(file).with_context(|| format!("cannot resolve {}", file.display()))?;
        let doc = json!({
            "layer": layer,
            "codec": "iq4_nl",
            "file": file,
            "offset": offset,
            "rows": rows,
            "row_bytes": ENGRAM_IQ4NL_ROW_BYTES,
            "row_bias": 0,
            "tensor": tensor,
        });
        let path = out_dir.join(format!("engram-{layer:02}.json"));
        fs::write(&path, serde_json::to_string_pretty(&doc)?)
            .with_context(|| format!("cannot write {}", path.display()))?;
        info!(target: "pack_engram", "layer {layer}: {rows} IQ4_NL rows at byte {offset} of {}", file.display());
    }
    Ok(())
}

/// Engram layers: every `blk.L.engram_embd.weight` of the Engram file, ascending (the hash
/// tables' rows follow this order: channel 0 is the first layer).
fn engram_layers(eg: &GgufSource) -> Result<Vec<usize>> {
    let mut layers: Vec<usize> = eg
        .tensor_names()
        .into_iter()
        .filter_map(|n| {
            n.strip_prefix("blk.")?
                .strip_suffix(".engram_embd.weight")?
                .parse()
                .ok()
        })
        .collect();
    layers.sort_unstable();
    if layers.is_empty() || layers.iter().any(|&l| l > 99) {
        bail!(
            "{} has no blk.L.engram_embd.weight tables for layers 0..=99 (found {layers:?})",
            eg.path().display()
        );
    }
    Ok(layers)
}

type F32Tensor = (Vec<u8>, Vec<usize>);

/// `(q, k)` F32 `[4, H]` of `layer`: `engram_q` / `engram_k`, or `engram_gate` with k = 1.0.
fn gate_weights(bb: &GgufSource, layer: usize) -> Result<(F32Tensor, F32Tensor)> {
    let read = |name: &str| -> Result<Option<F32Tensor>> {
        let Some(meta) = bb.meta(name) else {
            return Ok(None);
        };
        ensure!(
            meta.dtype == SourceDtype::F32 && meta.shape.len() == 2 && meta.shape[0] == 4,
            "{name} must be F32 [4, H], got {} {:?}",
            meta.dtype.as_str(),
            meta.shape
        );
        Ok(Some((bb.read_tensor_vec(name)?, meta.shape.clone())))
    };
    let q = read(&format!("blk.{layer}.engram_q.weight"))?;
    let k = read(&format!("blk.{layer}.engram_k.weight"))?;
    let gate = read(&format!("blk.{layer}.engram_gate.weight"))?;
    match (q, k, gate) {
        (Some(q), Some(k), None) if q.1 == k.1 => Ok((q, k)),
        (None, None, Some(gate)) => {
            let ones = 1.0f32.to_le_bytes().repeat(gate.0.len() / 4);
            let shape = gate.1.clone();
            Ok((gate, (ones, shape)))
        }
        _ => bail!(
            "blk.{layer} needs engram_q + engram_k of one shape, or engram_gate alone, in the backbone"
        ),
    }
}

fn write_tensors(
    path: &Path,
    tensors: Vec<(&str, SourceDtype, Vec<usize>, Vec<u8>)>,
) -> Result<()> {
    let mut entries = Vec::with_capacity(tensors.len());
    let mut end = 0u64;
    for (name, dtype, shape, bytes) in &tensors {
        entries.push((
            *name,
            dtype.as_str(),
            shape.clone(),
            end..end + bytes.len() as u64,
        ));
        end += bytes.len() as u64;
    }
    write_safetensors(path, &entries, |w| {
        for (_, _, _, bytes) in &tensors {
            std::io::Write::write_all(w, bytes)?;
        }
        Ok(())
    })
}

#[cfg(test)]
#[path = "pack_engram_gguf_tests.rs"]
mod tests;
