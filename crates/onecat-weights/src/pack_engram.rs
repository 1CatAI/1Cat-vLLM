// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 Engram sidecar generator (engram_hash / engram_small
// safetensors + per-layer `engram-XX.rows` 264-byte rows with .json metadata), #1887.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

use crate::SafetensorsSource;
use crate::source::{SourceDtype, SourceTensorMeta, WeightSource};

/// Row layout required by the V2 reader (`deepseek_v41/engram_io.rs`): 256 E4M3 code
/// bytes followed by 8 E8M0 scale bytes.
pub const ENGRAM_ROW_BYTES: usize = 264;
pub const ENGRAM_CODE_BYTES: usize = 256;
pub const ENGRAM_SCALE_BYTES: usize = 8;

/// Chunk size for the rows repack: 2M rows = 512 MiB codes + 16 MiB scales.
const ROWS_CHUNK: usize = 1 << 21;

/// Largest representable E4M3 magnitude is 448 * 2^(scale - 127); the V1 repacker biased
/// rows so that magnitude lands at 448 * 2^6 in FP16 (`benchmarks/.../repack_engram.py`).
const ENGRAM_ROW_BIAS_TARGET_EXPONENT: i64 = 6;

const HASH_TENSORS: [&str; 4] = [
    "model.engram_token_map",
    "model.engram_primes",
    "model.engram_offsets",
    "model.engram_multipliers",
];

#[derive(Debug, Clone)]
pub struct EngramPackOptions {
    /// HuggingFace checkpoint directory (single or sharded safetensors).
    pub model_dir: PathBuf,
    /// Output directory for the sidecar set.
    pub out_dir: PathBuf,
    /// Engram layer ids; defaults to `engram_layer_ids` from `config.json`.
    pub layers: Vec<usize>,
    /// Re-read every rows file after writing and require the CRC to match.
    pub verify: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngramLayerStats {
    pub layer: usize,
    pub rows: u64,
    pub row_bias: i64,
    pub scale_min: u8,
    pub scale_max: u8,
    pub nan_codes: u64,
    pub crc32: u32,
}

#[derive(Debug, Clone)]
pub struct EngramPackStats {
    pub out_dir: PathBuf,
    pub layers: Vec<EngramLayerStats>,
}

/// Generates the Engram sidecar set the V2 DeepSeek-V4.1 loader expects: the two
/// safetensors sidecars are exact byte copies of checkpoint tensors, and each layer's
/// `engram-XX.rows` repacks `layers.L.engram.embed.weight` + `.scale` into fixed
/// 264-byte rows with CRC-checked, fsynced writes.
pub fn pack_engram_sidecars(opts: &EngramPackOptions) -> Result<EngramPackStats> {
    reject_same_output_dir(&opts.model_dir, &opts.out_dir)?;
    let src = SafetensorsSource::open(&opts.model_dir)?;
    let layers = resolve_layers(&opts.model_dir, &opts.layers)?;
    fs::create_dir_all(&opts.out_dir)
        .with_context(|| format!("cannot create {}", opts.out_dir.display()))?;
    reject_same_output_dir(&opts.model_dir, &opts.out_dir)?;

    copy_tensors_to_safetensors(
        &src,
        &HASH_TENSORS,
        &opts.out_dir.join("engram_hash.safetensors"),
        "the Engram hash sidecar",
    )?;
    let small: Vec<String> = layers
        .iter()
        .flat_map(|l| {
            ["q_weight", "k_weight", "wkv.weight", "wkv.scale"]
                .map(|t| format!("layers.{l}.engram.{t}"))
        })
        .collect();
    let small_refs: Vec<&str> = small.iter().map(String::as_str).collect();
    copy_tensors_to_safetensors(
        &src,
        &small_refs,
        &opts.out_dir.join("engram_small.safetensors"),
        "the Engram small-weights sidecar",
    )?;

    let mut stats = Vec::with_capacity(layers.len());
    for &layer in &layers {
        stats.push(repack_rows_for_layer(
            &src,
            layer,
            &opts.out_dir,
            opts.verify,
        )?);
    }
    Ok(EngramPackStats {
        out_dir: opts.out_dir.clone(),
        layers: stats,
    })
}

fn resolve_layers(model_dir: &Path, override_layers: &[usize]) -> Result<Vec<usize>> {
    if !override_layers.is_empty() {
        if override_layers.iter().any(|&l| l > 99) {
            bail!("engram layer id {override_layers:?} exceeds the two-digit file name range");
        }
        return Ok(override_layers.to_vec());
    }
    let raw = fs::read_to_string(model_dir.join("config.json")).with_context(|| {
        format!(
            "no --layers given and no config.json in {}",
            model_dir.display()
        )
    })?;
    let root: Value = serde_json::from_str(&raw).context("invalid config.json")?;
    let text = root.get("text_config").unwrap_or(&root);
    let ids = text
        .get("engram_layer_ids")
        .and_then(Value::as_array)
        .with_context(|| "config.json has no engram_layer_ids; pass --layers explicitly")?;
    let layers: Vec<usize> = ids
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n <= 99)
        })
        .collect::<Option<_>>()
        .with_context(|| "engram_layer_ids must be integers in 0..=99")?;
    if layers.is_empty() {
        bail!("engram_layer_ids is empty; nothing to pack");
    }
    Ok(layers)
}

/// Copies the named tensors verbatim (dtype, shape, bytes) into one new safetensors file.
fn copy_tensors_to_safetensors(
    src: &SafetensorsSource,
    names: &[&str],
    out_path: &Path,
    what: &str,
) -> Result<()> {
    let mut header_entries = Vec::with_capacity(names.len());
    let mut blobs = Vec::with_capacity(names.len());
    let mut missing = Vec::new();
    let mut data_len = 0u64;
    for name in names {
        let Some(meta) = src.meta(name) else {
            missing.push(*name);
            continue;
        };
        let bytes = src.read_tensor_vec(name)?;
        header_entries.push((
            *name,
            meta.dtype.as_str(),
            meta.shape.clone(),
            data_len..data_len + bytes.len() as u64,
        ));
        data_len += bytes.len() as u64;
        blobs.push(bytes);
    }
    if !missing.is_empty() {
        bail!(
            "checkpoint {} is missing tensors: {} (V2 needs them shipped with the checkpoint)",
            what,
            missing.join(", ")
        );
    }
    write_safetensors(out_path, &header_entries, |w| {
        for blob in &blobs {
            w.write_all(blob)?;
        }
        Ok(())
    })
}

pub(crate) fn write_safetensors(
    path: &Path,
    entries: &[(&str, &str, Vec<usize>, std::ops::Range<u64>)],
    write_data: impl FnOnce(&mut fs::File) -> Result<()>,
) -> Result<()> {
    let mut header = String::from("{");
    for (i, (name, dtype, shape, range)) in entries.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let shape = serde_json::to_string(shape)?;
        header.push_str(&format!(
            r#""{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[{},{}]}}"#,
            range.start, range.end
        ));
    }
    header.push('}');
    let mut file =
        fs::File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    write_data(&mut file)?;
    file.flush()?;
    file.sync_data()
        .with_context(|| format!("fsync failed for {}", path.display()))?;
    info!(target: "pack_engram", "wrote {} ({} tensors, {} data bytes)", path.display(), entries.len(), entries.last().map(|e| e.3.end).unwrap_or(0));
    Ok(())
}

fn repack_rows_for_layer(
    src: &SafetensorsSource,
    layer: usize,
    out_dir: &Path,
    verify: bool,
) -> Result<EngramLayerStats> {
    let w_name = format!("layers.{layer}.engram.embed.weight");
    let s_name = format!("layers.{layer}.engram.embed.scale");
    let w_meta = expect_meta(src, &w_name)?;
    let s_meta = expect_meta(src, &s_name)?;
    let rows = match (w_meta.shape.as_slice(), s_meta.shape.as_slice()) {
        ([n, wc], [ns, sc]) if *wc == ENGRAM_CODE_BYTES && *sc == ENGRAM_SCALE_BYTES && n == ns => {
            *n as u64
        }
        _ => bail!(
            "engram rows layer {layer}: {w_name} must be [rows, {ENGRAM_CODE_BYTES}] (F8_E4M3/U8) and \
             {s_name} must be [rows, {ENGRAM_SCALE_BYTES}] (F8_E8M0/U8), got {:?} / {:?}",
            w_meta.shape,
            s_meta.shape
        ),
    };
    if !matches!(w_meta.dtype, SourceDtype::Fp8E4m3 | SourceDtype::U8)
        || !matches!(s_meta.dtype, SourceDtype::Fp8E8m0 | SourceDtype::U8)
    {
        bail!(
            "engram rows layer {layer}: {w_name} must be F8_E4M3/U8 and {s_name} must be F8_E8M0/U8, got {} / {}",
            w_meta.dtype.as_str(),
            s_meta.dtype.as_str()
        );
    }

    let part = out_dir.join(format!("engram-{layer:02}.rows.part"));
    let final_path = out_dir.join(format!("engram-{layer:02}.rows"));
    let file =
        fs::File::create(&part).with_context(|| format!("cannot create {}", part.display()))?;
    let mut out = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
    let mut crc = Crc32Ieee::new();
    let mut scale_hist = [0u64; 256];
    let mut nan_codes = 0u64;
    let mut start = 0u64;
    while start < rows {
        let count = (rows - start).min(ROWS_CHUNK as u64) as usize;
        let codes = src.read_row_slice(&w_name, start as usize, count)?;
        let scales = src.read_row_slice(&s_name, start as usize, count)?;
        nan_codes += codes.iter().filter(|&&b| (b & 0x7F) == 0x7F).count() as u64;
        for &s in &scales {
            scale_hist[s as usize] += 1;
        }
        for (row_codes, row_scales) in codes
            .chunks(ENGRAM_CODE_BYTES)
            .zip(scales.chunks(ENGRAM_SCALE_BYTES))
        {
            // Interleave per checkpoint row: 256 code bytes then the 8 scale bytes form
            // one 264-byte file row, matching the V2 reader's read_exact_at(row * 264).
            crc.update(row_codes);
            crc.update(row_scales);
            out.write_all(row_codes)?;
            out.write_all(row_scales)?;
        }
        start += count as u64;
        info!(target: "pack_engram", "layer {layer}: {:.1}% ({start}/{rows} rows)", start as f64 / rows as f64 * 100.0);
    }
    out.flush()?;
    out.get_ref()
        .sync_data()
        .with_context(|| format!("fsync failed for {}", part.display()))?;
    drop(out);

    let used: Vec<usize> = (0..256).filter(|&i| scale_hist[i] > 0).collect();
    let (scale_min, scale_max) = match (used.first(), used.last()) {
        (Some(&lo), Some(&hi)) => (lo as u8, hi as u8),
        _ => bail!("engram rows layer {layer}: the scale tensor is empty"),
    };
    let row_bias = ENGRAM_ROW_BIAS_TARGET_EXPONENT - (scale_max as i64 - 127);
    let crc_value = crc.finish();
    if verify {
        verify_rows_crc(&part, rows, crc_value)
            .with_context(|| format!("read-back verification failed for {}", part.display()))?;
    }
    fs::rename(&part, &final_path)
        .with_context(|| format!("cannot move {} into place", final_path.display()))?;

    let meta = json!({
        "layer": layer,
        "rows": rows,
        "row_bytes": ENGRAM_ROW_BYTES,
        "code_bytes": ENGRAM_CODE_BYTES,
        "scale_bytes": ENGRAM_SCALE_BYTES,
        "row_bias": row_bias,
        "scale_min": scale_min,
        "scale_max": scale_max,
        "nan_codes": nan_codes,
        "crc32": crc_value,
        "source": { "weight": w_name, "scale": s_name },
    });
    let meta_path = out_dir.join(format!("engram-{layer:02}.json"));
    fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)
        .with_context(|| format!("cannot write {}", meta_path.display()))?;
    Ok(EngramLayerStats {
        layer,
        rows,
        row_bias,
        scale_min,
        scale_max,
        nan_codes,
        crc32: crc_value,
    })
}

fn expect_meta(src: &SafetensorsSource, name: &str) -> Result<SourceTensorMeta> {
    src.meta(name)
        .cloned()
        .with_context(|| format!("tensor '{name}' not found in the checkpoint"))
}

fn reject_same_output_dir(model_dir: &Path, out_dir: &Path) -> Result<()> {
    let model_canon = fs::canonicalize(model_dir).unwrap_or_else(|_| model_dir.to_path_buf());
    let out_canon = fs::canonicalize(out_dir).unwrap_or_else(|_| out_dir.to_path_buf());
    if model_canon == out_canon {
        bail!(
            "--out ({}) must not be the same directory as --model ({}); write sidecars to a separate directory or {}/engram",
            out_dir.display(),
            model_dir.display(),
            model_dir.display()
        );
    }
    Ok(())
}

/// Re-reads the freshly written rows file and requires the streaming CRC to match the
/// one computed while packing (the C4140 fleet once stored misplaced 4 KiB pages that
/// decoded to NaN Engram embeddings hours later).
fn verify_rows_crc(path: &Path, rows: u64, expected: u32) -> Result<()> {
    let mut file = fs::File::open(path)?;
    let mut crc = Crc32Ieee::new();
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    let mut remaining = rows * ENGRAM_ROW_BYTES as u64;
    while remaining > 0 {
        let want = remaining.min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..want])?;
        crc.update(&buf[..want]);
        remaining -= want as u64;
    }
    let got = crc.finish();
    if got != expected {
        bail!(
            "read-back CRC {got:#010x} != written {expected:#010x}; the device stored different bytes than were written (check dmesg / SMART)"
        );
    }
    Ok(())
}

const CRC32_IEEE_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
            b += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// IEEE 802.3 CRC-32 (reflected, poly 0xEDB88320, init/xorout 0xFFFFFFFF) — the same
/// function as Python's `zlib.crc32`, matching the V1 repacker's recorded values.
struct Crc32Ieee {
    state: u32,
}

impl Crc32Ieee {
    fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    fn update(&mut self, bytes: &[u8]) {
        let mut crc = self.state;
        for &b in bytes {
            crc = (crc >> 8) ^ CRC32_IEEE_TABLE[((crc ^ b as u32) & 0xFF) as usize];
        }
        self.state = crc;
    }

    fn finish(self) -> u32 {
        !self.state
    }
}

#[cfg(test)]
#[path = "pack_engram_tests.rs"]
mod tests;
