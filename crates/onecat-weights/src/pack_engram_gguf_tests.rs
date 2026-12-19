// SPDX-License-Identifier: Apache-2.0
// Unit tests for the DeepSeek-V4.1 GGUF Engram sidecar writer.

use std::fs;
use std::path::{Path, PathBuf};

use super::*;
use crate::SafetensorsSource;

const H: usize = 8;
const ROWS: [u64; 2] = [10, 13]; // layer 1, layer 14

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("onecat_engram_gguf_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Minimal GGUF v3 writer: no KVs, tensors `(name, ne, ggml_type, bytes)` at 32-byte aligned
/// offsets. Returns each tensor's absolute data offset.
fn write_gguf(path: &Path, specs: &[(String, Vec<u64>, u32, Vec<u8>)]) -> Vec<u64> {
    let align = |n: usize| n.div_ceil(32) * 32;
    let mut hdr = b"GGUF".to_vec();
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    let mut data = Vec::new();
    let mut rel = Vec::new();
    for (name, ne, ty, bytes) in specs {
        data.resize(align(data.len()), 0);
        rel.push(data.len() as u64);
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&(ne.len() as u32).to_le_bytes());
        for d in ne {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(bytes);
    }
    hdr.resize(align(hdr.len()), 0);
    let base = hdr.len() as u64;
    hdr.extend_from_slice(&data);
    fs::write(path, hdr).unwrap();
    rel.into_iter().map(|r| base + r).collect()
}

fn pattern(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 31 + seed * 7) % 251) as u8)
        .collect()
}

fn i64s(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Hash tensors whose tables need exactly `ROWS` rows (channel c: max(offset + prime)).
fn hash_specs() -> Vec<(String, Vec<u64>, u32, Vec<u8>)> {
    let primes: Vec<i64> = (0..48).map(|i| if i < 24 { 3 } else { 5 }).collect();
    let offsets: Vec<i64> = (0..48)
        .map(|i| {
            if i < 24 {
                (i % 8) as i64
            } else {
                (i % 9) as i64
            }
        })
        .collect();
    vec![
        (
            "engram_token_map.weight".into(),
            vec![16],
            26,
            (0..16i32).flat_map(|t| (t * 3).to_le_bytes()).collect(),
        ),
        (
            "engram_primes.weight".into(),
            vec![24, 2],
            27,
            i64s(&primes),
        ),
        (
            "engram_offsets.weight".into(),
            vec![24, 2],
            27,
            i64s(&offsets),
        ),
        (
            "engram_multipliers.weight".into(),
            vec![4, 2],
            27,
            i64s(&[1, 3, 5, 7, 11, 13, 17, 19]),
        ),
    ]
}

/// Backbone: hash tensors plus, per Engram layer, F32 q/k (or one gate) and a Q5_K wkv.
fn write_backbone(path: &Path, upstream_names: bool) -> Vec<(String, Vec<u64>, u32, Vec<u8>)> {
    let mut specs = hash_specs();
    for (i, layer) in [1usize, 14].into_iter().enumerate() {
        let gate = f32s(
            &(0..4 * H)
                .map(|j| j as f32 * 0.25 - i as f32)
                .collect::<Vec<_>>(),
        );
        if upstream_names {
            specs.push((
                format!("blk.{layer}.engram_gate.weight"),
                vec![H as u64, 4],
                0,
                gate,
            ));
        } else {
            let k = f32s(
                &(0..4 * H)
                    .map(|j| 2.0 - j as f32 / 16.0)
                    .collect::<Vec<_>>(),
            );
            specs.push((
                format!("blk.{layer}.engram_q.weight"),
                vec![H as u64, 4],
                0,
                gate,
            ));
            specs.push((
                format!("blk.{layer}.engram_k.weight"),
                vec![H as u64, 4],
                0,
                k,
            ));
        }
        let wkv = if upstream_names {
            "engram_kv"
        } else {
            "engram_wkv"
        };
        let rows = 5 * H;
        specs.push((
            format!("blk.{layer}.{wkv}.weight"),
            vec![6144, rows as u64],
            13,
            pattern(rows * 24 * 176, layer),
        ));
    }
    specs.push((
        "output_norm.weight".into(),
        vec![H as u64],
        0,
        f32s(&[1.0; H]),
    ));
    write_gguf(path, &specs);
    specs
}

/// Engram file: one IQ4_NL table per layer. Returns (specs, absolute data offsets).
/// Tensors written to a test GGUF: name, shape, GGML type and bytes.
type TestTensors = Vec<(String, Vec<u64>, u32, Vec<u8>)>;

fn write_engram(path: &Path, rows: [u64; 2]) -> (TestTensors, Vec<u64>) {
    let specs: Vec<_> = [1usize, 14]
        .into_iter()
        .zip(rows)
        .map(|(layer, n)| {
            (
                format!("blk.{layer}.engram_embd.weight"),
                vec![256, n],
                20,
                pattern(n as usize * 144, 100 + layer),
            )
        })
        .collect();
    let offsets = write_gguf(path, &specs);
    (specs, offsets)
}

fn tensor(src: &SafetensorsSource, name: &str) -> (String, Vec<usize>, Vec<u8>) {
    let meta = src.meta(name).unwrap_or_else(|| panic!("missing {name}"));
    (
        meta.dtype.as_str().to_string(),
        meta.shape.clone(),
        src.read_tensor_vec(name).unwrap(),
    )
}

fn check_sidecars(upstream_names: bool) {
    let tmp = TempDir::new(if upstream_names { "upstream" } else { "old" });
    let (bb_path, eg_path, out) = (
        tmp.0.join("backbone.gguf"),
        tmp.0.join("engram.gguf"),
        tmp.0.join("sidecars"),
    );
    let bb = write_backbone(&bb_path, upstream_names);
    let (eg, eg_offsets) = write_engram(&eg_path, ROWS);
    write_dsv41_engram_sidecars_from_gguf(&bb_path, &eg_path, &out, 4).unwrap();

    let hash = SafetensorsSource::open(&out.join("engram_hash.safetensors")).unwrap();
    for (gguf_name, hf_name, dtype, shape) in [
        (
            "engram_token_map.weight",
            "model.engram_token_map",
            "I32",
            vec![16],
        ),
        (
            "engram_primes.weight",
            "model.engram_primes",
            "I64",
            vec![2, 24],
        ),
        (
            "engram_offsets.weight",
            "model.engram_offsets",
            "I64",
            vec![2, 24],
        ),
        (
            "engram_multipliers.weight",
            "model.engram_multipliers",
            "I64",
            vec![2, 4],
        ),
    ] {
        let want = &bb.iter().find(|s| s.0 == gguf_name).unwrap().3;
        assert_eq!(
            tensor(&hash, hf_name),
            (dtype.to_string(), shape, want.clone())
        );
    }

    let small = SafetensorsSource::open(&out.join("engram_small.safetensors")).unwrap();
    assert_eq!(small.tensor_names().len(), 4, "only q/k, no wkv");
    for layer in [1usize, 14] {
        let bytes = |name: &str| bb.iter().find(|s| s.0 == name).map(|s| s.3.clone());
        let (q, k) = if upstream_names {
            let gate = bytes(&format!("blk.{layer}.engram_gate.weight")).unwrap();
            (gate, f32s(&[1.0; 4 * H]))
        } else {
            (
                bytes(&format!("blk.{layer}.engram_q.weight")).unwrap(),
                bytes(&format!("blk.{layer}.engram_k.weight")).unwrap(),
            )
        };
        let f32_4h = |b: Vec<u8>| ("F32".to_string(), vec![4, H], b);
        assert_eq!(
            tensor(&small, &format!("layers.{layer}.engram.q_weight")),
            f32_4h(q)
        );
        assert_eq!(
            tensor(&small, &format!("layers.{layer}.engram.k_weight")),
            f32_4h(k)
        );
    }

    let file = fs::canonicalize(&eg_path).unwrap();
    let raw = fs::read(&eg_path).unwrap();
    for (i, layer) in [1usize, 14].into_iter().enumerate() {
        let meta: serde_json::Value =
            serde_json::from_slice(&fs::read(out.join(format!("engram-{layer:02}.json"))).unwrap())
                .unwrap();
        assert_eq!(
            meta,
            serde_json::json!({
                "layer": layer, "codec": "iq4_nl", "file": file, "offset": eg_offsets[i],
                "rows": ROWS[i], "row_bytes": 144, "row_bias": 0,
                "tensor": format!("blk.{layer}.engram_embd.weight"),
            })
        );
        let off = eg_offsets[i] as usize;
        assert_eq!(&raw[off..off + eg[i].3.len()], eg[i].3.as_slice());
        assert!(!out.join(format!("engram-{layer:02}.rows")).exists());
    }

    let bb_src = GgufSource::open(&bb_path).unwrap();
    let wkv = if upstream_names {
        "engram_kv"
    } else {
        "engram_wkv"
    };
    assert_eq!(
        dsv41_engram_wkv_gguf_name(&bb_src, 14).as_deref(),
        Some(format!("blk.14.{wkv}.weight").as_str())
    );
    assert_eq!(dsv41_engram_wkv_gguf_name(&bb_src, 2), None);
}

#[test]
fn gguf_engram_sidecars_from_converted_names() {
    check_sidecars(false);
}

#[test]
fn gguf_engram_sidecars_from_upstream_gate_and_kv_names() {
    check_sidecars(true);
}

#[test]
fn gguf_engram_sidecars_refuse_tables_or_wkv_that_do_not_fit() {
    let tmp = TempDir::new("refuse");
    let (bb_path, eg_path, out) = (
        tmp.0.join("backbone.gguf"),
        tmp.0.join("engram.gguf"),
        tmp.0.join("sidecars"),
    );
    write_backbone(&bb_path, false);
    // 40 wkv rows do not split over TP 3.
    write_engram(&eg_path, ROWS);
    let err = write_dsv41_engram_sidecars_from_gguf(&bb_path, &eg_path, &out, 3).unwrap_err();
    assert!(format!("{err:#}").contains("splits over TP 3"), "{err:#}");
    // A table one row short of what the hash addresses.
    write_engram(&eg_path, [ROWS[0], ROWS[1] - 1]);
    let err = write_dsv41_engram_sidecars_from_gguf(&bb_path, &eg_path, &out, 4).unwrap_err();
    assert!(format!("{err:#}").contains("needs 13"), "{err:#}");
    // No Engram tables at all.
    write_gguf(
        &eg_path,
        &[("x.weight".into(), vec![4], 0, f32s(&[0.0; 4]))],
    );
    assert!(write_dsv41_engram_sidecars_from_gguf(&bb_path, &eg_path, &out, 4).is_err());
}
