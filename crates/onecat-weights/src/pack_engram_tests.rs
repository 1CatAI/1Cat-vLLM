// SPDX-License-Identifier: Apache-2.0
// Unit tests for the DeepSeek-V4.1 Engram sidecar generator.

use std::fs;
use std::path::{Path, PathBuf};

use super::*;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "onecat_pack_engram_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or_default()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Minimal single-file safetensors writer (name, dtype, shape, raw bytes).
fn write_st(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = String::from("{");
    let mut data_len = 0usize;
    for (i, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let end = data_len + bytes.len();
        header.push_str(&format!(
            r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{data_len},{end}]}}"#
        ));
        data_len = end;
    }
    header.push('}');
    let mut out = Vec::new();
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for (_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    fs::write(path, out).unwrap();
}

/// Reference zlib-compatible CRC-32 (bitwise, independent of the production table-less
/// implementation on purpose: a shared bug would hide behind a shared algorithm).
fn crc32_ref(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn write_ensemble_checkpoint(model_dir: &Path) {
    let l1_codes: Vec<u8> = (0..768u32).map(|i| (i % 127) as u8).collect();
    let l1_scales: Vec<u8> = vec![
        125, 125, 126, 127, 120, 125, 126, 127, // row 0
        125, 126, 127, 127, 127, 127, 127, 127, // row 1
        120, 125, 126, 127, 125, 126, 127, 127, // row 2
    ];
    let config = r#"{"model_type":"deepseek_v4_1_flash","text_config":{
        "engram_layer_ids":[1,14],"engram_num_embeddings":[3,3]}}"#;
    fs::write(model_dir.join("config.json"), config).unwrap();

    // 4 hash tensors with distinct dtypes and shapes.
    write_st(
        &model_dir.join("model.safetensors"),
        &[
            ("model.engram_token_map", "I32", &[4], &[1u8; 16]),
            ("model.engram_primes", "I64", &[2, 2], &[1u8; 32]),
            ("model.engram_offsets", "I64", &[2, 2], &[2u8; 32]),
            ("model.engram_multipliers", "I64", &[2, 3], &[3u8; 48]),
            // small weights for both layers (bf16 q/k, F8 wkv.weight, F8_E8M0 wkv.scale)
            ("layers.1.engram.q_weight", "BF16", &[4, 3], &[0x11; 24]),
            ("layers.1.engram.k_weight", "BF16", &[4, 3], &[0x22; 24]),
            ("layers.14.engram.q_weight", "BF16", &[4, 3], &[0x33; 24]),
            ("layers.14.engram.k_weight", "BF16", &[4, 3], &[0x44; 24]),
        ],
    );
    // wkv tensors live in a second shard file so sharded sources are exercised too.
    write_st(
        &model_dir.join("model-00002.safetensors"),
        &[
            (
                "layers.1.engram.wkv.weight",
                "F8_E4M3",
                &[5, 7],
                &[0x55; 35],
            ),
            ("layers.1.engram.wkv.scale", "F8_E8M0", &[1, 7], &[0x66; 7]),
            (
                "layers.14.engram.wkv.weight",
                "F8_E4M3",
                &[5, 7],
                &[0x77; 35],
            ),
            ("layers.14.engram.wkv.scale", "F8_E8M0", &[1, 7], &[0x88; 7]),
            // 3 rows of codes + scales for each engram layer.
            ("layers.1.engram.embed.weight", "U8", &[3, 256], &l1_codes),
            ("layers.1.engram.embed.scale", "U8", &[3, 8], &l1_scales),
            (
                "layers.14.engram.embed.weight",
                "U8",
                &[3, 256],
                &[0xAB; 768],
            ),
            ("layers.14.engram.embed.scale", "U8", &[3, 8], &[130u8; 24]),
        ],
    );
}

fn read_header(path: &Path) -> (String, Vec<u8>) {
    let raw = fs::read(path).unwrap();
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    (
        String::from_utf8(raw[8..8 + n].to_vec()).unwrap(),
        raw[8 + n..].to_vec(),
    )
}

#[test]
fn engram_sidecar_pack_matches_the_v2_reader_contract() {
    let model_dir = temp_dir("model");
    let out_dir = temp_dir("out");
    write_ensemble_checkpoint(&model_dir);

    let stats = pack_engram_sidecars(&EngramPackOptions {
        model_dir: model_dir.clone(),
        out_dir: out_dir.clone(),
        layers: Vec::new(),
        verify: true,
    })
    .unwrap();

    // Both safetensors sidecars exist and keep the checkpoint dtype/shape verbatim.
    let (h, data) = read_header(&out_dir.join("engram_hash.safetensors"));
    assert!(h.contains(r#""model.engram_token_map":{"dtype":"I32","shape":[4],"#));
    assert!(h.contains(r#""model.engram_primes":{"dtype":"I64","shape":[2,2],"#));
    assert!(h.contains(r#""model.engram_offsets":{"dtype":"I64","shape":[2,2],"#));
    assert!(h.contains(r#""model.engram_multipliers":{"dtype":"I64","shape":[2,3],"#));
    assert_eq!(data.len(), 16 + 32 + 32 + 48);

    let (h, data) = read_header(&out_dir.join("engram_small.safetensors"));
    assert!(h.contains(r#""layers.1.engram.wkv.weight":{"dtype":"F8_E4M3","shape":[5,7],"#));
    assert!(h.contains(r#""layers.1.engram.wkv.scale":{"dtype":"F8_E8M0","shape":[1,7]"#));
    assert_eq!(data.len(), 24 * 4 + 35 * 2 + 7 * 2);

    // Rows file: 3 rows of exactly codes||scales, byte-identical to the checkpoint.
    let rows = fs::read(out_dir.join("engram-01.rows")).unwrap();
    assert_eq!(rows.len(), 3 * ENGRAM_ROW_BYTES);
    let l1_codes: Vec<u8> = (0..768u32).map(|i| (i % 127) as u8).collect();
    let l1_scales: Vec<u8> = vec![
        125, 125, 126, 127, 120, 125, 126, 127, 125, 126, 127, 127, 127, 127, 127, 127, 120, 125,
        126, 127, 125, 126, 127, 127,
    ];
    for r in 0..3 {
        assert_eq!(
            &rows[r * 264..r * 264 + 256],
            &l1_codes[r * 256..(r + 1) * 256]
        );
        assert_eq!(
            &rows[r * 264 + 256..(r + 1) * 264],
            &l1_scales[r * 8..(r + 1) * 8]
        );
    }

    // JSON metadata satisfies the V2 reader checks (layer/rows/row_bytes/row_bias).
    let meta: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("engram-01.json")).unwrap()).unwrap();
    assert_eq!(meta["layer"], 1);
    assert_eq!(meta["rows"], 3);
    assert_eq!(meta["row_bytes"], 264);
    assert_eq!(meta["scale_min"], 120);
    assert_eq!(meta["scale_max"], 127);
    assert_eq!(meta["row_bias"], 6);
    assert_eq!(meta["crc32"], crc32_ref(&rows) as u64);
    assert_eq!(meta["nan_codes"], 0);

    // Layer 14 uses scale exponent 130 everywhere -> bias 6 - (130-127) = 3.
    let stats_l14 = stats.layers.iter().find(|s| s.layer == 14).unwrap();
    assert_eq!(stats_l14.row_bias, 3);
    assert_eq!(stats_l14.scale_min, 130);
    assert_eq!(stats_l14.scale_max, 130);

    let _ = fs::remove_dir_all(&model_dir);
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn missing_hash_tensors_list_every_missing_name() {
    let model_dir = temp_dir("nohash");
    let out_dir = temp_dir("out2");
    fs::write(
        model_dir.join("config.json"),
        r#"{"text_config":{"engram_layer_ids":[1]}}"#,
    )
    .unwrap();
    write_st(
        &model_dir.join("model.safetensors"),
        &[("layers.1.engram.embed.weight", "U8", &[1, 256], &[7u8; 256])],
    );

    let err = pack_engram_sidecars(&EngramPackOptions {
        model_dir: model_dir.clone(),
        out_dir: out_dir.clone(),
        layers: Vec::new(),
        verify: false,
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("model.engram_token_map"), "got: {err}");
    assert!(err.contains("model.engram_multipliers"), "got: {err}");
    let _ = fs::remove_dir_all(&model_dir);
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn wrong_embed_geometry_is_rejected_before_any_rows_are_written() {
    let model_dir = temp_dir("badshape");
    let out_dir = temp_dir("out3");
    fs::write(
        model_dir.join("config.json"),
        r#"{"text_config":{"engram_layer_ids":[1]}}"#,
    )
    .unwrap();
    write_st(
        &model_dir.join("model.safetensors"),
        &[
            ("model.engram_token_map", "I32", &[1], &[0, 0, 0, 0]),
            ("model.engram_primes", "I64", &[1, 1], &[0u8; 8]),
            ("model.engram_offsets", "I64", &[1, 1], &[0u8; 8]),
            ("model.engram_multipliers", "I64", &[1, 1], &[0u8; 8]),
            ("layers.1.engram.q_weight", "BF16", &[4, 3], &[0; 24]),
            ("layers.1.engram.k_weight", "BF16", &[4, 3], &[0; 24]),
            ("layers.1.engram.wkv.weight", "F8_E4M3", &[5, 7], &[0; 35]),
            ("layers.1.engram.wkv.scale", "F8_E8M0", &[1, 7], &[0; 7]),
            // scale rows shorter than the code rows -> rejected.
            ("layers.1.engram.embed.weight", "U8", &[3, 256], &[0; 768]),
            ("layers.1.engram.embed.scale", "U8", &[2, 8], &[0; 16]),
        ],
    );

    let err = pack_engram_sidecars(&EngramPackOptions {
        model_dir: model_dir.clone(),
        out_dir: out_dir.clone(),
        layers: Vec::new(),
        verify: false,
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("must be [rows, 256]"), "got: {err}");
    let _ = fs::remove_dir_all(&model_dir);
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn explicit_layers_override_the_config_and_nan_codes_are_counted() {
    let model_dir = temp_dir("override");
    let out_dir = temp_dir("out4");
    fs::write(
        model_dir.join("config.json"),
        r#"{"text_config":{"engram_layer_ids":[99]}}"#,
    )
    .unwrap();
    // 0x7F / 0xFF codes are E4M3 NaN encodings and must be counted.
    let codes: Vec<u8> = (0..512)
        .map(|i| if i % 3 == 0 { 0xFF } else { (i % 127) as u8 })
        .collect();
    write_st(
        &model_dir.join("model.safetensors"),
        &[
            ("model.engram_token_map", "I32", &[1], &[0, 0, 0, 0]),
            ("model.engram_primes", "I64", &[1, 1], &[0u8; 8]),
            ("model.engram_offsets", "I64", &[1, 1], &[0u8; 8]),
            ("model.engram_multipliers", "I64", &[1, 1], &[0u8; 8]),
            ("layers.2.engram.q_weight", "BF16", &[4, 3], &[0; 24]),
            ("layers.2.engram.k_weight", "BF16", &[4, 3], &[0; 24]),
            ("layers.2.engram.wkv.weight", "F8_E4M3", &[5, 7], &[0; 35]),
            ("layers.2.engram.wkv.scale", "F8_E8M0", &[1, 7], &[0; 7]),
            ("layers.2.engram.embed.weight", "U8", &[2, 256], &codes),
            ("layers.2.engram.embed.scale", "U8", &[2, 8], &[127u8; 16]),
        ],
    );

    let stats = pack_engram_sidecars(&EngramPackOptions {
        model_dir: model_dir.clone(),
        out_dir: out_dir.clone(),
        layers: vec![2],
        verify: true,
    })
    .unwrap();
    assert_eq!(stats.layers.len(), 1);
    assert_eq!(stats.layers[0].layer, 2);
    assert_eq!(
        stats.layers[0].nan_codes,
        (0..512).filter(|i| i % 3 == 0).count() as u64
    );
    assert!(out_dir.join("engram-02.rows").is_file());
    assert!(!out_dir.join("engram-99.rows").is_file());
    let _ = fs::remove_dir_all(&model_dir);
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn accepts_fp8_e4m3_e8m0_engram_embed_and_rejects_same_output_dir() {
    let model_dir = temp_dir("fp8_engram");
    let out_dir = temp_dir("fp8_out");
    fs::write(
        model_dir.join("config.json"),
        r#"{"text_config":{"engram_layer_ids":[1]}}"#,
    )
    .unwrap();
    let codes = vec![0x2Au8; 2 * 256];
    let scales = vec![120u8; 2 * 8];
    write_st(
        &model_dir.join("model.safetensors"),
        &[
            ("model.engram_token_map", "I32", &[1], &[0, 0, 0, 0]),
            ("model.engram_primes", "I64", &[1, 1], &[0u8; 8]),
            ("model.engram_offsets", "I64", &[1, 1], &[0u8; 8]),
            ("model.engram_multipliers", "I64", &[1, 1], &[0u8; 8]),
            ("layers.1.engram.q_weight", "BF16", &[4, 3], &[0; 24]),
            ("layers.1.engram.k_weight", "BF16", &[4, 3], &[0; 24]),
            ("layers.1.engram.wkv.weight", "F8_E4M3", &[5, 7], &[0; 35]),
            ("layers.1.engram.wkv.scale", "F8_E8M0", &[1, 7], &[0; 7]),
            ("layers.1.engram.embed.weight", "F8_E4M3", &[2, 256], &codes),
            ("layers.1.engram.embed.scale", "F8_E8M0", &[2, 8], &scales),
        ],
    );

    // Same directory as --model must be rejected before creating duplicate top-level shards.
    let same_err = pack_engram_sidecars(&EngramPackOptions {
        model_dir: model_dir.clone(),
        out_dir: model_dir.clone(),
        layers: Vec::new(),
        verify: true,
    })
    .unwrap_err()
    .to_string();
    assert!(
        same_err.contains("must not be the same directory"),
        "got: {same_err}"
    );
    assert!(!model_dir.join("engram_hash.safetensors").exists());

    let stats = pack_engram_sidecars(&EngramPackOptions {
        model_dir: model_dir.clone(),
        out_dir: out_dir.clone(),
        layers: Vec::new(),
        verify: true,
    })
    .unwrap();
    assert_eq!(stats.layers.len(), 1);
    assert_eq!(stats.layers[0].rows, 2);
    assert_eq!(stats.layers[0].row_bias, 13);
    assert!(out_dir.join("engram-01.rows").is_file());
    let _ = fs::remove_dir_all(&model_dir);
    let _ = fs::remove_dir_all(&out_dir);
}
