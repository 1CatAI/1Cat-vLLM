// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for OnecwWriter and OnecwFile.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::loader::WeightArena;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("onecat_writer_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn roundtrip_tp2_replicated_omission_and_exact_bytes() {
    let tmp = TempDirGuard::new("tp2");
    let rep_embed: Vec<u8> = (0u8..96).collect();
    let rep_norm: Vec<u8> = (100u8..132).collect();
    let r0_w: Vec<u8> = (0..128).map(|i| (i * 3) as u8).collect();
    let r1_w: Vec<u8> = (0..128).map(|i| (i * 5 + 7) as u8).collect();

    let p0 = tmp.0.join("rank0.1cw");
    let p1 = tmp.0.join("rank1.1cw");

    let mut w0 = OnecwWriter::create(&p0, 0, 2, 2, 1, "Qwen3_5", true, false).unwrap();
    let mut w1 = OnecwWriter::create(&p1, 1, 2, 2, 1, "Qwen3_5", true, false).unwrap();
    assert!(!w0.omits_replicated_bytes());
    assert!(w1.omits_replicated_bytes());

    w0.add_tensor(
        "embed_tokens.weight",
        Some(&rep_embed),
        "fp16",
        "row_major",
        vec![4, 12],
        96,
        true,
        1.0,
        true,
    )
    .unwrap();
    w1.add_tensor(
        "embed_tokens.weight",
        None,
        "fp16",
        "row_major",
        vec![4, 12],
        96,
        true,
        1.0,
        false,
    )
    .unwrap();
    w0.add_tensor(
        "norm.weight",
        Some(&rep_norm),
        "fp16",
        "row_major",
        vec![16],
        32,
        true,
        1.0,
        true,
    )
    .unwrap();
    w1.add_tensor(
        "norm.weight",
        None,
        "fp16",
        "row_major",
        vec![16],
        32,
        true,
        1.0,
        false,
    )
    .unwrap();

    w0.finish_replicated_phase().unwrap();
    w1.finish_replicated_phase().unwrap();

    w0.add_tensor(
        "layers.0.mlp.down_proj.weight_packed",
        Some(&r0_w),
        "nvfp4_e2m1",
        "nvfp4_raw",
        vec![16, 8],
        128,
        false,
        0.25,
        true,
    )
    .unwrap();
    w1.add_tensor(
        "layers.0.mlp.down_proj.weight_packed",
        Some(&r1_w),
        "nvfp4_e2m1",
        "nvfp4_raw",
        vec![16, 8],
        128,
        false,
        0.25,
        true,
    )
    .unwrap();

    let st0 = w0.finish().unwrap();
    let st1 = w1.finish().unwrap();
    assert_eq!(st0.arena_bytes, st1.arena_bytes);
    assert_eq!(st0.replicated_bytes, st1.replicated_bytes);
    assert!(st1.data_bytes < st0.data_bytes);

    let f0 = OnecwFile::open(&p0).unwrap();
    let f1 = OnecwFile::open(&p1).unwrap();
    assert_eq!(f0.header().data_offset, ONECW_RESERVED_PREFIX);
    assert_eq!(f1.header().data_offset, ONECW_RESERVED_PREFIX);
    assert_ne!(f0.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
    assert_ne!(f1.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
    assert_eq!(f0.manifest().file_data_offset_in_arena, 0);
    assert_eq!(
        f1.manifest().file_data_offset_in_arena,
        f1.manifest().replicated_bytes
    );

    assert_eq!(
        f0.read_tensor_bytes("embed_tokens.weight").unwrap(),
        Some(rep_embed)
    );
    assert_eq!(f0.read_tensor_bytes("norm.weight").unwrap(), Some(rep_norm));
    assert_eq!(f1.read_tensor_bytes("embed_tokens.weight").unwrap(), None);
    assert_eq!(f1.read_tensor_bytes("norm.weight").unwrap(), None);
    assert_eq!(
        f0.read_tensor_bytes("layers.0.mlp.down_proj.weight_packed")
            .unwrap(),
        Some(r0_w)
    );
    assert_eq!(
        f1.read_tensor_bytes("layers.0.mlp.down_proj.weight_packed")
            .unwrap(),
        Some(r1_w)
    );
    assert_eq!(
        f1.tensor("layers.0.mlp.down_proj.weight_packed")
            .unwrap()
            .global_scale,
        0.25
    );

    // Verify WeightArena::read_header_and_manifest accepts both files identically.
    let (lh0, lm0) = WeightArena::read_header_and_manifest(&p0).unwrap();
    let (lh1, lm1) = WeightArena::read_header_and_manifest(&p1).unwrap();
    assert_eq!(lh0, *f0.header());
    assert_eq!(lh1, *f1.header());
    assert_eq!(lm0.tensors.len(), 3);
    assert_eq!(lm1.tensors.len(), 3);

    // Corrupt a manifest byte and verify FNV-1a checksum failure.
    let mut raw = fs::read(&p0).unwrap();
    raw[90] ^= 0x01;
    let bad = tmp.0.join("corrupt.1cw");
    fs::write(&bad, &raw).unwrap();
    assert!(OnecwFile::open(&bad).is_err());
}

#[test]
fn manifest_larger_than_reserved_prefix_falls_back_cleanly() {
    let tmp = TempDirGuard::new("overflow");
    let p = tmp.0.join("rank0.1cw");
    // Tiny 4096B prefix forced to overflow with 40 tensors so fallback path is exercised.
    let mut w =
        OnecwWriter::create_with_prefix(&p, 0, 1, 1, 1, "Test", false, false, 4096).unwrap();
    w.finish_replicated_phase().unwrap();
    for i in 0..40usize {
        let payload = vec![(i as u8).wrapping_mul(7); 32];
        w.add_tensor(
            format!("layers.{i}.proj.weight"),
            Some(&payload),
            "fp16",
            "row_major",
            vec![4, 4],
            32,
            false,
            1.0,
            true,
        )
        .unwrap();
    }
    w.finish().unwrap();
    let f = OnecwFile::open(&p).unwrap();
    assert!(f.header().data_offset > 4096);
    assert_eq!(f.header().data_offset % ONECW_DATA_ALIGN, 0);
    assert_eq!(
        f.read_tensor_bytes("layers.39.proj.weight").unwrap(),
        Some(vec![(39u8).wrapping_mul(7); 32])
    );
}

#[test]
fn atomic_write_cleans_tmp_on_drop_and_commits_cleanly_on_finish() {
    let tmp = TempDirGuard::new("atomic");
    let aborted = tmp.0.join("aborted.1cw");
    let aborted_tmp = temp_path_for(&aborted);
    {
        let mut w = OnecwWriter::create(&aborted, 0, 1, 1, 1, "Test", false, false).unwrap();
        let payload = vec![0xABu8; 64];
        w.add_tensor(
            "embed.weight",
            Some(&payload),
            "fp16",
            "row_major",
            vec![4, 8],
            64,
            true,
            1.0,
            false,
        )
        .unwrap();
        assert!(
            !aborted.exists(),
            "target .1cw must not exist before finish()"
        );
        assert!(aborted_tmp.exists(), "staging .tmp must exist during write");
    }
    assert!(
        !aborted.exists(),
        "dropped writer must not leave target .1cw"
    );
    assert!(
        !aborted_tmp.exists(),
        "dropped writer must unlink staging .tmp"
    );

    let ok_path = tmp.0.join("ok.1cw");
    let ok_tmp = temp_path_for(&ok_path);
    let mut w = OnecwWriter::create(&ok_path, 0, 1, 1, 1, "Test", false, false).unwrap();
    let payload = vec![0x5Au8; 64];
    w.add_tensor(
        "embed.weight",
        Some(&payload),
        "fp16",
        "row_major",
        vec![4, 8],
        64,
        true,
        1.0,
        true,
    )
    .unwrap();
    w.finish().unwrap();
    assert!(ok_path.exists());
    assert!(!ok_tmp.exists());
    let f = OnecwFile::open(&ok_path).unwrap();
    assert_eq!(f.read_tensor_bytes("embed.weight").unwrap(), Some(payload));
}
