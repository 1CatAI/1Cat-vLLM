// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for Mistral 5 (NemoChonk) block topology & DCP/KV sizing math.

use onecat_ops::OnecatKvCodec;
use onecat_plan::{KvCodecKind, ModelConfig};
use serde_json::json;

use super::buffers::{
    DsaKvLayoutArgs, compute_dsa_kv_block_layout, compute_idx_score_stride,
    dcp_virtual_to_phys_block, dsa_kv_per_block_bytes, resolve_dsa_kv_codec,
};
use super::dsa::resolve_idx_active_stride_and_chunk;
use super::m8_pack::pick_m8_geom;
use super::types::build_mistral5_blocks;
use super::{qpn8_qpn4_bytes, validate_mistral5_config};

const OFFICIAL_NEMOCHONK_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
const GIB: usize = 1024 * 1024 * 1024;
const MIB: usize = 1024 * 1024;

#[test]
fn build_blocks_matches_official_72_char_nemochonk_pattern() {
    assert_eq!(OFFICIAL_NEMOCHONK_PATTERN.len(), 72);
    let blocks = build_mistral5_blocks(OFFICIAL_NEMOCHONK_PATTERN).unwrap();
    assert_eq!(blocks.len(), 40);

    let gdp_blocks: Vec<_> = blocks.iter().filter(|b| b.is_gdp).collect();
    let dsa_blocks: Vec<_> = blocks.iter().filter(|b| !b.is_gdp).collect();
    let dense_blocks: Vec<_> = blocks.iter().filter(|b| b.has_ffn && !b.is_moe).collect();
    let moe_blocks: Vec<_> = blocks.iter().filter(|b| b.is_moe).collect();
    let mixer_only: Vec<_> = blocks.iter().filter(|b| !b.has_ffn).collect();

    assert_eq!(gdp_blocks.len(), 32);
    assert_eq!(dsa_blocks.len(), 8);
    assert_eq!(dense_blocks.len(), 4);
    assert_eq!(moe_blocks.len(), 28);
    assert_eq!(mixer_only.len(), 8);

    // Dense FFN sublayers live at 1, 3, 69, 71 paired with GDP mixers at 0, 2, 68, 70.
    let dense_ffn_sublayers: Vec<usize> = dense_blocks
        .iter()
        .map(|b| b.ffn_sublayer.unwrap())
        .collect();
    let dense_mix_sublayers: Vec<usize> = dense_blocks.iter().map(|b| b.mixer_sublayer).collect();
    assert_eq!(dense_ffn_sublayers, vec![1, 3, 69, 71]);
    assert_eq!(dense_mix_sublayers, vec![0, 2, 68, 70]);

    // All 8 DSA mixers sit at exact official sublayer indices and carry folded Shortcut MoEs.
    let dsa_sublayers: Vec<usize> = dsa_blocks.iter().map(|b| b.mixer_sublayer).collect();
    assert_eq!(dsa_sublayers, vec![5, 12, 21, 30, 39, 48, 57, 64]);
    for (idx, b) in dsa_blocks.iter().enumerate() {
        assert_eq!(b.dsa_layer_idx, Some(idx));
        assert_eq!(b.gdp_layer_idx, None);
        assert!(b.is_moe && b.has_ffn);
        assert_eq!(b.ffn_sublayer, Some(b.mixer_sublayer));
    }

    // All 32 GDP layers get sequential gdp_layer_idx 0..32.
    for (idx, b) in gdp_blocks.iter().enumerate() {
        assert_eq!(b.gdp_layer_idx, Some(idx));
        assert_eq!(b.dsa_layer_idx, None);
    }

    // All 28 Shortcut MoEs fold into their preceding mixer sublayer (`layers.{i}`).
    for b in &moe_blocks {
        assert!(b.has_ffn);
        assert_eq!(b.ffn_sublayer, Some(b.mixer_sublayer));
    }

    // The 8 mixer-only GDP blocks immediately precede each DSA block.
    let mixer_only_sublayers: Vec<usize> = mixer_only.iter().map(|b| b.mixer_sublayer).collect();
    assert_eq!(mixer_only_sublayers, vec![4, 11, 20, 29, 38, 47, 56, 63]);
    assert!(
        mixer_only
            .iter()
            .all(|b| b.is_gdp && b.ffn_sublayer.is_none())
    );

    // Sequential block_idx invariant.
    for (i, b) in blocks.iter().enumerate() {
        assert_eq!(b.block_idx, i);
    }
}

#[test]
fn build_blocks_rejects_invalid_patterns() {
    for bad in ["", "-", "E", "M--", "M*EE", "M-E", "MX", "*?E", "E*M"] {
        assert!(
            build_mistral5_blocks(bad).is_err(),
            "expected pattern '{bad}' to be rejected"
        );
    }
}

#[test]
fn kv_codec_mapping_and_per_block_bytes_keep_mtp_fp16() {
    assert_eq!(
        resolve_dsa_kv_codec(KvCodecKind::Fp16),
        OnecatKvCodec::ONECAT_KV_FP16
    );
    assert_eq!(
        resolve_dsa_kv_codec(KvCodecKind::Fp8E4m3),
        OnecatKvCodec::ONECAT_KV_FP8_E4M3
    );
    assert_eq!(
        resolve_dsa_kv_codec(KvCodecKind::Int8PerTokenHead),
        OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD
    );
    assert_eq!(
        resolve_dsa_kv_codec(KvCodecKind::Nvfp4Planar),
        OnecatKvCodec::ONECAT_KV_FP16
    );
    assert_eq!(
        resolve_dsa_kv_codec(KvCodecKind::Tq4Nc),
        OnecatKvCodec::ONECAT_KV_FP16
    );

    // NemoChonk: 8 trunk DSA layers, MQA-1 D=256, block_size=16, dsa_head_dim=128.
    let fp8_no_mtp =
        dsa_kv_per_block_bytes(OnecatKvCodec::ONECAT_KV_FP8_E4M3, 8, false, 16, 1, 256, 128);
    assert_eq!(fp8_no_mtp.kv_bytes_per_block, 16 * 256);
    assert_eq!(fp8_no_mtp.kv_scale_bytes_per_block, 16 * 4);
    assert_eq!(fp8_no_mtp.mtp_kv_bytes_per_block, 16 * 256 * 2);
    assert_eq!(fp8_no_mtp.idx_k_bytes_per_block, 16 * 128);
    assert_eq!(fp8_no_mtp.idx_s_bytes_per_block, 16 * 2 * 4);
    let expected_trunk_layer = 2 * (4096 + 64) + 2048 + 128;
    assert_eq!(fp8_no_mtp.bytes_per_phys_block, 8 * expected_trunk_layer);

    let fp8_with_mtp =
        dsa_kv_per_block_bytes(OnecatKvCodec::ONECAT_KV_FP8_E4M3, 8, true, 16, 1, 256, 128);
    // MTP adds FP16 K+V (2 * 8192) + INT8 indexer (2048 + 128) = 18560 B per physical block.
    let expected_mtp_layer = 2 * 8192 + 2048 + 128;
    assert_eq!(
        fp8_with_mtp.bytes_per_phys_block - fp8_no_mtp.bytes_per_phys_block,
        expected_mtp_layer
    );

    let fp16_no_mtp =
        dsa_kv_per_block_bytes(OnecatKvCodec::ONECAT_KV_FP16, 8, false, 16, 1, 256, 128);
    assert_eq!(fp16_no_mtp.kv_bytes_per_block, 8192);
    assert_eq!(fp16_no_mtp.kv_scale_bytes_per_block, 0);
    assert_eq!(
        fp16_no_mtp.bytes_per_phys_block,
        8 * (2 * 8192 + 2048 + 128)
    );
}

#[test]
fn dsa_kv_block_layout_respects_dcp_alignment_caps_and_safety_margin() {
    for dcp_size in [1usize, 2, 4, 8] {
        let layout = compute_dsa_kv_block_layout(DsaKvLayoutArgs {
            free_vram_bytes: 6 * GIB,
            safety_margin_bytes: 512 * MIB,
            kv_codec_kind: KvCodecKind::Fp8E4m3,
            num_dsa_layers: 8,
            has_mtp: true,
            block_size: 16,
            local_kv_heads: 1,
            head_dim: 256,
            dsa_head_dim: 128,
            dcp_size,
            max_context: 131_072,
            plan_kv_capacity_tokens: 524_288,
        })
        .unwrap();

        assert_eq!(layout.usable_virtual_blocks % dcp_size, 0);
        assert_eq!(
            layout.virtual_dummy_block as usize,
            layout.usable_virtual_blocks
        );
        assert_eq!(
            layout.phys_dummy_block as usize,
            layout.usable_virtual_blocks / dcp_size
        );
        assert_eq!(
            layout.phys_blocks,
            (layout.usable_virtual_blocks / dcp_size) + 1
        );
        // Capped cleanly to `plan_kv_capacity_tokens / block_size` (= 32768).
        assert_eq!(layout.usable_virtual_blocks, 32_768);
        assert!(layout.phys_blocks * layout.blk.bytes_per_phys_block <= 6 * GIB - 512 * MIB);
    }

    // When `plan_kv_capacity_tokens` is below `max_context`, the layout still honors `max_context`
    // as long as live VRAM has headroom.
    let ctx_floor = compute_dsa_kv_block_layout(DsaKvLayoutArgs {
        free_vram_bytes: 4 * GIB,
        safety_margin_bytes: 512 * MIB,
        kv_codec_kind: KvCodecKind::Fp8E4m3,
        num_dsa_layers: 8,
        has_mtp: false,
        block_size: 16,
        local_kv_heads: 1,
        head_dim: 256,
        dsa_head_dim: 128,
        dcp_size: 4,
        max_context: 65_536,
        plan_kv_capacity_tokens: 16_384,
    })
    .unwrap();
    assert_eq!(ctx_floor.usable_virtual_blocks, 4096);

    // Exhausted free VRAM below safety margin must fail cleanly instead of allocating 0 blocks.
    let oom = compute_dsa_kv_block_layout(DsaKvLayoutArgs {
        free_vram_bytes: 400 * MIB,
        safety_margin_bytes: 512 * MIB,
        kv_codec_kind: KvCodecKind::Fp8E4m3,
        num_dsa_layers: 8,
        has_mtp: true,
        block_size: 16,
        local_kv_heads: 1,
        head_dim: 256,
        dsa_head_dim: 128,
        dcp_size: 4,
        max_context: 65_536,
        plan_kv_capacity_tokens: 131_072,
    });
    assert!(oom.is_err());

    // Zero DSA layers + no MTP must never divide by zero.
    let zero_dsa = compute_dsa_kv_block_layout(DsaKvLayoutArgs {
        free_vram_bytes: 2 * GIB,
        safety_margin_bytes: 512 * MIB,
        kv_codec_kind: KvCodecKind::Fp16,
        num_dsa_layers: 0,
        has_mtp: false,
        block_size: 16,
        local_kv_heads: 1,
        head_dim: 256,
        dsa_head_dim: 128,
        dcp_size: 4,
        max_context: 4096,
        plan_kv_capacity_tokens: 0,
    })
    .unwrap();
    assert_eq!(zero_dsa.blk.bytes_per_phys_block, 0);
    assert_eq!(zero_dsa.usable_virtual_blocks, 256);
}

#[test]
fn dcp_ownership_and_idx_score_stride_invariants() {
    let usable = 64usize;
    let dcp = 4usize;
    for vb in 0..usable {
        let owners: Vec<(usize, usize)> = (0..dcp)
            .filter_map(|r| dcp_virtual_to_phys_block(vb, usable, dcp, r).map(|p| (r, p)))
            .collect();
        assert_eq!(owners, vec![(vb % dcp, vb / dcp)]);
    }
    // Dummy / out-of-range virtual block is never owned by any rank.
    for r in 0..dcp {
        assert_eq!(dcp_virtual_to_phys_block(usable, usable, dcp, r), None);
        assert_eq!(dcp_virtual_to_phys_block(usable + 7, usable, dcp, r), None);
    }

    // `idx_score_stride` is 64-aligned, full-width up to 256K, and `resolve_idx_active_stride_and_chunk`
    // guarantees ZERO silent truncation (`active_stride >= max_comp_len`) under 100% DCP skew up to 1M.
    const IDX_CHUNK_ROWS: usize = 64;
    for (max_kv, dcp_sz) in [
        (4096, 1),
        (4096, 4),
        (16_384, 4),
        (32_768, 4),
        (131_072, 4),
        (262_144, 4),
        (262_144, 8),
        (524_288, 4),
        (1_048_576, 4),
        (1_048_576, 8),
    ] {
        let stride = compute_idx_score_stride(max_kv, dcp_sz);
        assert_eq!(stride % 64, 0);
        assert!(stride <= max_kv);
        if dcp_sz == 1 || max_kv <= 262_144 {
            assert_eq!(stride, max_kv);
        } else {
            assert!(stride >= 262_144 && stride >= max_kv / dcp_sz);
        }
        let buf_elems = IDX_CHUNK_ROWS * stride;
        for probe_len in [1usize, 65, 16_385, max_kv / 2, max_kv] {
            let (active, chunk) =
                resolve_idx_active_stride_and_chunk(probe_len, 16, buf_elems, IDX_CHUNK_ROWS);
            assert!(
                active >= probe_len,
                "truncation for max_kv={max_kv} dcp={dcp_sz} probe={probe_len}: active={active}"
            );
            assert_eq!(active % 8, 0, "mcta_vec_ok requires 8-aligned score_stride");
            assert!((1..=IDX_CHUNK_ROWS).contains(&chunk));
            assert!(chunk * active <= buf_elems);
        }
    }
}

#[test]
fn validate_mistral5_config_requires_mqa1_kv_heads() {
    let mut cfg = ModelConfig::from_json_value(&json!({
        "architectures": ["Mistral5ForConditionalGeneration"],
        "model_type": "mistral5",
        "vocab_size": 262144,
        "hidden_size": 3072,
        "intermediate_size": 12288,
        "num_hidden_layers": 72,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "max_position_embeddings": 1048576,
        "partial_rotary_factor": 0.0,
        "hybrid_layer_pattern": OFFICIAL_NEMOCHONK_PATTERN,
        "linear_num_key_heads": 24,
        "linear_num_value_heads": 24,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "gdp_householder_rank": 3,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 4096,
        "shared_expert_intermediate_size": 4096,
        "moe_latent_dim": 768
    }))
    .unwrap();

    assert_eq!(validate_mistral5_config(&cfg, 4, 0).unwrap().len(), 40);
    for bad_kv in [0usize, 2, 4, 8] {
        cfg.num_key_value_heads = bad_kv;
        let err = validate_mistral5_config(&cfg, 4, 0).unwrap_err();
        assert!(
            err.to_string().contains("MQA-1"),
            "expected MQA-1 error for kv={bad_kv}, got: {err}"
        );
    }
}

#[test]
fn qpn8_qpn4_bytes_match_lm_head_quant_layout() {
    assert_eq!(qpn8_qpn4_bytes(0, 3072), (0, 0));
    assert_eq!(qpn8_qpn4_bytes(65_536, 100), (0, 0));
    let (q8, q4) = qpn8_qpn4_bytes(65_536, 3072);
    assert_eq!(q8, 65_536 * 3072 + (3072 / 128) * 65_536 * 2);
    assert_eq!(q4, (65_536 * 3072) / 2 + (3072 / 64) * 65_536 * 2);
}

#[test]
fn m8_packed_geom_covers_all_mistral5_tp4_trunk_and_lm_head_shapes() {
    // Very wide N >= 16384 (LM-Head): Tile=32, Warps=8.
    assert_eq!(pick_m8_geom(65_536, 3072), Some((32, 8)));
    // Trunk N > 1024 with K%256==0 (1-wave 80..290 CTAs): Tile=16, Warps=8.
    assert_eq!(pick_m8_geom(4640, 3072), Some((16, 8)));
    assert_eq!(pick_m8_geom(4752, 3072), Some((16, 8)));
    assert_eq!(pick_m8_geom(4096, 3072), Some((16, 8)));
    assert_eq!(pick_m8_geom(3072, 3072), Some((16, 8)));
    assert_eq!(pick_m8_geom(3072, 4096), Some((16, 8)));
    assert_eq!(pick_m8_geom(3072, 6144), Some((16, 8)));
    assert_eq!(pick_m8_geom(1680, 3072), Some((16, 8)));
    assert_eq!(pick_m8_geom(1280, 3072), Some((16, 8)));
    assert_eq!(pick_m8_geom(3072, 768), Some((16, 8)));
    assert_eq!(pick_m8_geom(3072, 1024), Some((16, 8)));
    assert_eq!(pick_m8_geom(3072, 1280), Some((16, 8)));
    // Small N <= 1024 with K%512==0 (shared_w1 128 CTAs, down_proj_rep 96, idx wq_b 64): (8, 8).
    assert_eq!(pick_m8_geom(1024, 3072), Some((8, 8)));
    assert_eq!(pick_m8_geom(768, 3072), Some((8, 8)));
    assert_eq!(pick_m8_geom(512, 3072), Some((8, 8)));
    // Narrow-K fallbacks: GDP o_proj [3072, 384] -> (32, 8), unfused up_proj [3072, 192] -> (32, 4).
    assert_eq!(pick_m8_geom(3072, 384), Some((32, 8)));
    assert_eq!(pick_m8_geom(3072, 192), Some((32, 4)));
    assert_eq!(pick_m8_geom(0, 3072), None);
}
