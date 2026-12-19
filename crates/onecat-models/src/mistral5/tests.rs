// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for Mistral 5 (NemoChonk) block topology & DCP/KV sizing math.

use onecat_ops::OnecatKvCodec;
use onecat_plan::{KvCodecKind, ModelConfig};
use serde_json::json;

use super::buffers::{
    DsaKvLayoutArgs, IDX_SCORE_BUF_BASE_ROWS, IDX_SCORE_CHUNK_ROWS, compute_dsa_kv_block_layout,
    compute_idx_score_stride, dcp_virtual_to_phys_block, dsa_kv_per_block_bytes,
    resolve_dsa_kv_codec,
};
use super::dsa::resolve_idx_active_stride_and_chunk;
use super::m8_pack::{M8_PACKED_MAX_TOKENS, pick_m8_geom};
use super::moe::{can_fuse_route_sum_ar, can_fuse_router_plan, moe_normed_scratch_bytes};
use super::types::{build_mistral5_blocks, compute_bt_row_delta, trim_trailing_neg_one};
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
    // guarantees ZERO silent truncation (`active_stride >= max_comp_len`) under 100% DCP skew up to 1M
    // while expanding prefill chunks up to `IDX_SCORE_CHUNK_ROWS = 256` at <=128K context.
    assert_eq!(IDX_SCORE_BUF_BASE_ROWS, 64);
    assert_eq!(IDX_SCORE_CHUNK_ROWS, 256);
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
        let (buf_elems, max_c) = (IDX_SCORE_BUF_BASE_ROWS * stride, IDX_SCORE_CHUNK_ROWS);
        for probe_len in [1usize, 65, 16_385, max_kv / 2, max_kv] {
            let (active, chunk) =
                resolve_idx_active_stride_and_chunk(probe_len, 16, buf_elems, max_c);
            assert!(
                active >= probe_len,
                "truncation for max_kv={max_kv} dcp={dcp_sz} probe={probe_len}: active={active}"
            );
            assert_eq!(active % 8, 0, "mcta_vec_ok requires 8-aligned score_stride");
            assert!((1..=IDX_SCORE_CHUNK_ROWS).contains(&chunk));
            assert!(chunk * active <= buf_elems);
        }
    }
    // Verify 4x prefill chunk expansion (256 rows) at 32K..=128K on 1M DCP=4.
    let buf_1m_dcp4 = IDX_SCORE_BUF_BASE_ROWS * compute_idx_score_stride(1_048_576, 4);
    for (ctx, exp_chunk) in [
        (32_768usize, 256usize),
        (65_536, 256),
        (131_072, 256),
        (262_144, 128),
        (524_288, 64),
        (1_048_576, 32),
    ] {
        let (active, chunk) =
            resolve_idx_active_stride_and_chunk(ctx, 16, buf_1m_dcp4, IDX_SCORE_CHUNK_ROWS);
        assert_eq!(active, ctx);
        assert_eq!(chunk, exp_chunk);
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

#[test]
fn concurrent_m32_m8_and_moe_fusion_guards_and_scratch_sizing() {
    assert_eq!(M8_PACKED_MAX_TOKENS, 32);

    // Fused router + route plan covers M=1..=64 (C=1..=16 verify) for 512E top-10.
    assert!(!can_fuse_router_plan(0, 512, 10));
    for m in 1..=64 {
        assert!(can_fuse_router_plan(m, 512, 10), "router M={m}");
    }
    assert!(can_fuse_router_plan(40, 512, 16));
    assert!(!can_fuse_router_plan(65, 512, 10));
    assert!(!can_fuse_router_plan(64, 513, 10));
    assert!(!can_fuse_router_plan(32, 512, 17));

    // `d_moe_normed` must always hold 64 * top_k * latent * 4 bytes even when max_step_tokens=512.
    let b_512 = moe_normed_scratch_bytes(512, 10, 768);
    assert_eq!(b_512, 64 * 10 * 768 * 4);
    assert_eq!(moe_normed_scratch_bytes(2048, 10, 768), 2048 * 768 * 2);

    // Fused route-sum + 1-stage NVLink AR covers M=1..=64 cleanly.
    assert!(!can_fuse_route_sum_ar(false, 16, 10, 768, b_512));
    assert!(!can_fuse_route_sum_ar(true, 0, 10, 768, b_512));
    for m in 1..=64 {
        assert!(
            can_fuse_route_sum_ar(true, m, 10, 768, b_512),
            "expected fused route_sum_ar at M={m}"
        );
    }
    assert!(!can_fuse_route_sum_ar(true, 65, 10, 768, b_512 * 2));
    assert!(!can_fuse_route_sum_ar(true, 64, 10, 768, b_512 - 1));
}

#[test]
fn delta_block_table_upload_preserves_full_row_invariant() {
    const DST_STRIDE: usize = 256;
    struct SimRow {
        gpu: Vec<i32>,
        shadow: Vec<i32>,
        valid: bool,
        dirty: usize,
    }
    impl SimRow {
        fn apply(&mut self, raw: &[i32]) -> (usize, usize) {
            let trimmed = trim_trailing_neg_one(raw);
            let prev = self.valid.then_some(self.shadow.as_slice());
            let (s, e) = compute_bt_row_delta(prev, self.dirty, trimmed, DST_STRIDE);
            for (off, dst) in self.gpu[s..e].iter_mut().enumerate() {
                *dst = trimmed.get(s + off).copied().unwrap_or(-1);
            }
            self.shadow.clear();
            self.shadow.extend_from_slice(trimmed);
            self.valid = true;
            self.dirty = trimmed.len();
            let mut expected = vec![-1i32; DST_STRIDE];
            expected[..trimmed.len()].copy_from_slice(trimmed);
            assert_eq!(self.gpu, expected);
            (s, e)
        }
    }

    let mut sim = SimRow {
        gpu: vec![-1i32; DST_STRIDE],
        shadow: Vec::new(),
        valid: false,
        dirty: 0,
    };

    // 1. Initial upload of 66 active blocks (padded with -1s on host) -> uploads [0..66).
    let mut r66: Vec<i32> = (10..76).collect();
    r66.extend_from_slice(&[-1, -1, -1]);
    assert_eq!(sim.apply(&r66), (0, 66));
    // 2. Identical next round -> zero DMA!
    assert_eq!(sim.apply(&r66), (0, 0));
    // 3. Append 1 new block -> 4-byte delta DMA [66..67)!
    let mut r67: Vec<i32> = (10..77).collect();
    r67.push(-1);
    assert_eq!(sim.apply(&r67), (66, 67));
    // 4. Shrink sequence to 20 blocks -> clears [20..67) with -1 tail!
    let r20: Vec<i32> = (10..30).collect();
    assert_eq!(sim.apply(&r20), (20, 67));
    // 5. Switch slot to dummy block -> clears [1..20) and writes col 0; repeat is 0-byte DMA.
    assert_eq!(sim.apply(&[999]), (0, 20));
    assert_eq!(sim.apply(&[999]), (0, 0));
    // 6. Simulate flat prefill write dirtying [0..150) and invalidating shadow -> restores all -1s.
    sim.gpu[..150].fill(42);
    sim.valid = false;
    sim.dirty = 150;
    let r10: Vec<i32> = (0..10).collect();
    assert_eq!(sim.apply(&r10), (0, 150));
    assert_eq!(sim.dirty, 10);
}
