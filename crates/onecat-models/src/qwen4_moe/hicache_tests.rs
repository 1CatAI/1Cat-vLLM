// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for Qwen4-MoE L2 CPU HiCache recurrent & KV-indexer layouts.

use super::*;

fn assert_contiguous_segments(segments: &[(usize, usize)], expected_total: usize) {
    let mut cursor = 0usize;
    for &(offset, len) in segments {
        assert_eq!(offset, cursor, "gap or overlap in host slot layout");
        cursor += len;
    }
    assert_eq!(cursor, expected_total);
}

#[test]
fn qwen4_recurrent_layout_gdn_only_matches_gdn_pool_bytes() {
    let gdn_bytes = 30 * (2048 * 3 * 2 + 8 * 128 * 128 * 4);
    let layout = Qwen4RecurrentHostLayout::new(gdn_bytes, false, 10, 1024, false, 147_456);
    assert_eq!(layout.gdn_bytes, gdn_bytes);
    assert_eq!(layout.qsa_num_layers, 0);
    assert_eq!(layout.qsa_rings_bytes, 0);
    assert_eq!(layout.ple_conv_bytes, 0);
    assert_eq!(layout.ple_ngram_bytes, 0);
    assert_eq!(layout.total_bytes, gdn_bytes);
    assert_contiguous_segments(
        &[
            (0, layout.gdn_bytes),
            (layout.qsa_rings_offset, layout.qsa_rings_bytes),
            (layout.ple_conv_offset, layout.ple_conv_bytes),
            (layout.ple_ngram_offset, layout.ple_ngram_bytes),
        ],
        layout.total_bytes,
    );
}

#[test]
fn qwen4_recurrent_layout_gdn_plus_qsa_has_zero_overlap() {
    let gdn_bytes = 30 * (2048 * 3 * 2 + 8 * 128 * 128 * 4);
    let qsa_ring_slot_bytes = 4 * 128 * 2;
    let layout =
        Qwen4RecurrentHostLayout::new(gdn_bytes, true, 10, qsa_ring_slot_bytes, false, 147_456);
    assert_eq!(layout.qsa_num_layers, 10);
    assert_eq!(layout.qsa_rings_offset, gdn_bytes);
    assert_eq!(layout.qsa_rings_bytes, 10 * 1024);
    assert_eq!(layout.ple_conv_offset, gdn_bytes + 10 * 1024);
    assert_eq!(layout.ple_conv_bytes, 0);
    assert_eq!(layout.ple_ngram_bytes, 0);
    assert_eq!(layout.total_bytes, gdn_bytes + 10 * 1024);
    assert_contiguous_segments(
        &[
            (0, layout.gdn_bytes),
            (layout.qsa_rings_offset, layout.qsa_rings_bytes),
            (layout.ple_conv_offset, layout.ple_conv_bytes),
            (layout.ple_ngram_offset, layout.ple_ngram_bytes),
        ],
        layout.total_bytes,
    );
}

#[test]
fn qwen4_recurrent_layout_gdn_plus_qsa_plus_ple_full_packing() {
    let gdn_bytes = 30 * (2048 * 3 * 2 + 8 * 128 * 128 * 4);
    let qsa_ring_slot_bytes = 4 * 128 * 2;
    let ple_conv_slot_bytes = 8192 * 9 * 2;
    let layout = Qwen4RecurrentHostLayout::new(
        gdn_bytes,
        true,
        10,
        qsa_ring_slot_bytes,
        true,
        ple_conv_slot_bytes,
    );
    assert_eq!(layout.qsa_rings_offset, gdn_bytes);
    assert_eq!(layout.qsa_rings_bytes, 10_240);
    assert_eq!(layout.ple_conv_offset, gdn_bytes + 10_240);
    assert_eq!(layout.ple_conv_bytes, 147_456);
    assert_eq!(layout.ple_ngram_offset, gdn_bytes + 10_240 + 147_456);
    assert_eq!(layout.ple_ngram_bytes, 16);
    assert_eq!(layout.total_bytes, gdn_bytes + 10_240 + 147_456 + 16);
    assert_contiguous_segments(
        &[
            (0, layout.gdn_bytes),
            (layout.qsa_rings_offset, layout.qsa_rings_bytes),
            (layout.ple_conv_offset, layout.ple_conv_bytes),
            (layout.ple_ngram_offset, layout.ple_ngram_bytes),
        ],
        layout.total_bytes,
    );
}

#[test]
fn qwen4_recurrent_layout_gdn_plus_ple_and_empty_edge_cases() {
    let ple_only = Qwen4RecurrentHostLayout::new(4096, false, 4, 1024, true, 2048 * 9 * 2);
    assert_eq!(ple_only.qsa_rings_bytes, 0);
    assert_eq!(ple_only.ple_conv_offset, 4096);
    assert_eq!(ple_only.ple_ngram_offset, 4096 + 2048 * 9 * 2);
    assert_eq!(ple_only.ple_ngram_bytes, 16);
    assert_eq!(ple_only.total_bytes, 4096 + 2048 * 9 * 2 + 16);
    assert_contiguous_segments(
        &[
            (0, ple_only.gdn_bytes),
            (ple_only.qsa_rings_offset, ple_only.qsa_rings_bytes),
            (ple_only.ple_conv_offset, ple_only.ple_conv_bytes),
            (ple_only.ple_ngram_offset, ple_only.ple_ngram_bytes),
        ],
        ple_only.total_bytes,
    );

    let empty = Qwen4RecurrentHostLayout::new(0, false, 0, 0, false, 0);
    assert_eq!(empty.total_bytes, 0);
}

#[test]
fn qwen4_kv_block_layout_handles_qsa_k_idx_caches() {
    let kv_arena_bytes = 10 * 2 * 16 * 256 * 2;
    let plain = Qwen4KvBlockHostLayout::new(kv_arena_bytes, false, 10, 4, 128);
    assert_eq!(plain.qsa_idx_bytes, 0);
    assert_eq!(plain.total_bytes, kv_arena_bytes);

    let with_qsa = Qwen4KvBlockHostLayout::new(kv_arena_bytes, true, 10, 4, 128);
    assert_eq!(with_qsa.qsa_idx_offset, kv_arena_bytes);
    assert_eq!(with_qsa.qsa_idx_block_bytes, 1024);
    assert_eq!(with_qsa.qsa_idx_bytes, 10_240);
    assert_eq!(with_qsa.total_bytes, kv_arena_bytes + 10_240);
    assert_contiguous_segments(
        &[
            (0, with_qsa.kv_arena_bytes),
            (with_qsa.qsa_idx_offset, with_qsa.qsa_idx_bytes),
        ],
        with_qsa.total_bytes,
    );
}

#[test]
fn qwen4_ple_ngram_ctx_host_roundtrip_preserves_neighbors_and_unaligned_offsets() {
    let layout = Qwen4RecurrentHostLayout::new(37, true, 2, 14, true, 19);
    assert_eq!(layout.ple_ngram_offset, 37 + 28 + 19);
    assert_eq!(layout.total_bytes, 37 + 28 + 19 + 16);

    let mut host_buf = vec![0xA5u8; layout.total_bytes + 8];
    let ctx_in = [151_645i64, -7i64];
    write_ngram_ctx_to_host(
        HostMutPtr::from_mut_slice(&mut host_buf),
        layout.ple_ngram_offset,
        ctx_in,
    );
    assert!(
        host_buf[..layout.ple_ngram_offset]
            .iter()
            .all(|&b| b == 0xA5)
    );
    assert!(host_buf[layout.total_bytes..].iter().all(|&b| b == 0xA5));

    let ctx_out = read_ngram_ctx_from_host(HostPtr::from_slice(&host_buf), layout.ple_ngram_offset)
        .expect("valid host ngram_ctx roundtrip");
    assert_eq!(ctx_out, ctx_in);

    assert!(decode_ngram_ctx(&[0u8; 15]).is_err());
    assert!(read_ngram_ctx_from_host(HostPtr::null(), 0).is_err());
}
