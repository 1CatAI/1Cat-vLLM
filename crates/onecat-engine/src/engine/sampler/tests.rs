// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for sampler bitmask & bias CSR packing.

use super::*;

#[test]
fn full_vocab_chunks_keep_absolute_row_offsets_and_skip_sparse_gaps() {
    let chunks =
        |runs: &[std::ops::Range<usize>]| spec::full_vocab_chunks(runs, 32).collect::<Vec<_>>();
    assert!(chunks(&[]).is_empty());
    assert_eq!(
        chunks(&[2..4, 6..71, 73..105]),
        [(2, 2), (6, 32), (38, 32), (70, 1), (73, 32)]
    );
}

struct TestBitmask(Vec<u32>);

impl TokenMaskProvider for TestBitmask {
    fn allowed_token_mask(&self, _prefix: &str, _vocab_size: usize) -> Option<Vec<u8>> {
        None
    }

    fn allowed_token_bitmask(&self, _prefix: &str, _vocab_size: usize) -> Option<Vec<u32>> {
        Some(self.0.clone())
    }
}

#[test]
fn bitmask_and_bias_csr_pack_exact() {
    let p: Arc<dyn TokenMaskProvider> = Arc::new(TestBitmask(vec![0b1011, 0b0100]));
    let masks = vec![Some((p, "a".to_string())), None];
    let (bits, idx) = build_bitmask_batch(&masks, 2, 64, 2);
    assert_eq!(idx, vec![0, -1]);
    assert_eq!(&bits[0..2], &[0b1011, 0b0100]);
    assert_eq!(&bits[2..4], &[0, 0]);

    let sp = SamplingParams {
        logit_bias: vec![(42, -3.5), (7, 0.0), (10, 2.0)],
        ..SamplingParams::default()
    };
    let bcsr = pack_bias_csr(&[sp, SamplingParams::default()]);
    assert_eq!(bcsr.offsets, vec![0, 2, 2]);
    assert_eq!(bcsr.ids, vec![42, 10]);
    assert_eq!(bcsr.vals, vec![-3.5, 2.0]);
}

struct MockSpecGrammar;

impl TokenMaskProvider for MockSpecGrammar {
    fn allowed_token_mask(&self, _prefix: &str, _vocab_size: usize) -> Option<Vec<u8>> {
        None
    }

    fn spec_verify_bitmasks(
        &self,
        prefix: &str,
        draft_tokens: &[i32],
        vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        assert_eq!(prefix, "{\"city\":\"");
        assert_eq!(draft_tokens, &[2, 5, 1]);
        let words = vocab_size.div_ceil(32);
        let mut r0 = vec![0u32; words];
        r0[0] = 1u32 << 2; // allows d_0 = 2
        let mut r1 = vec![0u32; words];
        r1[0] = 1u32 << 3; // disallows d_1 = 5 -> bit 5 == 0 -> prob 0.0 -> rejected!
        let r2 = vec![0u32; words]; // early-stopped all-zero mask
        let r3 = vec![0u32; words];
        Some(vec![Some(r0), Some(r1), Some(r2), Some(r3)])
    }
}

#[test]
fn spec_verify_bitmask_batch_packs_per_row_for_penalty_mask_desc() {
    let provider: Arc<dyn TokenMaskProvider> = Arc::new(MockSpecGrammar);
    let token_masks = vec![Some((provider, "{\"city\":\"".to_string())), None];
    // 2 sequences, verify_k = 4 (K = 3 drafts per sequence):
    let draft_tokens = vec![2, 5, 1, 9, 10, 11];
    let vocab_size = 64usize;
    let words = vocab_size.div_ceil(32);

    let (bitmask, row_idx) =
        build_spec_bitmask_batch(&token_masks, &draft_tokens, 2, 4, vocab_size, words);
    assert_eq!(bitmask.len(), 2 * 4 * words);
    assert_eq!(row_idx, vec![0, 1, 2, 3, -1, -1, -1, -1]);

    // Row 0 allows draft 2; row 1 allows token 3 and strictly masks disallowed draft 5 to 0.
    assert_eq!(&bitmask[0..2], &[1u32 << 2, 0]);
    assert_eq!(&bitmask[2..4], &[1u32 << 3, 0]);
    assert_eq!((bitmask[2] >> 5) & 1, 0);
    // Rows 2..4 (after grammar violation at j=1) are all-zero masks; unconstrained seq 1 rows are -1.
    assert_eq!(&bitmask[4..6], &[0, 0]);
    assert_eq!(&bitmask[6..8], &[0, 0]);

    let desc = OnecatPenaltyMaskDesc {
        num_rows: 8,
        local_vocab_size: 64,
        full_vocab_size: 64,
        num_seqs: 2,
        verify_k: 4,
        draft_row_stride: 3,
        grammar_bitmask: bitmask.as_ptr(),
        row_bitmask_indices: row_idx.as_ptr(),
        bitmask_words: words as i32,
        ..OnecatPenaltyMaskDesc::default()
    };
    assert_eq!(desc.num_rows, 8);
    assert_eq!(desc.verify_k, 4);
    assert_eq!(desc.bitmask_words, 2);
    assert!(!desc.grammar_bitmask.is_null());
    assert!(!desc.row_bitmask_indices.is_null());
}

#[test]
fn spec_top_logprobs_packing_and_row_temperature_expansion() {
    let sampling = vec![
        SamplingParams {
            temperature: 0.7,
            logprobs: true,
            top_logprobs: 2,
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: 0.0,
            logprobs: false,
            top_logprobs: 3, // top_logprobs > 0 alone must still produce TokenLogprobInfo
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: 0.5,
            logprobs: true,
            top_logprobs: 0,
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: 0.9,
            logprobs: false,
            top_logprobs: 0,
            ..SamplingParams::default()
        },
    ];
    let verify_k = 2usize;
    let temps = spec::expand_row_temperatures(&sampling, verify_k);
    assert_eq!(temps, vec![0.7, 0.7, 0.0, 0.0, 0.5, 0.5, 0.9, 0.9]);

    let max_top_lp = 3usize;
    let lp_vals = vec![-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8];
    let mut top_vals = vec![-9.0f32; 8 * max_top_lp];
    let mut top_ids = vec![-1i32; 8 * max_top_lp];
    // Row 0 (seq 0, j 0): 3 candidates, seq 0 requests top_logprobs = 2
    top_ids[0..3].copy_from_slice(&[10, 11, 12]);
    top_vals[0..3].copy_from_slice(&[-0.1, -1.5, -2.5]);
    // Row 1 (seq 0, j 1)
    top_ids[3..6].copy_from_slice(&[20, 21, 22]);
    top_vals[3..6].copy_from_slice(&[-0.2, -1.2, -3.0]);
    // Row 2 (seq 1, j 0): 2 valid + 1 padded (-1) candidate, seq 1 requests top_logprobs = 3
    top_ids[6..9].copy_from_slice(&[30, 31, -1]);
    top_vals[6..9].copy_from_slice(&[-0.3, -1.3, f32::NEG_INFINITY]);
    // Row 3 (seq 1, j 1)
    top_ids[9..12].copy_from_slice(&[40, 41, 42]);
    top_vals[9..12].copy_from_slice(&[-0.4, -1.4, -2.4]);

    let infos =
        spec::build_spec_logprob_infos(&sampling, verify_k, &lp_vals, &top_vals, &top_ids, 3);
    assert_eq!(infos.len(), 8);

    // Seq 0: trimmed to 2 top_logprobs per verify position
    let r0 = infos[0].as_ref().unwrap();
    assert_eq!(r0.logprob, -0.1);
    assert_eq!(r0.top_logprobs, vec![(10, -0.1), (11, -1.5)]);
    let r1 = infos[1].as_ref().unwrap();
    assert_eq!(r1.logprob, -0.2);
    assert_eq!(r1.top_logprobs, vec![(20, -0.2), (21, -1.2)]);

    // Seq 1: top_logprobs=3 filters out padded id == -1
    let r2 = infos[2].as_ref().unwrap();
    assert_eq!(r2.logprob, -0.3);
    assert_eq!(r2.top_logprobs, vec![(30, -0.3), (31, -1.3)]);
    let r3 = infos[3].as_ref().unwrap();
    assert_eq!(r3.logprob, -0.4);
    assert_eq!(r3.top_logprobs, vec![(40, -0.4), (41, -1.4), (42, -2.4)]);

    // Seq 2: logprobs=true, top_logprobs=0 -> empty top_logprobs vector
    let r4 = infos[4].as_ref().unwrap();
    assert_eq!(r4.logprob, -0.5);
    assert!(r4.top_logprobs.is_empty());

    // Seq 3: no logprobs requested -> None
    assert!(infos[6].is_none());
    assert!(infos[7].is_none());
}

#[test]
fn per_sequence_seeds_are_independent_of_batch_position_and_step0_exact() {
    // Step 0 preserves exact base seed; subsequent steps use collision-free golden-ratio mixing.
    assert_eq!(derive_seq_seed(42, 0), 42);
    assert_eq!(derive_seq_seed(0xCAFE_BABE, 0), 0xCAFE_BABE);
    assert_ne!(derive_seq_seed(42, 1), derive_seq_seed(43, 0));
    assert_ne!(derive_seq_seed(42, 1), derive_seq_seed(42, 2));

    let seeds_order1 = [
        derive_seq_seed(1001, 5),
        derive_seq_seed(2002, 0),
        derive_seq_seed(3003, 12),
    ];
    let seeds_order2 = [
        derive_seq_seed(3003, 12),
        derive_seq_seed(1001, 5),
        derive_seq_seed(2002, 0),
    ];
    assert_eq!(seeds_order1[0], seeds_order2[1]); // Seq A invariant to batch index
    assert_eq!(seeds_order1[1], seeds_order2[2]); // Seq B invariant
    assert_eq!(seeds_order1[2], seeds_order2[0]); // Seq C invariant
    assert_eq!(seeds_order1[1], 2002); // Step 0 exact base seed
    assert_ne!(seeds_order1[0], seeds_order1[1]);
    assert_ne!(seeds_order1[1], seeds_order1[2]);

    let params = [1001, 2002, 3003].map(|seed| SamplingParams {
        seed,
        ..SamplingParams::default()
    });
    let expanded = spec::expand_spec_row_seeds(&params, &seeds_order1, 3);
    assert_eq!(
        expanded,
        vec![
            seeds_order1[0],
            derive_seq_seed(1001, 6),
            derive_seq_seed(1001, 7),
            seeds_order1[1],
            derive_seq_seed(2002, 1),
            derive_seq_seed(2002, 2),
            seeds_order1[2],
            derive_seq_seed(3003, 13),
            derive_seq_seed(3003, 14),
        ]
    );
}

#[test]
fn topk_gt_64_routes_to_full_vocab_with_min_p_seeds_and_logprobs_parity() {
    let sampling = vec![
        SamplingParams {
            temperature: 0.8,
            top_k: 128,
            min_p: 0.15,
            seed: 101,
            logprobs: true,
            top_logprobs: 2,
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: 0.0,
            top_k: 128,
            min_p: 0.0,
            seed: 202,
            logprobs: false,
            top_logprobs: 0,
            ..SamplingParams::default()
        },
    ];
    let min_ps = [0.15f32, 0.0];
    let seeds = [
        derive_seq_seed(sampling[0].seed, 3),
        derive_seq_seed(sampling[1].seed, 0),
    ];
    assert!(validate_seeds(&sampling, &seeds, 2).is_ok());
    assert!(validate_seeds(&sampling, &seeds[..1], 2).is_err());
    assert!(validate_seeds(&sampling[..1], &seeds, 2).is_err());
    let mut out_lp = [0.0f32; 2];
    let mut out_tlp_v = [0.0f32; 4];
    let mut out_tlp_i = [-1i32; 4];
    let desc = OnecatSampleDesc {
        batch_size: 2,
        vocab_size: 512,
        seed: 0,
        step_offset: 0,
        min_ps: min_ps.as_ptr(),
        seeds: seeds.as_ptr(),
        out_token_logprobs: out_lp.as_mut_ptr(),
        out_top_logprob_vals: out_tlp_v.as_mut_ptr(),
        out_top_logprob_ids: out_tlp_i.as_mut_ptr(),
        top_logprobs_n: 2,
        ..OnecatSampleDesc::default()
    };
    assert!(!desc.min_ps.is_null());
    assert!(!desc.seeds.is_null());
    assert!(!desc.out_token_logprobs.is_null());
    assert!(!desc.out_top_logprob_vals.is_null());
    assert!(!desc.out_top_logprob_ids.is_null());
    assert_eq!(desc.top_logprobs_n, 2);

    let infos = build_standard_logprob_infos(
        &sampling,
        &[-0.25, -0.5],
        &[-0.25, -1.75, -0.5, -2.0],
        &[10, 11, 20, -1],
        2,
    );
    assert_eq!(infos.len(), 2);
    let lp0 = infos[0].as_ref().unwrap();
    assert_eq!(lp0.logprob, -0.25);
    assert_eq!(lp0.top_logprobs, vec![(10, -0.25), (11, -1.75)]);
    assert!(infos[1].is_none());
}

#[test]
fn spec_rejection_matching_and_per_position_seeds_exact() {
    // 3 sequences, K=3 (verify_k=4):
    //   seq 0: all 3 drafts match [10, 20, 30] -> bonus token 40 -> count 4
    //   seq 1: draft 0 matches (50), draft 1 mismatches (99 != 60) -> count 2
    //   seq 2: draft 0 mismatches (88 != 70) -> count 1
    let drafts = [10, 20, 30, 50, 60, 70, 70, 71, 72];
    let sampled = [10, 20, 30, 40, 50, 99, 70, 71, 88, 71, 72, 73];
    let (counts, out) = spec::match_spec_samples(&drafts, &sampled, 3, 4);
    assert_eq!(counts, vec![4, 2, 1]);
    assert_eq!(&out[0..4], &[10, 20, 30, 40]);
    assert_eq!(&out[4..6], &[50, 99]);
    assert_eq!(out[8], 88);

    // Per-position seeds: j=0 preserves exact seq seed, all positions distinct & batch-invariant.
    let params = [1001, 2002].map(|seed| SamplingParams {
        seed,
        ..SamplingParams::default()
    });
    let s1 = spec::expand_spec_row_seeds(&params, &[1001, 2002], 4);
    let reversed = [params[1].clone(), params[0].clone()];
    let s2 = spec::expand_spec_row_seeds(&reversed, &[2002, 1001], 4);
    assert_eq!(s1[0], 1001);
    assert_eq!(s1[4], 2002);
    assert_eq!(&s1[0..4], &s2[4..8]);
    assert_eq!(&s1[4..8], &s2[0..4]);
    assert_ne!(s1[0], s1[1]);
    assert_ne!(s1[1], s1[2]);
    assert_ne!(s1[2], s1[3]);

    // Decode starts after the first sampled token. Varying the draft width
    // or splitting a round must give the same draws at absolute positions.
    for start in [1, 2, 4, 65535] {
        let seeds = params.each_ref().map(|p| derive_seq_seed(p.seed, start));
        let rows = spec::expand_spec_row_seeds(&params, &seeds, 8);
        for (p, chunk) in params.iter().zip(rows.chunks_exact(8)) {
            for (j, &seed) in chunk.iter().enumerate() {
                assert_eq!(seed, derive_seq_seed(p.seed, start + j as u64));
            }
        }
    }

    let sampling = [
        SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 128,
            min_p: 0.05,
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 40,
            min_p: 0.0,
            ..SamplingParams::default()
        },
    ];
    assert_eq!(
        spec::expand_row_i32(&sampling, 2, |p| p.top_k),
        vec![128, 128, 40, 40]
    );
    assert_eq!(
        spec::expand_row_f32(&sampling, 2, |p| p.min_p),
        vec![0.05, 0.05, 0.0, 0.0]
    );
}

#[test]
fn pack_staged_row_params_matches_expanded_arrays_and_alignments() {
    let sampling = [
        SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: -1,
            min_p: 0.005,
            seed: 0xDEAD_BEEF_CAFE_BABE,
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 40,
            min_p: 0.0,
            seed: 0x0123_4567_89AB_CDEF,
            ..SamplingParams::default()
        },
    ];
    let seq_seeds = [
        derive_seq_seed(sampling[0].seed, 7),
        derive_seq_seed(sampling[1].seed, 0),
    ];

    for vk in [1usize, 4] {
        let rows = sampling.len() * vk;
        let mut buf = vec![0u32; rows * 6];
        let off = spec::pack_staged_row_params(&sampling, &seq_seeds, vk, &mut buf).unwrap();
        assert_eq!(off.seeds, 0);
        assert_eq!(off.temps, rows * 8);
        assert_eq!(off.top_ps, rows * 12);
        assert_eq!(off.top_ks, rows * 16);
        assert_eq!(off.min_ps, rows * 20);
        assert_eq!(off.total_u32s, rows * 6);
        assert!(off.seeds.is_multiple_of(8));
        assert!(off.temps.is_multiple_of(4));
        assert!(off.top_ps.is_multiple_of(4));
        assert!(off.top_ks.is_multiple_of(4));
        assert!(off.min_ps.is_multiple_of(4));

        let exp_seeds = spec::expand_spec_row_seeds(&sampling, &seq_seeds, vk);
        let exp_temps = spec::expand_row_temperatures(&sampling, vk);
        let exp_top_ps = spec::expand_row_f32(&sampling, vk, |p| p.top_p);
        let exp_top_ks = spec::expand_row_i32(&sampling, vk, |p| p.top_k);
        let exp_min_ps = spec::expand_row_f32(&sampling, vk, |p| p.min_p);

        for r in 0..rows {
            let b0 = buf[2 * r].to_ne_bytes();
            let b1 = buf[2 * r + 1].to_ne_bytes();
            let bytes = [b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]];
            assert_eq!(u64::from_ne_bytes(bytes), exp_seeds[r]);
            assert_eq!(f32::from_bits(buf[off.temps / 4 + r]), exp_temps[r]);
            assert_eq!(f32::from_bits(buf[off.top_ps / 4 + r]), exp_top_ps[r]);
            assert_eq!(buf[off.top_ks / 4 + r] as i32, exp_top_ks[r]);
            assert_eq!(f32::from_bits(buf[off.min_ps / 4 + r]), exp_min_ps[r]);
        }
    }

    let mut tiny = vec![0u32; 5];
    let mut ok = vec![0u32; 24];
    assert!(spec::pack_staged_row_params(&sampling, &seq_seeds, 1, &mut tiny).is_err());
    assert!(spec::pack_staged_row_params(&sampling, &seq_seeds[..1], 1, &mut ok).is_err());
}
