// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-CPU Packing Helpers for PP Stage 3 Logit Bias, Bitmasks & Logprobs.

use crate::request::TokenLogprobInfo;

use super::wire::PpStepWire;

pub(super) struct BiasCsr {
    pub(super) offsets: Vec<i32>,
    pub(super) ids: Vec<i32>,
    pub(super) vals: Vec<f32>,
}

/// Packs sparse per-sequence `logit_bias` pairs into CSR layout matching
/// `onecat_apply_penalties_and_mask_fp16` (`engine/sampler/mod.rs::pack_bias_csr`).
pub(super) fn pack_pp_bias_csr(logit_bias: &[Vec<(i32, f32)>], num_seqs: usize) -> BiasCsr {
    if !logit_bias.iter().any(|b| !b.is_empty()) {
        return BiasCsr {
            offsets: Vec::new(),
            ids: Vec::new(),
            vals: Vec::new(),
        };
    }
    let mut offsets = Vec::with_capacity(num_seqs + 1);
    let mut ids = Vec::new();
    let mut vals = Vec::new();
    offsets.push(0);
    for s in 0..num_seqs {
        if let Some(entries) = logit_bias.get(s) {
            for &(tok, bias) in entries {
                if tok >= 0 && bias != 0.0 {
                    ids.push(tok);
                    vals.push(bias);
                }
            }
        }
        offsets.push(ids.len() as i32);
    }
    BiasCsr { offsets, ids, vals }
}

pub(super) struct PackedBitmaskBatch {
    pub(super) words: Vec<u32>,
    pub(super) row_indices: Vec<i32>,
    pub(super) num_masked_rows: usize,
    pub(super) bitmask_words: usize,
}

/// Packs active per-sequence compact `u32` grammar bitmasks with an indirection table
/// `row_indices` (`-1` = unconstrained, `0..num_masked_rows` = row into `words`).
/// For speculative verify (`verify_k > 1`), constrains row `s * verify_k + 0` so defensive
/// 1-token fallback (`clamp_masked_verify_counts`) always enforces the exact mask.
pub(super) fn pack_pp_bitmask_batch(
    bitmasks: &[Option<Vec<u32>>],
    num_seqs: usize,
    verify_k: usize,
    vocab_size: usize,
) -> PackedBitmaskBatch {
    let bitmask_words = vocab_size.div_ceil(32).max(1);
    if !bitmasks.iter().any(Option::is_some) {
        return PackedBitmaskBatch {
            words: Vec::new(),
            row_indices: Vec::new(),
            num_masked_rows: 0,
            bitmask_words,
        };
    }
    let vk = verify_k.max(1);
    let total_rows = num_seqs * vk;
    let mut row_indices = vec![-1i32; total_rows];
    let mut words = Vec::new();
    let mut num_masked_rows = 0usize;
    for s in 0..num_seqs {
        if let Some(Some(bits)) = bitmasks.get(s) {
            let mask_idx = num_masked_rows as i32;
            let base = words.len();
            words.resize(base + bitmask_words, 0u32);
            let copy_n = bits.len().min(bitmask_words);
            words[base..base + copy_n].copy_from_slice(&bits[..copy_n]);
            row_indices[s * vk] = mask_idx;
            num_masked_rows += 1;
        }
    }
    PackedBitmaskBatch {
        words,
        row_indices,
        num_masked_rows,
        bitmask_words,
    }
}

/// Defensive fallback: if any sequence carrying an active single-step `token_mask_bitmasks`
/// entry reaches speculative verify, clamp its accepted count to 1 (masked position 0 only).
pub(super) fn clamp_masked_verify_counts(step: &PpStepWire, counts: &mut [i32]) {
    for (s, cnt) in counts.iter_mut().enumerate() {
        if step.token_mask_bitmasks.get(s).is_some_and(Option::is_some) {
            *cnt = 1;
        }
    }
}

/// Expands per-sequence temperatures `[num_seqs]` into per-verify-row `[num_seqs * verify_k]`
/// layout expected by `onecat_tp_merge_topk_and_sample`.
pub(super) fn expand_row_temperatures(temps: &[f32], verify_k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(temps.len().saturating_mul(verify_k));
    for &t in temps {
        for _ in 0..verify_k {
            out.push(t);
        }
    }
    out
}

/// Assembles per-sequence `Option<TokenLogprobInfo>` from Stage 3 GPU sparse Top-K outputs
/// for a standard 1-token prefill/decode step (matching `engine/sampler/mod.rs`).
pub(super) fn build_standard_logprobs(
    step: &PpStepWire,
    b: usize,
    lp_vals: &[f32],
    top_vals: &[f32],
    top_ids: &[i32],
    max_top_lp: usize,
) -> Vec<Option<TokenLogprobInfo>> {
    (0..b)
        .map(|i| {
            let want = step.want_logprobs.get(i).copied().unwrap_or(false);
            let top_k = step.top_logprobs.get(i).copied().unwrap_or(0);
            if !want && top_k == 0 {
                return None;
            }
            let take_n = top_k.min(max_top_lp);
            let mut tops = Vec::with_capacity(take_n);
            if take_n > 0 && max_top_lp > 0 {
                let base = i * max_top_lp;
                for j in 0..take_n {
                    let id = top_ids[base + j];
                    if id >= 0 {
                        tops.push((id, top_vals[base + j]));
                    }
                }
            }
            Some(TokenLogprobInfo {
                logprob: lp_vals[i],
                top_logprobs: tops,
            })
        })
        .collect()
}

/// Assembles accepted-token `Option<TokenLogprobInfo>` entries aligned 1:1 with the packed
/// `accepted_tokens` vector returned by `StageStepReply::Verify6Dspark`.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_verify_accepted_logprobs(
    step: &PpStepWire,
    b: usize,
    verify_k: usize,
    counts: &[i32],
    lp_vals: &[f32],
    top_vals: &[f32],
    top_ids: &[i32],
    max_top_lp: usize,
) -> Vec<Option<TokenLogprobInfo>> {
    let vk = verify_k.max(1);
    let mut out = Vec::with_capacity(b * vk);
    for (s, &raw_cnt) in counts.iter().enumerate().take(b) {
        let cnt = (raw_cnt as usize).clamp(1, vk);
        let want = step.want_logprobs.get(s).copied().unwrap_or(false);
        let top_k = step.top_logprobs.get(s).copied().unwrap_or(0);
        let req_lp = want || top_k > 0;
        let take_n = top_k.min(max_top_lp);
        for j in 0..cnt {
            if !req_lp {
                out.push(None);
                continue;
            }
            let row = s * vk + j;
            let mut tops = Vec::with_capacity(take_n);
            if take_n > 0 && max_top_lp > 0 {
                let base = row * max_top_lp;
                for m in 0..take_n {
                    let id = top_ids[base + m];
                    if id >= 0 {
                        tops.push((id, top_vals[base + m]));
                    }
                }
            }
            out.push(Some(TokenLogprobInfo {
                logprob: lp_vals[row],
                top_logprobs: tops,
            }));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use onecat_models::StepInput;

    use super::*;

    fn dummy_step_for_pack(num_seqs: usize) -> PpStepWire {
        PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids: vec![1; num_seqs],
                positions: vec![0; num_seqs],
                slot_mapping: Vec::new(),
                block_table: vec![0; num_seqs],
                max_blocks_per_seq: 1,
                seq_lens: vec![1; num_seqs],
                query_start_loc: (0..=num_seqs).map(|i| i as i32).collect(),
                state_slots: (0..num_seqs).map(|i| i as i32).collect(),
                reset_state_slots: Vec::new(),
                logit_token_indices: (0..num_seqs).map(|i| i as i32).collect(),
                num_seqs: num_seqs as i32,
                num_tokens: num_seqs as i32,
                max_q_len: 1,
                max_kv_len: 1,
                is_pure_decode: true,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
            },
            graph_bucket: None,
            temperatures: Vec::new(),
            top_ps: Vec::new(),
            top_ks: Vec::new(),
            min_ps: Vec::new(),
            repetition_penalties: Vec::new(),
            presence_penalties: Vec::new(),
            frequency_penalties: Vec::new(),
            logit_bias: Vec::new(),
            token_mask_bitmasks: Vec::new(),
            want_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            penalty_history_seeds: Vec::new(),
            all_greedy: true,
            seeds: vec![42; num_seqs],
            step_offset: 1,
        }
    }

    #[test]
    fn stage_step_pack_bias_bitmask_and_logprobs_parity() {
        let bcsr = pack_pp_bias_csr(
            &[vec![(42, -3.5), (7, 0.0), (-1, 5.0), (10, 2.0)], Vec::new()],
            2,
        );
        assert_eq!(bcsr.offsets, vec![0, 2, 2]);
        assert_eq!(bcsr.ids, vec![42, 10]);
        assert_eq!(bcsr.vals, vec![-3.5, 2.0]);
        assert!(pack_pp_bias_csr(&[], 2).ids.is_empty());

        let masks = vec![Some(vec![0b1011]), None, Some(vec![0b0100, 0b0010])];
        let std_bm = pack_pp_bitmask_batch(&masks, 3, 1, 64);
        assert_eq!(std_bm.bitmask_words, 2);
        assert_eq!(std_bm.num_masked_rows, 2);
        assert_eq!(std_bm.row_indices, vec![0, -1, 1]);
        assert_eq!(std_bm.words, vec![0b1011, 0, 0b0100, 0b0010]);

        let ver_bm = pack_pp_bitmask_batch(&masks, 3, 3, 64);
        assert_eq!(ver_bm.row_indices, vec![0, -1, -1, -1, -1, -1, 1, -1, -1]);

        let mut step = dummy_step_for_pack(3);
        step.token_mask_bitmasks = masks;
        step.want_logprobs = vec![true, false, false];
        step.top_logprobs = vec![2, 0, 1];

        let mut counts = vec![4, 5, 3];
        clamp_masked_verify_counts(&step, &mut counts);
        assert_eq!(counts, vec![1, 5, 1]);

        assert_eq!(
            expand_row_temperatures(&[0.5, 0.0], 3),
            vec![0.5, 0.5, 0.5, 0.0, 0.0, 0.0]
        );

        let std_lps = build_standard_logprobs(
            &step,
            3,
            &[-0.1, -0.2, -0.3],
            &[-0.1, -1.1, -0.2, -1.2, -0.3, -1.3],
            &[10, 11, 20, 21, 30, -1],
            2,
        );
        assert_eq!(
            std_lps[0].as_ref().unwrap().top_logprobs,
            vec![(10, -0.1), (11, -1.1)]
        );
        assert!(std_lps[1].is_none());
        assert_eq!(std_lps[2].as_ref().unwrap().top_logprobs, vec![(30, -0.3)]);

        let ver_lps = build_verify_accepted_logprobs(
            &step,
            3,
            2,
            &[1, 2, 1],
            &[-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
            &[
                -0.1, -1.0, -0.2, -2.0, -0.3, -3.0, -0.4, -4.0, -0.5, -5.0, -0.6, -6.0,
            ],
            &[10, 11, 12, 13, 20, 21, 22, 23, 30, -1, 32, 33],
            2,
        );
        assert_eq!(ver_lps.len(), 4);
        assert_eq!(ver_lps[0].as_ref().unwrap().logprob, -0.1);
        assert!(ver_lps[1].is_none());
        assert!(ver_lps[2].is_none());
        assert_eq!(ver_lps[3].as_ref().unwrap().top_logprobs, vec![(30, -0.5)]);
    }

    #[test]
    fn shortlist_classification_and_slot_penalty_history_isolation() {
        use crate::engine::sampler::{Shortlist, shortlist_for};
        use crate::pp_worker::wire::SlotPenaltyHistory;

        // Official DeepSeek-V4.1 default (T=1.0, top_p=1.0, top_k=-1) MUST use Full vocab!
        assert_eq!(shortlist_for(1.0, 1.0, -1, 0.0), Shortlist::Full);
        assert_eq!(shortlist_for(1.0, 0.95, -1, 0.0), Shortlist::CheckNucleus);
        assert_eq!(shortlist_for(1.0, 1.0, -1, 0.005), Shortlist::CheckNucleus);
        assert_eq!(shortlist_for(1.0, 0.95, -1, 0.05), Shortlist::CheckNucleus);
        assert_eq!(shortlist_for(1.0, 0.95, -1, 1.0), Shortlist::Full);
        assert_eq!(shortlist_for(1.0, 1.0, 100, 0.0), Shortlist::Full);
        assert_eq!(shortlist_for(1.0, 1.0, 64, 0.0), Shortlist::Bounded);
        assert_eq!(shortlist_for(0.0, 1.0, -1, 0.0), Shortlist::Bounded);

        // SlotPenaltyHistory: seed replaces stale history, reset clears cleanly.
        let mut hist = SlotPenaltyHistory::default();
        hist.record_outputs(&[0], &[999]);
        hist.seed_slots(&[(0, vec![(11, 0), (22, 3)])]);
        let (off, ids, cnts) = hist.build_csr(&[0]);
        assert_eq!(off, vec![0, 2]);
        let mut pairs: Vec<(i32, i32)> = ids.into_iter().zip(cnts).collect();
        pairs.sort_unstable();
        assert_eq!(pairs, vec![(11, 0), (22, 3)]);

        // `record_prompt` must not duplicate/overwrite already-seeded slot 0.
        let mut step = dummy_step_for_pack(1);
        step.input.token_ids = vec![77];
        step.penalty_history_seeds = vec![(0, vec![(11, 0), (22, 3)])];
        hist.record_prompt(&step);
        let (_, ids_after, _) = hist.build_csr(&[0]);
        assert!(!ids_after.contains(&77));

        hist.reset_slots(&[0]);
        let (off2, ids2, _) = hist.build_csr(&[0]);
        assert_eq!(off2, vec![0, 0]);
        assert!(ids2.is_empty());
    }
}
