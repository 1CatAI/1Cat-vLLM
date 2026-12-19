// SPDX-License-Identifier: Apache-2.0
// Unit and statistical parity tests for lossless Leviathan speculative rejection sampling.

use super::*;

fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (b >> 13) & 0x03FF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn naive_full_vocab_fp16(logits_f16: &[u16], p: &SamplingParams) -> (Vec<i32>, Vec<f32>) {
    let mut cands: Vec<(f32, i32)> = logits_f16
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| {
            let v = f16_bits_to_f32(b);
            v.is_finite().then_some((v, i as i32))
        })
        .collect();
    cands.sort_by(|&(va, ia), &(vb, ib)| {
        if better_cand(va, ia, vb, ib) {
            std::cmp::Ordering::Less
        } else if va == vb && ia == ib {
            std::cmp::Ordering::Equal
        } else {
            std::cmp::Ordering::Greater
        }
    });
    let inv_t = if p.temperature > 0.0 {
        p.temperature.recip()
    } else {
        1.0
    };
    let max_v = cands[0].0;
    let sum_all: f64 = cands
        .iter()
        .map(|&(v, _)| (((v - max_v) * inv_t) as f64).exp())
        .sum();
    let lse = max_v * inv_t + (sum_all.max(1e-38).ln() as f32);
    let sv: Vec<f32> = cands.iter().map(|&(v, _)| v).collect();
    let si: Vec<i32> = cands.iter().map(|&(_, id)| id).collect();
    let d = filter_sorted_candidates(&sv, &si, lse, true, p, 0);
    (d.ids, d.probs)
}

#[test]
fn leviathan_exact_distribution_parity_noisy_q_and_min_p() {
    // Target logits over 8 tokens with official Mistral 5 params (T=1.0, min_p=0.005).
    let p_logits = [2.1f32, 1.9, 1.5, 1.0, 0.4, -0.5, -2.0, -9.0];
    let p_ids: Vec<i32> = (0..8).collect();
    let sp = SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.005,
        seed: 12345,
        ..Default::default()
    };
    let target = filter_sorted_candidates(&p_logits, &p_ids, f32::NEG_INFINITY, false, &sp, 0);

    // Deliberately perturbed QPN8-like proposal `q` (different probs + omits token 6).
    let q_ids = [0, 1, 2, 3, 4, 5, -1, -1];
    let q_raw = [0.35f32, 0.25, 0.18, 0.10, 0.08, 0.04, 0.0, 0.0];

    let n_trials = 200_000usize;
    let mut counts = [0usize; 8];
    let mut accepted_n = 0usize;
    for t in 0..n_trials {
        let u_q = uniform_f64(0x1111_2222u64.wrapping_add(t as u64 * 17));
        let d = sample_categorical(&q_ids[..6], &q_raw[..6], u_q);
        let (acc, tok) = leviathan_step(
            &target,
            d,
            &q_ids,
            &q_raw,
            &sp,
            0x9999_8888u64.wrapping_add(t as u64 * 31),
        );
        if acc {
            accepted_n += 1;
        }
        counts[tok as usize] += 1;
    }
    assert_eq!(counts[7], 0);
    for (&id, &true_p) in target.ids.iter().zip(&target.probs) {
        let emp = counts[id as usize] as f64 / n_trials as f64;
        assert!(
            (emp - true_p as f64).abs() < 0.004,
            "token {id}: emp={emp:.5} true={true_p:.5}"
        );
    }
    let emp_acc = accepted_n as f64 / n_trials as f64;
    assert!(
        emp_acc > 0.85,
        "expected high Leviathan accept rate, got {emp_acc:.4}"
    );
}

#[test]
fn leviathan_grammar_mask_never_accepts_disallowed_draft() {
    let target = TargetRowDist {
        ids: vec![1, 2],
        probs: vec![0.6, 0.4],
        vals: vec![1.0, 0.5945],
        lse_eff: 1.5,
        inv_t: 1.0,
        top_logprobs: Vec::new(),
    };
    let q_ids = [0, 1];
    let q_probs = [0.9, 0.1];
    let sp = SamplingParams {
        temperature: 0.6,
        top_p: 0.95,
        ..Default::default()
    };
    let mut c1 = 0usize;
    let mut c2 = 0usize;
    let n = 100_000usize;
    for t in 0..n {
        let d = if uniform_f64(t as u64 + 1) < 0.9 {
            0
        } else {
            1
        };
        let (acc, tok) = leviathan_step(&target, d, &q_ids, &q_probs, &sp, t as u64 + 999999);
        assert_ne!(tok, 0, "masked token 0 must NEVER be emitted");
        if d == 0 {
            assert!(!acc);
        }
        if tok == 1 {
            c1 += 1;
        } else {
            c2 += 1;
        }
    }
    let p1 = c1 as f64 / n as f64;
    assert!((p1 - 0.6).abs() < 0.005, "p1={p1} expected 0.60");
    assert_eq!(c1 + c2, n);
}

#[test]
fn full_vocab_fp16_pruning_matches_naive_exact_across_modes() {
    // Mix sharp logits, ties, negative zero, NaN, and +/-Inf.
    let mut logits = vec![f32_to_f16_bits(-18.0); 4096];
    for (k, slot) in logits.iter_mut().take(120).enumerate() {
        *slot = f32_to_f16_bits(4.0 - (k as f32) * 0.08);
    }
    logits[500] = 0x8000; // -0.0
    logits[501] = 0x0000; // +0.0
    logits[502] = 0x7C00; // +Inf
    logits[503] = 0xFC00; // -Inf
    logits[504] = 0x7E00; // NaN

    let configs = [
        SamplingParams {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.005,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.0,
            ..Default::default()
        },
    ];
    for sp in &configs {
        let fast = target_dist_from_full_vocab_fp16(&logits, sp, true, 3);
        let (ref_ids, ref_probs) = naive_full_vocab_fp16(&logits, sp);
        // For min_p-only path ids are in vocab order; compare as maps.
        assert_eq!(fast.ids.len(), ref_ids.len());
        let mut fast_map: HashMap<i32, f32> = HashMap::new();
        for (&id, &pr) in fast.ids.iter().zip(&fast.probs) {
            fast_map.insert(id, pr);
        }
        for (&id, &rp) in ref_ids.iter().zip(&ref_probs) {
            let fp = fast_map.get(&id).copied().unwrap_or(-1.0);
            assert!(
                (fp - rp).abs() < 1e-6,
                "mismatch id={id}: fast={fp} ref={rp}"
            );
        }
        assert_eq!(fast.top_logprobs.len(), 3);
        assert_eq!(fast.top_logprobs[0].0, 0);
    }

    // Flat uniform distribution (forces fallback inside top_p branch): still exact!
    let flat = vec![f32_to_f16_bits(1.0); 512];
    let sp_flat = SamplingParams {
        temperature: 1.0,
        top_p: 0.5,
        ..Default::default()
    };
    let fast_flat = target_dist_from_full_vocab_fp16(&flat, &sp_flat, false, 0);
    let (ref_ids, _) = naive_full_vocab_fp16(&flat, &sp_flat);
    assert_eq!(fast_flat.ids, ref_ids);
}
