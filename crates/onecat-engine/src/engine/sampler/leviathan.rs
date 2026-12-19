// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Exact Lossless Leviathan Stochastic Speculative Rejection Sampler.
//
// Theorem 1 (Leviathan et al. 2023): for ANY discrete proposal `q(v)` and exact filtered
// target `p(v)`:
//   1. Accept `d ~ q` with probability `min(1, p(d) / q(d))`
//   2. On first rejection, sample `y ~ norm(max(0, p(v) - q(v)))`
//   3. If all `k` drafts are accepted, sample bonus token `y_k ~ p_k(v)`
// Output marginal distribution equals `p(v)` identically (0.000000 TV / KL shift), even
// when `q` comes from INT8-QPN8 Top-32 logits and `p` includes penalties / grammar masks.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::collections::HashMap;
use std::ops::Range;

use anyhow::Result;
use onecat_models::DraftTopKDist;

use crate::request::{MAX_TOP_LOGPROBS, SamplingParams, TokenLogprobInfo};

use super::spec::SpecRejectionOutput;
use super::{SEED_STEP_MIX, SPARSE_TOPK_K, SPARSE_TOPK_PACK_STRIDE};

const ACCEPT_DOMAIN: u64 = 0xA55E_7710_9B3C_2F1D;
const RESAMPLE_DOMAIN: u64 = 0x52E5_A317_4D8F_9C2B;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn uniform_f64(seed: u64) -> f64 {
    let bits = splitmix64(seed) >> 11;
    (bits as f64) * (1.0f64 / 9_007_199_254_740_992.0f64)
}

#[inline]
fn better_cand(va: f32, ia: i32, vb: f32, ib: i32) -> bool {
    (va > vb) || (va == vb && ia < ib)
}

/// Exact IEEE-754 binary16 -> binary32 decode (handles normals, subnormals, zero, inf, NaN).
#[inline]
pub(super) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

pub(super) struct TargetRowDist {
    pub ids: Vec<i32>,
    pub probs: Vec<f32>,
    pub vals: Vec<f32>,
    pub lse_eff: f32,
    pub inv_t: f32,
    pub top_logprobs: Vec<(i32, f32)>,
}

/// Merges `num_shards` packed Top-64 shard slices for one certified covered row and computes
/// the exact filtered target distribution `p(v)` matching `rejection_sampler.cu::compute_filtered_probs_t0`.
pub(super) fn target_dist_from_shortlist(
    packed: &[f32],
    num_shards: usize,
    total_rows: usize,
    row: usize,
    p: &SamplingParams,
    want_top_lp: usize,
) -> TargetRowDist {
    let k = SPARSE_TOPK_K;
    let stride = SPARSE_TOPK_PACK_STRIDE;
    let rank_stride = total_rows * stride;
    let n_shards = num_shards.clamp(1, 16);

    let mut max_lse = f32::NEG_INFINITY;
    for r in 0..n_shards {
        let lse = packed[r * rank_stride + row * stride + 2 * k];
        if lse.is_finite() {
            max_lse = max_lse.max(lse);
        }
    }
    let (global_lse, has_lse) = if max_lse.is_finite() {
        let mut sum_exp = 0.0f64;
        for r in 0..n_shards {
            let lse = packed[r * rank_stride + row * stride + 2 * k];
            if lse.is_finite() {
                sum_exp += ((lse - max_lse) as f64).exp();
            }
        }
        (max_lse + (sum_exp.max(1e-38).ln() as f32), true)
    } else {
        (f32::NEG_INFINITY, false)
    };

    let mut s_val = [f32::NEG_INFINITY; SPARSE_TOPK_K];
    let mut s_id = [-1i32; SPARSE_TOPK_K];
    let mut cursors = [0usize; 16];
    let mut n_valid = 0usize;
    for slot in 0..k {
        let mut best: Option<(usize, f32, i32)> = None;
        for (r, cur) in cursors.iter().enumerate().take(n_shards) {
            if *cur >= k {
                continue;
            }
            let base = r * rank_stride + row * stride;
            let v = packed[base + *cur];
            let id = packed[base + k + *cur].to_bits() as i32;
            if id < 0 || !v.is_finite() {
                continue;
            }
            if best.is_none_or(|(_, bv, bi)| better_cand(v, id, bv, bi)) {
                best = Some((r, v, id));
            }
        }
        let Some((r, v, id)) = best else {
            break;
        };
        s_val[slot] = v;
        s_id[slot] = id;
        cursors[r] += 1;
        n_valid += 1;
    }

    filter_sorted_candidates(
        &s_val[..n_valid],
        &s_id[..n_valid],
        global_lse,
        has_lse,
        p,
        want_top_lp,
    )
}

fn filter_sorted_candidates(
    s_val: &[f32],
    s_id: &[i32],
    global_lse: f32,
    has_lse: bool,
    p: &SamplingParams,
    want_top_lp: usize,
) -> TargetRowDist {
    let n_valid = s_val.len();
    if n_valid == 0 {
        return TargetRowDist {
            ids: vec![0],
            probs: vec![1.0],
            vals: vec![f32::NEG_INFINITY],
            lse_eff: f32::NEG_INFINITY,
            inv_t: 1.0,
            top_logprobs: Vec::new(),
        };
    }

    let max_v = s_val[0];
    let raw_inv_t = if p.temperature > 0.0 {
        p.temperature.recip()
    } else {
        1.0
    };
    let temp_greedy = p.temperature.is_nan() || p.temperature <= 0.0 || !raw_inv_t.is_finite();
    let inv_t = if temp_greedy { 1.0 } else { raw_inv_t };
    let lse_eff = if has_lse && global_lse.is_finite() {
        global_lse
    } else {
        let mut sum_all = 0.0f64;
        for &v in s_val {
            sum_all += (((v - max_v) * inv_t) as f64).exp();
        }
        max_v * inv_t + (sum_all.max(1e-38).ln() as f32)
    };

    let take_lp = want_top_lp.min(MAX_TOP_LOGPROBS).min(n_valid);
    let mut top_logprobs = Vec::with_capacity(take_lp);
    for i in 0..take_lp {
        top_logprobs.push((s_id[i], s_val[i] * inv_t - lse_eff));
    }

    let eff_k = if p.top_k > 0 && (p.top_k as usize) < n_valid {
        p.top_k as usize
    } else {
        n_valid
    };
    if temp_greedy || eff_k == 1 {
        return TargetRowDist {
            ids: vec![s_id[0]],
            probs: vec![1.0],
            vals: vec![s_val[0]],
            lse_eff,
            inv_t,
            top_logprobs,
        };
    }

    let mut weights = vec![0.0f32; eff_k];
    let mut sum_w = 0.0f32;
    for i in 0..eff_k {
        let mut w = ((s_val[i] - max_v) * inv_t).exp();
        if p.min_p > 0.0 && i > 0 && w < p.min_p {
            w = 0.0;
        }
        weights[i] = w;
        sum_w += w;
    }

    if p.top_p > 0.0 && p.top_p < 1.0 && sum_w > 0.0 {
        let use_full_basis = p.top_k <= 0 && p.min_p <= 0.0 && has_lse && global_lse.is_finite();
        let inv_sum_w = sum_w.recip();
        let mut cum = 0.0f32;
        for i in 0..eff_k {
            if weights[i] <= 0.0 {
                continue;
            }
            let keep =
                i == 0 || cum < p.top_p || (s_val[i] == s_val[i - 1] && weights[i - 1] > 0.0);
            cum += if use_full_basis {
                (s_val[i] * inv_t - global_lse).exp()
            } else {
                weights[i] * inv_sum_w
            };
            if !keep {
                weights[i] = 0.0;
            }
        }
    }

    let mut ids = Vec::with_capacity(eff_k);
    let mut probs = Vec::with_capacity(eff_k);
    let mut vals = Vec::with_capacity(eff_k);
    let mut filt_sum = 0.0f64;
    for i in 0..eff_k {
        if weights[i] > 0.0 {
            ids.push(s_id[i]);
            probs.push(weights[i]);
            vals.push(s_val[i]);
            filt_sum += weights[i] as f64;
        }
    }
    if filt_sum <= 0.0 || ids.is_empty() {
        return TargetRowDist {
            ids: vec![s_id[0]],
            probs: vec![1.0],
            vals: vec![s_val[0]],
            lse_eff,
            inv_t,
            top_logprobs,
        };
    }
    let inv_filt = 1.0 / filt_sum;
    for pr in &mut probs {
        *pr = ((*pr as f64) * inv_filt) as f32;
    }
    TargetRowDist {
        ids,
        probs,
        vals,
        lse_eff,
        inv_t,
        top_logprobs,
    }
}

#[inline]
fn fp16_finite_key(bits: u16) -> i16 {
    if (bits & 0x7C00) == 0x7C00 {
        i16::MIN
    } else if (bits & 0x8000) != 0 {
        -((bits & 0x7FFF) as i16)
    } else {
        bits as i16
    }
}

#[inline]
fn key_to_f16_f32(key: i16) -> f32 {
    let bits = if key < 0 {
        0x8000u16 | ((-key) as u16)
    } else {
        key as u16
    };
    f16_bits_to_f32(bits)
}

#[inline]
fn fp16_lower_bound_key(cut_f32: f32) -> i16 {
    if !cut_f32.is_finite() {
        return if cut_f32.is_sign_positive() {
            31744
        } else {
            -31743
        };
    }
    let (mut lo, mut hi) = (-31743i32, 31744i32);
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if key_to_f16_f32(mid as i16) < cut_f32 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    (lo - 1).clamp(-31743, 31744) as i16
}

fn top_logprobs_from_fp16(
    logits_f16: &[u16],
    take_lp: usize,
    inv_t: f32,
    global_lse: f32,
) -> Vec<(i32, f32)> {
    if take_lp == 0 {
        return Vec::new();
    }
    let mut top: Vec<(i16, f32, i32)> = Vec::with_capacity(take_lp + 1);
    for (i, &bits) in logits_f16.iter().enumerate() {
        let key = fp16_finite_key(bits);
        if key == i16::MIN {
            continue;
        }
        if top.len() == take_lp && key < top[take_lp - 1].0 {
            continue;
        }
        let v = f16_bits_to_f32(bits);
        let id = i as i32;
        if top.len() < take_lp || better_cand(v, id, top[take_lp - 1].1, top[take_lp - 1].2) {
            let pos = top
                .binary_search_by(|&(_, bv, bi)| {
                    if better_cand(bv, bi, v, id) {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Greater
                    }
                })
                .unwrap_or_else(|e| e);
            top.insert(pos, (key, v, id));
            if top.len() > take_lp {
                top.pop();
            }
        }
    }
    top.into_iter()
        .map(|(_, v, id)| (id, v * inv_t - global_lse))
        .collect()
}

/// Computes exact filtered target distribution `p(v)` from full-vocab FP16 logits `[vocab_size]`
/// for rare rows not covered by the Top-64 shortlist (100% lossless, monotonic FP16-key pruning).
pub(super) fn target_dist_from_full_vocab_fp16(
    logits_f16: &[u16],
    p: &SamplingParams,
    want_logprobs: bool,
    want_top_lp: usize,
) -> TargetRowDist {
    let mut max_key = i16::MIN;
    let mut best_id = 0i32;
    for (i, &bits) in logits_f16.iter().enumerate() {
        let key = fp16_finite_key(bits);
        if key > max_key {
            max_key = key;
            best_id = i as i32;
        }
    }
    if max_key == i16::MIN {
        return filter_sorted_candidates(&[], &[], f32::NEG_INFINITY, false, p, want_top_lp);
    }
    let max_v = key_to_f16_f32(max_key);
    let raw_inv_t = if p.temperature > 0.0 {
        p.temperature.recip()
    } else {
        1.0
    };
    let temp_greedy = p.temperature.is_nan() || p.temperature <= 0.0 || !raw_inv_t.is_finite();
    let inv_t = if temp_greedy { 1.0 } else { raw_inv_t };
    let eff_t = inv_t.recip();
    let take_lp = want_top_lp.min(MAX_TOP_LOGPROBS);
    let need_global_lse = want_logprobs
        || take_lp > 0
        || (!temp_greedy && p.top_p > 0.0 && p.top_p < 1.0 && p.min_p <= 0.0 && p.top_k <= 0);
    let lse_cut_key = fp16_lower_bound_key(max_v - 36.0 * eff_t).min(max_key);

    let compute_lse = || {
        let mut sum_all = 0.0f64;
        for &bits in logits_f16 {
            if fp16_finite_key(bits) < lse_cut_key {
                continue;
            }
            let v = f16_bits_to_f32(bits);
            sum_all += (((v - max_v) * inv_t) as f64).exp();
        }
        max_v * inv_t + (sum_all.max(1e-38).ln() as f32)
    };

    if temp_greedy || p.top_k == 1 {
        let global_lse = if need_global_lse {
            compute_lse()
        } else {
            f32::NEG_INFINITY
        };
        let top_logprobs = top_logprobs_from_fp16(logits_f16, take_lp, inv_t, global_lse);
        return TargetRowDist {
            ids: vec![best_id],
            probs: vec![1.0],
            vals: vec![max_v],
            lse_eff: global_lse,
            inv_t,
            top_logprobs,
        };
    }

    let min_p_cut = if p.min_p > 0.0 {
        max_v + p.temperature * p.min_p.ln() - 1e-4 * p.temperature.max(1.0)
    } else {
        f32::NEG_INFINITY
    };
    let min_p_key = if p.min_p > 0.0 {
        fp16_lower_bound_key(min_p_cut).min(max_key)
    } else {
        -31743
    };

    // Fast path: `min_p`-only / full-softmax (`top_k <= 0`, `top_p >= 1.0`): 1 integer-key scan.
    if p.top_k <= 0 && (p.top_p <= 0.0 || p.top_p >= 1.0) {
        let scan_key = if need_global_lse {
            min_p_key.min(lse_cut_key)
        } else {
            min_p_key
        };
        let (mut ids, mut probs, mut vals) = (
            Vec::with_capacity(256),
            Vec::with_capacity(256),
            Vec::with_capacity(256),
        );
        let (mut filt_sum, mut sum_all) = (0.0f64, 0.0f64);
        for (i, &bits) in logits_f16.iter().enumerate() {
            let key = fp16_finite_key(bits);
            if key < scan_key {
                continue;
            }
            let v = f16_bits_to_f32(bits);
            let w_f64 = (((v - max_v) * inv_t) as f64).exp();
            if need_global_lse && key >= lse_cut_key {
                sum_all += w_f64;
            }
            let id = i as i32;
            let w = w_f64 as f32;
            if key < min_p_key || (p.min_p > 0.0 && id != best_id && w < p.min_p) || w <= 0.0 {
                continue;
            }
            ids.push(id);
            probs.push(w);
            vals.push(v);
            filt_sum += w as f64;
        }
        let inv_filt = 1.0 / filt_sum.max(1e-38);
        for pr in &mut probs {
            *pr = ((*pr as f64) * inv_filt) as f32;
        }
        let global_lse = if need_global_lse {
            max_v * inv_t + (sum_all.max(1e-38).ln() as f32)
        } else {
            f32::NEG_INFINITY
        };
        let top_logprobs = top_logprobs_from_fp16(logits_f16, take_lp, inv_t, global_lse);
        return TargetRowDist {
            ids,
            probs,
            vals,
            lse_eff: global_lse,
            inv_t,
            top_logprobs,
        };
    }

    // Fast exact nucleus path (`top_p < 1.0`, `min_p == 0`, `top_k <= 0`): avoids O(V log V) sort.
    let cmp_desc = |&(va, ia): &(f32, i32), &(vb, ib): &(f32, i32)| {
        if better_cand(va, ia, vb, ib) {
            std::cmp::Ordering::Less
        } else if va == vb && ia == ib {
            std::cmp::Ordering::Equal
        } else {
            std::cmp::Ordering::Greater
        }
    };
    let (mut cands, global_lse) = if p.top_k <= 0 && p.min_p <= 0.0 {
        let cand_cut_key = fp16_lower_bound_key(max_v - 12.0 * eff_t).min(max_key);
        let mut cands = Vec::with_capacity(512);
        let (mut sum_all, mut above_sum) = (0.0f64, 0.0f64);
        for (i, &bits) in logits_f16.iter().enumerate() {
            let key = fp16_finite_key(bits);
            if key < lse_cut_key {
                continue;
            }
            let v = f16_bits_to_f32(bits);
            let w = (((v - max_v) * inv_t) as f64).exp();
            sum_all += w;
            if key >= cand_cut_key {
                above_sum += w;
                cands.push((v, i as i32));
            }
        }
        if above_sum <= sum_all * ((p.top_p as f64) + 1e-5) {
            cands.clear();
            for (i, &bits) in logits_f16.iter().enumerate() {
                if fp16_finite_key(bits) != i16::MIN {
                    cands.push((f16_bits_to_f32(bits), i as i32));
                }
            }
        }
        (cands, max_v * inv_t + (sum_all.max(1e-38).ln() as f32))
    } else {
        let global_lse = if need_global_lse {
            compute_lse()
        } else {
            f32::NEG_INFINITY
        };
        let mut cands = Vec::with_capacity(512);
        for (i, &bits) in logits_f16.iter().enumerate() {
            let key = fp16_finite_key(bits);
            if key < min_p_key {
                continue;
            }
            let v = f16_bits_to_f32(bits);
            let id = i as i32;
            if p.min_p > 0.0 && id != best_id && ((v - max_v) * inv_t).exp() < p.min_p {
                continue;
            }
            cands.push((v, id));
        }
        if p.top_k > 0 && (p.top_k as usize) < cands.len() {
            let k = p.top_k as usize;
            cands.select_nth_unstable_by(k, cmp_desc);
            cands.truncate(k);
        }
        (cands, global_lse)
    };
    cands.sort_unstable_by(cmp_desc);
    let top_logprobs = if take_lp == 0 {
        Vec::new()
    } else if cands.len() >= take_lp && p.min_p <= 0.0 {
        cands[..take_lp]
            .iter()
            .map(|&(v, id)| (id, v * inv_t - global_lse))
            .collect()
    } else {
        top_logprobs_from_fp16(logits_f16, take_lp, inv_t, global_lse)
    };
    let s_val: Vec<f32> = cands.iter().map(|&(v, _)| v).collect();
    let s_id: Vec<i32> = cands.iter().map(|&(_, id)| id).collect();
    let mut dist = filter_sorted_candidates(&s_val, &s_id, global_lse, need_global_lse, p, 0);
    dist.top_logprobs = top_logprobs;
    dist
}

#[inline]
fn lookup_prob(ids: &[i32], probs: &[f32], target: i32) -> f64 {
    for (&id, &pr) in ids.iter().zip(probs) {
        if id == target {
            return pr as f64;
        }
    }
    0.0
}

#[inline]
fn sample_categorical(ids: &[i32], probs: &[f32], u: f64) -> i32 {
    let mut acc = 0.0f64;
    for (&id, &pr) in ids.iter().zip(probs) {
        acc += pr as f64;
        if u < acc {
            return id;
        }
    }
    ids.last().copied().unwrap_or(0)
}

/// Exact Leviathan accept/reject step for one draft position `j < k`.
/// Returns `(accepted, emitted_token)`.
pub(super) fn leviathan_step(
    target: &TargetRowDist,
    draft_tok: i32,
    q_ids: &[i32],
    q_probs: &[f32],
    sampling: &SamplingParams,
    row_seed: u64,
) -> (bool, i32) {
    if sampling.temperature.is_nan() || sampling.temperature <= 0.0 || sampling.top_k == 1 {
        let best = target.ids.first().copied().unwrap_or(0);
        return (draft_tok == best, best);
    }

    let p_d = lookup_prob(&target.ids, &target.probs, draft_tok);
    let q_d = lookup_prob(q_ids, q_probs, draft_tok);
    let u_acc = uniform_f64(row_seed ^ ACCEPT_DOMAIN);
    if q_d > 0.0 && (p_d >= q_d || u_acc * q_d < p_d) {
        return (true, draft_tok);
    }

    // Rejected: sample from exact residual `norm(max(0, p(v) - q(v)))` over `p`'s support.
    let u_res = uniform_f64(row_seed ^ RESAMPLE_DOMAIN);
    let mut z = 0.0f64;
    for (&id, &pv) in target.ids.iter().zip(&target.probs) {
        let qv = lookup_prob(q_ids, q_probs, id);
        let diff = (pv as f64) - qv;
        if diff > 0.0 {
            z += diff;
        }
    }
    if z <= 0.0 {
        return (false, sample_categorical(&target.ids, &target.probs, u_res));
    }
    let threshold = u_res * z;
    let mut acc = 0.0f64;
    let mut chosen = target.ids[0];
    for (&id, &pv) in target.ids.iter().zip(&target.probs) {
        let qv = lookup_prob(q_ids, q_probs, id);
        let diff = (pv as f64) - qv;
        if diff > 0.0 {
            chosen = id;
            acc += diff;
            if threshold < acc {
                break;
            }
        }
    }
    (false, chosen)
}

#[inline]
pub(super) fn sample_bonus_token(target: &TargetRowDist, row_seed: u64) -> i32 {
    sample_categorical(
        &target.ids,
        &target.probs,
        uniform_f64(row_seed ^ ACCEPT_DOMAIN),
    )
}

#[inline]
pub(super) fn row_seed_at(params: &SamplingParams, seq_seed: u64, j: usize) -> u64 {
    let base_off = seq_seed ^ params.seed;
    let off = base_off.wrapping_add((j as u64).wrapping_mul(SEED_STEP_MIX));
    params.seed ^ off
}

#[inline]
pub(super) fn is_row_uncovered(uncovered: &[Range<usize>], row: usize) -> bool {
    uncovered.iter().any(|r| r.contains(&row))
}

#[inline]
pub(super) fn token_logprob_info(
    target: &TargetRowDist,
    emitted: i32,
    sp: &SamplingParams,
) -> Option<TokenLogprobInfo> {
    if !(sp.logprobs || sp.top_logprobs > 0) {
        return None;
    }
    let lp = target
        .ids
        .iter()
        .zip(&target.vals)
        .find(|&(&id, _)| id == emitted)
        .map(|(_, &v)| v * target.inv_t - target.lse_eff)
        .unwrap_or(f32::NEG_INFINITY);
    let take_n = sp.top_logprobs.min(target.top_logprobs.len());
    Some(TokenLogprobInfo {
        logprob: lp,
        top_logprobs: target.top_logprobs[..take_n].to_vec(),
    })
}

#[inline]
pub(super) fn draft_q_slice(
    dist: &DraftTopKDist,
    seq: usize,
    k: usize,
    step: usize,
) -> (&[i32], &[f32]) {
    let slot = seq * k + step;
    let off = slot * dist.top_k;
    (
        &dist.ids[off..off + dist.top_k],
        &dist.probs[off..off + dist.top_k],
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_leviathan_batch(
    packed_host: &[f32],
    uncovered_f16: &HashMap<usize, Vec<u16>>,
    full_rows: &[Range<usize>],
    q_dist: &DraftTopKDist,
    draft_tokens: &[i32],
    sampling: &[SamplingParams],
    seq_seeds: &[u64],
    num_shards: usize,
    n_seqs: usize,
    vk: usize,
    want_logprobs: bool,
    max_top_lp: usize,
) -> Result<SpecRejectionOutput> {
    let total_rows = n_seqs * vk;
    let k = vk.saturating_sub(1);
    let mut counts = vec![1i32; n_seqs];
    let mut out_tokens = vec![0i32; total_rows];
    let mut lp_out = want_logprobs.then(|| vec![None; total_rows]);
    for s in 0..n_seqs {
        let sp = &sampling[s];
        let top_lp_n = sp.top_logprobs.min(max_top_lp);
        for j in 0..vk {
            let row = s * vk + j;
            let target = if packed_host.is_empty() || is_row_uncovered(full_rows, row) {
                let row_f16 = uncovered_f16
                    .get(&row)
                    .ok_or_else(|| anyhow::anyhow!("missing uncovered logits row {row}"))?;
                target_dist_from_full_vocab_fp16(row_f16, sp, sp.logprobs, top_lp_n)
            } else {
                target_dist_from_shortlist(packed_host, num_shards, total_rows, row, sp, top_lp_n)
            };
            let rseed = row_seed_at(sp, seq_seeds[s], j);
            if j < k {
                let (q_ids, q_probs) = draft_q_slice(q_dist, s, k, j);
                let (acc, tok) =
                    leviathan_step(&target, draft_tokens[s * k + j], q_ids, q_probs, sp, rseed);
                out_tokens[row] = tok;
                if let Some(ref mut lps) = lp_out {
                    lps[row] = token_logprob_info(&target, tok, sp);
                }
                if !acc {
                    counts[s] = (j + 1) as i32;
                    break;
                }
            } else {
                let tok = sample_bonus_token(&target, rseed);
                out_tokens[row] = tok;
                if let Some(ref mut lps) = lp_out {
                    lps[row] = token_logprob_info(&target, tok, sp);
                }
                counts[s] = vk as i32;
            }
        }
    }
    Ok((counts, out_tokens, lp_out))
}

#[cfg(test)]
#[path = "leviathan_tests.rs"]
mod tests;
