// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.x — Model-free suffix drafter for speculative rounds (opt-in, `--spec-suffix`).

//! Proposes a sequence's next `k` tokens by finding the longest recent suffix of its tokens
//! earlier in the same sequence (prompt + output: file rewrites, edits, re-quoted context) or in
//! a bounded corpus of recently finished outputs (repeated agent boilerplate).
//!
//! Runs once on the coordinator, so every TP rank verifies the same drafts. The target model
//! verifies every drafted token, so greedy output and the distribution of sampled output are
//! unchanged; only the round's speed changes. The corpus is shared across requests: a request's
//! verified output can become another request's draft. That never alters a greedy output or a
//! sampling distribution, but which draws a fixed seed yields depends on the drafts it met.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// n-gram length used as the index key (the minimum match is longer, see `MIN_MATCH`).
const NGRAM: usize = 4;
/// A suffix match shorter than this never drafts: short matches mispredict at edit boundaries.
const MIN_MATCH: usize = 6;
/// Longest suffix compared when ranking candidate positions.
const MAX_MATCH: usize = 64;
/// Most recent candidate positions kept per n-gram key.
const CANDIDATES: usize = 4;
/// Prompt tail kept and indexed per sequence (all output tokens are kept).
const MAX_PROMPT: usize = 131_072;
/// Positions indexed per sequence per call, so a long prompt never stalls a scheduling round.
const INDEX_PER_CALL: usize = 4_096;
/// Capacity of the cross-request corpus (tokens); the oldest half is dropped when full.
const CORPUS_TOKENS: usize = 131_072;
/// Output tokens of a finished request ingested into the corpus (its tail).
const CORPUS_PER_REQUEST: usize = 8_192;
/// Rounds a sequence sits out after a suffix round that accepted fewer than half its drafts.
const MISS_COOLDOWN: u8 = 2;
/// Corpus separator between requests; never a valid token id.
const SEP: i32 = -1;

#[inline]
fn ngram_key(gram: &[i32]) -> u64 {
    gram.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
        (h ^ u64::from(t as u32)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Length of the common suffix of `a[..a_end]` and `b[..b_end]`, capped at `MAX_MATCH`.
#[inline]
fn common_suffix(a: &[i32], a_end: usize, b: &[i32], b_end: usize) -> usize {
    let mut m = 0;
    while m < MAX_MATCH && m < a_end && m < b_end && a[a_end - 1 - m] == b[b_end - 1 - m] {
        m += 1;
    }
    m
}

/// n-gram -> most recent continuation starts (`end + 1`, `0` = empty), newest first.
#[derive(Default)]
struct NgramIndex {
    map: HashMap<u64, [u32; CANDIDATES]>,
}

impl NgramIndex {
    /// Indexes the n-gram ending at `end` (continuation starts at `end`); skips separators.
    fn insert(&mut self, tokens: &[i32], end: usize) {
        if end < NGRAM || end > tokens.len() || end > u32::MAX as usize - 1 {
            return;
        }
        let gram = &tokens[end - NGRAM..end];
        if gram.contains(&SEP) {
            return;
        }
        let slot = self.map.entry(ngram_key(gram)).or_insert([0; CANDIDATES]);
        slot.rotate_right(1);
        slot[0] = end as u32 + 1;
    }

    fn candidates(&self, tail: &[i32]) -> impl Iterator<Item = usize> + '_ {
        self.map
            .get(&ngram_key(tail))
            .into_iter()
            .flat_map(|slot| slot.iter().filter(|&&p| p != 0).map(|&p| p as usize - 1))
    }
}

/// Tokens of one live sequence (prompt tail + all output) and their index.
struct SeqHistory {
    tokens: Vec<i32>,
    /// Number of prompt tokens at the front of `tokens`.
    prompt_kept: usize,
    /// Output tokens already appended.
    output_seen: usize,
    /// Next n-gram end position to index (every end below it is indexed).
    indexed: usize,
    index: NgramIndex,
    cooldown: u8,
    /// The last verified suffix round accepted every draft: the copy is running verbatim, so
    /// the next round may verify wider than the model drafter (Stage 2 wide tier).
    full_streak: bool,
}

impl SeqHistory {
    fn new(prompt: &[i32]) -> Self {
        let tail = &prompt[prompt.len().saturating_sub(MAX_PROMPT)..];
        Self {
            tokens: tail.to_vec(),
            prompt_kept: tail.len(),
            output_seen: 0,
            indexed: NGRAM,
            index: NgramIndex::default(),
            cooldown: 0,
            full_streak: false,
        }
    }

    /// Appends newly committed output and indexes up to `INDEX_PER_CALL` more positions.
    fn sync(&mut self, output: &[i32]) {
        if output.len() > self.output_seen {
            self.tokens.extend_from_slice(&output[self.output_seen..]);
            self.output_seen = output.len();
        }
        // Ends run up to `tokens.len()`: the current suffix is indexed with an empty continuation
        // and becomes a candidate once later tokens follow it.
        let stop = self.tokens.len().min(self.indexed + INDEX_PER_CALL);
        while self.indexed <= stop {
            self.index.insert(&self.tokens, self.indexed);
            self.indexed += 1;
        }
    }
}

/// Recent finished outputs, separated by `SEP`, with their own index.
#[derive(Default)]
struct Corpus {
    tokens: Vec<i32>,
    index: NgramIndex,
}

impl Corpus {
    fn ingest(&mut self, output: &[i32]) {
        let tail = &output[output.len().saturating_sub(CORPUS_PER_REQUEST)..];
        if tail.len() < MIN_MATCH {
            return;
        }
        if self.tokens.len() + tail.len() + 1 > CORPUS_TOKENS {
            let keep = self.tokens.split_off(self.tokens.len() / 2);
            self.tokens = keep;
            self.index = NgramIndex::default();
            for end in NGRAM..=self.tokens.len() {
                self.index.insert(&self.tokens, end);
            }
        }
        let start = self.tokens.len();
        self.tokens.extend_from_slice(tail);
        self.tokens.push(SEP);
        for end in start + NGRAM..=self.tokens.len() {
            self.index.insert(&self.tokens, end);
        }
    }
}

/// Best continuation for `hist` among `index` positions of `src`, as `(match_len, start)`.
/// When `src` is `hist` itself, candidates must leave the current suffix out of the match.
fn best_match(
    hist: &[i32],
    src: &[i32],
    index: &NgramIndex,
    k: usize,
    same: bool,
) -> Option<(usize, usize)> {
    let n = hist.len();
    let mut best: Option<(usize, usize)> = None;
    for start in index.candidates(&hist[n - NGRAM..]) {
        if (same && start >= n) || start > src.len() {
            continue;
        }
        let avail = src[start..]
            .iter()
            .take(k)
            .take_while(|&&t| t != SEP)
            .count();
        if avail < k {
            continue;
        }
        let m = common_suffix(src, start, hist, n);
        if m >= MIN_MATCH && best.is_none_or(|(bm, _)| m > bm) {
            best = Some((m, start));
        }
    }
    best
}

/// Per-sequence histories + shared corpus. Inert (no memory, no work) while disabled.
pub(crate) struct SuffixDrafter {
    enabled: Arc<AtomicBool>,
    /// The runners verify host drafts (DFlash2) and the engine is single-node.
    supported: bool,
    seqs: HashMap<u64, SeqHistory>,
    corpus: Corpus,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new(Arc::new(AtomicBool::new(false)), false)
    }
}

impl SuffixDrafter {
    pub(crate) fn new(enabled: Arc<AtomicBool>, supported: bool) -> Self {
        Self {
            enabled,
            supported,
            seqs: HashMap::new(),
            corpus: Corpus::default(),
        }
    }

    /// The runtime switch and support flag, carried over when the scheduler is rebuilt.
    pub(crate) fn switch(&self) -> (Arc<AtomicBool>, bool) {
        (Arc::clone(&self.enabled), self.supported)
    }

    /// Active only when switched on at runtime and supported by the loaded runners.
    pub(crate) fn active(&mut self) -> bool {
        let on = self.supported && self.enabled.load(Ordering::Relaxed);
        if !on && (!self.seqs.is_empty() || !self.corpus.tokens.is_empty()) {
            self.seqs.clear();
            self.corpus = Corpus::default();
        }
        on
    }

    /// Drops histories of sequences that left the batch, keeping their output in the corpus.
    pub(crate) fn retain_live(&mut self, live: &HashSet<u64>) {
        if self.seqs.len() <= live.len() && self.seqs.keys().all(|id| live.contains(id)) {
            return;
        }
        let gone: Vec<u64> = self
            .seqs
            .keys()
            .filter(|id| !live.contains(id))
            .copied()
            .collect();
        for id in gone {
            if let Some(h) = self.seqs.remove(&id) {
                self.corpus.ingest(&h.tokens[h.prompt_kept..]);
            }
        }
    }

    /// Syncs one sequence and drafts its next `k` tokens, or `None` without a strong match.
    #[cfg(test)]
    pub(crate) fn draft(
        &mut self,
        seq_id: u64,
        prompt: &[i32],
        output: &[i32],
        k: usize,
    ) -> Option<Vec<i32>> {
        self.draft_widest(seq_id, prompt, output, &[k])
    }

    /// Syncs one sequence once and drafts the widest of `widths` (tried in the given order,
    /// widest first) that has a strong match with a full-width continuation, or `None`.
    pub(crate) fn draft_widest(
        &mut self,
        seq_id: u64,
        prompt: &[i32],
        output: &[i32],
        widths: &[usize],
    ) -> Option<Vec<i32>> {
        let h = self
            .seqs
            .entry(seq_id)
            .or_insert_with(|| SeqHistory::new(prompt));
        if output.len() < h.output_seen {
            *h = SeqHistory::new(prompt);
        }
        h.sync(output);
        if h.cooldown > 0 {
            h.cooldown -= 1;
            return None;
        }
        let n = h.tokens.len();
        if n < MIN_MATCH {
            return None;
        }
        for &k in widths.iter().filter(|&&k| k > 0) {
            let own = best_match(&h.tokens, &h.tokens, &h.index, k, true);
            let shared = best_match(&h.tokens, &self.corpus.tokens, &self.corpus.index, k, false);
            let drafted = match (own, shared) {
                (Some((m, s)), Some((cm, _))) if m >= cm => Some(h.tokens[s..s + k].to_vec()),
                (_, Some((_, cs))) => Some(self.corpus.tokens[cs..cs + k].to_vec()),
                (Some((_, s)), None) => Some(h.tokens[s..s + k].to_vec()),
                (None, None) => None,
            };
            if drafted.is_some() {
                return drafted;
            }
        }
        None
    }

    /// Records a verified suffix round: a sequence that accepted fewer than half its drafts
    /// leaves the next rounds to the model drafter; one that accepted all of them may go wide.
    pub(crate) fn observe(&mut self, seq_id: u64, accepted: usize, k: usize) {
        if let Some(h) = self.seqs.get_mut(&seq_id) {
            if accepted * 2 < k {
                h.cooldown = MISS_COOLDOWN;
            }
            h.full_streak = k > 0 && accepted >= k;
        }
    }

    /// True when the sequence's last suffix round accepted every draft. A wide round costs
    /// nearly twice a drafter-width verify on MoE targets (twice the experts touched), so it
    /// only pays inside a verbatim run; any rejection drops back to the drafter width.
    pub(crate) fn wide_ok(&self, seq_id: u64) -> bool {
        self.seqs.get(&seq_id).is_some_and(|h| h.full_streak)
    }
}

#[cfg(test)]
#[path = "suffix_draft_tests.rs"]
mod tests;
