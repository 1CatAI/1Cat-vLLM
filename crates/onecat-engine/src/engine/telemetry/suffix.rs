// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.x — Suffix-draft counters (model-free drafts verified in place of the model's).

/// Monotonic counters for speculative rounds whose drafts came from the suffix drafter. They are
/// also counted in the parent `SpecTelemetryStats` totals, so these isolate the suffix share.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SuffixTelemetry {
    /// Sequence-rounds verified from suffix drafts.
    pub seq_rounds: u64,
    pub draft_proposed: u64,
    pub draft_accepted: u64,
}

impl SuffixTelemetry {
    pub fn record(&mut self, seq_rounds: usize, proposed: usize, accepted: usize) {
        self.seq_rounds += seq_rounds as u64;
        self.draft_proposed += proposed as u64;
        self.draft_accepted += accepted as u64;
    }

    pub fn delta(&self, before: &Self) -> Self {
        Self {
            seq_rounds: self.seq_rounds.saturating_sub(before.seq_rounds),
            draft_proposed: self.draft_proposed.saturating_sub(before.draft_proposed),
            draft_accepted: self.draft_accepted.saturating_sub(before.draft_accepted),
        }
    }

    /// Accepted / proposed suffix drafts (`None` before any suffix round).
    pub fn accept_rate(&self) -> Option<f64> {
        (self.draft_proposed > 0).then(|| self.draft_accepted as f64 / self.draft_proposed as f64)
    }
}
