// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.x — Runtime switch for model-free suffix drafts (`onecat serve --spec-suffix`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};

use super::OnecatEngine;

/// Suffix-draft switch shared by the engine handle and the coordinator's scheduler.
#[derive(Debug, Default)]
pub(crate) struct SuffixSwitch {
    /// Read by the scheduler every speculative round.
    pub(super) enabled: Arc<AtomicBool>,
    /// Every rank's runner verifies host drafts and the engine is single-node (set at startup).
    pub(super) supported: AtomicBool,
}

impl OnecatEngine {
    /// Turns model-free suffix drafts on or off for subsequent greedy speculative rounds.
    ///
    /// Fails when the loaded drafter cannot verify host drafts: only DFlash2 can (its context
    /// KV is refreshed from the verify pass), and only on a single-node engine.
    pub fn set_suffix_drafts(&self, enabled: bool) -> Result<()> {
        if enabled && !self.shared.suffix.supported.load(Ordering::Acquire) {
            bail!(
                "suffix drafts need a DFlash2 drafter (--dflash2-dir with --mtp-steps > 0) on a \
                 single-node engine; this model's speculative drafter cannot verify host drafts"
            );
        }
        self.shared.suffix.enabled.store(enabled, Ordering::Release);
        Ok(())
    }

    /// Whether suffix drafts are currently on.
    pub fn suffix_drafts_enabled(&self) -> bool {
        self.shared.suffix.enabled.load(Ordering::Acquire)
    }
}
