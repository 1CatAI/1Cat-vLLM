// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Zero-Bubble Pipelined Cooperative Inter-Layer Prefill Cancellation.
//
// Enables non-graph prefill steps (`num_tokens >= CANCEL_PACER_MIN_TOKENS`) across ALL model
// families to abort cleanly at layer boundaries when EVERY active sequence in the step has been
// cancelled (client disconnect / stream drop), while keeping full GPU occupancy during normal
// execution via a 2-slot pre-allocated CUDA Event pipeline (`depth = 2`):
//   - Before layer `L >= 2`, the host synchronizes on `events[L & 1]` (layer `L - 2` completed)
//     while layer `L - 1` is already executing on GPU -> strictly zero GPU bubble.
//   - All TP ranks agree lockstep via a single `Barrier` and monotonic `aborted_at: AtomicUsize`
//     layer index (`aborted_at <= checkpoint_idx`), mathematically preventing cross-rank
//     divergence or NCCL/P2P collective deadlocks even when cancellation races across iterations.
//   - Zero runtime `cudaEventCreate` / `cudaEventDestroy` calls; zero `unsafe`; zero panics.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use anyhow::Result;
use onecat_ops::{Event, OnecatStream};

/// Minimum prefill step token count that activates the cooperative inter-layer cancel pacer.
/// Shorter prefills (< 512 tokens) and all pure-decode / CUDA Graph steps bypass pacing entirely.
pub const CANCEL_PACER_MIN_TOKENS: i32 = 512;

/// Outcome of a cancelable `ModelRunner::forward_prepared_cancelable` execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardOutcome {
    /// Forward completed normally; contains the FP16 logits device pointer on rank 0 (or sharded).
    Completed(*const c_void),
    /// All sequences in the step were cancelled; remaining layers and LM-head were skipped cleanly.
    Aborted,
}

/// Cross-rank lockstep cancellation gate shared by all TP ranks executing one prefill step.
pub struct StepCancelGate {
    world_size: usize,
    cancel_flags: Vec<Arc<AtomicBool>>,
    barrier: Option<Barrier>,
    /// Monotonic checkpoint index where lockstep abort was latched (`usize::MAX` = not aborted).
    /// Using an ordered layer index instead of a boolean guarantees that if Rank 0 advances to
    /// checkpoint `L` and latches `aborted_at = L` while Rank `r` is still checking `L - 1`,
    /// Rank `r` evaluates `L <= L - 1 == false`, launches layer `L - 1`, and aborts in lockstep
    /// with Rank 0 at checkpoint `L` using only a single barrier per checkpoint.
    aborted_at: AtomicUsize,
}

impl StepCancelGate {
    /// Builds a new step cancel gate for `world_size` TP ranks and one cancel flag per sequence.
    /// Returns `None` if `world_size == 0` or `cancel_flags` is empty.
    pub fn new(world_size: usize, cancel_flags: Vec<Arc<AtomicBool>>) -> Option<Self> {
        if world_size == 0 || cancel_flags.is_empty() {
            return None;
        }
        let barrier = (world_size > 1).then(|| Barrier::new(world_size));
        Some(Self {
            world_size,
            cancel_flags,
            barrier,
            aborted_at: AtomicUsize::new(usize::MAX),
        })
    }

    /// Returns `true` iff EVERY sequence in the step has been cancelled.
    /// Never aborts a batch that still contains at least one live sequence.
    #[inline]
    pub fn all_cancelled(&self) -> bool {
        self.cancel_flags
            .iter()
            .all(|flag| flag.load(Ordering::Acquire))
    }

    /// Performs a lockstep cancellation check at monotonic `checkpoint_idx` across all TP ranks.
    /// Returns `true` iff EVERY rank agrees to abort BEFORE executing `checkpoint_idx`.
    #[inline]
    pub fn checkpoint_lockstep(&self, rank: usize, checkpoint_idx: usize) -> bool {
        if self.world_size <= 1 {
            if self.aborted_at.load(Ordering::Acquire) == usize::MAX && self.all_cancelled() {
                self.aborted_at.store(checkpoint_idx, Ordering::Release);
            }
            return self.aborted_at.load(Ordering::Acquire) <= checkpoint_idx;
        }
        if rank == 0
            && self.aborted_at.load(Ordering::Acquire) == usize::MAX
            && self.all_cancelled()
        {
            self.aborted_at.store(checkpoint_idx, Ordering::Release);
        }
        if let Some(ref barrier) = self.barrier {
            barrier.wait();
        }
        self.aborted_at.load(Ordering::Acquire) <= checkpoint_idx
    }

    /// Returns whether this gate latched an abort during the step.
    #[inline]
    pub fn was_aborted(&self) -> bool {
        self.aborted_at.load(Ordering::Acquire) != usize::MAX
    }
}

/// Borrowed per-rank cancellation context passed into `ModelRunner::forward_prepared_cancelable`.
#[derive(Clone, Copy)]
pub struct StepCancelContext<'a> {
    pub gate: &'a StepCancelGate,
    pub rank: usize,
    pub events: &'a [Event; 2],
    pub min_tokens: i32,
}

impl<'a> StepCancelContext<'a> {
    #[inline]
    pub fn new(gate: &'a StepCancelGate, rank: usize, events: &'a [Event; 2]) -> Self {
        Self {
            gate,
            rank,
            events,
            min_tokens: CANCEL_PACER_MIN_TOKENS,
        }
    }
}

/// Depth-2 pipelined inter-layer cancellation pacer.
/// Zero-cost no-op when `ctx` is `None` or `num_tokens < ctx.min_tokens`.
pub struct LayerCancelPacer<'a> {
    ctx: Option<StepCancelContext<'a>>,
    aborted: bool,
}

impl<'a> LayerCancelPacer<'a> {
    #[inline]
    pub fn new(ctx: Option<StepCancelContext<'a>>, num_tokens: i32) -> Self {
        let active = ctx.filter(|c| num_tokens >= c.min_tokens);
        Self {
            ctx: active,
            aborted: false,
        }
    }

    /// Called at the top of each layer iteration `step_idx` (`0, 1, 2, ...`).
    /// For `step_idx >= 2`, synchronizes `events[step_idx & 1]` (layer `step_idx - 2` completed
    /// while layer `step_idx - 1` is running on GPU) before checking lockstep cancellation.
    /// Returns `Ok(true)` when the caller MUST break out of the layer loop immediately.
    #[inline]
    pub fn before_layer(&mut self, step_idx: usize) -> Result<bool> {
        let Some(ctx) = self.ctx else {
            return Ok(false);
        };
        if step_idx >= 2 {
            ctx.events[step_idx & 1].sync()?;
        }
        if ctx.gate.checkpoint_lockstep(ctx.rank, step_idx) {
            self.aborted = true;
            return Ok(true);
        }
        Ok(false)
    }

    /// Called immediately after launching layer `step_idx` on `stream`.
    #[inline]
    pub fn after_layer(&self, step_idx: usize, stream: OnecatStream) -> Result<()> {
        let Some(ctx) = self.ctx else {
            return Ok(());
        };
        ctx.events[step_idx & 1].record(stream)?;
        Ok(())
    }

    /// Final lockstep check after the layer loop (before LM-head / post-forward hooks).
    /// Returns `true` when the step was aborted either inside the loop or at `post_idx`.
    #[inline]
    pub fn check_before_head(&mut self, post_idx: usize) -> bool {
        if self.aborted {
            return true;
        }
        let Some(ctx) = self.ctx else {
            return false;
        };
        if ctx.gate.checkpoint_lockstep(ctx.rank, post_idx) {
            self.aborted = true;
            return true;
        }
        false
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.aborted
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use std::time::Duration;

    use super::StepCancelGate;

    #[test]
    fn gate_only_aborts_when_every_sequence_is_cancelled() {
        let f0 = Arc::new(AtomicBool::new(false));
        let f1 = Arc::new(AtomicBool::new(false));
        let gate = StepCancelGate::new(1, vec![Arc::clone(&f0), Arc::clone(&f1)])
            .expect("non-empty flags");

        assert!(!gate.all_cancelled());
        assert!(!gate.checkpoint_lockstep(0, 0));

        // Cancelling only one of two sequences in a batched step must NOT abort the live one.
        f0.store(true, Ordering::Release);
        assert!(!gate.all_cancelled());
        assert!(!gate.checkpoint_lockstep(0, 1));
        assert!(!gate.was_aborted());

        // Once every sequence in the batch is cancelled, the next checkpoint aborts cleanly.
        f1.store(true, Ordering::Release);
        assert!(gate.all_cancelled());
        assert!(gate.checkpoint_lockstep(0, 2));
        assert!(gate.was_aborted());
    }

    #[test]
    fn tp4_lockstep_checkpoints_agree_even_under_asymmetric_rank_delay() {
        let flag = Arc::new(AtomicBool::new(false));
        let gate = Arc::new(StepCancelGate::new(4, vec![Arc::clone(&flag)]).expect("tp4 gate"));
        let num_layers = 28usize;
        let mut handles = Vec::with_capacity(4);

        for rank in 0..4 {
            let g = Arc::clone(&gate);
            let f = Arc::clone(&flag);
            handles.push(thread::spawn(move || {
                let mut executed = 0usize;
                for layer in 0..num_layers {
                    if rank == 0 && layer == 5 {
                        // Cancel right as Rank 0 enters checkpoint 5 while other ranks may lag.
                        f.store(true, Ordering::Release);
                    }
                    if rank == 3 && layer == 4 {
                        // Simulate Rank 3 waking late from checkpoint 4 while Rank 0 hits 5.
                        thread::sleep(Duration::from_millis(2));
                    }
                    if g.checkpoint_lockstep(rank, layer) {
                        break;
                    }
                    executed += 1;
                }
                executed
            }));
        }

        let counts: Vec<usize> = handles
            .into_iter()
            .map(|h| h.join().expect("rank thread join"))
            .collect();
        assert_eq!(counts, vec![5, 5, 5, 5]);
        assert!(gate.was_aborted());
    }

    #[test]
    fn empty_flags_or_zero_world_returns_none() {
        assert!(StepCancelGate::new(0, vec![Arc::new(AtomicBool::new(true))]).is_none());
        assert!(StepCancelGate::new(1, Vec::new()).is_none());
    }
}
