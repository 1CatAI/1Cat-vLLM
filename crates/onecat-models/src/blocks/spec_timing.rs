// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Optional zero-extra-sync CUDA Event stage timer for speculative rounds
// (draft GPU time vs target verify GPU time, lazily allocated only when enabled).

use anyhow::Result;
use onecat_ops::{Event, OnecatStream, Session};

/// Pure-GPU speculative round timing breakdown measured via CUDA Events on rank 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecGpuTiming {
    /// Pure GPU draft time in microseconds (`None` when draft+verify are fused in one super-graph
    /// or when the runner only timed the whole speculative round).
    pub draft_us: Option<f32>,
    /// Pure GPU target-verify (+ LM head) time in microseconds (`None` when fused in a super-graph).
    pub verify_us: Option<f32>,
    /// Total GPU execution time of the speculative round in microseconds.
    pub total_gpu_us: f32,
    /// `true` when draft and verify executed inside one fused CUDA super-graph launch.
    pub fused_super_graph: bool,
}

struct EventTriple {
    start: Event,
    mid: Event,
    end: Event,
}

/// Lazily-allocated CUDA Event triple that incurs zero overhead when disabled and requires zero
/// additional GPU stream synchronization when enabled (elapsed times are read only after the
/// round's existing host D2H sync).
#[derive(Default)]
pub struct SpecGpuTimer {
    enabled: bool,
    events: Option<EventTriple>,
    started: bool,
    has_mid: bool,
    has_end: bool,
    last: Option<SpecGpuTiming>,
}

impl SpecGpuTimer {
    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.started = false;
            self.has_mid = false;
            self.has_end = false;
            self.last = None;
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Records the round-start CUDA event on `stream` (no-op when disabled).
    #[inline]
    pub fn mark_start(&mut self, sess: &Session, stream: OnecatStream) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if self.events.is_none() {
            self.events = Some(EventTriple {
                start: Event::new(sess, true)?,
                mid: Event::new(sess, true)?,
                end: Event::new(sess, true)?,
            });
        }
        self.started = false;
        self.has_mid = false;
        self.has_end = false;
        self.last = None;
        if let Some(ref ev) = self.events {
            ev.start.record(stream)?;
            self.started = true;
        }
        Ok(())
    }

    /// Records the boundary between draft and target verify on `stream` (no-op when disabled).
    #[inline]
    pub fn mark_after_draft(&mut self, stream: OnecatStream) -> Result<()> {
        if !self.enabled || !self.started {
            return Ok(());
        }
        if let Some(ref ev) = self.events {
            ev.mid.record(stream)?;
            self.has_mid = true;
        }
        Ok(())
    }

    /// Records the end of target verify (+ LM head) on `stream` (no-op when disabled).
    #[inline]
    pub fn mark_after_verify(&mut self, stream: OnecatStream) -> Result<()> {
        if !self.enabled || !self.started {
            return Ok(());
        }
        if let Some(ref ev) = self.events {
            ev.end.record(stream)?;
            self.has_end = true;
        }
        Ok(())
    }

    /// Computes elapsed GPU microseconds AFTER the caller's existing stream/event sync has already
    /// completed (never forces an extra GPU synchronization).
    #[inline]
    pub fn finish_already_synced(&mut self, fused_super_graph: bool) {
        if !self.enabled || !self.started || !self.has_end {
            return;
        }
        let Some(ref ev) = self.events else {
            return;
        };
        let Ok(total_gpu_us) = Event::elapsed_us(&ev.start, &ev.end) else {
            return;
        };
        if !total_gpu_us.is_finite() || total_gpu_us < 0.0 {
            return;
        }
        let (draft_us, verify_us) = if !fused_super_graph && self.has_mid {
            match (
                Event::elapsed_us(&ev.start, &ev.mid),
                Event::elapsed_us(&ev.mid, &ev.end),
            ) {
                (Ok(d), Ok(v)) if d.is_finite() && v.is_finite() && d >= 0.0 && v >= 0.0 => {
                    (Some(d), Some(v))
                }
                _ => (None, None),
            }
        } else {
            (None, None)
        };
        self.last = Some(SpecGpuTiming {
            draft_us,
            verify_us,
            total_gpu_us,
            fused_super_graph,
        });
        self.started = false;
        self.has_mid = false;
        self.has_end = false;
    }

    #[inline]
    pub fn take_last(&mut self) -> Option<SpecGpuTiming> {
        self.last.take()
    }
}
