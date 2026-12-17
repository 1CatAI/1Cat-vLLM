// SPDX-License-Identifier: Apache-2.0
//! Draft-only sliding KV. Keep logical positions absolute for RoPE, masking and split-K.
use crate::{MtpRoundInput, StepInput};
use anyhow::{Result, ensure};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, PinnedBuf, Session};

#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    pub window: usize,
    page: usize,
    pages: usize,
    slots: usize,
}

impl Layout {
    pub fn new(window: i32, page: usize, slots: usize, k: usize) -> Option<Self> {
        if window <= 0 || page == 0 || slots == 0 || k >= page {
            return None;
        }
        // One unaligned window plus all uncommitted positions, including rejected suffix.
        let pages = (window as usize + k + page - 1).div_ceil(page);
        let blocks = pages.checked_mul(slots)?.checked_add(1)?;
        if blocks.checked_mul(page)? > i32::MAX as usize {
            return None;
        }
        Some(Self {
            window: window as usize,
            page,
            pages,
            slots,
        })
    }
    pub fn blocks(self) -> usize {
        self.pages * self.slots + 1
    }
    fn block(self, slot: usize, logical: usize) -> i32 {
        (slot * self.pages + logical % self.pages) as i32
    }
    fn token(self, slot: usize, p: usize) -> i32 {
        self.block(slot, p / self.page) * self.page as i32 + (p % self.page) as i32
    }
    fn dummy(self) -> i32 {
        (self.blocks() - 1) as i32
    }

    pub(super) fn prefill(
        self,
        input: &StepInput,
        pool: &crate::blocks::HybridGdnPool,
        active: usize,
        slots: &mut [i32],
    ) -> Result<()> {
        slots.fill(-1);
        for i in 0..input.num_seqs as usize {
            let slot = active_slot(input, i, pool, active)?;
            let start = input.query_start_loc[i] as usize;
            let end = input.query_start_loc[i + 1] as usize;
            let len = input.seq_lens[i] as usize;
            ensure!(
                slot < self.slots && start <= end && end <= slots.len() && len >= end - start,
                "invalid draft prefill range"
            );
            // Never let multiple CTAs race for the same slot in a long chunk.
            let count = (end - start).min(self.window);
            for (j, x) in slots[end - count..end].iter_mut().enumerate() {
                *x = self.token(slot, len - count + j);
            }
        }
        Ok(())
    }
}

/// Read-only DFlash2 sliding-ring geometry shared lock-free between Main Path and Prefill Lane.
#[derive(Clone, Copy, Debug)]
pub(super) struct RingMeta {
    pub layout: Layout,
    pub active: usize,
    pub parts: [(usize, usize); 2],
}

pub(super) struct Ring {
    pub meta: RingMeta,
    pub table: DeviceBuffer,
    host: PinnedBuf<i32>,
    prefill_device: DeviceBuffer,
    prefill_host: PinnedBuf<i32>,
}
impl Ring {
    pub fn alloc(
        sess: &Session,
        meta: RingMeta,
        entries: usize,
        tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        Ok(Self {
            meta,
            table: sess.alloc_zeroed(entries * 4, stream)?,
            host: PinnedBuf::filled(entries, meta.layout.dummy())?,
            prefill_device: sess.alloc_buffer(tokens * 4)?,
            prefill_host: PinnedBuf::filled(tokens, -1)?,
        })
    }
    pub fn prefill(
        &mut self,
        input: &StepInput,
        pool: &crate::blocks::HybridGdnPool,
        active: usize,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let host = &mut self.prefill_host[..input.num_tokens as usize];
        self.meta.layout.prefill(input, pool, active, host)?;
        self.prefill_device.copy_from_host_slice(host, stream)?;
        Ok(DevicePtr::from_buf(&self.prefill_device))
    }

    pub fn draft(
        &mut self,
        round: Option<&MtpRoundInput>,
        stride: usize,
        k1: usize,
        slots: &mut [i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let l = self.meta.layout;
        for (i, row) in slots.chunks_exact_mut(k1).enumerate() {
            let (lo, hi) = if let Some(r) = round.filter(|r| i < r.num_seqs as usize) {
                let slot = r.mtp_seq_slots[i] as usize;
                let p = r.base_kv_lens[i] as usize;
                ensure!(
                    slot < self.meta.active && p <= i32::MAX as usize && k1 <= l.page,
                    "invalid draft ring row"
                );
                let lo = p.saturating_sub(l.window - 1) / l.page;
                let hi = (p + k1).div_ceil(l.page);
                ensure!(
                    hi <= stride && hi - lo <= l.pages,
                    "draft window exceeds page table"
                );
                for b in lo..hi {
                    self.host[i * stride + b] = l.block(slot, b);
                }
                for (j, x) in row.iter_mut().enumerate() {
                    *x = l.token(slot, p + j);
                }
                (lo, hi)
            } else {
                self.host[i * stride] = l.dummy();
                for (j, x) in row.iter_mut().enumerate() {
                    *x = l.dummy() * l.page as i32 + j as i32;
                }
                (0, 1)
            };
            let start = i * stride + lo;
            onecat_ops::mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(&self.table, start * 4),
                &self.host[start..i * stride + hi],
                stream,
            )?;
        }
        Ok(())
    }
}

use super::{Qwen4MoeRank, types::Qwen4DFlash2Shared};
use crate::blocks::HybridGdnPool;
use onecat_ops::{HostMutPtr, HostPtr, mem};

fn physical(pool: &HybridGdnPool, slot: i32) -> Result<usize> {
    let phys = pool.translate_slot(slot) as usize;
    ensure!(
        phys < pool.phys_total_slots,
        "unmapped draft checkpoint slot"
    );
    Ok(phys)
}

// Even a request without speculation can seed a later speculative prefix hit.
fn active_slot(input: &StepInput, i: usize, pool: &HybridGdnPool, active: usize) -> Result<usize> {
    let slot = input.mtp_seq_slots.get(i).copied().unwrap_or(-1);
    if slot < 0 {
        return Ok(active + physical(pool, input.state_slots[i])?);
    }
    ensure!((slot as usize) < active, "bad active draft slot");
    Ok(slot as usize)
}

impl RingMeta {
    pub(super) fn bytes(&self, s: &Qwen4DFlash2Shared) -> usize {
        self.layout.pages * (self.parts[0].1 + self.parts[1].1) * 2 * s.num_layers
    }
    fn visit(
        &self,
        s: &Qwen4DFlash2Shared,
        mut op: impl FnMut(&DeviceBuffer, usize, usize) -> Result<()>,
    ) -> Result<()> {
        for buf in s.k_caches.iter().chain(&s.v_caches) {
            for (off, width) in self.parts {
                if width > 0 {
                    let bytes = width * self.layout.pages;
                    ensure!(
                        off + bytes * self.layout.slots <= buf.len(),
                        "draft checkpoint layout"
                    );
                    op(buf, off, bytes)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn sync_prefix(
        &self,
        s: &Qwen4DFlash2Shared,
        pool: &HybridGdnPool,
        input: &StepInput,
        copies: &[(i32, i32)],
        restore: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if restore {
            // No stale bytes from an earlier owner may enter a short disk snapshot.
            for (i, &slot) in input.state_slots.iter().enumerate() {
                if input.reset_state_slots.contains(&slot) {
                    let dst = active_slot(input, i, pool, self.active)?;
                    ensure!(dst < self.layout.slots, "draft reset exceeds ring");
                    self.visit(s, |buf, off, n| {
                        mem::memset_async(
                            DeviceMutPtr::from_buf_offset(buf, off + dst * n),
                            0,
                            n,
                            stream,
                        )
                    })?;
                }
            }
        }
        for &(a, b) in copies {
            let (prefix, seq) = if restore { (a, b) } else { (b, a) };
            let i = input
                .state_slots
                .iter()
                .position(|&v| v == seq)
                .ok_or_else(|| anyhow::anyhow!("missing draft checkpoint row"))?;
            let live = active_slot(input, i, pool, self.active)?;
            let saved = self.active + physical(pool, prefix)?;
            ensure!(
                live < self.layout.slots && saved < self.layout.slots && live != saved,
                "draft prefix slot collision"
            );
            let (src, dst) = if restore {
                (saved, live)
            } else {
                (live, saved)
            };
            self.visit(s, |buf, off, n| {
                mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(buf, off + dst * n),
                    DevicePtr::from_buf_offset(buf, off + src * n),
                    n,
                    stream,
                )
            })?;
        }
        Ok(())
    }
}

impl Ring {
    pub fn sync_prefix(
        &self,
        s: &Qwen4DFlash2Shared,
        pool: &HybridGdnPool,
        input: &StepInput,
        copies: &[(i32, i32)],
        restore: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        self.meta
            .sync_prefix(s, pool, input, copies, restore, stream)
    }
}
impl Qwen4MoeRank {
    pub(super) fn draft_snapshot_bytes(&self) -> usize {
        self.dflash2.as_ref().map_or(0, |df| {
            df.ring.as_ref().map_or(0, |r| r.meta.bytes(&df.shared))
        })
    }
    pub(super) fn draft_host_copy(
        &self,
        slot: usize,
        total: usize,
        dst: Option<HostMutPtr>,
        src: Option<HostPtr>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Ok(());
        };
        let Some(r) = &df.ring else { return Ok(()) };
        let m = r.meta;
        let idx = m.active + physical(&self.shared.gdn_pool, slot as i32)?;
        ensure!(idx < m.layout.slots, "draft host slot outside ring");
        let mut host = total - m.bytes(&df.shared);
        m.visit(&df.shared, |buf, off, n| {
            ensure!(host + n <= total, "short draft checkpoint");
            if let Some(d) = dst {
                mem::memcpy_d2h_host_async(
                    d.byte_add(host),
                    DevicePtr::from_buf_offset(buf, off + idx * n),
                    n,
                    stream,
                )?;
            } else if let Some(p) = src {
                mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(buf, off + idx * n),
                    p.byte_add(host),
                    n,
                    stream,
                )?;
            }
            host += n;
            Ok(())
        })?;
        ensure!(host == total, "incomplete draft checkpoint");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wraps_and_rejects_without_overwriting_visible_tokens() {
        let l = Layout::new(2048, 16, 4, 7).unwrap();
        assert_eq!(l.blocks(), 521);
        let mut cache = vec![usize::MAX; l.blocks() * 16];
        for slot in [3, 0, 2, 1] {
            for p in 0..2048 {
                cache[l.token(slot, p) as usize] = p;
            }
        }
        for p in 2048..6400 {
            for slot in [1, 3, 0, 2] {
                for j in 0..=7 {
                    cache[l.token(slot, p + j) as usize] = if j == 0 { p } else { usize::MAX };
                }
                for q in [p - 2047, p - 2046, p - 1, p] {
                    assert_eq!(cache[l.token(slot, q) as usize], q);
                }
            }
        }
        assert!(
            cache[l.dummy() as usize * 16..]
                .iter()
                .all(|&x| x == usize::MAX)
        );
    }
    #[test]
    fn absolute_page_table_covers_all_alignments() {
        assert!(Layout::new(0, 16, 8, 7).is_none());
        assert!(Layout::new(2048, 4, 8, 7).is_none());
        for k in 1..=7 {
            let l = Layout::new(2048, 16, 8, k).unwrap();
            for p in [0usize, 2047, 2048, 4096, 819200, 1024000] {
                for b in p..p + 16 {
                    let lo = b.saturating_sub(2047) / 16;
                    let hi = (b + k) / 16;
                    assert!(hi - lo < l.pages);
                    for q in [b.saturating_sub(2047), b, b + k] {
                        assert_eq!(l.token(7, q), l.block(7, q / 16) * 16 + (q % 16) as i32);
                        assert!(l.token(7, q) < l.dummy() * 16);
                    }
                }
            }
        }
    }
}
