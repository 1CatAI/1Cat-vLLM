// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Complete Inkling-2 & Inkling-2-Mini SConv L2 CPU HiCache host offload.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatStream};

use super::Inkling2Rank;

/// Iterates `(state_idx, host_byte_offset, slot_bytes)` for every active (`slot_bytes > 0`)
/// `Inkling2Rank` SConv state buffer in deterministic packed host-buffer order.
#[inline]
fn for_each_sconv_segment<E>(
    slot_sizes: impl IntoIterator<Item = usize>,
    mut f: impl FnMut(usize, usize, usize) -> std::result::Result<(), E>,
) -> std::result::Result<usize, E> {
    let mut host_off = 0usize;
    for (idx, sz) in slot_sizes.into_iter().enumerate() {
        if sz == 0 {
            continue;
        }
        f(idx, host_off, sz)?;
        host_off = host_off.saturating_add(sz);
    }
    Ok(host_off)
}

#[inline]
pub(super) fn sconv_host_bytes_total(slot_sizes: impl IntoIterator<Item = usize>) -> usize {
    slot_sizes
        .into_iter()
        .fold(0usize, |acc, sz| acc.saturating_add(sz))
}

impl Inkling2Rank {
    #[inline]
    fn total_state_slots(&self) -> usize {
        self.usable_state_slots + 1 + self.num_prefix_state_slots
    }

    #[inline]
    pub(super) fn sconv_host_bytes_per_slot(&self) -> usize {
        sconv_host_bytes_total(self.sconv_states.iter().map(|st| st.slot_bytes))
    }

    fn validate_sconv_slot(&self, op_name: &str, slot: usize) -> Result<usize> {
        let total_slots = self.total_state_slots();
        if slot >= total_slots {
            bail!("Inkling2Rank::{op_name}: slot {slot} >= total_state_slots {total_slots}");
        }
        for_each_sconv_segment(
            self.sconv_states.iter().map(|st| st.slot_bytes),
            |idx, _host_off, sz| {
                let end = (slot + 1).saturating_mul(sz);
                if end > self.sconv_states[idx].conv_state.len() {
                    bail!(
                        "Inkling2Rank::{op_name}: sconv_states[{idx}] len {} < required {end}",
                        self.sconv_states[idx].conv_state.len()
                    );
                }
                Ok(())
            },
        )
    }

    pub(super) fn evict_sconv_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let total_bytes = self.validate_sconv_slot("evict_gdn_slot_to_host_async", slot)?;
        if total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if dst_host_buf.is_null() {
            bail!("Inkling2Rank::evict_gdn_slot_to_host_async: dst_host_buf is null");
        }
        let copied = for_each_sconv_segment(
            self.sconv_states.iter().map(|st| st.slot_bytes),
            |idx, host_off, sz| {
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(host_off),
                    DevicePtr::from_buf_offset(&self.sconv_states[idx].conv_state, slot * sz),
                    sz,
                    dma_stream,
                )
            },
        )?;
        if copied != total_bytes {
            bail!("Inkling2Rank::evict_gdn_slot_to_host_async: copied {copied} != {total_bytes}");
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(copied)
    }

    pub(super) fn prefetch_sconv_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let total_bytes = self.validate_sconv_slot("prefetch_gdn_slot_from_host_async", slot)?;
        if total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if src_host_buf.is_null() {
            bail!("Inkling2Rank::prefetch_gdn_slot_from_host_async: src_host_buf is null");
        }
        let copied = for_each_sconv_segment(
            self.sconv_states.iter().map(|st| st.slot_bytes),
            |idx, host_off, sz| {
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(&self.sconv_states[idx].conv_state, slot * sz),
                    src_host_buf.byte_add(host_off),
                    sz,
                    dma_stream,
                )
            },
        )?;
        if copied != total_bytes {
            bail!(
                "Inkling2Rank::prefetch_gdn_slot_from_host_async: copied {copied} != {total_bytes}"
            );
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(copied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_sconv_segments(slot_sizes: &[usize]) -> (Vec<(usize, usize, usize)>, usize) {
        let mut segs = Vec::new();
        let total = for_each_sconv_segment::<std::convert::Infallible>(
            slot_sizes.iter().copied(),
            |idx, off, sz| {
                segs.push((idx, off, sz));
                Ok(())
            },
        )
        .expect("infallible sconv layout iteration");
        (segs, total)
    }

    fn assert_segments_contiguous(segs: &[(usize, usize, usize)], expected_total: usize) {
        let mut cursor = 0usize;
        for &(_idx, off, sz) in segs {
            assert!(sz > 0, "zero-sized segment must be skipped");
            assert_eq!(off, cursor, "gap or overlap in Inkling2 SConv host layout");
            cursor += sz;
        }
        assert_eq!(cursor, expected_total);
    }

    #[test]
    fn inkling2_sconv_layout_empty_for_pure_attention_model() {
        let (segs, total) = collect_sconv_segments(&[]);
        assert!(segs.is_empty());
        assert_eq!(total, 0);
        assert_eq!(sconv_host_bytes_total([]), 0);
    }

    #[test]
    fn inkling2_sconv_layout_packs_heterogeneous_ops_and_loop_passes_contiguously() {
        // Inkling-2-Mini SConv ops across heterogeneous widths, kernel sizes, and loop passes:
        //   - K/V SConv (channels=256, k=4 -> 1536 B) x2 passes
        //   - Global dynamic SConv (channels=512, k=8 -> 7168 B)
        //   - Post-attn / MLP SConv (channels=2048, k=4 -> 12288 B)
        //   - Degenerate kernel_size=1 entry (0 B) skipped cleanly without gap
        let specs: &[(usize, usize)] = &[
            (256, 4),
            (256, 4),
            (512, 8),
            (2048, 4),
            (256, 1),
            (256, 4),
            (256, 4),
            (2048, 4),
        ];
        let slot_sizes: Vec<usize> = specs
            .iter()
            .map(|&(ch, k)| ch * k.saturating_sub(1) * 2)
            .collect();
        let (segs, total) = collect_sconv_segments(&slot_sizes);

        let expected_total = 1536 + 1536 + 7168 + 12288 + 1536 + 1536 + 12288;
        assert_eq!(total, expected_total);
        assert_eq!(
            sconv_host_bytes_total(slot_sizes.iter().copied()),
            expected_total
        );
        assert_eq!(segs.len(), 7);
        assert_eq!(segs[0], (0, 0, 1536));
        assert_eq!(segs[2], (2, 3072, 7168));
        assert_eq!(segs[3], (3, 10_240, 12_288));
        // Entry 4 (0 B) skipped; entry 5 starts immediately at 22_528.
        assert_eq!(segs[4], (5, 22_528, 1536));
        assert_segments_contiguous(&segs, expected_total);
    }
}
