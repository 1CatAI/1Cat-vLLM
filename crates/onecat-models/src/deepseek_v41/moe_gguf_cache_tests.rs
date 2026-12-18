// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Layout of the GGUF MoE expert slot cache (host side; the GPU test is in
// moe_gguf_tests.rs).

use anyhow::Result;
use onecat_weights::ExpertColdBlock;

use super::{ExpertHomes, cache_layout, expert_bytes, slot_bytes, spare_slots};

/// Six experts of 0x300 / 0x100 bytes: 0, 3, 5 in a device bank, 1, 2, 4 at host positions
/// 2, 0, 1 (the load's order is the host run's, not the ids').
fn homes() -> ExpertHomes {
    let (h13, h2) = (0x7000_0000u64, 0x8000_0000u64);
    let (b13, b2) = (0x300u64, 0x100u64);
    let dev = |slot: u64| (0x1000 + slot * b13, 0x9000 + slot * b2);
    let host = |p: u64| (h13 + p * b13, h2 + p * b2);
    let at = [dev(0), host(2), host(0), dev(1), host(1), dev(2)];
    ExpertHomes {
        w13: at.iter().map(|a| a.0).collect(),
        w2: at.iter().map(|a| a.1).collect(),
        cold: (
            ExpertColdBlock {
                host_addr: 0x5000_0000,
                device_addr: h13,
                bytes: 3 * b13,
            },
            ExpertColdBlock {
                host_addr: 0x6000_0000,
                device_addr: h2,
                bytes: 3 * b2,
            },
        ),
    }
}

#[test]
fn layout_puts_device_experts_then_spare_slots_and_host_positions() -> Result<()> {
    let h = homes();
    assert_eq!(expert_bytes(&h)?, (0x300, 0x100));
    assert_eq!(slot_bytes((0x300, 0x100)), 0x400);
    assert_eq!(slot_bytes((0x301, 0x1)), 0x500);
    let lay = cache_layout(&h, 2, 0xA000_0000)?;
    assert_eq!((lay.num_slots, lay.num_host), (5, 3));
    // where: slot ids for 0, 3, 5; -(p + 1) for 1, 2, 4; then owners, stamps, clock.
    assert_eq!(&lay.state[..6], &[0, -3, -1, 1, -2, 2]);
    assert_eq!(&lay.state[6..11], &[0, 3, 5, -1, -1]);
    assert!(lay.state[11..].iter().all(|&v| v == 0));
    assert_eq!(lay.state.len(), 6 + 2 * 5 + 1);
    let slots13 = &lay.addrs[..5];
    let slots2 = &lay.addrs[5..10];
    assert_eq!(slots13, &[0x1000, 0x1300, 0x1600, 0xA000_0000, 0xA000_0400]);
    assert_eq!(slots2, &[0x9000, 0x9100, 0x9200, 0xA000_0300, 0xA000_0700]);
    assert_eq!(&lay.addrs[10..13], &[0x7000_0000, 0x7000_0300, 0x7000_0600]);
    assert_eq!(&lay.addrs[13..16], &[0x8000_0000, 0x8000_0100, 0x8000_0200]);
    assert_eq!(&lay.addrs[16..], &[0, 0, 0, 0]);
    Ok(())
}

#[test]
fn layout_refuses_homes_that_disagree() {
    let mut h = homes();
    h.w2[1] = h.w2[2];
    assert!(cache_layout(&h, 0, 0).is_err());
    let mut h = homes();
    h.cold.1.bytes += 1;
    assert!(expert_bytes(&h).is_err());
}

#[test]
fn spare_slots_leave_headroom_and_kv() {
    let gib = 1u64 << 30;
    // 8 GiB free, 5 GiB headroom, 1.5 GiB KV: 1.5 GiB over 40 layers of 2 MiB slots.
    let per_layer = 40 * 2 * (1u64 << 20);
    assert_eq!(
        spare_slots(8 * gib, 5 * gib, gib * 3 / 2, per_layer, 154),
        19
    );
    assert_eq!(
        spare_slots(8 * gib, 5 * gib, gib * 3 / 2, per_layer, 10),
        10
    );
    assert_eq!(spare_slots(6 * gib, 5 * gib, 2 * gib, per_layer, 154), 0);
    assert_eq!(spare_slots(8 * gib, 0, 0, 0, 154), 0);
}
