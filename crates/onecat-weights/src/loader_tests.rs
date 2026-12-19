// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Tests of the .1cw loader's host-memory and page-cache budgeting.

use super::{
    HostMemSnapshot, parse_cgroup_limit_bytes, parse_cgroup_reclaimable_file_bytes,
    parse_meminfo_snapshot, ple_evict_bytes_for_rank,
};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[test]
fn rsi_0072_partial_deficit_preserves_majority_of_35b_weights_and_ple() {
    // Exact 4x V100-32GB 35B FP8 geometry from RSI-0072:
    // MemTotal=67,095,113,728 B, MemAvailable=61,167,554,560 B,
    // 4x .1cw = 38,714,481,408 B, PLE = 20,480,458,752 B.
    let mem = HostMemSnapshot {
        mem_total_bytes: 67_095_113_728,
        mem_available_bytes: Some(61_167_554_560),
        cgroup_limit_bytes: None,
        cgroup_available_bytes: None,
    };
    let rank_total = 38_714_481_408u64;
    let this_rank = rank_total / 4;
    let ple = 20_480_458_752u64;
    let evict = ple_evict_bytes_for_rank(mem, rank_total, this_rank, ple);
    assert!(evict > 0 && evict < this_rank / 10);
    assert_eq!(evict % 4096, 0);
}

#[test]
fn rsi_0072_handles_tight_host_ample_host_cgroup_and_non_ple() {
    let ev = |m: HostMemSnapshot, rt: u64, tr: u64, p: u64| ple_evict_bytes_for_rank(m, rt, tr, p);
    // Ample 256 GiB host keeps 100% of .1cw + PLE.
    let ample = HostMemSnapshot {
        mem_total_bytes: 256 * GIB,
        mem_available_bytes: Some(240 * GIB),
        ..Default::default()
    };
    assert_eq!(ev(ample, 40 * GIB, 10 * GIB, 20 * GIB), 0);

    // Non-PLE pack never triggers PLE eviction.
    let host62 = HostMemSnapshot {
        mem_total_bytes: 62 * GIB,
        mem_available_bytes: Some(57 * GIB),
        ..Default::default()
    };
    assert_eq!(ev(host62, 40 * GIB, 10 * GIB, 0), 0);

    // Flash-Next on 62 GiB host (84 GiB .1cw + 51 GiB PLE): evicts 100% of .1cw so
    // 51 GiB PLE stays resident with zero decode page faults, while 256 GiB host retains 100%.
    let evict_fn = ev(host62, 84 * GIB, 21 * GIB, 51 * GIB);
    assert_eq!(evict_fn, 21 * GIB);
    assert_eq!(ev(ample, 84 * GIB, 21 * GIB, 51 * GIB), 0);

    // Cgroup 48 GiB container cap overrides 256 GiB host total.
    let cg48 = HostMemSnapshot {
        mem_total_bytes: 256 * GIB,
        mem_available_bytes: Some(240 * GIB),
        cgroup_limit_bytes: Some(48 * GIB),
        cgroup_available_bytes: Some(46 * GIB),
    };
    assert_eq!(ev(cg48, 40 * GIB, 10 * GIB, 20 * GIB), 5 * GIB);

    // Live memory pressure (MemAvailable = 32 GiB): evicts 80% safely.
    let busy = HostMemSnapshot {
        mem_total_bytes: 62 * GIB,
        mem_available_bytes: Some(32 * GIB),
        ..Default::default()
    };
    assert_eq!(ev(busy, 40 * GIB, 10 * GIB, 20 * GIB), 8 * GIB);

    // Tight 26 GiB container with 20 GiB PLE: evicts 100% of .1cw.
    let tight = HostMemSnapshot {
        mem_total_bytes: 62 * GIB,
        mem_available_bytes: Some(58 * GIB),
        cgroup_limit_bytes: Some(26 * GIB),
        cgroup_available_bytes: Some(25 * GIB),
    };
    assert_eq!(ev(tight, 40 * GIB, 10 * GIB, 20 * GIB), 10 * GIB);

    assert_eq!(
        parse_meminfo_snapshot("MemTotal:       65522572 kB\nMemAvailable:   59733940 kB\n"),
        Some((65_522_572 * 1024, Some(59_733_940 * 1024)))
    );
    assert_eq!(parse_cgroup_limit_bytes("max\n"), None);
    assert_eq!(parse_cgroup_limit_bytes("9223372036854771712\n"), None);
    assert_eq!(parse_cgroup_limit_bytes("51539607552\n"), Some(48 * GIB));
    let stat = "anon 100\ninactive_file 1048576\nactive_file 2097152\n";
    assert_eq!(parse_cgroup_reclaimable_file_bytes(stat), 3 * MIB);
}
