// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for PLE page-cache warm-up, foreground cooldown, and self-eviction cap.

use super::*;

static TEST_LOCK: Mutex<()> = Mutex::new(());
static TEST_FILE_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempFile(PathBuf);

impl TempFile {
    fn new(label: &str, data: &[u8]) -> Self {
        let seq = TEST_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "onecat_ple_prefetch_{label}_{}_{seq}.bin",
            std::process::id()
        ));
        fs::write(&path, data).unwrap();
        Self(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct TestYieldHold;

impl TestYieldHold {
    fn enter() -> Self {
        PLE_PREFETCH_YIELD_DEPTH.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for TestYieldHold {
    fn drop(&mut self) {
        PLE_PREFETCH_YIELD_DEPTH.fetch_sub(1, Ordering::AcqRel);
    }
}

fn reset_global_state() {
    join_ple_prefetch();
    if let Some(lock) = PLE_PREFETCH_HANDLES.get()
        && let Ok(mut map) = lock.lock()
    {
        map.clear();
    }
    PLE_PREFETCH_INFLIGHT.store(0, Ordering::Release);
    PLE_PREFETCH_YIELD_DEPTH.store(0, Ordering::Release);
    PLE_PREFETCH_LAST_FG_MS.store(0, Ordering::Release);
    PLE_PREFETCH_BYTES_DONE.store(0, Ordering::Release);
    PLE_PREFETCH_BYTES_TOTAL.store(0, Ordering::Release);
    PLE_PREFETCH_TRACKED.store(false, Ordering::Release);
    PLE_PREFETCH_COMPLETED_ONCE.store(false, Ordering::Release);
}

#[test]
fn ple_warmup_snapshot_progress_pct_bounds() {
    let starting = PleWarmupSnapshot {
        active: true,
        bytes_done: 0,
        bytes_total: 20_000_000_000,
        completed_once: false,
    };
    assert!((starting.progress_pct() - 0.0).abs() < 1e-9);

    let quarter = PleWarmupSnapshot {
        active: true,
        bytes_done: 5_000_000_000,
        bytes_total: 20_000_000_000,
        completed_once: false,
    };
    assert!((quarter.progress_pct() - 25.0).abs() < 1e-9);

    let clamped = PleWarmupSnapshot {
        active: false,
        bytes_done: 25_000_000_000,
        bytes_total: 20_000_000_000,
        completed_once: true,
    };
    assert!((clamped.progress_pct() - 100.0).abs() < 1e-9);

    let zero_inactive = PleWarmupSnapshot {
        active: false,
        bytes_done: 0,
        bytes_total: 0,
        completed_once: true,
    };
    assert!((zero_inactive.progress_pct() - 100.0).abs() < 1e-9);

    let zero_active = PleWarmupSnapshot {
        active: true,
        bytes_done: 0,
        bytes_total: 0,
        completed_once: false,
    };
    assert!((zero_active.progress_pct() - 0.0).abs() < 1e-9);
}

#[test]
fn prefetch_yields_to_foreground_read_and_completes_without_join() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_global_state();

    assert!(ple_warmup_status().is_none());
    assert!(!ple_prefetch_active());
    {
        let noop = PlePrefetchYieldGuard::enter();
        assert!(!noop.is_active());
        assert_eq!(PLE_PREFETCH_YIELD_DEPTH.load(Ordering::Acquire), 0);
    }

    let file_len = 256 * 1024usize;
    let data: Vec<u8> = (0..file_len)
        .map(|i| ((i.wrapping_mul(31) + 7) & 0xFF) as u8)
        .collect();
    let tmp = TempFile::new("yield_and_complete", &data);
    let key = fs::canonicalize(&tmp.0).unwrap_or_else(|_| tmp.0.clone());

    let total = file_len as u64;
    {
        let _hold = TestYieldHold::enter();
        let started = spawn_ple_prefetch_with_slice(key.clone(), total, 64 * 1024, 4096, 40);
        assert!(started);
        // Duplicate spawn for the same in-flight file must be skipped.
        let dup = spawn_ple_prefetch_with_slice(key.clone(), total, 64 * 1024, 4096, 40);
        assert!(!dup);
        assert!(ple_prefetch_active());

        {
            let fg_yield = PlePrefetchYieldGuard::enter();
            assert!(fg_yield.is_active());
            assert_eq!(PLE_PREFETCH_YIELD_DEPTH.load(Ordering::Acquire), 2);

            // Foreground mmap read completes immediately without joining prefetch.
            let mmap = MmapReadOnly::open_random(&tmp.0).unwrap();
            let slice = mmap.as_slice();
            assert_eq!(slice.len(), file_len);
            assert_eq!(slice[0], data[0]);
            assert_eq!(slice[file_len / 2], data[file_len / 2]);
            assert_eq!(slice[file_len - 1], data[file_len - 1]);
        }
        assert_eq!(PLE_PREFETCH_YIELD_DEPTH.load(Ordering::Acquire), 1);

        // While foreground yield is held, background I/O remains paused at 0 bytes.
        thread::sleep(Duration::from_millis(15));
        let snap = ple_warmup_status().unwrap();
        assert!(snap.active);
        assert_eq!(snap.bytes_done, 0);
        assert_eq!(snap.bytes_total, file_len as u64);
        assert!(!snap.completed_once);
        assert!((snap.progress_pct() - 0.0).abs() < 1e-9);
    }
    assert_eq!(PLE_PREFETCH_YIELD_DEPTH.load(Ordering::Acquire), 0);

    // Background warm-up resumes after cooldown and flips active -> false on its own.
    let deadline = Instant::now() + Duration::from_secs(5);
    while ple_prefetch_active() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(!ple_prefetch_active());

    let done = ple_warmup_status().unwrap();
    assert!(!done.active);
    assert_eq!(done.bytes_done, file_len as u64);
    assert_eq!(done.bytes_total, file_len as u64);
    assert!(done.completed_once);
    assert!((done.progress_pct() - 100.0).abs() < 1e-9);

    join_ple_prefetch();
    assert!(!ple_prefetch_active());
    reset_global_state();
}

#[test]
fn foreground_cooldown_pauses_background_between_short_decode_rounds() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_global_state();

    let file_len = 256 * 1024usize;
    let data = vec![0xA5u8; file_len];
    let tmp = TempFile::new("fg_cooldown", &data);
    let key = fs::canonicalize(&tmp.0).unwrap_or_else(|_| tmp.0.clone());

    // Simulate active decoding: short <1ms foreground guards spaced 12ms apart
    // while cooldown is 80ms -> background I/O must stay completely paused at 0 bytes.
    PLE_PREFETCH_LAST_FG_MS.store(monotonic_ms(), Ordering::Release);
    assert!(spawn_ple_prefetch_with_slice(
        key,
        file_len as u64,
        64 * 1024,
        4096,
        80
    ));
    for _ in 0..4 {
        {
            let g = PlePrefetchYieldGuard::enter();
            assert!(g.is_active());
        }
        thread::sleep(Duration::from_millis(12));
        let snap = ple_warmup_status().unwrap();
        assert!(snap.active);
        assert_eq!(snap.bytes_done, 0);
    }

    // Once foreground stops touching PLE, cooldown expires and warm-up completes cleanly.
    let deadline = Instant::now() + Duration::from_secs(5);
    while ple_prefetch_active() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(!ple_prefetch_active());
    assert_eq!(ple_warmup_status().unwrap().bytes_done, file_len as u64);
    reset_global_state();
}

#[test]
fn self_eviction_detector_trips_on_flat_residency_and_allows_normal_growth() {
    let file_len = 51_200_245_760u64; // Flash-Next 51.20 GB PLE table
    let window = 2 * 1024 * 1024 * 1024u64; // 2 GiB read window (~21.4 expected samples / 512)
    let samples = 512usize;

    // Clean growth: +20 samples (~100% of expected) -> keep warming.
    assert!(!is_self_evicting(window, file_len, samples, 100, 120));
    // Mild transient noise: +6 samples (~28% >= 25%) -> keep warming.
    assert!(!is_self_evicting(window, file_len, samples, 100, 106));
    // Cache ceiling reached: 0 net gain over 2 GiB read -> self-evicting!
    assert!(is_self_evicting(window, file_len, samples, 350, 350));
    // Active regression: residency dropped -> self-evicting!
    assert!(is_self_evicting(window, file_len, samples, 350, 340));
    // Near-full (>= 96%) never false-trips on final stretch.
    assert!(!is_self_evicting(window, file_len, samples, 495, 497));
    // Too-small window (< 8 expected samples) does not false-trip.
    assert!(!is_self_evicting(
        512 * 1024 * 1024,
        file_len,
        samples,
        200,
        200
    ));
}

#[test]
fn start_ple_prefetch_if_cold_skips_respawn_after_eviction_capped_pass() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_global_state();

    let data = vec![0x42u8; 64 * 1024];
    let tmp = TempFile::new("eviction_capped_skip", &data);
    let key = fs::canonicalize(&tmp.0).unwrap_or_else(|_| tmp.0.clone());
    let mmap = MmapReadOnly::open_random(&tmp.0).unwrap();

    // Seed an earlier eviction-capped completion for this canonical table path.
    let lock = PLE_PREFETCH_HANDLES.get_or_init(|| Mutex::new(HashMap::new()));
    lock.lock().unwrap().insert(
        key.clone(),
        PrefetchEntry::Finished {
            eviction_capped: true,
            finished_at: Instant::now(),
        },
    );
    // Even if OS pages were dropped on Linux, Phase-2 init_ple_state must NOT respawn.
    if let Ok(file) = File::open(&tmp.0) {
        ops_mem::fadvise_dontneed(&file, 0, data.len() as i64);
    }

    start_ple_prefetch_if_cold(&tmp.0, &mmap);
    assert!(!ple_prefetch_active());
    let snap = ple_warmup_status().unwrap();
    assert!(!snap.active);
    assert!(snap.completed_once);
    assert_eq!(snap.bytes_done, data.len() as u64);

    reset_global_state();
}

#[test]
fn start_ple_prefetch_if_cold_skips_when_already_warm() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_global_state();

    let data = vec![0x5Au8; 16 * 1024];
    let tmp = TempFile::new("already_warm", &data);
    let mmap = MmapReadOnly::open_random(&tmp.0).unwrap();
    // Touch every page so the temp file is resident in the OS page cache.
    let mut sum = 0usize;
    for &b in mmap.as_slice().iter().step_by(4096) {
        sum += b as usize;
    }
    assert!(sum > 0);

    start_ple_prefetch_if_cold(&tmp.0, &mmap);
    assert!(!ple_prefetch_active());
    let snap = ple_warmup_status().unwrap();
    assert!(!snap.active);
    assert_eq!(snap.bytes_done, data.len() as u64);
    assert_eq!(snap.bytes_total, data.len() as u64);
    assert!(snap.completed_once);
    assert!((snap.progress_pct() - 100.0).abs() < 1e-9);

    reset_global_state();
}

#[test]
fn decode_ple_rows_parallel_matches_serial_across_token_counts() {
    let num_rows = 256usize;
    let row_dim = 128usize;
    let table: Vec<u8> = (0..num_rows * row_dim)
        .map(|i| ((i.wrapping_mul(17) + 3) & 0xFF) as u8)
        .collect();
    let mut lut = [0u16; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = ((i as u16).wrapping_mul(257)) ^ 0x3C00;
    }

    for n in [0usize, 1, 16, 17, 36, 64, 512, 513, 2071] {
        let total_rows = n * 16;
        let row_offs: Vec<usize> = (0..total_rows)
            .map(|r| ((r.wrapping_mul(29) + 11) % num_rows) * row_dim)
            .collect();
        let mut serial = vec![0u16; total_rows * row_dim];
        let mut par = vec![0u16; total_rows * row_dim];

        decode_ple_rows_serial(&table, &row_offs, row_dim, &lut, &mut serial);
        decode_ple_rows_parallel(&table, &row_offs, row_dim, &lut, &mut par, n);
        assert_eq!(par, serial, "parity mismatch at num_tokens={n}");
    }
}

#[test]
fn rsi_0066_prefetch_resolves_local_sidecar_and_never_falls_back_externally() {
    let seq = TEST_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "onecat_ple_prefetch_reloc_{}_{seq}",
        std::process::id()
    ));
    let old_dir = root.join("old");
    let new_dir = root.join("new");
    fs::create_dir_all(&old_dir).unwrap();
    fs::create_dir_all(&new_dir).unwrap();

    let old_bin = old_dir.join("ple_ngram_fp8.bin");
    let new_bin = new_dir.join("ple_ngram_fp8.bin");
    fs::write(&old_bin, vec![1u8; 64]).unwrap();
    fs::write(&new_bin, vec![2u8; 64]).unwrap();
    let meta = serde_json::json!({
        "table_file": old_bin.to_string_lossy(),
        "num_rows": 16,
        "row_dim": 4
    });
    fs::write(new_dir.join("ple_meta.json"), meta.to_string()).unwrap();

    // Relocated legacy pack uses new_dir's local sidecar, NOT old_dir's.
    assert_eq!(resolve_ple_bin_path(&new_dir), Some(new_bin.clone()));

    // Truncated local sidecar must not be prefetched.
    fs::write(&new_bin, vec![2u8; 16]).unwrap();
    assert_eq!(resolve_ple_bin_path(&new_dir), None);

    // Missing local sidecar must NOT fall back to old_bin even though old_bin exists.
    fs::remove_file(&new_bin).unwrap();
    assert_eq!(resolve_ple_bin_path(&new_dir), None);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn issue_1932_ple_residency_policy_validation_mlock_and_eviction_cooldown() {
    use onecat_plan::PleResidencyPolicy;

    assert!(PleResidencyPolicy::default().validate().is_ok());
    assert!(
        PleResidencyPolicy {
            pin: true,
            rewarm_threshold_pct: Some(95),
        }
        .validate()
        .is_ok()
    );
    assert!(
        PleResidencyPolicy {
            pin: false,
            rewarm_threshold_pct: Some(0),
        }
        .validate()
        .is_err()
    );
    assert!(
        PleResidencyPolicy {
            pin: false,
            rewarm_threshold_pct: Some(100),
        }
        .validate()
        .is_err()
    );

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_global_state();

    // Small 8 KiB file pins cleanly with `mlock(2)` under default RLIMIT_MEMLOCK.
    let tmp = TempFile::new("ple_pin_ok", &vec![0x5Au8; 8192]);
    let mmap = Arc::new(MmapReadOnly::open_random(&tmp.0).unwrap());
    configure_ple_residency(PleResidencyPolicy {
        pin: true,
        rewarm_threshold_pct: None,
    });
    apply_ple_residency_policy(&tmp.0, &mmap).expect("small mlock should succeed");
    assert!(ple_warmup_status().unwrap().completed_once);

    // Expired `eviction_capped` entry must NOT permanently lock out re-warm.
    let key = fs::canonicalize(&tmp.0).unwrap();
    let lock = PLE_PREFETCH_HANDLES.get_or_init(|| Mutex::new(HashMap::new()));
    lock.lock().unwrap().insert(
        key.clone(),
        PrefetchEntry::Finished {
            eviction_capped: true,
            finished_at: Instant::now() - PLE_EVICT_COOLDOWN - Duration::from_secs(1),
        },
    );
    assert_eq!(check_or_reap(&key), PrefetchCheck::FinishedClean);

    configure_ple_residency(PleResidencyPolicy::default());
    reset_global_state();
}
