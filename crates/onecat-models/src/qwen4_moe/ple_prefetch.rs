// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Asynchronous multi-threaded PLE page-cache warm-up helpers (safe Rust).

use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use onecat_ops::mem as ops_mem;
use onecat_ops::mem::{MmapReadOnly, decode_fp8_row_lut, prefetch_t0};
use tracing::info;

const PLE_WARM_CHUNK_BYTES: usize = 64 * 1024 * 1024;
const PLE_WARM_READ_SLICE: usize = 1024 * 1024;
const PLE_YIELD_POLL_INTERVAL: Duration = Duration::from_millis(2);

static PLE_PREFETCH_INFLIGHT: AtomicUsize = AtomicUsize::new(0);
static PLE_PREFETCH_YIELD_DEPTH: AtomicUsize = AtomicUsize::new(0);
static PLE_PREFETCH_BYTES_DONE: AtomicU64 = AtomicU64::new(0);
static PLE_PREFETCH_BYTES_TOTAL: AtomicU64 = AtomicU64::new(0);
static PLE_PREFETCH_TRACKED: AtomicBool = AtomicBool::new(false);
static PLE_PREFETCH_COMPLETED_ONCE: AtomicBool = AtomicBool::new(false);
static PLE_PREFETCH_HANDLES: OnceLock<Mutex<HashMap<PathBuf, JoinHandle<()>>>> = OnceLock::new();

/// Snapshot of asynchronous PLE page-cache warm-up progress for `/v1/1cat/status` and routers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleWarmupSnapshot {
    pub active: bool,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub completed_once: bool,
}

impl PleWarmupSnapshot {
    /// Warm-up completion percentage in `0.0..=100.0`, rounded to 2 decimal places.
    #[inline]
    pub fn progress_pct(self) -> f64 {
        if self.bytes_total == 0 {
            return if self.active { 0.0 } else { 100.0 };
        }
        let clamped = self.bytes_done.min(self.bytes_total);
        let pct = (clamped as f64 / self.bytes_total as f64) * 100.0;
        (pct * 100.0).round() / 100.0
    }
}

/// Returns `true` while any background PLE page-cache warm-up thread is still running.
#[inline]
pub(crate) fn ple_prefetch_active() -> bool {
    PLE_PREFETCH_INFLIGHT.load(Ordering::Acquire) > 0
}

/// Returns live PLE warm-up telemetry, or `None` when no PLE table has been tracked in this process.
#[inline]
pub fn ple_warmup_status() -> Option<PleWarmupSnapshot> {
    if !PLE_PREFETCH_TRACKED.load(Ordering::Acquire) {
        return None;
    }
    let active = PLE_PREFETCH_INFLIGHT.load(Ordering::Acquire) > 0;
    let bytes_total = PLE_PREFETCH_BYTES_TOTAL.load(Ordering::Acquire);
    let bytes_done = PLE_PREFETCH_BYTES_DONE.load(Ordering::Acquire);
    let completed_once = PLE_PREFETCH_COMPLETED_ONCE.load(Ordering::Acquire);
    Some(PleWarmupSnapshot {
        active,
        bytes_done: bytes_done.min(bytes_total),
        bytes_total,
        completed_once,
    })
}

/// RAII guard that pauses background PLE warm-up I/O while a foreground request decodes its needed
/// PLE rows. Zero-cost single atomic load when warm (`!ple_prefetch_active()`).
pub(crate) struct PlePrefetchYieldGuard {
    entered: bool,
}

impl PlePrefetchYieldGuard {
    #[inline]
    pub(crate) fn enter() -> Self {
        if !ple_prefetch_active() {
            return Self { entered: false };
        }
        PLE_PREFETCH_YIELD_DEPTH.fetch_add(1, Ordering::AcqRel);
        Self { entered: true }
    }

    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.entered
    }
}

impl Drop for PlePrefetchYieldGuard {
    #[inline]
    fn drop(&mut self) {
        if self.entered {
            PLE_PREFETCH_YIELD_DEPTH.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

struct InflightJobGuard {
    file_len: u64,
    completed: bool,
}

impl Drop for InflightJobGuard {
    fn drop(&mut self) {
        if self.completed {
            PLE_PREFETCH_BYTES_DONE.store(self.file_len, Ordering::Release);
            PLE_PREFETCH_COMPLETED_ONCE.store(true, Ordering::Release);
        }
        PLE_PREFETCH_INFLIGHT.fetch_sub(1, Ordering::AcqRel);
    }
}

#[inline(always)]
pub(super) fn prefetch_ple_row(table: &[u8], off: usize, row_dim: usize) {
    prefetch_t0(table, off);
    if row_dim > 64 {
        prefetch_t0(table, off + 64);
    }
    if row_dim > 128 {
        prefetch_t0(table, off + 128);
    }
}

/// Decodes `row_offs` sequentially with L1 lookahead prefetch into `h_buf`.
#[inline]
pub(super) fn decode_ple_rows_serial(
    table: &[u8],
    row_offs: &[usize],
    row_dim: usize,
    fp8_lut: &[u16; 256],
    h_buf: &mut [u16],
) {
    let total_rows = row_offs.len();
    if total_rows == 0 || row_dim == 0 {
        return;
    }
    const PREFETCH_AHEAD: usize = 16;
    for &off in row_offs.iter().take(total_rows.min(PREFETCH_AHEAD)) {
        prefetch_ple_row(table, off, row_dim);
    }
    for (idx, &off) in row_offs.iter().enumerate() {
        if idx + PREFETCH_AHEAD < total_rows {
            prefetch_ple_row(table, row_offs[idx + PREFETCH_AHEAD], row_dim);
        }
        decode_fp8_row_lut(
            &table[off..off + row_dim],
            &mut h_buf[idx * row_dim..(idx + 1) * row_dim],
            fp8_lut,
        );
    }
}

/// Decodes only the current request's needed PLE rows in parallel across up to `min(8, num_tokens / 16)`
/// threads so cold page faults exploit concurrent NVMe queue depth without waiting for the full 20 GB table.
pub(super) fn decode_ple_rows_parallel(
    table: &[u8],
    row_offs: &[usize],
    row_dim: usize,
    fp8_lut: &[u16; 256],
    h_buf: &mut [u16],
    num_tokens: usize,
) {
    let total_rows = row_offs.len();
    let workers = (num_tokens / 16).min(8);
    if total_rows == 0 || row_dim == 0 || workers <= 1 {
        decode_ple_rows_serial(table, row_offs, row_dim, fp8_lut, h_buf);
        return;
    }
    let chunk_rows = total_rows.div_ceil(workers);
    let chunk_elems = chunk_rows * row_dim;
    thread::scope(|s| {
        let mut iter = row_offs
            .chunks(chunk_rows)
            .zip(h_buf.chunks_mut(chunk_elems));
        let first = iter.next();
        for (offs_chunk, dst_chunk) in iter {
            s.spawn(move || {
                decode_ple_rows_serial(table, offs_chunk, row_dim, fp8_lut, dst_chunk);
            });
        }
        if let Some((offs_chunk, dst_chunk)) = first {
            decode_ple_rows_serial(table, offs_chunk, row_dim, fp8_lut, dst_chunk);
        }
    });
}

fn resolve_ple_bin_path(pack_dir: &Path) -> Option<PathBuf> {
    if let Ok(meta) = fs::read_to_string(pack_dir.join("ple_meta.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&meta)
        && let Some(raw_table) = val.get("table_file").and_then(|v| v.as_str())
    {
        let local = onecat_weights::resolve_local_ple_sidecar_path(pack_dir, raw_table).ok()?;
        let file_meta = fs::metadata(&local).ok()?;
        if !file_meta.is_file() {
            return None;
        }
        if let (Some(rows), Some(dim)) = (
            val.get("num_rows").and_then(|v| v.as_u64()),
            val.get("row_dim").and_then(|v| v.as_u64()),
        ) && let Some(expected) = rows.checked_mul(dim)
            && file_meta.len() != expected
        {
            return None;
        }
        return Some(local);
    }
    let direct = pack_dir.join("ple_ngram_fp8.bin");
    direct.is_file().then_some(direct)
}

#[inline]
fn wait_while_yielded() -> u64 {
    let mut waited_ms = 0u64;
    let step_ms = PLE_YIELD_POLL_INTERVAL.as_millis() as u64;
    while PLE_PREFETCH_YIELD_DEPTH.load(Ordering::Acquire) > 0 {
        thread::sleep(PLE_YIELD_POLL_INTERVAL);
        waited_ms = waited_ms.saturating_add(step_ms);
    }
    waited_ms
}

fn warm_ple_file_with_slice(path: &Path, chunk_bytes: usize, read_slice: usize) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let file_len = file.metadata().map_or(0, |m| m.len() as usize);
    if file_len < 4096 {
        return false;
    }
    let chunk_bytes = chunk_bytes.max(4096);
    let read_slice = read_slice.clamp(4096, chunk_bytes);
    let t0 = Instant::now();
    let num_chunks = file_len.div_ceil(chunk_bytes);
    let threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(1, 16)
        .min(num_chunks.max(1));
    let next_chunk = AtomicUsize::new(0);
    let had_error = AtomicBool::new(false);
    let total_yield_ms = AtomicU64::new(0);
    thread::scope(|s| {
        let (file_ref, next_ref, err_ref, yield_ref) =
            (&file, &next_chunk, &had_error, &total_yield_ms);
        for _ in 0..threads {
            s.spawn(move || {
                let mut buf = vec![0u8; read_slice];
                loop {
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= num_chunks {
                        return;
                    }
                    let mut cur = ci * chunk_bytes;
                    let end = (cur + chunk_bytes).min(file_len);
                    while cur < end {
                        let waited = wait_while_yielded();
                        if waited > 0 {
                            yield_ref.fetch_add(waited, Ordering::Relaxed);
                        }
                        let take = (end - cur).min(buf.len());
                        let next_cur = cur + take;
                        let yielded = PLE_PREFETCH_YIELD_DEPTH.load(Ordering::Acquire) > 0;
                        if next_cur < end && !yielded {
                            let next_take = (end - next_cur).min(buf.len());
                            let off = next_cur as i64;
                            let len = next_take as i64;
                            ops_mem::fadvise_willneed(file_ref, off, len);
                        }
                        if file_ref
                            .read_exact_at(&mut buf[..take], cur as u64)
                            .is_err()
                        {
                            err_ref.store(true, Ordering::Release);
                            return;
                        }
                        PLE_PREFETCH_BYTES_DONE.fetch_add(take as u64, Ordering::Relaxed);
                        cur = next_cur;
                    }
                }
            });
        }
    });
    if had_error.load(Ordering::Acquire) {
        return false;
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let gb_s = if elapsed_s > 0.0 {
        (file_len as f64 / 1e9) / elapsed_s
    } else {
        0.0
    };
    let yield_ms = total_yield_ms.load(Ordering::Relaxed);
    info!(
        table = %path.display(),
        threads,
        gb = format_args!("{:.2}", file_len as f64 / 1e9),
        elapsed_s = format_args!("{:.3}", elapsed_s),
        gb_per_s = format_args!("{:.2}", gb_s),
        yield_ms,
        "completed parallel PLE page-cache warm-up"
    );
    true
}

fn is_inflight_or_reap(key: &Path) -> bool {
    let Some(lock) = PLE_PREFETCH_HANDLES.get() else {
        return false;
    };
    let stale = {
        let Ok(mut map) = lock.lock() else {
            return false;
        };
        let finished = match map.get(key) {
            Some(h) => h.is_finished(),
            None => return false,
        };
        if !finished {
            return true;
        }
        map.remove(key)
    };
    if let Some(h) = stale {
        let _ = h.join();
    }
    false
}

fn record_already_warm(file_len: u64) {
    if !ple_prefetch_active() {
        PLE_PREFETCH_BYTES_TOTAL.store(file_len, Ordering::Release);
        PLE_PREFETCH_BYTES_DONE.store(file_len, Ordering::Release);
        PLE_PREFETCH_COMPLETED_ONCE.store(true, Ordering::Release);
        PLE_PREFETCH_TRACKED.store(true, Ordering::Release);
    }
}

fn spawn_ple_prefetch_with_slice(
    key: PathBuf,
    file_len: u64,
    chunk_bytes: usize,
    read_slice: usize,
) -> bool {
    let lock = PLE_PREFETCH_HANDLES.get_or_init(|| Mutex::new(HashMap::new()));
    let stale = {
        let Ok(mut map) = lock.lock() else {
            return false;
        };
        let done = match map.get(&key) {
            Some(h) if !h.is_finished() => return false,
            Some(_) => true,
            None => false,
        };
        let removed = if done { map.remove(&key) } else { None };
        PLE_PREFETCH_BYTES_TOTAL.store(file_len, Ordering::Release);
        PLE_PREFETCH_BYTES_DONE.store(0, Ordering::Release);
        PLE_PREFETCH_INFLIGHT.fetch_add(1, Ordering::AcqRel);
        PLE_PREFETCH_TRACKED.store(true, Ordering::Release);

        let spawn_path = key.clone();
        let spawned = thread::Builder::new()
            .name("onecat-ple-prefetch".to_string())
            .spawn(move || {
                let mut guard = InflightJobGuard {
                    file_len,
                    completed: false,
                };
                guard.completed = warm_ple_file_with_slice(&spawn_path, chunk_bytes, read_slice);
            });
        match spawned {
            Ok(handle) => {
                map.insert(key, handle);
                removed
            }
            Err(_) => {
                PLE_PREFETCH_INFLIGHT.fetch_sub(1, Ordering::AcqRel);
                drop(map);
                if let Some(h) = removed {
                    let _ = h.join();
                }
                return false;
            }
        }
    };
    if let Some(h) = stale {
        let _ = h.join();
    }
    true
}

pub(crate) fn start_ple_prefetch_if_cold(path: &Path, mmap: &MmapReadOnly) {
    if mmap.len() < 4096 {
        return;
    }
    let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if is_inflight_or_reap(&key) {
        return;
    }
    // Sample 256 pages across the full table and require >= 99% residency: even 5% cold
    // pages causes near-100% probability of a 40ms+ major fault per 8-token verify step.
    let (resident, sampled) = mmap.sampled_residency(256);
    if sampled > 0 && resident * 100 >= sampled * 99 {
        record_already_warm(mmap.len() as u64);
        return;
    }
    let _ = spawn_ple_prefetch_with_slice(
        key,
        mmap.len() as u64,
        PLE_WARM_CHUNK_BYTES,
        PLE_WARM_READ_SLICE,
    );
}

/// Starts asynchronous multi-threaded PLE page-cache warm-up before `WeightArena` loading
/// so 20 GB `ple_ngram_fp8.bin` warm-up overlaps 100% with 4-rank `.1cw` H2D loading.
pub fn start_ple_prefetch_for_pack_dir(pack_dir: &Path) {
    let Some(bin_path) = resolve_ple_bin_path(pack_dir) else {
        return;
    };
    if let Ok(mmap) = MmapReadOnly::open_random(&bin_path) {
        start_ple_prefetch_if_cold(&bin_path, &mmap);
    }
}

/// Joins any in-flight background PLE warm-up threads (for explicit teardown or tests).
#[inline]
pub fn join_ple_prefetch() {
    let Some(lock) = PLE_PREFETCH_HANDLES.get() else {
        return;
    };
    let handles: Vec<JoinHandle<()>> = {
        let Ok(mut map) = lock.lock() else {
            return;
        };
        if map.is_empty() {
            return;
        }
        map.drain().map(|(_, h)| h).collect()
    };
    for h in handles {
        let _ = h.join();
    }
}

#[cfg(test)]
mod tests {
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
        PLE_PREFETCH_INFLIGHT.store(0, Ordering::Release);
        PLE_PREFETCH_YIELD_DEPTH.store(0, Ordering::Release);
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
            let started = spawn_ple_prefetch_with_slice(key.clone(), total, 64 * 1024, 4096);
            assert!(started);
            // Duplicate spawn for the same in-flight file must be skipped.
            let dup = spawn_ple_prefetch_with_slice(key.clone(), total, 64 * 1024, 4096);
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

        // Background warm-up resumes and flips active -> false on its own without join().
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
}
