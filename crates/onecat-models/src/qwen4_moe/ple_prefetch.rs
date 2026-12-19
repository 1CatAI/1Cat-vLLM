// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Asynchronous multi-threaded PLE page-cache warm-up helpers (safe Rust).

use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::mem::{MmapReadOnly, decode_fp8_row_lut, prefetch_t0};
use onecat_plan::PleResidencyPolicy;
use tracing::info;

const PLE_WARM_CHUNK_BYTES: usize = 64 * 1024 * 1024;
const PLE_WARM_READ_SLICE: usize = 1024 * 1024;
const PLE_YIELD_POLL_INTERVAL: Duration = Duration::from_millis(2);
const PLE_FG_COOLDOWN_MS: u64 = 250;
const PLE_EVICT_PROBE_SAMPLES: usize = 512;
const PLE_EVICT_MIN_FILE_BYTES: usize = 4 * 1024 * 1024 * 1024;
const PLE_EVICT_WINDOW_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const PLE_EVICT_COOLDOWN: Duration = Duration::from_secs(60);
const PLE_REWARM_POLL_SECS: u64 = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WarmupOutcome {
    completed: bool,
    eviction_capped: bool,
}

enum PrefetchEntry {
    Running(JoinHandle<WarmupOutcome>),
    Finished {
        eviction_capped: bool,
        finished_at: Instant,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefetchCheck {
    NotStarted,
    Running,
    FinishedClean,
    FinishedEvictionCapped,
}

struct EvictionMonitor {
    baseline_res: usize,
    baseline_read_bytes: u64,
    next_check_read_bytes: u64,
}

static PLE_PREFETCH_INFLIGHT: AtomicUsize = AtomicUsize::new(0);
static PLE_PREFETCH_YIELD_DEPTH: AtomicUsize = AtomicUsize::new(0);
static PLE_PREFETCH_LAST_FG_MS: AtomicU64 = AtomicU64::new(0);
static PLE_PREFETCH_EPOCH: OnceLock<Instant> = OnceLock::new();
static PLE_PREFETCH_BYTES_DONE: AtomicU64 = AtomicU64::new(0);
static PLE_PREFETCH_BYTES_TOTAL: AtomicU64 = AtomicU64::new(0);
static PLE_PREFETCH_TRACKED: AtomicBool = AtomicBool::new(false);
static PLE_PREFETCH_COMPLETED_ONCE: AtomicBool = AtomicBool::new(false);
static PLE_POLICY_PIN: AtomicBool = AtomicBool::new(false);
static PLE_POLICY_REWARM_PCT: AtomicU8 = AtomicU8::new(0);
static PLE_PREFETCH_HANDLES: OnceLock<Mutex<HashMap<PathBuf, PrefetchEntry>>> = OnceLock::new();

/// Configures process-wide opt-in PLE page-cache residency controls (`--ple-pin`, `--ple-rewarm`, #1932).
pub fn configure_ple_residency(policy: PleResidencyPolicy) {
    PLE_POLICY_PIN.store(policy.pin, Ordering::Release);
    PLE_POLICY_REWARM_PCT.store(policy.rewarm_threshold_pct.unwrap_or(0), Ordering::Release);
}

#[inline]
pub(crate) fn current_ple_residency() -> PleResidencyPolicy {
    let pct = PLE_POLICY_REWARM_PCT.load(Ordering::Acquire);
    PleResidencyPolicy {
        pin: PLE_POLICY_PIN.load(Ordering::Acquire),
        rewarm_threshold_pct: (pct > 0).then_some(pct),
    }
}

#[inline]
fn monotonic_ms() -> u64 {
    let epoch = PLE_PREFETCH_EPOCH.get_or_init(Instant::now);
    (epoch.elapsed().as_millis() as u64).saturating_add(1)
}

#[inline]
fn should_yield_to_foreground(cooldown_ms: u64) -> bool {
    if PLE_PREFETCH_YIELD_DEPTH.load(Ordering::Acquire) > 0 {
        return true;
    }
    if cooldown_ms == 0 {
        return false;
    }
    let last_fg = PLE_PREFETCH_LAST_FG_MS.load(Ordering::Acquire);
    last_fg > 0 && monotonic_ms().saturating_sub(last_fg) < cooldown_ms
}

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
/// PLE rows and extends a short foreground cooldown across consecutive decode rounds. Zero-cost
/// single atomic load when warm (`!ple_prefetch_active()`).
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
        PLE_PREFETCH_LAST_FG_MS.store(monotonic_ms(), Ordering::Release);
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
            PLE_PREFETCH_LAST_FG_MS.store(monotonic_ms(), Ordering::Release);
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
fn wait_while_yielded(cooldown_ms: u64) -> u64 {
    let mut waited_ms = 0u64;
    let step_ms = PLE_YIELD_POLL_INTERVAL.as_millis() as u64;
    while should_yield_to_foreground(cooldown_ms) {
        thread::sleep(PLE_YIELD_POLL_INTERVAL);
        waited_ms = waited_ms.saturating_add(step_ms);
    }
    waited_ms
}

/// Returns `true` when reading `window_read_bytes` of non-resident slices failed to raise
/// global file residency by at least 25% of expected gain (indicating OS/cgroup page-cache
/// self-eviction where further sequential reads only evict earlier PLE pages).
pub(super) fn is_self_evicting(
    window_read_bytes: u64,
    file_len: u64,
    samples: usize,
    prev_res: usize,
    cur_res: usize,
) -> bool {
    if window_read_bytes == 0 || file_len == 0 || samples == 0 {
        return false;
    }
    // Never cut off a pass that is already near 100% resident.
    if cur_res.saturating_mul(100) >= samples.saturating_mul(96) {
        return false;
    }
    let expected_gain = ((window_read_bytes as u128) * (samples as u128)) / (file_len as u128);
    if expected_gain < 8 {
        return false;
    }
    let actual_gain = cur_res.saturating_sub(prev_res) as u128;
    actual_gain.saturating_mul(4) < expected_gain
}

fn eviction_check_window_bytes(file_len: usize) -> u64 {
    if file_len < PLE_EVICT_MIN_FILE_BYTES {
        return 0;
    }
    let min_window = (file_len as u64 / 32).max(512 * 1024 * 1024);
    PLE_EVICT_WINDOW_BYTES.max(min_window)
}

fn warm_ple_file_with_slice(
    path: &Path,
    chunk_bytes: usize,
    read_slice: usize,
    cooldown_ms: u64,
) -> WarmupOutcome {
    let Ok(file) = File::open(path) else {
        return WarmupOutcome {
            completed: false,
            eviction_capped: false,
        };
    };
    let file_len = file.metadata().map_or(0, |m| m.len() as usize);
    if file_len < 4096 {
        return WarmupOutcome {
            completed: false,
            eviction_capped: false,
        };
    }
    let mmap = MmapReadOnly::open_random(path).ok();
    let (start_res, start_sampled) = mmap
        .as_ref()
        .map_or((0, 0), |m| m.sampled_residency(PLE_EVICT_PROBE_SAMPLES));
    let check_window = eviction_check_window_bytes(file_len);
    let monitor = Mutex::new(EvictionMonitor {
        baseline_res: start_res,
        baseline_read_bytes: 0,
        next_check_read_bytes: check_window,
    });
    let next_check_atomic = AtomicU64::new(check_window);
    let last_res = AtomicUsize::new(start_res);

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
    let self_evicted = AtomicBool::new(false);
    let total_yield_ms = AtomicU64::new(0);
    let read_bytes = AtomicU64::new(0);
    let skipped_bytes = AtomicU64::new(0);

    thread::scope(|s| {
        let file_ref = &file;
        let mmap_ref = &mmap;
        let next_ref = &next_chunk;
        let err_ref = &had_error;
        let evict_ref = &self_evicted;
        let yield_ref = &total_yield_ms;
        let read_ref = &read_bytes;
        let skip_ref = &skipped_bytes;
        let mon_ref = &monitor;
        let next_chk_ref = &next_check_atomic;
        let last_res_ref = &last_res;

        for _ in 0..threads {
            s.spawn(move || {
                let _ = ops_mem::set_thread_numa_interleave_all();
                let mut buf = vec![0u8; read_slice];
                loop {
                    if evict_ref.load(Ordering::Acquire) || err_ref.load(Ordering::Acquire) {
                        return;
                    }
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= num_chunks {
                        return;
                    }
                    let mut cur = ci * chunk_bytes;
                    let end = (cur + chunk_bytes).min(file_len);
                    while cur < end {
                        let waited = wait_while_yielded(cooldown_ms);
                        if waited > 0 {
                            yield_ref.fetch_add(waited, Ordering::Relaxed);
                        }
                        if evict_ref.load(Ordering::Acquire) || err_ref.load(Ordering::Acquire) {
                            return;
                        }
                        let take = (end - cur).min(buf.len());
                        let next_cur = cur + take;
                        if mmap_ref
                            .as_ref()
                            .is_some_and(|m| m.is_range_resident(cur, take))
                        {
                            skip_ref.fetch_add(take as u64, Ordering::Relaxed);
                            PLE_PREFETCH_BYTES_DONE.fetch_add(take as u64, Ordering::Relaxed);
                            cur = next_cur;
                            continue;
                        }
                        let yielded = should_yield_to_foreground(cooldown_ms);
                        if next_cur < end && !yielded {
                            let next_take = (end - next_cur).min(buf.len());
                            let next_resident = mmap_ref
                                .as_ref()
                                .is_some_and(|m| m.is_range_resident(next_cur, next_take));
                            if !next_resident {
                                ops_mem::fadvise_willneed(
                                    file_ref,
                                    next_cur as i64,
                                    next_take as i64,
                                );
                            }
                        }
                        if file_ref
                            .read_exact_at(&mut buf[..take], cur as u64)
                            .is_err()
                        {
                            err_ref.store(true, Ordering::Release);
                            return;
                        }
                        let new_read =
                            read_ref.fetch_add(take as u64, Ordering::Relaxed) + take as u64;
                        PLE_PREFETCH_BYTES_DONE.fetch_add(take as u64, Ordering::Relaxed);
                        if check_window > 0
                            && new_read >= next_chk_ref.load(Ordering::Relaxed)
                            && let Some(ref m) = *mmap_ref
                            && let Ok(mut mon) = mon_ref.try_lock()
                            && new_read >= mon.next_check_read_bytes
                        {
                            let (cur_res, cur_sampled) =
                                m.sampled_residency(PLE_EVICT_PROBE_SAMPLES);
                            last_res_ref.store(cur_res, Ordering::Relaxed);
                            let window_read = new_read.saturating_sub(mon.baseline_read_bytes);
                            if is_self_evicting(
                                window_read,
                                file_len as u64,
                                cur_sampled,
                                mon.baseline_res,
                                cur_res,
                            ) {
                                evict_ref.store(true, Ordering::Release);
                                return;
                            }
                            mon.baseline_res = cur_res;
                            mon.baseline_read_bytes = new_read;
                            mon.next_check_read_bytes = new_read.saturating_add(check_window);
                            next_chk_ref.store(mon.next_check_read_bytes, Ordering::Relaxed);
                        }
                        cur = next_cur;
                    }
                }
            });
        }
    });
    if had_error.load(Ordering::Acquire) {
        return WarmupOutcome {
            completed: false,
            eviction_capped: false,
        };
    }
    let mut eviction_capped = self_evicted.load(Ordering::Acquire);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let total_read = read_bytes.load(Ordering::Relaxed);
    let total_skipped = skipped_bytes.load(Ordering::Relaxed);
    let gb_s = if elapsed_s > 0.0 {
        (total_read as f64 / 1e9) / elapsed_s
    } else {
        0.0
    };
    let yield_ms = total_yield_ms.load(Ordering::Relaxed);
    let (end_res, end_sampled) = if eviction_capped {
        (last_res.load(Ordering::Relaxed), start_sampled)
    } else {
        mmap.as_ref()
            .map_or((0, 0), |m| m.sampled_residency(PLE_EVICT_PROBE_SAMPLES))
    };
    // If we just read every missing slice to EOF (>= 512 MiB read) and residency is still < 95%,
    // the OS/cgroup reclaimed earlier PLE pages near the end of the pass — mark eviction-capped
    // so Phase-2 `init_ple_state` does not respawn a thrashing full-table rescan at READY.
    if !eviction_capped
        && total_read >= (file_len as u64 / 16).max(512 * 1024 * 1024)
        && end_sampled > 0
        && end_res.saturating_mul(100) < end_sampled.saturating_mul(95)
    {
        eviction_capped = true;
    }
    let resident_pct = if end_sampled > 0 {
        (end_res as f64 * 100.0) / (end_sampled as f64)
    } else {
        100.0
    };
    info!(
        table = %path.display(),
        threads,
        gb = format_args!("{:.2}", file_len as f64 / 1e9),
        read_gb = format_args!("{:.2}", total_read as f64 / 1e9),
        skipped_gb = format_args!("{:.2}", total_skipped as f64 / 1e9),
        resident_pct = format_args!("{:.1}", resident_pct),
        eviction_capped,
        elapsed_s = format_args!("{:.3}", elapsed_s),
        gb_per_s = format_args!("{:.2}", gb_s),
        yield_ms,
        "completed parallel PLE page-cache warm-up"
    );
    WarmupOutcome {
        completed: true,
        eviction_capped,
    }
}

fn check_or_reap(key: &Path) -> PrefetchCheck {
    let Some(lock) = PLE_PREFETCH_HANDLES.get() else {
        return PrefetchCheck::NotStarted;
    };
    let finished_handle = {
        let Ok(mut map) = lock.lock() else {
            return PrefetchCheck::NotStarted;
        };
        match map.get(key) {
            None => return PrefetchCheck::NotStarted,
            Some(PrefetchEntry::Finished {
                eviction_capped,
                finished_at,
            }) => {
                return if *eviction_capped && finished_at.elapsed() < PLE_EVICT_COOLDOWN {
                    PrefetchCheck::FinishedEvictionCapped
                } else {
                    PrefetchCheck::FinishedClean
                };
            }
            Some(PrefetchEntry::Running(h)) if !h.is_finished() => {
                return PrefetchCheck::Running;
            }
            Some(PrefetchEntry::Running(_)) => match map.remove(key) {
                Some(PrefetchEntry::Running(h)) => h,
                _ => return PrefetchCheck::NotStarted,
            },
        }
    };
    let outcome = finished_handle.join().unwrap_or(WarmupOutcome {
        completed: false,
        eviction_capped: false,
    });
    if let Ok(mut map) = lock.lock() {
        map.entry(key.to_path_buf())
            .or_insert(PrefetchEntry::Finished {
                eviction_capped: outcome.eviction_capped,
                finished_at: Instant::now(),
            });
    }
    if outcome.eviction_capped {
        PrefetchCheck::FinishedEvictionCapped
    } else {
        PrefetchCheck::FinishedClean
    }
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
    cooldown_ms: u64,
) -> bool {
    let lock = PLE_PREFETCH_HANDLES.get_or_init(|| Mutex::new(HashMap::new()));
    let stale = {
        let Ok(mut map) = lock.lock() else {
            return false;
        };
        let removed = match map.get(&key) {
            Some(PrefetchEntry::Running(h)) if !h.is_finished() => return false,
            Some(PrefetchEntry::Running(_)) => match map.remove(&key) {
                Some(PrefetchEntry::Running(h)) => Some(h),
                _ => None,
            },
            Some(PrefetchEntry::Finished { .. }) => {
                let _ = map.remove(&key);
                None
            }
            None => None,
        };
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
                let outcome =
                    warm_ple_file_with_slice(&spawn_path, chunk_bytes, read_slice, cooldown_ms);
                guard.completed = outcome.completed;
                outcome
            });
        match spawned {
            Ok(handle) => {
                map.insert(key, PrefetchEntry::Running(handle));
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
    match check_or_reap(&key) {
        PrefetchCheck::Running => return,
        PrefetchCheck::FinishedEvictionCapped => {
            record_already_warm(mmap.len() as u64);
            info!(
                table = %path.display(),
                "skipping PLE re-warm after earlier pass reached host page-cache ceiling"
            );
            return;
        }
        PrefetchCheck::NotStarted | PrefetchCheck::FinishedClean => {}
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
        PLE_FG_COOLDOWN_MS,
    );
}

/// Applies configured `--ple-pin` / `--ple-rewarm` policy on rank 0 after mapping the PLE table (#1932).
pub(crate) fn apply_ple_residency_policy(path: &Path, mmap: &Arc<MmapReadOnly>) -> Result<()> {
    let policy = current_ple_residency();
    if policy.pin {
        join_ple_prefetch();
        let t0 = Instant::now();
        mmap.lock_pages()?;
        record_already_warm(mmap.len() as u64);
        info!(
            table = %path.display(),
            gib = format_args!("{:.2}", mmap.len() as f64 / (1024.0 * 1024.0 * 1024.0)),
            elapsed_s = format_args!("{:.3}", t0.elapsed().as_secs_f64()),
            "pinned shared PLE table in host RAM via mlock(2)"
        );
        return Ok(());
    }
    start_ple_prefetch_if_cold(path, mmap);
    if let Some(threshold_pct) = policy.rewarm_threshold_pct {
        start_ple_rewarm_watcher(path, mmap, threshold_pct);
    }
    Ok(())
}

/// Spawns a zero-hot-path-cost daemon thread that probes `mincore(2)` residency every 15s and
/// triggers yielding background re-warm whenever residency drops below `threshold_pct` (#1932).
pub(crate) fn start_ple_rewarm_watcher(path: &Path, mmap: &Arc<MmapReadOnly>, threshold_pct: u8) {
    if mmap.len() < 4096 || threshold_pct == 0 {
        return;
    }
    let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let weak = Arc::downgrade(mmap);
    let _ = thread::Builder::new().name("onecat-ple-rewarm".into()).spawn(move || {
        let mut ticks = 0u64;
        loop {
            thread::sleep(Duration::from_secs(1));
            let Some(map) = weak.upgrade() else { return; };
            ticks += 1;
            if ticks < PLE_REWARM_POLL_SECS { continue; }
            ticks = 0;
            if ple_prefetch_active()
                || matches!(check_or_reap(&key), PrefetchCheck::Running | PrefetchCheck::FinishedEvictionCapped)
            {
                continue;
            }
            let (resident, sampled) = map.sampled_residency(256);
            if sampled > 0 && resident * 100 < sampled * usize::from(threshold_pct) {
                let pct = (resident as f64 * 100.0) / (sampled as f64);
                info!(table = %key.display(), resident_pct = format_args!("{pct:.1}"), threshold_pct,
                    "PLE page-cache residency dropped below threshold; triggering background re-warm");
                let _ = spawn_ple_prefetch_with_slice(
                    key.clone(), map.len() as u64, PLE_WARM_CHUNK_BYTES, PLE_WARM_READ_SLICE, PLE_FG_COOLDOWN_MS,
                );
            }
        }
    });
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
    let handles: Vec<(PathBuf, JoinHandle<WarmupOutcome>)> = {
        let Ok(mut map) = lock.lock() else {
            return;
        };
        if map.is_empty() {
            return;
        }
        let mut out = Vec::new();
        for (k, entry) in map.drain() {
            if let PrefetchEntry::Running(h) = entry {
                out.push((k, h));
            }
        }
        out
    };
    for (_, h) in handles {
        let _ = h.join();
    }
}

#[cfg(test)]
#[path = "ple_prefetch_tests.rs"]
mod tests;
