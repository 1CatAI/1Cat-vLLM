// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe host pointer wrappers, mmap tables, fadvise, prefetch, and LUT helpers.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::mem::size_of;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::thread;

use anyhow::{Context, Result, bail};

use crate::mem::{DeviceMutPtr, DevicePtr};

// ============================================================================
// HostPtr / HostMutPtr (Send + Sync wrappers for worker-thread slice dispatch)
// ============================================================================

/// Read-only host pointer (`Send + Sync`) for dispatching pinned/borrowed slices across
/// synchronized worker threads without raw pointer arithmetic in model code.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostPtr(*const c_void);

unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}

impl Default for HostPtr {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

impl HostPtr {
    #[inline]
    pub const fn null() -> Self {
        Self(ptr::null())
    }

    #[inline]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }

    #[inline]
    pub const fn from_raw(ptr: *const c_void) -> Self {
        Self(ptr)
    }

    #[inline]
    pub fn from_slice<T>(slice: &[T]) -> Self {
        Self(slice.as_ptr() as *const c_void)
    }

    #[inline]
    pub fn from_raw_u64(addr: u64) -> Self {
        Self(addr as usize as *const c_void)
    }

    #[inline]
    pub fn as_u64(self) -> u64 {
        self.0 as usize as u64
    }

    #[inline]
    pub fn byte_add(self, bytes: usize) -> Self {
        Self(self.0.cast::<u8>().wrapping_add(bytes).cast())
    }

    #[inline]
    pub fn elem_add<T>(self, elems: usize) -> Self {
        self.byte_add(elems.saturating_mul(size_of::<T>()))
    }

    #[inline]
    pub const fn as_ptr(self) -> *const c_void {
        self.0
    }

    #[inline]
    pub const fn as_device_ptr(self) -> DevicePtr {
        DevicePtr::from_raw(self.0)
    }

    /// Reinterprets `[self .. self + len * size_of::<T>()]` as an immutable slice.
    #[inline]
    pub fn read_slice<'a, T: Copy>(self, len: usize) -> &'a [T] {
        if len == 0 || self.0.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.0 as *const T, len) }
        }
    }

    #[inline]
    pub fn as_slice<'a, T: Copy>(self, len: usize) -> &'a [T] {
        self.read_slice(len)
    }

    #[inline]
    pub fn with_slice<T: Copy, R>(self, len: usize, f: impl FnOnce(&[T]) -> R) -> R {
        f(self.read_slice::<T>(len))
    }
}

/// Writable host pointer (`Send + Sync`) for synchronized disjoint writes from background
/// pread/PLE worker threads into caller-owned pinned/heap staging buffers.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostMutPtr(*mut c_void);

unsafe impl Send for HostMutPtr {}
unsafe impl Sync for HostMutPtr {}

impl Default for HostMutPtr {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

impl HostMutPtr {
    #[inline]
    pub const fn null() -> Self {
        Self(ptr::null_mut())
    }

    #[inline]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }

    #[inline]
    pub const fn from_raw(ptr: *mut c_void) -> Self {
        Self(ptr)
    }

    #[inline]
    pub fn from_mut_slice<T>(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr() as *mut c_void)
    }

    #[inline]
    pub fn from_raw_u64(addr: u64) -> Self {
        Self(addr as usize as *mut c_void)
    }

    #[inline]
    pub fn as_u64(self) -> u64 {
        self.0 as usize as u64
    }

    #[inline]
    pub fn byte_add(self, bytes: usize) -> Self {
        Self(self.0.cast::<u8>().wrapping_add(bytes).cast())
    }

    #[inline]
    pub fn elem_add<T>(self, elems: usize) -> Self {
        self.byte_add(elems.saturating_mul(size_of::<T>()))
    }

    #[inline]
    pub const fn as_const(self) -> HostPtr {
        HostPtr(self.0 as *const c_void)
    }

    #[inline]
    pub const fn as_ptr(self) -> *const c_void {
        self.0 as *const c_void
    }

    #[inline]
    pub const fn as_mut_ptr(self) -> *mut c_void {
        self.0
    }

    #[inline]
    pub const fn as_device_mut_ptr(self) -> DeviceMutPtr {
        DeviceMutPtr::from_raw(self.0)
    }

    #[inline]
    pub fn read_slice<'a, T: Copy>(self, len: usize) -> &'a [T] {
        self.as_const().read_slice(len)
    }

    /// Reinterprets `[self .. self + len * size_of::<T>()]` as a mutable slice.
    #[inline]
    pub fn write_slice<'a, T: Copy>(self, len: usize) -> &'a mut [T] {
        if len == 0 || self.0.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.0 as *mut T, len) }
        }
    }

    #[inline]
    pub fn as_mut_slice<'a, T: Copy>(self, len: usize) -> &'a mut [T] {
        self.write_slice(len)
    }

    #[inline]
    pub fn with_mut_slice<T: Copy, R>(self, len: usize, f: impl FnOnce(&mut [T]) -> R) -> R {
        f(self.write_slice::<T>(len))
    }

    #[inline]
    pub fn copy_from_slice<T: Copy>(self, src: &[T]) {
        if src.is_empty() || self.0.is_null() {
            return;
        }
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.0 as *mut T, src.len());
        }
    }

    #[inline]
    pub fn copy_nonoverlapping<T: Copy>(self, src: HostPtr, count: usize) {
        if count == 0 || self.0.is_null() || src.0.is_null() {
            return;
        }
        unsafe {
            ptr::copy_nonoverlapping(src.0 as *const T, self.0 as *mut T, count);
        }
    }

    #[inline]
    pub fn write_bytes(self, val: u8, count: usize) {
        if count == 0 || self.0.is_null() {
            return;
        }
        unsafe {
            ptr::write_bytes(self.0 as *mut u8, val, count);
        }
    }
}

// ============================================================================
// Safe Host OS / Memory-Mapped Table / Prefetch / LUT Helpers
// ============================================================================

/// Backing allocation for `MmapReadOnly` (either a file-backed read-only mmap or a shared
/// anonymous THP-backed RAM buffer populated from disk).
struct MmapBacking {
    _file: Option<File>,
    ptr: *const u8,
    len: usize,
    anon_ram: bool,
}

unsafe impl Send for MmapBacking {}
unsafe impl Sync for MmapBacking {}

impl Drop for MmapBacking {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut c_void, self.len);
            }
            self.ptr = ptr::null();
            self.len = 0;
        }
    }
}

type SharedRamEntry = Arc<Mutex<Weak<MmapBacking>>>;
static SHARED_RAM_TABLES: OnceLock<Mutex<HashMap<PathBuf, SharedRamEntry>>> = OnceLock::new();

/// Read-only memory mapping (`MAP_PRIVATE` file mmap or shared THP-backed anonymous RAM)
/// with page-residency probing.
pub struct MmapReadOnly {
    inner: Arc<MmapBacking>,
}

unsafe impl Send for MmapReadOnly {}
unsafe impl Sync for MmapReadOnly {}

impl MmapReadOnly {
    pub fn open_random(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open mmap file {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("failed to stat {}", path.display()))?
            .len() as usize;
        if len == 0 {
            bail!("mmap file {} is empty", path.display());
        }
        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            bail!("mmap failed for {} ({len} bytes)", path.display());
        }
        unsafe {
            let _ = libc::madvise(mapped, len, libc::MADV_RANDOM);
        }
        Ok(Self {
            inner: Arc::new(MmapBacking {
                _file: Some(file),
                ptr: mapped as *const u8,
                len,
                anon_ram: false,
            }),
        })
    }

    /// Loads `path` into a process-shared, read-only, THP-backed anonymous RAM allocation
    /// (`MAP_PRIVATE | MAP_ANONYMOUS` + `MADV_HUGEPAGE` + `mprotect(PROT_READ)`).
    /// Concurrent TP ranks calling this with the same path share a single physical allocation
    /// via `Arc`, and the source file's OS page cache is dropped afterward via `fadvise_dontneed`.
    pub fn open_ram_shared(path: &Path) -> Result<Self> {
        let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let file = File::open(&key)
            .with_context(|| format!("failed to open RAM table file {}", key.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("failed to stat {}", key.display()))?
            .len() as usize;
        if len == 0 {
            bail!("RAM table file {} is empty", key.display());
        }

        let map = SHARED_RAM_TABLES.get_or_init(|| Mutex::new(HashMap::new()));
        let entry_lock = {
            let mut guard = map
                .lock()
                .map_err(|_| anyhow::anyhow!("SHARED_RAM_TABLES mutex poisoned"))?;
            Arc::clone(
                guard
                    .entry(key.clone())
                    .or_insert_with(|| Arc::new(Mutex::new(Weak::new()))),
            )
        };
        let mut slot = entry_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("RAM table entry mutex poisoned"))?;
        if let Some(existing) = slot.upgrade()
            && existing.len == len
        {
            return Ok(Self { inner: existing });
        }

        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            bail!("anonymous mmap failed for {} ({len} bytes)", key.display());
        }
        // Wrap immediately so any error during parallel read or mprotect unmaps cleanly.
        let backing = MmapBacking {
            _file: None,
            ptr: mapped as *const u8,
            len,
            anon_ram: true,
        };
        #[cfg(target_os = "linux")]
        unsafe {
            let _ = libc::madvise(mapped, len, libc::MADV_HUGEPAGE);
        }

        const CHUNK_BYTES: usize = 64 * 1024 * 1024;
        let num_chunks = len.div_ceil(CHUNK_BYTES);
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(1, 16)
            .min(num_chunks.max(1));
        let next_chunk = AtomicUsize::new(0);
        let had_error = AtomicBool::new(false);
        let base_addr = mapped as usize;
        thread::scope(|s| {
            let (file_ref, next_ref, err_ref) = (&file, &next_chunk, &had_error);
            for _ in 0..threads {
                s.spawn(move || {
                    loop {
                        if err_ref.load(Ordering::Acquire) {
                            return;
                        }
                        let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                        if ci >= num_chunks {
                            return;
                        }
                        let off = ci * CHUNK_BYTES;
                        let take = (len - off).min(CHUNK_BYTES);
                        // SAFETY: disjoint `[off..off+take]` slices inside `[0..len]` writable mmap.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, take)
                        };
                        if file_ref.read_exact_at(dst, off as u64).is_err() {
                            err_ref.store(true, Ordering::Release);
                            return;
                        }
                    }
                });
            }
        });
        if had_error.load(Ordering::Acquire) {
            bail!("failed reading {} into anonymous RAM", key.display());
        }

        let rc = unsafe { libc::mprotect(mapped, len, libc::PROT_READ) };
        if rc != 0 {
            bail!("mprotect(PROT_READ) failed for {}", key.display());
        }
        // Release the duplicate OS page-cache copy of the source file now that it lives in RAM.
        fadvise_dontneed(&file, 0, len as i64);

        let arc = Arc::new(backing);
        *slot = Arc::downgrade(&arc);
        Ok(Self { inner: arc })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.inner.len == 0 || self.inner.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.inner.ptr, self.inner.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }

    #[inline]
    pub fn is_anon_ram(&self) -> bool {
        self.inner.anon_ram
    }

    /// Samples `samples` evenly-spaced 4KB pages via `mincore(2)` and returns
    /// `(resident_pages, sampled_pages)`. Always returns `(samples, samples)` for anonymous RAM
    /// or non-Linux targets.
    pub fn sampled_residency(&self, samples: usize) -> (usize, usize) {
        const PAGE_SZ: usize = 4096;
        if self.inner.anon_ram
            || samples == 0
            || self.inner.len < PAGE_SZ
            || self.inner.ptr.is_null()
        {
            return (samples, samples);
        }
        #[cfg(target_os = "linux")]
        {
            let total_pages = self.inner.len / PAGE_SZ;
            let mut resident = 0usize;
            for s in 0..samples {
                let p_idx = (s * total_pages) / samples;
                let mut flag: libc::c_uchar = 0;
                let rc = unsafe {
                    libc::mincore(
                        self.inner.ptr.add(p_idx * PAGE_SZ) as *mut c_void,
                        PAGE_SZ,
                        &mut flag,
                    )
                };
                if rc == 0 && (flag & 1) != 0 {
                    resident += 1;
                }
            }
            (resident, samples)
        }
        #[cfg(not(target_os = "linux"))]
        {
            (samples, samples)
        }
    }

    /// Returns `true` if every 4 KiB page overlapping `[offset .. offset + len)` is
    /// currently resident in the OS page cache (`mincore(2)`). Returns `false` on
    /// non-Linux, out-of-bounds offsets, or if `mincore(2)` fails.
    pub fn is_range_resident(&self, offset: usize, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        if self.inner.ptr.is_null() || offset >= self.inner.len {
            return false;
        }
        if self.inner.anon_ram {
            return true;
        }
        #[cfg(target_os = "linux")]
        {
            const PAGE_SZ: usize = 4096;
            const BATCH_PAGES: usize = 256; // 1 MiB per stack-allocated mincore batch
            let start = offset & !(PAGE_SZ - 1);
            let end = offset.saturating_add(len).min(self.inner.len);
            if end <= start {
                return false;
            }
            let mut flags = [0 as libc::c_uchar; BATCH_PAGES];
            let mut cur = start;
            while cur < end {
                let remaining = end - cur;
                let batch_pages = remaining.div_ceil(PAGE_SZ).min(BATCH_PAGES);
                let batch_bytes = (batch_pages * PAGE_SZ).min(self.inner.len - cur);
                let rc = unsafe {
                    libc::mincore(
                        self.inner.ptr.add(cur) as *mut c_void,
                        batch_bytes,
                        flags.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return false;
                }
                if flags[..batch_pages].iter().any(|&f| (f & 1) == 0) {
                    return false;
                }
                cur = cur.saturating_add(batch_pages * PAGE_SZ);
            }
            true
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

/// Parses Linux `/sys/devices/system/node/online` (e.g. `"0-1\n"` or `"0,2-3"`) into a
/// bitmask of online NUMA node indices in `0..63`. Returns `None` when empty or invalid.
#[cfg(any(target_os = "linux", test))]
fn parse_numa_online_mask(text: &str) -> Option<usize> {
    let mut mask = 0usize;
    let max_node = (usize::BITS as usize).saturating_sub(1);
    for token in text.trim().split(',') {
        let part = token.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = part.split_once('-') {
            let lo = lo_s.trim().parse::<usize>().ok()?;
            let hi = hi_s.trim().parse::<usize>().ok()?;
            if lo > hi {
                return None;
            }
            for node in lo..=hi.min(max_node.saturating_sub(1)) {
                mask |= 1usize << node;
            }
        } else {
            let node = part.parse::<usize>().ok()?;
            if node < max_node {
                mask |= 1usize << node;
            }
        }
    }
    (mask != 0).then_some(mask)
}

/// Best-effort per-thread NUMA interleaving (`MPOL_INTERLEAVE`) across all online NUMA
/// nodes so large multi-tens-of-GB page-cache warm-up spreads evenly across sockets on
/// dual-socket hosts instead of overflowing one socket's local LRU. No-op on single-node
/// hosts or when blocked by container seccomp.
pub fn set_thread_numa_interleave_all() -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::sync::OnceLock;
        const MPOL_INTERLEAVE: libc::c_int = 3;
        static ONLINE_MASK: OnceLock<Option<usize>> = OnceLock::new();
        let Some(mask) = *ONLINE_MASK.get_or_init(|| {
            let text = std::fs::read_to_string("/sys/devices/system/node/online").ok()?;
            parse_numa_online_mask(&text)
        }) else {
            return false;
        };
        if mask.count_ones() <= 1 {
            return false;
        }
        let maxnode = usize::BITS as usize;
        let rc = unsafe {
            libc::syscall(
                libc::SYS_set_mempolicy,
                MPOL_INTERLEAVE,
                &mask as *const usize,
                maxnode,
            )
        };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Hints to the OS kernel to drop cached pages for `[offset..offset+len]` of `file`.
#[inline]
pub fn fadvise_dontneed(file: &File, offset: i64, len: i64) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

/// Hints to the OS kernel to asynchronously read ahead `[offset..offset+len]` of `file`.
#[inline]
pub fn fadvise_willneed(file: &File, offset: i64, len: i64) {
    onecat_sys::os::fadvise_willneed(file, offset, len);
}

/// Non-faulting L1 cache prefetch hint at `slice[offset]`.
#[inline(always)]
pub fn prefetch_t0(slice: &[u8], offset: usize) {
    onecat_sys::os::prefetch_read_t0(slice, offset);
}

/// Fast 8x-unrolled byte-to-u16 LUT decode (`dst[i] = lut[src[i]]`) with zero bounds checks in the hot loop.
#[inline(always)]
pub fn decode_fp8_row_lut(src: &[u8], dst: &mut [u16], lut: &[u16; 256]) {
    let n = src.len().min(dst.len());
    let mut d = 0usize;
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while d + 8 <= n {
            *dp.add(d) = *lut.get_unchecked(*sp.add(d) as usize);
            *dp.add(d + 1) = *lut.get_unchecked(*sp.add(d + 1) as usize);
            *dp.add(d + 2) = *lut.get_unchecked(*sp.add(d + 2) as usize);
            *dp.add(d + 3) = *lut.get_unchecked(*sp.add(d + 3) as usize);
            *dp.add(d + 4) = *lut.get_unchecked(*sp.add(d + 4) as usize);
            *dp.add(d + 5) = *lut.get_unchecked(*sp.add(d + 5) as usize);
            *dp.add(d + 6) = *lut.get_unchecked(*sp.add(d + 6) as usize);
            *dp.add(d + 7) = *lut.get_unchecked(*sp.add(d + 7) as usize);
            d += 8;
        }
        while d < n {
            *dp.add(d) = *lut.get_unchecked(*sp.add(d) as usize);
            d += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parse_numa_online_mask_handles_ranges_lists_and_invalid() {
        assert_eq!(parse_numa_online_mask("0\n"), Some(0b1));
        assert_eq!(parse_numa_online_mask("0-1\n"), Some(0b11));
        assert_eq!(parse_numa_online_mask("0,2-3\n"), Some(0b1101));
        assert_eq!(parse_numa_online_mask(""), None);
        assert_eq!(parse_numa_online_mask("3-1"), None);
        assert_eq!(parse_numa_online_mask("abc"), None);
    }

    #[test]
    fn mmap_is_range_resident_bounds_and_touched_pages() {
        let path = std::env::temp_dir().join(format!(
            "onecat_host_mincore_test_{}.bin",
            std::process::id()
        ));
        let data = vec![0x3Cu8; 16 * 1024];
        std::fs::write(&path, &data).unwrap();
        let mmap = MmapReadOnly::open_random(&path).unwrap();
        assert!(mmap.is_range_resident(0, 0));
        assert!(!mmap.is_range_resident(data.len(), 4096));
        let sum: usize = mmap
            .as_slice()
            .iter()
            .step_by(4096)
            .map(|&b| b as usize)
            .sum();
        assert!(sum > 0);
        #[cfg(target_os = "linux")]
        assert!(mmap.is_range_resident(0, data.len()));
        #[cfg(not(target_os = "linux"))]
        assert!(!mmap.is_range_resident(0, data.len()));
        drop(mmap);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_ram_shared_loads_exact_bytes_and_deduplicates() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "onecat_ram_shared_test_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let payload: Vec<u8> = (0..(128 * 1024)).map(|i| (i * 31 % 251) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }
        let m1 = MmapReadOnly::open_ram_shared(&path).unwrap();
        let m2 = MmapReadOnly::open_ram_shared(&path).unwrap();
        assert!(m1.is_anon_ram());
        assert!(m2.is_anon_ram());
        assert_eq!(m1.len(), payload.len());
        assert_eq!(m1.as_slice(), payload.as_slice());
        assert_eq!(m1.as_slice().as_ptr(), m2.as_slice().as_ptr());
        assert_eq!(m1.sampled_residency(32), (32, 32));
        assert!(m1.is_range_resident(0, payload.len()));
        drop(m1);
        drop(m2);
        let _ = fs::remove_file(&path);
    }
}
