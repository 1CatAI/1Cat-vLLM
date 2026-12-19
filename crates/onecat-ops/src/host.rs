// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe host pointer wrappers, mmap tables, fadvise, prefetch, and LUT helpers.

use std::ffi::c_void;
use std::fs::File;
use std::mem::size_of;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;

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

/// Read-only `MAP_PRIVATE` memory mapping with `MADV_RANDOM` and page-residency probing.
pub struct MmapReadOnly {
    _file: File,
    ptr: *const u8,
    len: usize,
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
            _file: file,
            ptr: mapped as *const u8,
            len,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Pins the mapped pages in host RAM via `mlock(2)` so OS page-cache pressure cannot evict
    /// them (#1932). Locks in 256 MiB chunks and returns an actionable error mentioning
    /// `RLIMIT_MEMLOCK` / `LimitMEMLOCK=infinity` on failure.
    pub fn lock_pages(&self) -> Result<()> {
        if self.len == 0 || self.ptr.is_null() {
            return Ok(());
        }
        const CHUNK: usize = 256 * 1024 * 1024;
        let mut off = 0usize;
        while off < self.len {
            let chunk = (self.len - off).min(CHUNK);
            let rc = unsafe { libc::mlock(self.ptr.add(off) as *const c_void, chunk) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                let total_gib = self.len as f64 / (1024.0 * 1024.0 * 1024.0);
                let locked_gib = off as f64 / (1024.0 * 1024.0 * 1024.0);
                bail!(
                    "mlock failed while pinning PLE table ({total_gib:.2} GiB, locked {locked_gib:.2} GiB before error): {err}. \
                     Raise RLIMIT_MEMLOCK (`ulimit -l unlimited` or systemd `LimitMEMLOCK=infinity`) \
                     and verify available host RAM / cgroup memory limit."
                );
            }
            off += chunk;
        }
        Ok(())
    }

    /// Samples `samples` evenly-spaced 4KB pages via `mincore(2)` and returns
    /// `(resident_pages, sampled_pages)`. Always returns `(samples, samples)` on non-Linux.
    pub fn sampled_residency(&self, samples: usize) -> (usize, usize) {
        const PAGE_SZ: usize = 4096;
        if samples == 0 || self.len < PAGE_SZ || self.ptr.is_null() {
            return (samples, samples);
        }
        #[cfg(target_os = "linux")]
        {
            let total_pages = self.len / PAGE_SZ;
            let mut resident = 0usize;
            for s in 0..samples {
                let p_idx = (s * total_pages) / samples;
                let mut flag: libc::c_uchar = 0;
                let rc = unsafe {
                    libc::mincore(
                        self.ptr.add(p_idx * PAGE_SZ) as *mut c_void,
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
        if self.ptr.is_null() || offset >= self.len {
            return false;
        }
        #[cfg(target_os = "linux")]
        {
            const PAGE_SZ: usize = 4096;
            const BATCH_PAGES: usize = 256; // 1 MiB per stack-allocated mincore batch
            let start = offset & !(PAGE_SZ - 1);
            let end = offset.saturating_add(len).min(self.len);
            if end <= start {
                return false;
            }
            let mut flags = [0 as libc::c_uchar; BATCH_PAGES];
            let mut cur = start;
            while cur < end {
                let remaining = end - cur;
                let batch_pages = remaining.div_ceil(PAGE_SZ).min(BATCH_PAGES);
                let batch_bytes = (batch_pages * PAGE_SZ).min(self.len - cur);
                let rc = unsafe {
                    libc::mincore(
                        self.ptr.add(cur) as *mut c_void,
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

impl Drop for MmapReadOnly {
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
    use super::{MmapReadOnly, parse_numa_online_mask};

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
}
