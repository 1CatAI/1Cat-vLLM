// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe OS / POSIX wrappers (single-source FFI boundary in onecat-sys).

use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::ptr;

/// RAII read-only memory mapping (`mmap(PROT_READ, MAP_SHARED)` + `munmap` on Drop).
pub struct MmapRo {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapRo {}
unsafe impl Sync for MmapRo {}

impl MmapRo {
    /// Maps the first `len` bytes of `file` read-only.
    pub fn map_file(file: &File, len: usize) -> std::io::Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
            });
        }
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            ptr: raw as *const u8,
            len,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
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
}

impl Drop for MmapRo {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Advises the OS page cache to asynchronously read ahead `[offset..offset+len]` of `file`.
#[inline]
pub fn fadvise_willneed(file: &File, offset: i64, len: i64) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_WILLNEED);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

/// Advises the OS page cache that `[offset..offset+len]` of `file` will not be needed soon
/// (`len == 0` means through EOF), allowing immediate eviction without LRU thrashing.
#[inline]
pub fn fadvise_dontneed(file: &File, offset: i64, len: i64) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

/// Issues a non-faulting L1 cache prefetch hint for `slice.as_ptr().add(offset)` when in-bounds.
#[inline]
pub fn prefetch_read_t0(slice: &[u8], offset: usize) {
    #[cfg(target_arch = "x86_64")]
    if offset < slice.len() {
        unsafe {
            core::arch::x86_64::_mm_prefetch(
                slice.as_ptr().add(offset) as *const i8,
                core::arch::x86_64::_MM_HINT_T0,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (slice, offset);
    }
}
