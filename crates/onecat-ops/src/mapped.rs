// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Device-mapped pinned host arenas (kernels read them in place over PCIe)
// and NUMA placement of such arenas next to the GPU that reads them.

use std::ffi::{c_char, c_void};
use std::ptr;

use anyhow::Result;
use onecat_sys::{check, ffi};

use crate::host::HostMutPtr;
use crate::mem::DevicePtr;

/// Page-locked host bytes mapped into the device address space (`cudaHostAllocMapped |
/// Portable`). Kernels address them like device memory; every read crosses PCIe.
pub struct MappedHostArena {
    host: *mut c_void,
    dev: *mut c_void,
    len: usize,
}

// SAFETY: the arena is a plain owned allocation; callers synchronize writes (load time) and
// GPU reads (afterwards) themselves.
unsafe impl Send for MappedHostArena {}
// SAFETY: see `Send`; shared references only hand out addresses.
unsafe impl Sync for MappedHostArena {}

impl MappedHostArena {
    /// Allocates `bytes` of mapped pinned memory, its pages placed by the calling thread's
    /// NUMA policy (see `with_thread_numa_preferred`).
    pub fn new(bytes: usize) -> Result<Self> {
        let mut host: *mut c_void = ptr::null_mut();
        let mut dev: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_pinned_alloc_mapped(&mut host, &mut dev, bytes) })?;
        Ok(Self {
            host,
            dev,
            len: bytes,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Host address of byte `offset` (for filling the arena).
    #[inline]
    pub fn host_ptr(&self, offset: usize) -> HostMutPtr {
        HostMutPtr::from_raw(self.host).byte_add(offset)
    }

    /// Device-visible address of byte `offset`.
    #[inline]
    pub fn device_ptr(&self, offset: usize) -> DevicePtr {
        DevicePtr::from_raw(self.dev as *const c_void).byte_add(offset)
    }
}

impl Drop for MappedHostArena {
    fn drop(&mut self) {
        if !self.host.is_null() {
            let _ = unsafe { ffi::onecat_pinned_free(self.host) };
            self.host = ptr::null_mut();
            self.dev = ptr::null_mut();
            self.len = 0;
        }
    }
}

/// NUMA node of a CUDA device (from its PCI bus id in sysfs), `None` when unknown.
pub fn gpu_numa_node(device_id: i32) -> Option<i32> {
    let mut buf = [0 as c_char; 32];
    let st = unsafe { ffi::onecat_device_pci_bus_id(device_id, buf.as_mut_ptr(), 32) };
    check(st).ok()?;
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    let bus = String::from_utf8(bytes).ok()?.to_ascii_lowercase();
    let text = std::fs::read_to_string(format!("/sys/bus/pci/devices/{bus}/numa_node")).ok()?;
    let node: i32 = text.trim().parse().ok()?;
    (node >= 0).then_some(node)
}

/// Runs `f` with the calling thread's memory policy set to prefer NUMA node `node`
/// (`MPOL_PREFERRED`), then back to the default. Best effort: a refused policy runs `f` as is.
pub fn with_thread_numa_preferred<R>(node: Option<i32>, f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "linux")]
    {
        const MPOL_DEFAULT: libc::c_int = 0;
        const MPOL_PREFERRED: libc::c_int = 1;
        let set = match node {
            Some(n) if (0..64).contains(&n) => {
                let mask: u64 = 1u64 << n;
                let rc = unsafe {
                    libc::syscall(
                        libc::SYS_set_mempolicy,
                        MPOL_PREFERRED,
                        &mask as *const u64,
                        65usize,
                    )
                };
                rc == 0
            }
            _ => false,
        };
        let out = f();
        if set {
            unsafe {
                libc::syscall(
                    libc::SYS_set_mempolicy,
                    MPOL_DEFAULT,
                    ptr::null::<u64>(),
                    0usize,
                );
            }
        }
        out
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = node;
        f()
    }
}
