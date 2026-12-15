// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe GPU pointer types, pinned buffers, and CUDA memory/stream/event ops.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::ops::{Deref, DerefMut};
use std::ptr;

use anyhow::{Context, Result, bail};
use onecat_sys::{DeviceBuffer, Event, OnecatStream, PinnedRing, check, ffi};

pub use crate::host::{
    HostMutPtr, HostPtr, MmapReadOnly, decode_fp8_row_lut, fadvise_dontneed, fadvise_willneed,
    prefetch_t0, set_thread_numa_interleave_all,
};

// ============================================================================
// DevicePtr / DeviceMutPtr (Send + Sync transparent GPU address wrappers)
// ============================================================================

/// Read-only device memory pointer (`Send + Sync`, zero-cost `#[repr(transparent)]`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DevicePtr(*const c_void);

unsafe impl Send for DevicePtr {}
unsafe impl Sync for DevicePtr {}

impl Default for DevicePtr {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

impl DevicePtr {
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
    pub const fn from_typed<T>(ptr: *const T) -> Self {
        Self(ptr as *const c_void)
    }

    #[inline]
    pub fn from_buf(buf: &DeviceBuffer) -> Self {
        Self(buf.as_ptr())
    }

    #[inline]
    pub fn from_opt_buf(buf: Option<&DeviceBuffer>) -> Self {
        match buf {
            Some(b) => Self(b.as_ptr()),
            None => Self::null(),
        }
    }

    #[inline]
    pub fn from_opt(ptr: Option<DevicePtr>) -> Self {
        ptr.unwrap_or_else(Self::null)
    }

    #[inline]
    pub fn from_buf_offset(buf: &DeviceBuffer, byte_off: usize) -> Self {
        debug_assert!(byte_off <= buf.len());
        Self(buf.as_ptr().cast::<u8>().wrapping_add(byte_off).cast())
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
    pub fn byte_add(self, bytes: usize) -> DevicePtr {
        Self(self.0.cast::<u8>().wrapping_add(bytes).cast())
    }

    #[inline]
    pub fn elem_add<T>(self, elems: usize) -> DevicePtr {
        self.byte_add(elems.saturating_mul(size_of::<T>()))
    }

    #[inline]
    pub const fn as_ptr(self) -> *const c_void {
        self.0
    }

    #[inline]
    pub const fn as_typed_ptr<T>(self) -> *const T {
        self.0 as *const T
    }

    #[inline]
    pub fn slice_as_raw_ptrs(slice: &[DevicePtr]) -> *const *const c_void {
        slice.as_ptr() as *const *const c_void
    }
}

impl From<&DeviceBuffer> for DevicePtr {
    #[inline]
    fn from(buf: &DeviceBuffer) -> Self {
        Self::from_buf(buf)
    }
}

impl From<DeviceMutPtr> for DevicePtr {
    #[inline]
    fn from(ptr: DeviceMutPtr) -> Self {
        ptr.as_const()
    }
}

impl From<Option<DevicePtr>> for DevicePtr {
    #[inline]
    fn from(ptr: Option<DevicePtr>) -> Self {
        ptr.unwrap_or_else(Self::null)
    }
}

/// Writable device memory pointer (`Send + Sync`, zero-cost `#[repr(transparent)]`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeviceMutPtr(*mut c_void);

unsafe impl Send for DeviceMutPtr {}
unsafe impl Sync for DeviceMutPtr {}

impl Default for DeviceMutPtr {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

impl DeviceMutPtr {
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
    pub const fn from_typed<T>(ptr: *mut T) -> Self {
        Self(ptr as *mut c_void)
    }

    #[inline]
    pub fn from_buf(buf: &DeviceBuffer) -> Self {
        Self(buf.as_mut_ptr())
    }

    #[inline]
    pub fn from_opt_buf(buf: Option<&DeviceBuffer>) -> Self {
        match buf {
            Some(b) => Self(b.as_mut_ptr()),
            None => Self::null(),
        }
    }

    #[inline]
    pub fn from_opt(ptr: Option<DeviceMutPtr>) -> Self {
        ptr.unwrap_or_else(Self::null)
    }

    #[inline]
    pub fn from_buf_offset(buf: &DeviceBuffer, byte_off: usize) -> Self {
        debug_assert!(byte_off <= buf.len());
        Self(buf.as_mut_ptr().cast::<u8>().wrapping_add(byte_off).cast())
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
    pub fn byte_add(self, bytes: usize) -> DeviceMutPtr {
        Self(self.0.cast::<u8>().wrapping_add(bytes).cast())
    }

    #[inline]
    pub fn elem_add<T>(self, elems: usize) -> DeviceMutPtr {
        self.byte_add(elems.saturating_mul(size_of::<T>()))
    }

    #[inline]
    pub const fn as_const(self) -> DevicePtr {
        DevicePtr(self.0 as *const c_void)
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
    pub const fn as_typed_mut_ptr<T>(self) -> *mut T {
        self.0 as *mut T
    }

    #[inline]
    pub fn slice_as_raw_ptrs(slice: &[DeviceMutPtr]) -> *const *mut c_void {
        slice.as_ptr() as *const *mut c_void
    }
}

impl From<&DeviceBuffer> for DeviceMutPtr {
    #[inline]
    fn from(buf: &DeviceBuffer) -> Self {
        Self::from_buf(buf)
    }
}

impl From<Option<DeviceMutPtr>> for DeviceMutPtr {
    #[inline]
    fn from(ptr: Option<DeviceMutPtr>) -> Self {
        ptr.unwrap_or_else(Self::null)
    }
}

// ============================================================================
// PinnedBuf<T> (RAII page-locked host memory via onecat_pinned_alloc/free)
// ============================================================================

/// Page-locked (pinned) host buffer backed by `cudaMallocHost` via `onecat_pinned_alloc`.
pub struct PinnedBuf<T: Copy + Send> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for PinnedBuf<T> {}
unsafe impl<T: Copy + Send + Sync> Sync for PinnedBuf<T> {}

impl<T: Copy + Send> PinnedBuf<T> {
    fn alloc_raw(len: usize) -> Result<*mut T> {
        if len == 0 {
            return Ok(ptr::null_mut());
        }
        let bytes = len
            .checked_mul(size_of::<T>())
            .context("PinnedBuf byte size overflow")?;
        let mut raw: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_pinned_alloc(&mut raw, bytes.max(1)) })?;
        Ok(raw as *mut T)
    }

    pub fn new(len: usize) -> Result<Self>
    where
        T: Default,
    {
        Self::filled(len, T::default())
    }

    pub fn zeroed(len: usize) -> Result<Self> {
        let typed = Self::alloc_raw(len)?;
        if len > 0 {
            unsafe {
                ptr::write_bytes(typed, 0, len);
            }
        }
        Ok(Self {
            ptr: typed,
            len,
            _marker: PhantomData,
        })
    }

    pub fn filled(len: usize, val: T) -> Result<Self> {
        let typed = Self::alloc_raw(len)?;
        if len > 0 {
            unsafe {
                for i in 0..len {
                    typed.add(i).write(val);
                }
            }
        }
        Ok(Self {
            ptr: typed,
            len,
            _marker: PhantomData,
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

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.len * size_of::<T>()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 || self.ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    #[inline]
    pub fn as_device_ptr(&self) -> DevicePtr {
        DevicePtr(self.ptr as *const c_void)
    }

    #[inline]
    pub fn as_device_mut_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr(self.ptr as *mut c_void)
    }

    #[inline]
    pub fn as_host_ptr(&self) -> HostPtr {
        HostPtr::from_raw(self.ptr as *const c_void)
    }

    #[inline]
    pub fn as_host_mut_ptr(&self) -> HostMutPtr {
        HostMutPtr::from_raw(self.ptr as *mut c_void)
    }
}

impl<T: Copy + Send> Deref for PinnedBuf<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy + Send> DerefMut for PinnedBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + Send> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { ffi::onecat_pinned_free(self.ptr as *mut c_void) };
            self.ptr = ptr::null_mut();
            self.len = 0;
        }
    }
}

// ============================================================================
// Safe CUDA Memory, Stream, Event, and PinnedRing Operations
// ============================================================================

#[inline]
pub fn memcpy_d2d_async(
    dst: DeviceMutPtr,
    src: DevicePtr,
    bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe { ffi::onecat_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), bytes, stream) })?;
    Ok(())
}

#[inline]
pub fn memcpy_h2d_slice_async<T: Copy>(
    dst: DeviceMutPtr,
    src: &[T],
    stream: OnecatStream,
) -> Result<()> {
    let bytes = std::mem::size_of_val(src);
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe {
        ffi::onecat_memcpy_h2d_async(
            dst.as_mut_ptr(),
            src.as_ptr() as *const c_void,
            bytes,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn memcpy_d2h_slice_async<T: Copy>(
    dst: &mut [T],
    src: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    let bytes = std::mem::size_of_val(dst);
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe {
        ffi::onecat_memcpy_d2h_async(dst.as_mut_ptr() as *mut c_void, src.as_ptr(), bytes, stream)
    })?;
    Ok(())
}

#[inline]
pub fn memcpy_h2d_ptr_async(
    dst: DeviceMutPtr,
    src: DevicePtr,
    bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe { ffi::onecat_memcpy_h2d_async(dst.as_mut_ptr(), src.as_ptr(), bytes, stream) })?;
    Ok(())
}

#[inline]
pub fn memcpy_d2h_ptr_async(
    dst: DeviceMutPtr,
    src: DevicePtr,
    bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe { ffi::onecat_memcpy_d2h_async(dst.as_mut_ptr(), src.as_ptr(), bytes, stream) })?;
    Ok(())
}

#[inline]
pub fn memcpy_h2d_host_async(
    dst: DeviceMutPtr,
    src: HostPtr,
    bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    memcpy_h2d_ptr_async(dst, src.as_device_ptr(), bytes, stream)
}

#[inline]
pub fn memcpy_d2h_host_async(
    dst: HostMutPtr,
    src: DevicePtr,
    bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    memcpy_d2h_ptr_async(dst.as_device_mut_ptr(), src, bytes, stream)
}

#[inline]
pub fn memcpy_h2d_raw_bytes(dst: DeviceMutPtr, src: &[u8], stream: OnecatStream) -> Result<()> {
    memcpy_h2d_slice_async(dst, src, stream)
}

#[inline]
pub fn memset_async(
    dst: DeviceMutPtr,
    value: i32,
    bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe { ffi::onecat_memset_async(dst.as_mut_ptr(), value, bytes, stream) })?;
    Ok(())
}

#[inline]
pub fn stream_sync(stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_stream_sync(stream) })?;
    Ok(())
}

#[inline]
pub fn stream_wait_event(stream: OnecatStream, event: &Event) -> Result<()> {
    check(unsafe { ffi::onecat_stream_wait_event(stream, event.raw()) })?;
    Ok(())
}

#[inline]
pub fn event_record(event: &Event, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_event_record(event.raw(), stream) })?;
    Ok(())
}

#[inline]
pub fn event_is_ready(event: &Event) -> Result<bool> {
    Ok(event.is_ready()?)
}

/// Copies `len` elements from device pointer `src` into a newly allocated host `Vec<T>` and syncs `stream`.
pub fn read_device_vec<T: Copy + Default>(
    src: DevicePtr,
    len: usize,
    stream: OnecatStream,
) -> Result<Vec<T>> {
    let mut out = vec![T::default(); len];
    if len > 0 {
        memcpy_d2h_slice_async(&mut out, src, stream)?;
        stream_sync(stream)?;
    }
    Ok(out)
}

/// Safely acquires a `PinnedRing` slot as a typed mutable slice of `len` elements.
pub fn pinned_ring_acquire_slice<T: Copy>(
    ring: &mut PinnedRing,
    len: usize,
) -> Result<(u32, &mut [T])> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .context("pinned_ring_acquire_slice byte size overflow")?;
    if bytes > ring.slot_bytes() {
        bail!(
            "pinned ring slice request ({bytes} B) exceeds slot_bytes ({})",
            ring.slot_bytes()
        );
    }
    let (slot_idx, host_ptr) = ring.acquire()?;
    if len == 0 {
        return Ok((slot_idx, &mut []));
    }
    if (host_ptr as usize) & (align_of::<T>() - 1) != 0 {
        bail!(
            "pinned ring pointer {:p} not aligned to {} bytes",
            host_ptr,
            align_of::<T>()
        );
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(host_ptr as *mut T, len) };
    Ok((slot_idx, slice))
}

#[inline]
pub fn pinned_ring_submit_h2d(
    ring: &PinnedRing,
    slot_idx: u32,
    dst: DeviceMutPtr,
    nbytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    unsafe { ring.submit_h2d(slot_idx, dst.as_mut_ptr(), nbytes, stream) }?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn device_ptr_null_checks_and_offset_arithmetic() {
        assert_send_sync::<DevicePtr>();
        assert_send_sync::<DeviceMutPtr>();
        assert_send_sync::<HostPtr>();
        assert_send_sync::<HostMutPtr>();

        let null_p = DevicePtr::null();
        assert!(null_p.is_null());
        assert_eq!(null_p, DevicePtr::default());
        assert_eq!(DevicePtr::from_opt(None), null_p);
        assert_eq!(DevicePtr::from(None::<DevicePtr>), null_p);
        assert_eq!(null_p.as_u64(), 0);

        let base = DevicePtr::from_raw_u64(0x1000_0000);
        assert!(!base.is_null());
        assert_eq!(base.as_u64(), 0x1000_0000);
        assert_eq!(base.byte_add(256).as_u64(), 0x1000_0100);
        assert_eq!(base.elem_add::<u16>(64).as_u64(), 0x1000_0080);
        assert_eq!(base.elem_add::<f32>(32).as_u64(), 0x1000_0080);
        assert_eq!(DevicePtr::from_opt(Some(base)), base);
    }

    #[test]
    fn device_mut_ptr_conversions_and_offset_arithmetic() {
        let null_m = DeviceMutPtr::null();
        assert!(null_m.is_null());
        assert_eq!(null_m, DeviceMutPtr::default());
        assert_eq!(DeviceMutPtr::from_opt(None), null_m);
        assert_eq!(DeviceMutPtr::from(None::<DeviceMutPtr>), null_m);

        let base = DeviceMutPtr::from_raw_u64(0x2000_0000);
        assert!(!base.is_null());
        assert_eq!(base.byte_add(512).as_u64(), 0x2000_0200);
        assert_eq!(base.elem_add::<i32>(16).as_u64(), 0x2000_0040);
        let c_ptr: DevicePtr = base.into();
        assert_eq!(c_ptr, base.as_const());
        assert_eq!(c_ptr.as_u64(), 0x2000_0000);
    }

    #[test]
    fn host_ptr_and_fp8_lut_decode_without_gpu() {
        let mut buf = [10u32, 20, 30, 40];
        let hp = HostMutPtr::from_mut_slice(&mut buf);
        assert!(!hp.is_null());
        assert_eq!(hp.elem_add::<u32>(2).read_slice::<u32>(2), &[30, 40]);
        hp.elem_add::<u32>(1).copy_from_slice(&[99u32]);
        assert_eq!(buf, [10, 99, 30, 40]);

        let mut lut = [0u16; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = (i as u16).wrapping_mul(3).wrapping_add(1);
        }
        let src: Vec<u8> = (0..19u8).collect();
        let mut dst = vec![0u16; 19];
        decode_fp8_row_lut(&src, &mut dst, &lut);
        for (i, &v) in dst.iter().enumerate() {
            assert_eq!(v, (i as u16) * 3 + 1);
        }
    }
}
