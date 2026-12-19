// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe RAII wrappers around lib1cat_sm70.so C ABI.

pub mod ffi;
pub mod os;

use std::ffi::{CStr, CString, c_void};
use std::ptr;

pub use ffi::{
    ONECAT_ABI_VERSION, ONECAT_NCCL_ID_BYTES, OnecatAbiLayoutEntry, OnecatAttnResStackDesc,
    OnecatBackendCaps, OnecatBackendInfo, OnecatBoundedLmHeadDesc, OnecatC2PoolNormDesc,
    OnecatCommMoeRouteSumRmsNormDesc, OnecatCommRmsNormDesc, OnecatCommSandwichNormDesc,
    OnecatCommWideResDesc, OnecatConcat5WayDesc, OnecatDcpLseCombineDesc, OnecatDcpMqaKvWriteDesc,
    OnecatDcpPagedLseDesc, OnecatDcpSlotMapDesc, OnecatDcpTokenSparseMqaDesc,
    OnecatDecodeRingAdvanceDesc, OnecatDenseLinearExDesc, OnecatDequantNvfp4Desc,
    OnecatDequantWna16Desc, OnecatDeviceInfo, OnecatDsaIndexerPrepDesc, OnecatDtype,
    OnecatGdnSplitDesc, OnecatGdnStepDesc, OnecatGdnVerify3In1Desc, OnecatGdpStepDesc,
    OnecatGemmBf16Desc, OnecatGemmFp8Desc, OnecatGemmFp16Desc, OnecatGemmFp16HmmaDesc,
    OnecatGemmFp16M8PackedDesc, OnecatGemmFp16MultiDesc, OnecatGemmGgufDesc,
    OnecatGemmInt8Qpn8Desc, OnecatGemmNvfp4Desc, OnecatGemmWna16Desc, OnecatGgmlType,
    OnecatHc1HopDesc, OnecatHcCollapseExpandDesc, OnecatHcCombineDesc, OnecatHcMixesDesc,
    OnecatHcNormDesc, OnecatHcPack1HopDesc, OnecatHcPeerReduceDesc, OnecatHcPeerUpMixDesc,
    OnecatHcTransitionDesc, OnecatKvClipNormWriteDesc, OnecatKvCodec, OnecatLayerNormDesc,
    OnecatLmHeadQpnDesc, OnecatLocalTopkDesc, OnecatLogitSoftcapDesc, OnecatLoopControllerDesc,
    OnecatLoraBgmvDesc, OnecatMlaAttnDesc, OnecatMlaDcpCombineDesc, OnecatMlaDcpInt8AttnDesc,
    OnecatMlaIndexInt8Desc, OnecatMlaIndexPartialDesc, OnecatMlaIndexerDesc, OnecatMlaPrepDesc,
    OnecatMlaRingCommitDesc, OnecatMlaRingPrepDesc, OnecatMlaTopkCausalDesc,
    OnecatMlaTopkLocalDesc, OnecatMlaTopkMergeDesc, OnecatMoeActivation, OnecatMoeDenseDesc,
    OnecatMoeDenseSoftcapDesc, OnecatMoeFusedDesc, OnecatMoeGgufDesc, OnecatMoeMxfp4ForwardDesc,
    OnecatMoeMxfp4LatentDesc, OnecatMoeMxfp4PrepackDesc, OnecatMoeNvfp4GroupedDesc,
    OnecatMoeNvfp4PrepackDesc, OnecatMoeNvfp4SoftcapDesc, OnecatMoeRouterDesc,
    OnecatMoeRouterPlanDesc, OnecatMoeRouterSqrtSpDesc, OnecatMoeSigmoidTopkDesc,
    OnecatMoeSkinnyNvfp4W2Desc, OnecatMoeSkinnyNvfp4W13Desc, OnecatMoeSkinnyPrefillDesc,
    OnecatMoeSkinnyW2Desc, OnecatMoeSkinnyW13Desc, OnecatMoeWna16Desc, OnecatMtpAdvanceDesc,
    OnecatMtpCommitSyncDesc, OnecatMtpPrepRoundDesc, OnecatNgramDilatedConvDesc,
    OnecatNgramGateDesc, OnecatNvfp4ArgmaxRemapDesc, OnecatNvfp4DirectPushDesc,
    OnecatNvfp4QkvzBaDesc, OnecatNvfp4Qpn2ExDesc, OnecatNvfp4Qpn2Split4Desc,
    OnecatP2pArConvRmsNormDesc, OnecatPagedAttnDesc, OnecatPagedLatentInt8WriteDesc,
    OnecatPagedLatentWriteDesc, OnecatPenaltyMaskDesc, OnecatQkNormMropeKvDesc,
    OnecatQkNormRopeKvDesc, OnecatQrClipScaleDesc, OnecatQsaDenseDecodeDesc,
    OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc, OnecatQsaScorerDesc, OnecatQsaSparseAttnDesc,
    OnecatQsaTopkPagesDesc, OnecatQuantLayout, OnecatQuantizeNvfp4Desc, OnecatRelPagedAttnDesc,
    OnecatRmsNormDesc, OnecatRopeTailDesc, OnecatSampleDesc, OnecatSconvDynamicDesc,
    OnecatSconvResidualDesc, OnecatSconvStepDesc, OnecatSliceCopyDesc, OnecatSmPartitionInfo,
    OnecatSpecConvPrepareDesc, OnecatSpecCtxKvWriteDesc, OnecatSpecDraftAttnDesc,
    OnecatSpecDraftPrepDesc, OnecatSpecGateUpSiluDesc, OnecatSpecGemmWmmaDesc,
    OnecatSpecGroupedConvDesc, OnecatSpecMarkovDesc, OnecatSpecMixRmsNormDesc,
    OnecatSpecPagedGqaDesc, OnecatSpecRejectionTopkDesc, OnecatSpecRmsNormResDesc,
    OnecatSpecRnnMarkovDesc, OnecatSpecSelectorDesc, OnecatSplit4WayDesc, OnecatStatus,
    OnecatStream, OnecatTpMergeSampleDesc, OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc,
    OnecatVisionRope2dDesc, OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc,
    OnecatVramPoolStats, OnecatWideResDesc,
};

#[derive(Debug, thiserror::Error)]
pub enum OnecatError {
    #[error("1Cat C ABI error ({status:?}): {detail}")]
    Abi {
        status: OnecatStatus,
        detail: String,
    },
    #[error(
        "ABI version mismatch: expected {expected}, lib1cat_sm70.so reported {actual}. Install onecat and lib1cat_sm70.so from the same build"
    )]
    AbiVersionMismatch { expected: u32, actual: u32 },
    #[error("invalid argument: {0}")]
    InvalidArg(String),
}

pub type Result<T> = std::result::Result<T, OnecatError>;

pub fn last_error_message() -> String {
    unsafe {
        let ptr = ffi::onecat_last_error();
        if ptr.is_null() {
            "no error detail".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

#[inline]
pub fn check(status: OnecatStatus) -> Result<()> {
    if status == OnecatStatus::ONECAT_OK {
        Ok(())
    } else {
        let detail = last_error_message();
        Err(OnecatError::Abi { status, detail })
    }
}

pub fn abi_version() -> u32 {
    unsafe { ffi::onecat_abi_version() }
}

pub fn verify_abi_version() -> Result<u32> {
    let actual = abi_version();
    if actual != ONECAT_ABI_VERSION {
        return Err(OnecatError::AbiVersionMismatch {
            expected: ONECAT_ABI_VERSION,
            actual,
        });
    }
    Ok(actual)
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub device_id: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub sm_clock_mhz: i32,
    pub mem_clock_mhz: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub nvlink_peers_mask: u32,
    pub ecc_uncorrected: u64,
    pub name: String,
}

impl From<OnecatDeviceInfo> for DeviceInfo {
    fn from(raw: OnecatDeviceInfo) -> Self {
        let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Self {
            device_id: raw.device_id,
            sm_major: raw.sm_major,
            sm_minor: raw.sm_minor,
            sm_count: raw.sm_count,
            sm_clock_mhz: raw.sm_clock_mhz,
            mem_clock_mhz: raw.mem_clock_mhz,
            total_vram_bytes: raw.total_vram_bytes,
            free_vram_bytes: raw.free_vram_bytes,
            nvlink_peers_mask: raw.nvlink_peers_mask,
            ecc_uncorrected: raw.ecc_uncorrected,
            name,
        }
    }
}

pub fn device_count() -> Result<i32> {
    let mut count = 0i32;
    check(unsafe { ffi::onecat_device_count(&mut count) })?;
    Ok(count)
}

pub fn device_query(device_id: i32) -> Result<DeviceInfo> {
    let mut raw = OnecatDeviceInfo::default();
    check(unsafe { ffi::onecat_device_query(device_id, &mut raw) })?;
    Ok(DeviceInfo::from(raw))
}

pub fn probe_all_devices() -> Result<Vec<DeviceInfo>> {
    let n = device_count()?;
    let mut out = Vec::with_capacity(n.max(0) as usize);
    for id in 0..n {
        out.push(device_query(id)?);
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendInfo {
    pub abi_version: u32,
    pub min_sm: u32,
    pub max_sm: u32,
    pub caps_mask: u32,
    pub arch_name: String,
    pub backend_lib: String,
}

impl BackendInfo {
    #[inline]
    pub fn has_cap(&self, cap: OnecatBackendCaps) -> bool {
        (self.caps_mask & (cap as u32)) != 0
    }
}

impl From<OnecatBackendInfo> for BackendInfo {
    fn from(raw: OnecatBackendInfo) -> Self {
        let arch_name = unsafe { CStr::from_ptr(raw.arch_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let backend_lib = unsafe { CStr::from_ptr(raw.backend_lib.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Self {
            abi_version: raw.abi_version,
            min_sm: raw.min_sm,
            max_sm: raw.max_sm,
            caps_mask: raw.caps_mask,
            arch_name,
            backend_lib,
        }
    }
}

pub fn query_backend_info() -> Result<BackendInfo> {
    let mut raw = OnecatBackendInfo::default();
    check(unsafe { ffi::onecat_query_backend_info(&mut raw) })?;
    Ok(BackendInfo::from(raw))
}

// ============================================================================
// Session
// ============================================================================

pub struct Session {
    raw: ffi::OnecatSession,
}

unsafe impl Send for Session {}

impl Session {
    pub fn new(device_id: i32) -> Result<Self> {
        let mut raw: ffi::OnecatSession = ptr::null_mut();
        check(unsafe { ffi::onecat_session_create(device_id, &mut raw) })?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> ffi::OnecatSession {
        self.raw
    }

    #[inline]
    pub fn device_id(&self) -> i32 {
        unsafe { ffi::onecat_session_device_id(self.raw) }
    }

    #[inline]
    pub fn compute_stream(&self) -> ffi::OnecatStream {
        unsafe { ffi::onecat_session_compute_stream(self.raw) }
    }

    #[inline]
    pub fn copy_stream(&self) -> ffi::OnecatStream {
        unsafe { ffi::onecat_session_copy_stream(self.raw) }
    }

    #[inline]
    pub fn comm_stream(&self) -> ffi::OnecatStream {
        unsafe { ffi::onecat_session_comm_stream(self.raw) }
    }

    pub fn bind_thread(&self) -> Result<()> {
        check(unsafe { ffi::onecat_session_bind_thread(self.raw) })
    }

    pub fn sync(&self) -> Result<()> {
        check(unsafe { ffi::onecat_session_sync(self.raw) })
    }

    pub fn alloc_buffer(&self, nbytes: usize) -> Result<DeviceBuffer> {
        DeviceBuffer::alloc(self, nbytes)
    }

    pub fn alloc_zeroed(&self, nbytes: usize, stream: ffi::OnecatStream) -> Result<DeviceBuffer> {
        let buf = DeviceBuffer::alloc(self, nbytes)?;
        if nbytes > 0 {
            check(unsafe { ffi::onecat_memset_async(buf.as_mut_ptr(), 0, nbytes, stream) })?;
        }
        Ok(buf)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_session_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// Owned DeviceBuffer (raw VRAM allocation bound to a Session)
// ============================================================================

pub struct DeviceBuffer {
    sess_raw: ffi::OnecatSession,
    ptr: *mut c_void,
    nbytes: usize,
}

unsafe impl Send for DeviceBuffer {}
// SAFETY: `DeviceBuffer` holds only an immutable GPU allocation address/length and has
// zero host interior mutability; concurrent kernels accessing disjoint byte slices on
// separate CUDA streams (e.g., Same-GPU Mini-PD Prefill Lane + Main Decode) synchronize
// explicitly via CUDA streams and events.
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(sess: &Session, nbytes: usize) -> Result<Self> {
        if nbytes == 0 {
            return Ok(Self {
                sess_raw: sess.raw(),
                ptr: ptr::null_mut(),
                nbytes: 0,
            });
        }
        let mut ptr: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_vram_alloc(sess.raw(), nbytes, &mut ptr) })?;
        Ok(Self {
            sess_raw: sess.raw(),
            ptr,
            nbytes,
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nbytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nbytes == 0
    }

    #[inline]
    pub fn offset_ptr(&self, byte_offset: usize) -> *const c_void {
        debug_assert!(byte_offset <= self.nbytes);
        unsafe { (self.ptr as *const u8).add(byte_offset) as *const c_void }
    }

    #[inline]
    pub fn offset_mut_ptr(&self, byte_offset: usize) -> *mut c_void {
        debug_assert!(byte_offset <= self.nbytes);
        unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void }
    }

    pub fn copy_from_host_slice<T: Copy>(
        &self,
        src: &[T],
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        if bytes > self.nbytes {
            return Err(OnecatError::InvalidArg(format!(
                "H2D slice {bytes} bytes exceeds DeviceBuffer capacity {}",
                self.nbytes
            )));
        }
        if bytes == 0 {
            return Ok(());
        }
        check(unsafe {
            ffi::onecat_memcpy_h2d_async(self.ptr, src.as_ptr() as *const c_void, bytes, stream)
        })
    }

    pub fn copy_to_host_slice<T: Copy>(
        &self,
        dst: &mut [T],
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        let bytes = std::mem::size_of_val(dst);
        if bytes > self.nbytes {
            return Err(OnecatError::InvalidArg(format!(
                "D2H slice {bytes} bytes exceeds DeviceBuffer capacity {}",
                self.nbytes
            )));
        }
        if bytes == 0 {
            return Ok(());
        }
        check(unsafe {
            ffi::onecat_memcpy_d2h_async(dst.as_mut_ptr() as *mut c_void, self.ptr, bytes, stream)
        })
    }

    pub fn memset(&self, value: i32, stream: ffi::OnecatStream) -> Result<()> {
        if self.nbytes == 0 {
            return Ok(());
        }
        check(unsafe { ffi::onecat_memset_async(self.ptr, value, self.nbytes, stream) })
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::onecat_vram_free(self.sess_raw, self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

// ============================================================================
// Stream & Event
// ============================================================================

pub struct Stream {
    raw: ffi::OnecatStream,
}

unsafe impl Send for Stream {}

impl Stream {
    pub fn new(sess: &Session, high_priority: bool) -> Result<Self> {
        let mut raw = ffi::OnecatStream::null();
        check(unsafe {
            ffi::onecat_stream_create(sess.raw(), i32::from(high_priority), &mut raw)
        })?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> ffi::OnecatStream {
        self.raw
    }

    pub fn sync(&self) -> Result<()> {
        check(unsafe { ffi::onecat_stream_sync(self.raw) })
    }

    pub fn wait_event(&self, event: &Event) -> Result<()> {
        check(unsafe { ffi::onecat_stream_wait_event(self.raw, event.raw()) })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_stream_destroy(self.raw) };
            self.raw = ffi::OnecatStream::null();
        }
    }
}

pub fn stream_sync(stream: ffi::OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_stream_sync(stream) })
}

pub fn stream_wait_event(stream: ffi::OnecatStream, event: &Event) -> Result<()> {
    check(unsafe { ffi::onecat_stream_wait_event(stream, event.raw()) })
}

// ============================================================================
// SmPartition (CUDA 12.5+ Green Contexts for Same-GPU Mini-PD)
// ============================================================================

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SmPartitionSupport {
    pub driver_version: i32,
    pub min_sm_granularity: i32,
    pub supported: bool,
}

pub struct SmPartition {
    raw: ffi::OnecatSmPartition,
}

unsafe impl Send for SmPartition {}

impl SmPartition {
    pub fn supported(device_id: i32) -> Result<SmPartitionSupport> {
        let mut driver_version = 0i32;
        let mut min_sm_granularity = 0i32;
        let mut supported = false;
        check(unsafe {
            ffi::onecat_sm_partition_supported(
                device_id,
                &mut driver_version,
                &mut min_sm_granularity,
                &mut supported,
            )
        })?;
        Ok(SmPartitionSupport {
            driver_version,
            min_sm_granularity,
            supported,
        })
    }

    pub fn new(sess: &Session, requested_sms: i32) -> Result<Self> {
        let mut raw: ffi::OnecatSmPartition = ptr::null_mut();
        check(unsafe { ffi::onecat_sm_partition_create(sess.raw(), requested_sms, &mut raw) })?;
        Ok(Self { raw })
    }

    pub fn whole_gpu(sess: &Session) -> Result<Self> {
        Self::new(sess, 0)
    }

    /// Creates a hardware-disjoint complementary pair `(primary, remainder)` of SM partitions
    /// from a single `cuDevSmResourceSplitByCount` split (`primary ∩ remainder = ∅`).
    pub fn create_pair(sess: &Session, primary_sms: i32) -> Result<(Self, Self)> {
        let mut primary: ffi::OnecatSmPartition = ptr::null_mut();
        let mut remainder: ffi::OnecatSmPartition = ptr::null_mut();
        check(unsafe {
            ffi::onecat_sm_partition_create_pair(
                sess.raw(),
                primary_sms,
                &mut primary,
                &mut remainder,
            )
        })?;
        Ok((Self { raw: primary }, Self { raw: remainder }))
    }

    #[inline]
    pub fn raw(&self) -> ffi::OnecatSmPartition {
        self.raw
    }

    #[inline]
    pub fn stream(&self) -> ffi::OnecatStream {
        unsafe { ffi::onecat_sm_partition_stream(self.raw) }
    }

    pub fn info(&self) -> Result<OnecatSmPartitionInfo> {
        let mut out = OnecatSmPartitionInfo::default();
        check(unsafe { ffi::onecat_sm_partition_query(self.raw, &mut out) })?;
        Ok(out)
    }

    pub fn sync(&self) -> Result<()> {
        stream_sync(self.stream())
    }
}

impl Drop for SmPartition {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_sm_partition_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// # Safety
/// `dst` and `src` must point to valid device allocations of at least `nbytes` bytes
/// remaining valid until `stream` completes.
pub unsafe fn memcpy_d2d_async(
    dst: *mut c_void,
    src: *const c_void,
    nbytes: usize,
    stream: ffi::OnecatStream,
) -> Result<()> {
    if nbytes == 0 {
        return Ok(());
    }
    check(unsafe { ffi::onecat_memcpy_d2d_async(dst, src, nbytes, stream) })
}

/// # Safety
/// `dst` (device) and `src` (host) must be valid for `nbytes` bytes until `stream` completes.
pub unsafe fn memcpy_h2d_async(
    dst: *mut c_void,
    src: *const c_void,
    nbytes: usize,
    stream: ffi::OnecatStream,
) -> Result<()> {
    if nbytes == 0 {
        return Ok(());
    }
    check(unsafe { ffi::onecat_memcpy_h2d_async(dst, src, nbytes, stream) })
}

/// # Safety
/// `dst` (host) and `src` (device) must be valid for `nbytes` bytes until `stream` completes.
pub unsafe fn memcpy_d2h_async(
    dst: *mut c_void,
    src: *const c_void,
    nbytes: usize,
    stream: ffi::OnecatStream,
) -> Result<()> {
    if nbytes == 0 {
        return Ok(());
    }
    check(unsafe { ffi::onecat_memcpy_d2h_async(dst, src, nbytes, stream) })
}

/// # Safety
/// `dst` must point to a valid device allocation of at least `nbytes` bytes.
pub unsafe fn memset_async(
    dst: *mut c_void,
    value: i32,
    nbytes: usize,
    stream: ffi::OnecatStream,
) -> Result<()> {
    if nbytes == 0 {
        return Ok(());
    }
    check(unsafe { ffi::onecat_memset_async(dst, value, nbytes, stream) })
}

pub struct Event {
    raw: ffi::OnecatEvent,
}

unsafe impl Send for Event {}

impl Event {
    pub fn new(sess: &Session, enable_timing: bool) -> Result<Self> {
        let mut raw: ffi::OnecatEvent = ptr::null_mut();
        check(unsafe { ffi::onecat_event_create(sess.raw(), enable_timing, &mut raw) })?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> ffi::OnecatEvent {
        self.raw
    }

    pub fn record(&self, stream: ffi::OnecatStream) -> Result<()> {
        check(unsafe { ffi::onecat_event_record(self.raw, stream) })
    }

    pub fn sync(&self) -> Result<()> {
        check(unsafe { ffi::onecat_event_sync(self.raw) })
    }

    pub fn is_ready(&self) -> Result<bool> {
        let mut ready = false;
        check(unsafe { ffi::onecat_event_query(self.raw, &mut ready) })?;
        Ok(ready)
    }

    pub fn elapsed_us(start: &Event, end: &Event) -> Result<f32> {
        let mut us = 0.0f32;
        check(unsafe { ffi::onecat_event_elapsed_us(start.raw(), end.raw(), &mut us) })?;
        Ok(us)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_event_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// VramPool
// ============================================================================

pub struct VramPool {
    raw: ffi::OnecatVramPool,
}

unsafe impl Send for VramPool {}

impl VramPool {
    pub fn new(sess: &Session, capacity_bytes: usize) -> Result<Self> {
        let mut raw: ffi::OnecatVramPool = ptr::null_mut();
        check(unsafe { ffi::onecat_vram_pool_create(sess.raw(), capacity_bytes, &mut raw) })?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> ffi::OnecatVramPool {
        self.raw
    }

    pub fn alloc(&self, nbytes: usize, alignment: usize) -> Result<*mut c_void> {
        let mut ptr: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_vram_pool_alloc(self.raw, nbytes, alignment, &mut ptr) })?;
        Ok(ptr)
    }

    /// # Safety
    /// `ptr` must have been allocated from this `VramPool` and not yet freed.
    pub unsafe fn free(&self, ptr: *mut c_void) -> Result<()> {
        check(unsafe { ffi::onecat_vram_pool_free(self.raw, ptr) })
    }

    pub fn reset(&self) -> Result<()> {
        check(unsafe { ffi::onecat_vram_pool_reset(self.raw) })
    }

    pub fn stats(&self) -> Result<OnecatVramPoolStats> {
        let mut st = OnecatVramPoolStats::default();
        check(unsafe { ffi::onecat_vram_pool_stats(self.raw, &mut st) })?;
        Ok(st)
    }
}

impl Drop for VramPool {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_vram_pool_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// PinnedRing
// ============================================================================

pub struct PinnedRing {
    raw: ffi::OnecatPinnedRing,
    slot_bytes: usize,
}

unsafe impl Send for PinnedRing {}

impl PinnedRing {
    pub fn new(sess: &Session, num_slots: u32, slot_bytes: usize) -> Result<Self> {
        let mut raw: ffi::OnecatPinnedRing = ptr::null_mut();
        check(unsafe {
            ffi::onecat_pinned_ring_create(sess.raw(), num_slots, slot_bytes, &mut raw)
        })?;
        Ok(Self { raw, slot_bytes })
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn acquire(&self) -> Result<(u32, *mut u8)> {
        let mut idx = 0u32;
        let mut ptr: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_pinned_ring_acquire(self.raw, &mut idx, &mut ptr) })?;
        Ok((idx, ptr as *mut u8))
    }

    /// # Safety
    /// `dst_dev` must point to a valid device allocation of at least `nbytes` bytes
    /// and `slot_idx` must be a slot acquired from `self.acquire()`.
    pub unsafe fn submit_h2d(
        &self,
        slot_idx: u32,
        dst_dev: *mut c_void,
        nbytes: usize,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe {
            ffi::onecat_pinned_ring_submit_h2d(self.raw, slot_idx, dst_dev, nbytes, stream)
        })
    }

    pub fn sync_all(&self) -> Result<()> {
        check(unsafe { ffi::onecat_pinned_ring_sync_all(self.raw) })
    }
}

impl Drop for PinnedRing {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_pinned_ring_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// GraphCache
// ============================================================================

pub struct GraphCache {
    raw: ffi::OnecatGraphCache,
}

unsafe impl Send for GraphCache {}

impl GraphCache {
    pub fn new(sess: &Session) -> Result<Self> {
        let mut raw: ffi::OnecatGraphCache = ptr::null_mut();
        check(unsafe { ffi::onecat_graph_cache_create(sess.raw(), &mut raw) })?;
        Ok(Self { raw })
    }

    pub fn begin_capture(&self, stream: ffi::OnecatStream) -> Result<()> {
        check(unsafe { ffi::onecat_graph_begin_capture(self.raw, stream) })
    }

    pub fn end_capture(&self, bucket_key: u64, stream: ffi::OnecatStream) -> Result<()> {
        check(unsafe { ffi::onecat_graph_end_capture(self.raw, bucket_key, stream) })
    }

    pub fn has(&self, bucket_key: u64) -> bool {
        unsafe { ffi::onecat_graph_has(self.raw, bucket_key) }
    }

    pub fn launch(&self, bucket_key: u64, stream: ffi::OnecatStream) -> Result<()> {
        check(unsafe { ffi::onecat_graph_launch(self.raw, bucket_key, stream) })
    }

    pub fn count(&self) -> u32 {
        unsafe { ffi::onecat_graph_count(self.raw) }
    }
}

impl Drop for GraphCache {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_graph_cache_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// AbortCoord
// ============================================================================

pub struct AbortCoord {
    raw: ffi::OnecatAbortCoord,
}

unsafe impl Send for AbortCoord {}
unsafe impl Sync for AbortCoord {}

impl AbortCoord {
    pub fn new(shm_name: &str, rank: u32, world_size: u32) -> Result<Self> {
        let c_name = CString::new(shm_name)
            .map_err(|_| OnecatError::InvalidArg("shm_name contains interior NUL".into()))?;
        let mut raw: ffi::OnecatAbortCoord = ptr::null_mut();
        check(unsafe { ffi::onecat_abort_create(c_name.as_ptr(), rank, world_size, &mut raw) })?;
        Ok(Self { raw })
    }

    pub fn heartbeat(&self) {
        unsafe { ffi::onecat_abort_heartbeat(self.raw) };
    }

    pub fn trigger(&self, reason_code: i32) {
        unsafe { ffi::onecat_abort_trigger(self.raw, reason_code) };
    }

    pub fn is_triggered(&self) -> bool {
        unsafe { ffi::onecat_abort_is_triggered(self.raw) }
    }

    pub fn check_peers(&self, timeout_ms: u64) -> bool {
        unsafe { ffi::onecat_abort_check_peers(self.raw, timeout_ms) }
    }
}

impl Drop for AbortCoord {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_abort_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// Comm
// ============================================================================

pub struct Comm {
    raw: ffi::OnecatComm,
}

unsafe impl Send for Comm {}

impl Comm {
    pub fn create_local_p2p(sessions: &[Session]) -> Result<Vec<Self>> {
        if sessions.is_empty() {
            return Err(OnecatError::InvalidArg("sessions must not be empty".into()));
        }
        let raw_sessions: Vec<ffi::OnecatSession> = sessions.iter().map(|s| s.raw()).collect();
        let mut raw_comms = vec![ptr::null_mut(); sessions.len()];
        check(unsafe {
            ffi::onecat_comm_create_local_p2p(
                raw_sessions.as_ptr(),
                raw_sessions.len() as i32,
                raw_comms.as_mut_ptr(),
            )
        })?;
        Ok(raw_comms.into_iter().map(|raw| Self { raw }).collect())
    }

    pub fn new(
        sess: &Session,
        rank: i32,
        world_size: i32,
        local_rank: i32,
        local_world_size: i32,
        unique_id: Option<&[u8; ONECAT_NCCL_ID_BYTES]>,
        ipc_shm_prefix: Option<&str>,
    ) -> Result<Self> {
        let c_prefix = match ipc_shm_prefix {
            Some(s) => Some(
                CString::new(s)
                    .map_err(|_| OnecatError::InvalidArg("ipc_shm_prefix has NUL".into()))?,
            ),
            None => None,
        };
        let mut raw: ffi::OnecatComm = ptr::null_mut();
        check(unsafe {
            ffi::onecat_comm_create(
                sess.raw(),
                rank,
                world_size,
                local_rank,
                local_world_size,
                unique_id.map_or(ptr::null(), |id| id.as_ptr()),
                c_prefix.as_ref().map_or(ptr::null(), |p| p.as_ptr()),
                &mut raw,
            )
        })?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> ffi::OnecatComm {
        self.raw
    }

    #[inline]
    pub fn rank(&self) -> i32 {
        unsafe { ffi::onecat_comm_rank(self.raw) }
    }

    #[inline]
    pub fn world_size(&self) -> i32 {
        unsafe { ffi::onecat_comm_world_size(self.raw) }
    }

    #[inline]
    pub fn has_nvlink_p2p(&self) -> bool {
        unsafe { ffi::onecat_comm_has_nvlink_p2p(self.raw) }
    }

    /// # Safety
    /// `send_buf` and `recv_buf` must point to valid device buffers of `count` elements of `dtype`.
    pub unsafe fn all_reduce(
        &self,
        send_buf: *const c_void,
        recv_buf: *mut c_void,
        count: usize,
        dtype: OnecatDtype,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe {
            ffi::onecat_comm_all_reduce(self.raw, send_buf, recv_buf, count, dtype, stream)
        })
    }

    /// # Safety
    /// `buf` must point to a valid device buffer of at least `nbytes` bytes.
    pub unsafe fn broadcast(
        &self,
        buf: *mut c_void,
        nbytes: usize,
        root_rank: i32,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe { ffi::onecat_comm_broadcast(self.raw, buf, nbytes, root_rank, stream) })
    }

    /// # Safety
    /// `send_buf` (`send_count` elems) and `recv_buf` (`world_size * send_count` elems) must be valid device buffers.
    pub unsafe fn all_gather(
        &self,
        send_buf: *const c_void,
        recv_buf: *mut c_void,
        send_count: usize,
        dtype: OnecatDtype,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe {
            ffi::onecat_comm_all_gather(self.raw, send_buf, recv_buf, send_count, dtype, stream)
        })
    }

    /// # Safety
    /// `send_buf` and `recv_buf` must each point to valid device buffers of `world_size * slice_count` elements.
    pub unsafe fn all_to_all(
        &self,
        send_buf: *const c_void,
        recv_buf: *mut c_void,
        slice_count: usize,
        dtype: OnecatDtype,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe {
            ffi::onecat_comm_all_to_all(self.raw, send_buf, recv_buf, slice_count, dtype, stream)
        })
    }

    pub fn all_reduce_rms_norm_fp16(
        &self,
        desc: &OnecatCommRmsNormDesc,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe { ffi::onecat_comm_all_reduce_rms_norm_fp16(self.raw, desc, stream) })
    }

    pub fn push_1stage_rms_norm_fp16_overwrite_res(
        &self,
        desc: &OnecatCommRmsNormDesc,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe {
            ffi::onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(self.raw, desc, stream)
        })
    }

    pub fn push_1stage_sandwich_norm_fp16(
        &self,
        desc: &OnecatCommSandwichNormDesc,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe { ffi::onecat_comm_1stage_push_sandwich_norm_fp16(self.raw, desc, stream) })
    }

    pub fn push_1stage_wide_res_rmsnorm_fp16(
        &self,
        desc: &OnecatCommWideResDesc,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe { ffi::onecat_comm_1stage_push_wide_res_rmsnorm_fp16(self.raw, desc, stream) })
    }

    pub fn push_1stage_moe_route_sum_rms_norm_fp16(
        &self,
        desc: &OnecatCommMoeRouteSumRmsNormDesc,
        stream: ffi::OnecatStream,
    ) -> Result<()> {
        check(unsafe {
            ffi::onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(self.raw, desc, stream)
        })
    }

    pub fn barrier(&self, stream: ffi::OnecatStream) -> Result<()> {
        check(unsafe { ffi::onecat_comm_barrier(self.raw, stream) })
    }
}

impl Drop for Comm {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_comm_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// Tracer
// ============================================================================

pub struct Tracer {
    raw: ffi::OnecatTracer,
}

unsafe impl Send for Tracer {}

impl Tracer {
    pub fn new(sess: &Session, max_spans: u32) -> Result<Self> {
        let mut raw: ffi::OnecatTracer = ptr::null_mut();
        check(unsafe { ffi::onecat_tracer_create(sess.raw(), max_spans, &mut raw) })?;
        Ok(Self { raw })
    }

    pub fn begin(&self, category: &str, name: &str, stream: ffi::OnecatStream) -> Result<u32> {
        let c_cat = CString::new(category)
            .map_err(|_| OnecatError::InvalidArg("category contains NUL".into()))?;
        let c_name =
            CString::new(name).map_err(|_| OnecatError::InvalidArg("name contains NUL".into()))?;
        let mut span_id = 0u32;
        check(unsafe {
            ffi::onecat_tracer_begin(
                self.raw,
                c_cat.as_ptr(),
                c_name.as_ptr(),
                stream,
                &mut span_id,
            )
        })?;
        Ok(span_id)
    }

    pub fn end(&self, span_id: u32, stream: ffi::OnecatStream) -> Result<()> {
        check(unsafe { ffi::onecat_tracer_end(self.raw, span_id, stream) })
    }

    pub fn flush_json(&self, path: &str) -> Result<()> {
        let c_path =
            CString::new(path).map_err(|_| OnecatError::InvalidArg("path contains NUL".into()))?;
        check(unsafe { ffi::onecat_tracer_flush_json(self.raw, c_path.as_ptr()) })
    }

    pub fn reset(&self) {
        unsafe { ffi::onecat_tracer_reset(self.raw) };
    }
}

impl Drop for Tracer {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_tracer_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// Safe Wrappers for Speculative / Vocab-Parallel / Tensor Split-Concat Ops
// ============================================================================

/// # Safety
/// All device pointers must reference valid device buffers matching the given dimensions.
pub unsafe fn local_argmax_fp16(
    logits: *const c_void,
    out_max_vals: *mut f32,
    out_max_ids: *mut i32,
    batch_size: i32,
    local_vocab_size: i32,
    vocab_offset: i32,
    stream: ffi::OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_local_argmax_fp16(
            logits,
            out_max_vals,
            out_max_ids,
            batch_size,
            local_vocab_size,
            vocab_offset,
            stream,
        )
    })
}

/// # Safety
/// All device pointers must reference valid device buffers matching `world_size` and `batch_size`.
pub unsafe fn reduce_local_argmax(
    gathered_vals: *const f32,
    gathered_ids: *const i32,
    out_token_ids: *mut i32,
    world_size: i32,
    batch_size: i32,
    stream: ffi::OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_reduce_local_argmax(
            gathered_vals,
            gathered_ids,
            out_token_ids,
            world_size,
            batch_size,
            stream,
        )
    })
}

pub fn split_4way_fp16(desc: &OnecatSplit4WayDesc, stream: ffi::OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_split_4way_fp16(desc, stream) })
}

/// # Safety
/// `a`, `b`, and `out` must point to valid FP16 device buffers matching `num_tokens`, `da`, `db`.
pub unsafe fn concat_2way_fp16(
    a: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    num_tokens: i32,
    da: i32,
    db: i32,
    stream: ffi::OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_concat_2way_fp16(a, b, out, num_tokens, da, db, stream) })
}

#[cfg(test)]
mod abi_layout_tests;

#[cfg(test)]
mod comm_wide_res_layout_tests {
    use std::mem::{offset_of, size_of};

    use crate::ffi::OnecatCommWideResDesc;

    #[test]
    fn comm_wide_res_desc_c_abi_layout() {
        assert_eq!(size_of::<OnecatCommWideResDesc>(), 112);
        assert_eq!(offset_of!(OnecatCommWideResDesc, streams_in), 0);
        assert_eq!(offset_of!(OnecatCommWideResDesc, streams_out), 8);
        assert_eq!(offset_of!(OnecatCommWideResDesc, update_partial), 16);
        assert_eq!(offset_of!(OnecatCommWideResDesc, write_logit), 24);
        assert_eq!(offset_of!(OnecatCommWideResDesc, retention_logit), 32);
        assert_eq!(offset_of!(OnecatCommWideResDesc, read_logit1), 40);
        assert_eq!(offset_of!(OnecatCommWideResDesc, norm_weight1), 48);
        assert_eq!(offset_of!(OnecatCommWideResDesc, out1), 56);
        assert_eq!(offset_of!(OnecatCommWideResDesc, read_logit2), 64);
        assert_eq!(offset_of!(OnecatCommWideResDesc, norm_weight2), 72);
        assert_eq!(offset_of!(OnecatCommWideResDesc, out2), 80);
        assert_eq!(offset_of!(OnecatCommWideResDesc, num_tokens), 88);
        assert_eq!(offset_of!(OnecatCommWideResDesc, num_streams), 92);
        assert_eq!(offset_of!(OnecatCommWideResDesc, hidden_size), 96);
        assert_eq!(offset_of!(OnecatCommWideResDesc, max_forget), 100);
        assert_eq!(offset_of!(OnecatCommWideResDesc, eps1), 104);
        assert_eq!(offset_of!(OnecatCommWideResDesc, eps2), 108);
    }
}
