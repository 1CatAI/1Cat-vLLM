// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for NVLink P2P, DirectPush, P2P-LL, and NCCL collectives.

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_sys::ffi::{
    ONECAT_NCCL_ID_BYTES, OnecatCommRmsNormDesc, OnecatDtype, OnecatP2pArConvRmsNormDesc,
    OnecatStatus, OnecatStream,
};
use onecat_sys::{Comm, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

// ============================================================================
// DirectPushMailbox (NVLink 1-stage DirectPush mailbox metadata)
// ============================================================================

/// Safe `Send + Sync` descriptor for NVLink DirectPush peer mailbox pointers.
#[derive(Copy, Clone, Debug)]
pub struct DirectPushMailbox {
    pub slot0: [DeviceMutPtr; 3],
    pub slot1: [DeviceMutPtr; 3],
    pub push_gen: DevicePtr,
    pub world_size: i32,
    pub rank: i32,
    pub max_elems: i64,
}

impl DirectPushMailbox {
    /// Queries NVLink DirectPush mailbox pointers; returns `None` if unavailable on this `Comm`.
    pub fn query(comm: &Comm) -> Option<Self> {
        let mut slot0 = [ptr::null_mut(); 3];
        let mut slot1 = [ptr::null_mut(); 3];
        let mut push_gen: *mut u32 = ptr::null_mut();
        let mut world_size: i32 = 0;
        let mut rank: i32 = 0;
        let mut max_elems: i64 = 0;
        let st = unsafe {
            ffi::onecat_comm_get_direct_push_mailbox(
                comm.raw(),
                slot0.as_mut_ptr(),
                slot1.as_mut_ptr(),
                &mut push_gen,
                &mut world_size,
                &mut rank,
                &mut max_elems,
            )
        };
        if st == OnecatStatus::ONECAT_OK && !push_gen.is_null() {
            Some(Self {
                slot0: [
                    DeviceMutPtr::from_raw(slot0[0]),
                    DeviceMutPtr::from_raw(slot0[1]),
                    DeviceMutPtr::from_raw(slot0[2]),
                ],
                slot1: [
                    DeviceMutPtr::from_raw(slot1[0]),
                    DeviceMutPtr::from_raw(slot1[1]),
                    DeviceMutPtr::from_raw(slot1[2]),
                ],
                push_gen: DevicePtr::from_typed(push_gen as *const u32),
                world_size,
                rank,
                max_elems,
            })
        } else {
            None
        }
    }
}

/// Queries NVLink DirectPush mailbox pointers, returning a `Result` error if unsupported.
pub fn get_direct_push_mailbox(comm: &Comm) -> Result<DirectPushMailbox> {
    let mut slot0 = [ptr::null_mut(); 3];
    let mut slot1 = [ptr::null_mut(); 3];
    let mut push_gen: *mut u32 = ptr::null_mut();
    let mut world_size: i32 = 0;
    let mut rank: i32 = 0;
    let mut max_elems: i64 = 0;
    check(unsafe {
        ffi::onecat_comm_get_direct_push_mailbox(
            comm.raw(),
            slot0.as_mut_ptr(),
            slot1.as_mut_ptr(),
            &mut push_gen,
            &mut world_size,
            &mut rank,
            &mut max_elems,
        )
    })?;
    Ok(DirectPushMailbox {
        slot0: [
            DeviceMutPtr::from_raw(slot0[0]),
            DeviceMutPtr::from_raw(slot0[1]),
            DeviceMutPtr::from_raw(slot0[2]),
        ],
        slot1: [
            DeviceMutPtr::from_raw(slot1[0]),
            DeviceMutPtr::from_raw(slot1[1]),
            DeviceMutPtr::from_raw(slot1[2]),
        ],
        push_gen: DevicePtr::from_typed(push_gen as *const u32),
        world_size,
        rank,
        max_elems,
    })
}

// ============================================================================
// P2pLlHandle (RAII Low-Latency NVLink P2P Handle)
// ============================================================================

/// RAII handle for SM70 low-latency NVLink P2P fused collectives (`onecat_p2p_ll_*`).
pub struct P2pLlHandle {
    raw: *mut c_void,
}

unsafe impl Send for P2pLlHandle {}
unsafe impl Sync for P2pLlHandle {}

impl P2pLlHandle {
    pub fn init(comm: &Comm) -> Result<Self> {
        let mut raw: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_p2p_ll_init(comm.raw(), &mut raw) })?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        !self.raw.is_null()
    }

    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    #[inline]
    pub(crate) fn as_raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn get_bufs(&self, out_bufs: DeviceMutPtr) -> Result<()> {
        check(unsafe { ffi::onecat_p2p_ll_get_bufs(self.raw, out_bufs.as_mut_ptr()) })?;
        Ok(())
    }
}

impl Drop for P2pLlHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_p2p_ll_release(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// Standard Collectives & P2P Send/Recv
// ============================================================================

pub fn get_nccl_unique_id() -> Result<[u8; ONECAT_NCCL_ID_BYTES]> {
    let mut id = [0u8; ONECAT_NCCL_ID_BYTES];
    check(unsafe { ffi::onecat_comm_get_nccl_unique_id(id.as_mut_ptr()) })?;
    Ok(id)
}

#[inline]
pub fn all_reduce(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_reduce(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            count,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn broadcast(
    comm: &Comm,
    buf: DeviceMutPtr,
    nbytes: usize,
    root_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_broadcast(comm.raw(), buf.as_mut_ptr(), nbytes, root_rank, stream)
    })?;
    Ok(())
}

#[inline]
pub fn all_gather(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    send_count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_gather(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            send_count,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn all_to_all(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    slice_count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_to_all(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            slice_count,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn pair_exchange(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    self_dst: DeviceMutPtr,
    nbytes: usize,
    peer_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_pair_exchange(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            self_dst.as_mut_ptr(),
            nbytes,
            peer_rank,
            stream,
        )
    })?;
    Ok(())
}

/// Descriptor for 1-hop fused LL NVLink pair exchange + exact FP32 DCP=2 LSE combine.
#[derive(Clone, Copy, Debug)]
pub struct PairDcpLseCombineArgs {
    pub send_o: DevicePtr,
    pub send_lse: DevicePtr,
    pub self_o: DevicePtr,
    pub self_lse: DevicePtr,
    pub q_gate: DevicePtr,
    pub output: DeviceMutPtr,
    pub total_rows: i32,
    pub head_dim: i32,
    pub peer_rank: i32,
}

/// 1-hop fused LL NVLink pair exchange + exact FP32 DCP=2 LSE combine + optional `q_gate`.
/// Returns `Ok(false)` when device P2P is unavailable or geometry exceeds LL capacity.
#[inline]
pub fn try_pair_dcp_lse_combine_fp16(
    comm: &Comm,
    args: &PairDcpLseCombineArgs,
    stream: OnecatStream,
) -> Result<bool> {
    let st = unsafe {
        ffi::onecat_comm_pair_dcp_lse_combine_fp16(
            comm.raw(),
            args.send_o.as_ptr(),
            args.send_lse.as_typed_ptr::<f32>(),
            args.self_o.as_ptr(),
            args.self_lse.as_typed_ptr::<f32>(),
            args.q_gate.as_ptr(),
            args.output.as_mut_ptr(),
            args.total_rows,
            args.head_dim,
            args.peer_rank,
            stream,
        )
    };
    if st == onecat_sys::OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(st)?;
    Ok(true)
}

/// Descriptor for 1-hop fused LL NVLink DCP=2 Split-K reduce + pair exchange + LSE combine.
#[derive(Clone, Copy, Debug)]
pub struct PairDcpSplitkCombineArgs {
    pub split_o: DevicePtr,
    pub split_lse: DevicePtr,
    pub send_o: DevicePtr,
    pub send_lse: DevicePtr,
    pub self_o: DevicePtr,
    pub self_lse: DevicePtr,
    pub q_gate: DevicePtr,
    pub output: DeviceMutPtr,
    pub num_tokens: i32,
    pub local_q_heads: i32,
    pub head_dim: i32,
    pub num_splits: i32,
    pub self_sub: i32,
    pub peer_rank: i32,
}

/// 1-hop fused LL NVLink DCP=2 Split-K reduce + pair exchange + exact FP32 LSE combine + `q_gate`.
#[inline]
pub fn pair_dcp_splitk_reduce_combine_fp16(
    comm: &Comm,
    args: &PairDcpSplitkCombineArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_pair_dcp_splitk_reduce_combine_fp16(
            comm.raw(),
            args.split_o.as_ptr(),
            args.split_lse.as_typed_ptr::<f32>(),
            args.send_o.as_ptr(),
            args.send_lse.as_typed_ptr::<f32>(),
            args.self_o.as_ptr(),
            args.self_lse.as_typed_ptr::<f32>(),
            args.q_gate.as_ptr(),
            args.output.as_mut_ptr(),
            args.num_tokens,
            args.local_q_heads,
            args.head_dim,
            args.num_splits,
            args.self_sub,
            args.peer_rank,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn send(
    comm: &Comm,
    buf: DevicePtr,
    nbytes: usize,
    peer_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_send(comm.raw(), buf.as_ptr(), nbytes, peer_rank, stream) })?;
    Ok(())
}

#[inline]
pub fn recv(
    comm: &Comm,
    buf: DeviceMutPtr,
    nbytes: usize,
    peer_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_recv(comm.raw(), buf.as_mut_ptr(), nbytes, peer_rank, stream)
    })?;
    Ok(())
}

#[inline]
pub fn all_reduce_rms_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_all_reduce_rms_norm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn barrier(comm: &Comm, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_comm_barrier(comm.raw(), stream) })?;
    Ok(())
}

// ============================================================================
// NVLink DirectPush & P2P-LL Fused Collectives
// ============================================================================

#[inline]
pub fn push_1stage_rms_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_1stage_push_rms_norm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn prefill_push_rs_rms_norm_ag_fp16(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_prefill_push_rs_rms_norm_ag_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn push_1stage_rms_norm_fp16_overwrite_res(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(comm.raw(), desc, stream)
    })?;
    Ok(())
}

#[inline]
pub fn top1x_argmax(
    comm: &Comm,
    local_packed: DevicePtr,
    out_ids: DeviceMutPtr,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_top1x_argmax(
            comm.raw(),
            local_packed.as_ptr(),
            out_ids.as_typed_mut_ptr::<i32>(),
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn p2p_ll_top1x(
    handle: &P2pLlHandle,
    local_vals_or_packed: DevicePtr,
    local_ids: DevicePtr,
    out_ids: DeviceMutPtr,
    out_gather_packed: DeviceMutPtr,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_p2p_ll_top1x(
            handle.as_raw(),
            local_vals_or_packed.as_ptr(),
            local_ids.as_typed_ptr::<i32>(),
            out_ids.as_typed_mut_ptr::<i32>(),
            out_gather_packed.as_mut_ptr(),
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn p2p_ll_ar_conv_rmsnorm(
    handle: &P2pLlHandle,
    desc: &OnecatP2pArConvRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_p2p_ll_ar_conv_rmsnorm(handle.as_raw(), desc, stream) })?;
    Ok(())
}
