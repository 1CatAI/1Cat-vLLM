// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Safe runtime handles, device probing, ABI checks & backend capability query.

//! Safe runtime handles, device probing, ABI version checks, backend identity queries,
//! and stream synchronization re-exported from `onecat-sys` so upper crates never depend
//! directly on `onecat-sys`.

pub use onecat_sys::{
    AbortCoord, BackendInfo, Comm, DeviceBuffer, DeviceInfo, Event, GraphCache, ONECAT_ABI_VERSION,
    ONECAT_COMM_CAP_DIRECT_PUSH, ONECAT_COMM_CAP_GRAPH_SAFE, ONECAT_COMM_CAP_HOST_MAPPED,
    ONECAT_COMM_CAP_P2P_LL, ONECAT_COMM_CAP_PAIRWISE_LARGE, ONECAT_COMM_CAP_PEER_ATOMIC,
    OnecatBackendCaps, OnecatBackendInfo, OnecatCommCaps, OnecatCommMode, OnecatError,
    OnecatInterconnectTier, OnecatSmPartitionInfo, OnecatVramPoolStats, PinnedRing, Session,
    SmPartition, SmPartitionSupport, Stream, Tracer, VramPool, abi_version, device_count,
    device_query, last_error_message, probe_all_devices, stream_sync, stream_wait_event,
    verify_abi_version,
};

/// Query the loaded native backend library's architecture range and capability bitmask.
#[inline]
pub fn query_backend_info() -> onecat_sys::Result<BackendInfo> {
    onecat_sys::query_backend_info()
}
