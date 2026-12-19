// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Exact C ABI FFI bindings matching csrc/sm70/include/onecat/*.h.

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_void};

pub const ONECAT_ABI_VERSION: u32 = 20303;
pub const ONECAT_NCCL_ID_BYTES: usize = 128;

// ============================================================================
// types.h
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum OnecatStatus {
    ONECAT_OK = 0,
    ONECAT_ERR_INVALID_ARG = 1,
    ONECAT_ERR_CUDA = 2,
    ONECAT_ERR_OOM = 3,
    ONECAT_ERR_UNSUPPORTED = 4,
    ONECAT_ERR_COMM = 5,
    ONECAT_ERR_IO = 6,
    ONECAT_ERR_CHECKSUM = 7,
    ONECAT_ERR_ABORTED = 8,
    ONECAT_ERR_FALLBACK_FORBIDDEN = 9,
    ONECAT_ERR_INTERNAL = 10,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum OnecatDtype {
    ONECAT_DTYPE_FP16 = 0,
    ONECAT_DTYPE_BF16 = 1,
    ONECAT_DTYPE_FP32 = 2,
    ONECAT_DTYPE_FP8_E4M3 = 3,
    ONECAT_DTYPE_FP8_E5M2 = 4,
    ONECAT_DTYPE_INT8 = 5,
    ONECAT_DTYPE_UINT8 = 6,
    ONECAT_DTYPE_INT32 = 7,
    ONECAT_DTYPE_INT64 = 8,
    ONECAT_DTYPE_NVFP4_E2M1 = 9,
    ONECAT_DTYPE_MXFP4_E2M1 = 10,
    ONECAT_DTYPE_INT4_AWQ = 11,
    ONECAT_DTYPE_INT4_GPTQ = 12,
    ONECAT_DTYPE_W8A16 = 13,
    ONECAT_DTYPE_GGUF_RAW = 14,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum OnecatGgmlType {
    ONECAT_GGML_Q4_0 = 2,
    ONECAT_GGML_Q8_0 = 8,
    ONECAT_GGML_Q2_K = 10,
    ONECAT_GGML_Q3_K = 11,
    ONECAT_GGML_Q4_K = 12,
    ONECAT_GGML_Q5_K = 13,
    ONECAT_GGML_Q6_K = 14,
    ONECAT_GGML_IQ2_XXS = 16,
    ONECAT_GGML_IQ2_XS = 17,
    ONECAT_GGML_IQ3_XXS = 18,
    ONECAT_GGML_IQ4_NL = 20,
    ONECAT_GGML_IQ3_S = 21,
    ONECAT_GGML_IQ2_S = 22,
    ONECAT_GGML_IQ4_XS = 23,
    ONECAT_GGML_IQ1_M = 29,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum OnecatKvCodec {
    ONECAT_KV_FP16 = 0,
    ONECAT_KV_INT8_PER_TOKEN_HEAD = 1,
    ONECAT_KV_FP8_E4M3 = 2,
    ONECAT_KV_NVFP4_PLANAR = 3,
    ONECAT_KV_TQ4_NC = 4,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum OnecatQuantLayout {
    ONECAT_LAYOUT_ROW_MAJOR = 0,
    ONECAT_LAYOUT_NVFP4_RAW = 1,
    ONECAT_LAYOUT_NVFP4_QPN2 = 2,
    ONECAT_LAYOUT_NVFP4_TURBOMIND = 3,
    ONECAT_LAYOUT_FP8_BLOCK32 = 4,
    ONECAT_LAYOUT_FP8_QPN8 = 5,
    ONECAT_LAYOUT_MXFP4_V41 = 6,
    ONECAT_LAYOUT_AWQ_QPN = 7,
    ONECAT_LAYOUT_MARLIN = 8,
    ONECAT_LAYOUT_GGUF_NATIVE = 9,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum OnecatMoeActivation {
    #[default]
    ONECAT_MOE_ACT_SWIGLU = 0,
    ONECAT_MOE_ACT_GEGLU = 1,
    ONECAT_MOE_ACT_CLAMPED_RELU2 = 2,
}

#[repr(C)]
pub struct OnecatSessionImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatStreamImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatEventImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatVramPoolImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatPinnedRingImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatGraphCacheImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatAbortCoordImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatTracerImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatCommImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatHcPeerPoolImpl {
    _private: [u8; 0],
}
#[repr(C)]
pub struct OnecatSmPartitionImpl {
    _private: [u8; 0],
}

pub type OnecatSession = *mut OnecatSessionImpl;

/// Opaque CUDA stream handle (`OnecatStream` in `onecat/types.h`).
///
/// Wrapped in a `#[repr(transparent)]` newtype so it is 100% C-ABI identical to
/// `OnecatStreamImpl*` while preventing accidental raw-pointer dereference or
/// arithmetic in safe higher-level crates.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct OnecatStream(pub *mut OnecatStreamImpl);

unsafe impl Send for OnecatStream {}
unsafe impl Sync for OnecatStream {}

impl OnecatStream {
    #[inline]
    pub const fn null() -> Self {
        Self(std::ptr::null_mut())
    }

    #[inline]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }
}

impl Default for OnecatStream {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

pub type OnecatEvent = *mut OnecatEventImpl;
pub type OnecatVramPool = *mut OnecatVramPoolImpl;
pub type OnecatPinnedRing = *mut OnecatPinnedRingImpl;
pub type OnecatGraphCache = *mut OnecatGraphCacheImpl;
pub type OnecatAbortCoord = *mut OnecatAbortCoordImpl;
pub type OnecatTracer = *mut OnecatTracerImpl;
pub type OnecatComm = *mut OnecatCommImpl;
pub type OnecatHcPeerPool = *mut OnecatHcPeerPoolImpl;
pub type OnecatSmPartition = *mut OnecatSmPartitionImpl;

// ============================================================================
// types.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDeviceInfo {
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
    pub name: [c_char; 64],
}

impl Default for OnecatDeviceInfo {
    fn default() -> Self {
        Self {
            device_id: 0,
            sm_major: 0,
            sm_minor: 0,
            sm_count: 0,
            sm_clock_mhz: 0,
            mem_clock_mhz: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
            nvlink_peers_mask: 0,
            ecc_uncorrected: 0,
            name: [0; 64],
        }
    }
}

// ============================================================================
// runtime.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct OnecatVramPoolStats {
    pub capacity_bytes: usize,
    pub allocated_bytes: usize,
    pub peak_bytes: usize,
    pub num_live_blocks: usize,
    pub num_free_blocks: usize,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatAbiLayoutEntry {
    pub struct_name: *const c_char,
    pub field_name: *const c_char,
    pub size_or_offset: usize,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum OnecatBackendCaps {
    ONECAT_CAP_WMMA_FP16 = 1,
    ONECAT_CAP_NVLINK_P2P_LL = 1 << 1,
    ONECAT_CAP_FP8_EMULATED = 1 << 2,
    ONECAT_CAP_FP8_NATIVE_TC = 1 << 3,
    ONECAT_CAP_BF16_NATIVE = 1 << 4,
    ONECAT_CAP_TMA_WGMMA = 1 << 5,
    ONECAT_CAP_LORA_BGMV = 1 << 6,
    ONECAT_CAP_MOE_GEGLU = 1 << 7,
    ONECAT_CAP_GREEN_CTX_LANE = 1 << 8,
    ONECAT_CAP_KV_TQ4_QSA_D256 = 1 << 9,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct OnecatBackendInfo {
    pub abi_version: u32,
    pub min_sm: u32,
    pub max_sm: u32,
    pub caps_mask: u32,
    pub arch_name: [c_char; 16],
    pub backend_lib: [c_char; 32],
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct OnecatSmPartitionInfo {
    pub device_id: i32,
    pub requested_sms: i32,
    pub granted_sms: i32,
    pub total_sms: i32,
    pub driver_version: i32,
    pub green_ctx_active: bool,
}

// ============================================================================
// comm.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatCommRmsNormDesc {
    pub hidden_inout: *mut c_void,
    pub residual_inout: *mut c_void,
    pub norm_weight: *const c_void,
    pub k16_output: *mut c_void,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub eps: f32,
    pub gemma_style: bool,
    pub recv_only: bool,
}

impl Default for OnecatCommRmsNormDesc {
    fn default() -> Self {
        Self {
            hidden_inout: std::ptr::null_mut(),
            residual_inout: std::ptr::null_mut(),
            norm_weight: std::ptr::null(),
            k16_output: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            eps: 0.0,
            gemma_style: false,
            recv_only: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatCommWideResDesc {
    pub streams_in: *const c_void,
    pub streams_out: *mut c_void,
    pub update_partial: *const c_void,
    pub write_logit: *const f32,
    pub retention_logit: *const f32,
    pub read_logit1: *const f32,
    pub norm_weight1: *const c_void,
    pub out1: *mut c_void,
    pub read_logit2: *const f32,
    pub norm_weight2: *const c_void,
    pub out2: *mut c_void,
    pub num_tokens: i32,
    pub num_streams: i32,
    pub hidden_size: i32,
    pub max_forget: f32,
    pub eps1: f32,
    pub eps2: f32,
}

impl Default for OnecatCommWideResDesc {
    fn default() -> Self {
        Self {
            streams_in: std::ptr::null(),
            streams_out: std::ptr::null_mut(),
            update_partial: std::ptr::null(),
            write_logit: std::ptr::null(),
            retention_logit: std::ptr::null(),
            read_logit1: std::ptr::null(),
            norm_weight1: std::ptr::null(),
            out1: std::ptr::null_mut(),
            read_logit2: std::ptr::null(),
            norm_weight2: std::ptr::null(),
            out2: std::ptr::null_mut(),
            num_tokens: 0,
            num_streams: 0,
            hidden_size: 0,
            max_forget: 0.0,
            eps1: 0.0,
            eps2: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatCommMoeRouteSumRmsNormDesc {
    pub down_f32: *const f32,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub norm_weight: *const c_void,
    pub output: *mut c_void,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub eps: f32,
}

impl Default for OnecatCommMoeRouteSumRmsNormDesc {
    fn default() -> Self {
        Self {
            down_f32: std::ptr::null(),
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            norm_weight: std::ptr::null(),
            output: std::ptr::null_mut(),
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            eps: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatP2pArConvRmsNormDesc {
    pub partial: *const c_void,
    pub delta: *const c_void,
    pub base: *const c_void,
    pub residual_f32: *const c_void,
    pub norm_weight: *const c_void,
    pub row_scales: *const c_void,
    pub out_norm: *mut c_void,
    pub out_res_f32: *mut c_void,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub block_size: i32,
    pub d_stride0: i32,
    pub d_stride1: i32,
    pub residual_scale: f32,
    pub eps: f32,
}

impl Default for OnecatP2pArConvRmsNormDesc {
    fn default() -> Self {
        Self {
            partial: std::ptr::null(),
            delta: std::ptr::null(),
            base: std::ptr::null(),
            residual_f32: std::ptr::null(),
            norm_weight: std::ptr::null(),
            row_scales: std::ptr::null(),
            out_norm: std::ptr::null_mut(),
            out_res_f32: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            block_size: 0,
            d_stride0: 0,
            d_stride1: 0,
            residual_scale: 0.0,
            eps: 0.0,
        }
    }
}

// ============================================================================
// ops_gemm.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmFp16Desc {
    pub a: *const c_void,
    pub b: *const c_void,
    pub bias: *const c_void,
    pub c: *mut c_void,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub alpha: f32,
    pub beta: f32,
    pub out_fp32: bool,
    pub accumulate_fp32: bool,
}

impl Default for OnecatGemmFp16Desc {
    fn default() -> Self {
        Self {
            a: std::ptr::null(),
            b: std::ptr::null(),
            bias: std::ptr::null(),
            c: std::ptr::null_mut(),
            m: 0,
            n: 0,
            k: 0,
            alpha: 0.0,
            beta: 0.0,
            out_fp32: false,
            accumulate_fp32: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmNvfp4Desc {
    pub input: *const c_void,
    pub weight_codes: *const c_void,
    pub weight_scales: *const c_void,
    pub global_scale: *const c_void,
    pub global_scale_host: f32,
    pub bias: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub layout: OnecatQuantLayout,
    pub fuse_silu_mul: bool,
}

impl Default for OnecatGemmNvfp4Desc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            weight_codes: std::ptr::null(),
            weight_scales: std::ptr::null(),
            global_scale: std::ptr::null(),
            global_scale_host: 0.0,
            bias: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            fuse_silu_mul: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDequantNvfp4Desc {
    pub weight_codes: *const c_void,
    pub weight_scales: *const c_void,
    pub out_fp16: *mut c_void,
    pub global_scale: f32,
    pub n: i32,
    pub k: i32,
    pub layout: OnecatQuantLayout,
}

impl Default for OnecatDequantNvfp4Desc {
    fn default() -> Self {
        Self {
            weight_codes: std::ptr::null(),
            weight_scales: std::ptr::null(),
            out_fp16: std::ptr::null_mut(),
            global_scale: 0.0,
            n: 0,
            k: 0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmFp8Desc {
    pub input: *const c_void,
    pub weight_codes: *const c_void,
    pub weight_scales: *const c_void,
    pub bias: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub block_n: i32,
    pub block_k: i32,
    pub layout: OnecatQuantLayout,
}

impl Default for OnecatGemmFp8Desc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            weight_codes: std::ptr::null(),
            weight_scales: std::ptr::null(),
            bias: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            block_n: 0,
            block_k: 0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQuantizeNvfp4Desc {
    pub src_fp16: *const c_void,
    pub row_indices: *const i32,
    pub out_codes: *mut c_void,
    pub out_scales: *mut c_void,
    pub num_rows: i32,
    pub k: i32,
    pub global_scale: f32,
}

impl Default for OnecatQuantizeNvfp4Desc {
    fn default() -> Self {
        Self {
            src_fp16: std::ptr::null(),
            row_indices: std::ptr::null(),
            out_codes: std::ptr::null_mut(),
            out_scales: std::ptr::null_mut(),
            num_rows: 0,
            k: 0,
            global_scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatBoundedLmHeadDesc {
    pub x_fp16: *const c_void,
    pub w_fp16: *const c_void,
    pub w_i8: *const c_void,
    pub s_g128_fp16: *const c_void,
    pub e_row_l2: *const f32,
    pub gather_packed: *const c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub out_packed: *mut c_void,
    pub tp_size: i32,
    pub m: i32,
    pub n_local: i32,
    pub k: i32,
    pub vocab_offset: i32,
}

impl Default for OnecatBoundedLmHeadDesc {
    fn default() -> Self {
        Self {
            x_fp16: std::ptr::null(),
            w_fp16: std::ptr::null(),
            w_i8: std::ptr::null(),
            s_g128_fp16: std::ptr::null(),
            e_row_l2: std::ptr::null(),
            gather_packed: std::ptr::null(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            out_packed: std::ptr::null_mut(),
            tp_size: 0,
            m: 0,
            n_local: 0,
            k: 0,
            vocab_offset: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatNvfp4Qpn2ExDesc {
    pub a_fp16: *const c_void,
    pub a_k16: *const c_void,
    pub w_codes: *const c_void,
    pub w_scales: *const c_void,
    pub global_scale: f32,
    pub out_fp16: *mut c_void,
    pub out_k16: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub fuse_silu_mul: bool,
}

impl Default for OnecatNvfp4Qpn2ExDesc {
    fn default() -> Self {
        Self {
            a_fp16: std::ptr::null(),
            a_k16: std::ptr::null(),
            w_codes: std::ptr::null(),
            w_scales: std::ptr::null(),
            global_scale: 0.0,
            out_fp16: std::ptr::null_mut(),
            out_k16: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            fuse_silu_mul: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatNvfp4DirectPushDesc {
    pub a_fp16: *const c_void,
    pub a_k16: *const c_void,
    pub w_codes: *const c_void,
    pub w_scales: *const c_void,
    pub global_scale: f32,
    pub out_fp16: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub slot0_peer0: *mut c_void,
    pub slot0_peer1: *mut c_void,
    pub slot0_peer2: *mut c_void,
    pub slot1_peer0: *mut c_void,
    pub slot1_peer1: *mut c_void,
    pub slot1_peer2: *mut c_void,
    pub push_gen: *const u32,
    pub push_world_size: i32,
}

impl Default for OnecatNvfp4DirectPushDesc {
    fn default() -> Self {
        Self {
            a_fp16: std::ptr::null(),
            a_k16: std::ptr::null(),
            w_codes: std::ptr::null(),
            w_scales: std::ptr::null(),
            global_scale: 0.0,
            out_fp16: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            slot0_peer0: std::ptr::null_mut(),
            slot0_peer1: std::ptr::null_mut(),
            slot0_peer2: std::ptr::null_mut(),
            slot1_peer0: std::ptr::null_mut(),
            slot1_peer1: std::ptr::null_mut(),
            slot1_peer2: std::ptr::null_mut(),
            push_gen: std::ptr::null(),
            push_world_size: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmFp16HmmaDesc {
    pub a: *const c_void,
    pub b: *const c_void,
    pub c: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub alpha: f32,
}

impl Default for OnecatGemmFp16HmmaDesc {
    fn default() -> Self {
        Self {
            a: std::ptr::null(),
            b: std::ptr::null(),
            c: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            alpha: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmFp16MultiDesc {
    pub a: *const c_void,
    pub weights: *const *const c_void,
    pub outputs: *const *mut c_void,
    pub n_list: *const i32,
    pub num_outs: i32,
    pub w_tail16: *const c_void,
    pub out_tail16: *mut c_void,
    pub m: i32,
    pub k: i32,
}

impl Default for OnecatGemmFp16MultiDesc {
    fn default() -> Self {
        Self {
            a: std::ptr::null(),
            weights: std::ptr::null(),
            outputs: std::ptr::null(),
            n_list: std::ptr::null(),
            num_outs: 0,
            w_tail16: std::ptr::null(),
            out_tail16: std::ptr::null_mut(),
            m: 0,
            k: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmFp16M8PackedDesc {
    pub a: *const c_void,
    pub w_packed: *const c_void,
    pub c: *mut c_void,
    pub outputs: *const *mut c_void,
    pub n_list: *const i32,
    pub num_outs: i32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub tile: i32,
    pub warps: i32,
    pub alpha: f32,
    pub beta: f32,
    pub clamp_limit: f32,
    pub a_row_stride: i32,
    pub out_fp32: i32,
    pub a1: *const c_void,
    pub k0: i32,
    pub k1: i32,
    pub a1_row_stride: i32,
}

impl Default for OnecatGemmFp16M8PackedDesc {
    fn default() -> Self {
        Self {
            a: std::ptr::null(),
            w_packed: std::ptr::null(),
            c: std::ptr::null_mut(),
            outputs: std::ptr::null(),
            n_list: std::ptr::null(),
            num_outs: 0,
            m: 0,
            n: 0,
            k: 0,
            tile: 0,
            warps: 0,
            alpha: 0.0,
            beta: 0.0,
            clamp_limit: 0.0,
            a_row_stride: 0,
            out_fp32: 0,
            a1: std::ptr::null(),
            k0: 0,
            k1: 0,
            a1_row_stride: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatNvfp4QkvzBaDesc {
    pub a_fp16: *const c_void,
    pub qkvz_codes: *const c_void,
    pub qkvz_scales: *const c_void,
    pub qkvz_global_scale: f32,
    pub ba_fp16_weight: *const c_void,
    pub out_qkvz: *mut c_void,
    pub out_ba: *mut c_void,
    pub m: i32,
    pub n_qkvz: i32,
    pub n_ba: i32,
    pub k: i32,
}

impl Default for OnecatNvfp4QkvzBaDesc {
    fn default() -> Self {
        Self {
            a_fp16: std::ptr::null(),
            qkvz_codes: std::ptr::null(),
            qkvz_scales: std::ptr::null(),
            qkvz_global_scale: 0.0,
            ba_fp16_weight: std::ptr::null(),
            out_qkvz: std::ptr::null_mut(),
            out_ba: std::ptr::null_mut(),
            m: 0,
            n_qkvz: 0,
            n_ba: 0,
            k: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatNvfp4Qpn2Split4Desc {
    pub a_fp16: *const c_void,
    pub a_k16: *const c_void,
    pub w_codes: *const c_void,
    pub w_scales: *const c_void,
    pub global_scale: f32,
    pub out0: *mut c_void,
    pub out1: *mut c_void,
    pub out2: *mut c_void,
    pub out3: *mut c_void,
    pub w0: i32,
    pub w1: i32,
    pub w2: i32,
    pub w3: i32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub k: i32,
}

impl Default for OnecatNvfp4Qpn2Split4Desc {
    fn default() -> Self {
        Self {
            a_fp16: std::ptr::null(),
            a_k16: std::ptr::null(),
            w_codes: std::ptr::null(),
            w_scales: std::ptr::null(),
            global_scale: 0.0,
            out0: std::ptr::null_mut(),
            out1: std::ptr::null_mut(),
            out2: std::ptr::null_mut(),
            out3: std::ptr::null_mut(),
            w0: 0,
            w1: 0,
            w2: 0,
            w3: 0,
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            k: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatNvfp4ArgmaxRemapDesc {
    pub a_fp16: *const c_void,
    pub w_codes: *const c_void,
    pub w_scales: *const c_void,
    pub global_scale: f32,
    pub vocab_map: *const i32,
    pub out_packed: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub n: i32,
    pub k: i32,
}

impl Default for OnecatNvfp4ArgmaxRemapDesc {
    fn default() -> Self {
        Self {
            a_fp16: std::ptr::null(),
            w_codes: std::ptr::null(),
            w_scales: std::ptr::null(),
            global_scale: 0.0,
            vocab_map: std::ptr::null(),
            out_packed: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            n: 0,
            k: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmInt8Qpn8Desc {
    pub a: *const c_void,
    pub codes: *const c_void,
    pub scales_f16: *const c_void,
    pub outputs: *const *mut c_void,
    pub n_list: *const i32,
    pub num_outs: i32,
    pub ba_weight: *const c_void,
    pub b_out: *mut c_void,
    pub a_out: *mut c_void,
    pub ba_n: i32,
    pub m: i32,
    pub k: i32,
    pub alpha: f32,
}

impl Default for OnecatGemmInt8Qpn8Desc {
    fn default() -> Self {
        Self {
            a: std::ptr::null(),
            codes: std::ptr::null(),
            scales_f16: std::ptr::null(),
            outputs: std::ptr::null(),
            n_list: std::ptr::null(),
            num_outs: 0,
            ba_weight: std::ptr::null(),
            b_out: std::ptr::null_mut(),
            a_out: std::ptr::null_mut(),
            ba_n: 0,
            m: 0,
            k: 0,
            alpha: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatLmHeadQpnDesc {
    pub input: *const c_void,
    pub codes: *const c_void,
    pub scales_f16: *const c_void,
    pub fp16_weight: *const c_void,
    pub hot_ids: *const i32,
    pub out_vals: *mut f32,
    pub out_ids: *mut i32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub vocab_offset: i32,
}

impl Default for OnecatLmHeadQpnDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            codes: std::ptr::null(),
            scales_f16: std::ptr::null(),
            fp16_weight: std::ptr::null(),
            hot_ids: std::ptr::null(),
            out_vals: std::ptr::null_mut(),
            out_ids: std::ptr::null_mut(),
            m: 0,
            n: 0,
            k: 0,
            vocab_offset: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmWna16Desc {
    pub input: *const c_void,
    pub qweight: *const c_void,
    pub scales: *const c_void,
    pub qzeros: *const c_void,
    pub bias: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub bits: i32,
    pub group_size: i32,
    pub has_zero_point: bool,
    pub zeros_are_fp16: bool,
    pub fuse_silu_mul: bool,
    pub layout: OnecatQuantLayout,
}

impl Default for OnecatGemmWna16Desc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            qweight: std::ptr::null(),
            scales: std::ptr::null(),
            qzeros: std::ptr::null(),
            bias: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            bits: 0,
            group_size: 0,
            has_zero_point: false,
            zeros_are_fp16: false,
            fuse_silu_mul: false,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDequantWna16Desc {
    pub qweight: *const c_void,
    pub scales: *const c_void,
    pub qzeros: *const c_void,
    pub out_fp16: *mut c_void,
    pub n: i32,
    pub k: i32,
    pub bits: i32,
    pub group_size: i32,
    pub has_zero_point: bool,
    pub zeros_are_fp16: bool,
    pub layout: OnecatQuantLayout,
}

impl Default for OnecatDequantWna16Desc {
    fn default() -> Self {
        Self {
            qweight: std::ptr::null(),
            scales: std::ptr::null(),
            qzeros: std::ptr::null(),
            out_fp16: std::ptr::null_mut(),
            n: 0,
            k: 0,
            bits: 0,
            group_size: 0,
            has_zero_point: false,
            zeros_are_fp16: false,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmGgufDesc {
    pub input: *const c_void,
    pub weight: *const c_void,
    pub bias: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub ggml_type: OnecatGgmlType,
    pub input_is_q8_1: bool,
    pub fuse_silu_mul: bool,
}

impl Default for OnecatGemmGgufDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            weight: std::ptr::null(),
            bias: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            ggml_type: OnecatGgmlType::ONECAT_GGML_Q4_0,
            input_is_q8_1: false,
            fuse_silu_mul: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmBf16Desc {
    pub input: *const c_void,
    pub weight: *const c_void,
    pub bias: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub alpha: f32,
    pub input_fp32: bool,
    pub out_fp32: bool,
    pub bias_fp32: bool,
}

impl Default for OnecatGemmBf16Desc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            weight: std::ptr::null(),
            bias: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            alpha: 1.0,
            input_fp32: false,
            out_fp32: false,
            bias_fp32: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDenseLinearExDesc {
    pub a_fp16: *const c_void,
    pub a_k16: *const c_void,
    pub w_codes: *const *const c_void,
    pub w_scales: *const *const c_void,
    pub w_zeros: *const *const c_void,
    pub global_scales: *const f32,
    pub ba_fp16_weight: *const c_void,
    pub outputs: *const *mut c_void,
    pub out_k16: *mut c_void,
    pub out_ba: *mut c_void,
    pub w_n_list: *const i32,
    pub out_n_list: *const i32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub slot0_peer0: *mut c_void,
    pub slot0_peer1: *mut c_void,
    pub slot0_peer2: *mut c_void,
    pub slot1_peer0: *mut c_void,
    pub slot1_peer1: *mut c_void,
    pub slot1_peer2: *mut c_void,
    pub push_gen: *const u32,
    pub push_world_size: i32,
    pub num_weights: i32,
    pub num_outs: i32,
    pub n_ba: i32,
    pub m: i32,
    pub k: i32,
    pub block_n: i32,
    pub block_k: i32,
    pub weight_dtype: OnecatDtype,
    pub layout: OnecatQuantLayout,
    pub ggml_type: OnecatGgmlType,
    pub fuse_silu_mul: bool,
    pub has_zero_point: bool,
    pub zeros_are_fp16: bool,
}

impl Default for OnecatDenseLinearExDesc {
    fn default() -> Self {
        Self {
            a_fp16: std::ptr::null(),
            a_k16: std::ptr::null(),
            w_codes: std::ptr::null(),
            w_scales: std::ptr::null(),
            w_zeros: std::ptr::null(),
            global_scales: std::ptr::null(),
            ba_fp16_weight: std::ptr::null(),
            outputs: std::ptr::null(),
            out_k16: std::ptr::null_mut(),
            out_ba: std::ptr::null_mut(),
            w_n_list: std::ptr::null(),
            out_n_list: std::ptr::null(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            slot0_peer0: std::ptr::null_mut(),
            slot0_peer1: std::ptr::null_mut(),
            slot0_peer2: std::ptr::null_mut(),
            slot1_peer0: std::ptr::null_mut(),
            slot1_peer1: std::ptr::null_mut(),
            slot1_peer2: std::ptr::null_mut(),
            push_gen: std::ptr::null(),
            push_world_size: 0,
            num_weights: 0,
            num_outs: 0,
            n_ba: 0,
            m: 0,
            k: 0,
            block_n: 0,
            block_k: 0,
            weight_dtype: OnecatDtype::ONECAT_DTYPE_FP16,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            ggml_type: OnecatGgmlType::ONECAT_GGML_Q4_0,
            fuse_silu_mul: false,
            has_zero_point: false,
            zeros_are_fp16: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatLoraBgmvDesc {
    pub input: *const c_void,
    pub output: *mut c_void,
    pub lora_a: *const c_void,
    pub lora_b: *const c_void,
    pub adapter_scales: *const f32,
    pub adapter_ranks: *const i32,
    pub token_adapters: *const i32,
    pub scratch: *mut c_void,
    pub num_tokens: i32,
    pub in_features: i32,
    pub out_features: i32,
    pub num_adapters: i32,
    pub max_rank: i32,
}

impl Default for OnecatLoraBgmvDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            output: std::ptr::null_mut(),
            lora_a: std::ptr::null(),
            lora_b: std::ptr::null(),
            adapter_scales: std::ptr::null(),
            adapter_ranks: std::ptr::null(),
            token_adapters: std::ptr::null(),
            scratch: std::ptr::null_mut(),
            num_tokens: 0,
            in_features: 0,
            out_features: 0,
            num_adapters: 0,
            max_rank: 0,
        }
    }
}

// ============================================================================
// ops_norm_quant.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatRmsNormDesc {
    pub input: *const c_void,
    pub hidden_inout: *mut c_void,
    pub residual_inout: *mut c_void,
    pub gate_z: *const c_void,
    pub weight: *const c_void,
    pub output: *mut c_void,
    pub num_tokens: i32,
    pub num_heads: i32,
    pub hidden_size: i32,
    pub eps: f32,
    pub gemma_style: bool,
}

impl Default for OnecatRmsNormDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            hidden_inout: std::ptr::null_mut(),
            residual_inout: std::ptr::null_mut(),
            gate_z: std::ptr::null(),
            weight: std::ptr::null(),
            output: std::ptr::null_mut(),
            num_tokens: 0,
            num_heads: 0,
            hidden_size: 0,
            eps: 0.0,
            gemma_style: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatHcNormDesc {
    pub x: *const c_void,
    pub weight: *const c_void,
    pub w_inj: *const c_void,
    pub output: *mut c_void,
    pub out_inj: *mut c_void,
    pub num_tokens: i32,
    pub hc_count: i32,
    pub hidden_size: i32,
    pub eps: f32,
    pub per_branch_weight: bool,
}

impl Default for OnecatHcNormDesc {
    fn default() -> Self {
        Self {
            x: std::ptr::null(),
            weight: std::ptr::null(),
            w_inj: std::ptr::null(),
            output: std::ptr::null_mut(),
            out_inj: std::ptr::null_mut(),
            num_tokens: 0,
            hc_count: 0,
            hidden_size: 0,
            eps: 0.0,
            per_branch_weight: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatHcCombineDesc {
    pub x_residual: *const c_void,
    pub block_out: *const c_void,
    pub inj_logits: *const c_void,
    pub norm_w: *const c_void,
    pub next_w_inj: *const c_void,
    pub out_hyper: *mut c_void,
    pub out_normed: *mut c_void,
    pub out_next_inj: *mut c_void,
    pub num_tokens: i32,
    pub hc_count: i32,
    pub hidden_size: i32,
    pub eps: f32,
    pub per_branch_weight: bool,
}

impl Default for OnecatHcCombineDesc {
    fn default() -> Self {
        Self {
            x_residual: std::ptr::null(),
            block_out: std::ptr::null(),
            inj_logits: std::ptr::null(),
            norm_w: std::ptr::null(),
            next_w_inj: std::ptr::null(),
            out_hyper: std::ptr::null_mut(),
            out_normed: std::ptr::null_mut(),
            out_next_inj: std::ptr::null_mut(),
            num_tokens: 0,
            hc_count: 0,
            hidden_size: 0,
            eps: 0.0,
            per_branch_weight: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatNgramGateDesc {
    pub key: *const c_void,
    pub query: *const c_void,
    pub value: *const c_void,
    pub norm_key_w: *const c_void,
    pub norm_query_w: *const c_void,
    pub norm_conv_w: *const c_void,
    pub q_weight_fp32: *const f32,
    pub k_weight_fp32: *const f32,
    pub hidden_inout_fp32: *mut f32,
    pub out_gated: *mut c_void,
    pub out_normalized: *mut c_void,
    pub num_tokens: i32,
    pub hc_count: i32,
    pub hidden_size: i32,
    pub tp_size: i32,
    pub local_cols: i32,
    pub eps: f32,
}

impl Default for OnecatNgramGateDesc {
    fn default() -> Self {
        Self {
            key: std::ptr::null(),
            query: std::ptr::null(),
            value: std::ptr::null(),
            norm_key_w: std::ptr::null(),
            norm_query_w: std::ptr::null(),
            norm_conv_w: std::ptr::null(),
            q_weight_fp32: std::ptr::null(),
            k_weight_fp32: std::ptr::null(),
            hidden_inout_fp32: std::ptr::null_mut(),
            out_gated: std::ptr::null_mut(),
            out_normalized: std::ptr::null_mut(),
            num_tokens: 0,
            hc_count: 0,
            hidden_size: 0,
            tp_size: 0,
            local_cols: 0,
            eps: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatNgramDilatedConvDesc {
    pub conv_in: *const c_void,
    pub gated_value: *const c_void,
    pub conv_weight: *const c_void,
    pub conv_state: *mut c_void,
    pub state_slots: *const i32,
    pub out_state_slots: *const i32,
    pub query_start_loc: *const i32,
    pub hyper_inout: *mut c_void,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub channels: i32,
}

impl Default for OnecatNgramDilatedConvDesc {
    fn default() -> Self {
        Self {
            conv_in: std::ptr::null(),
            gated_value: std::ptr::null(),
            conv_weight: std::ptr::null(),
            conv_state: std::ptr::null_mut(),
            state_slots: std::ptr::null(),
            out_state_slots: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            hyper_inout: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            channels: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecGroupedConvDesc {
    pub x: *const c_void,
    pub delta_full: *const c_void,
    pub base: *const c_void,
    pub out: *mut c_void,
    pub in_row_scales: *const f32,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub block_size: i32,
    pub num_groups: i32,
    pub group_size: i32,
    pub taps: i32,
    pub delta_row_stride: i32,
    pub delta_side_offset: i32,
    pub output_scale: f32,
    pub in_residual_scale: f32,
}

impl Default for OnecatSpecGroupedConvDesc {
    fn default() -> Self {
        Self {
            x: std::ptr::null(),
            delta_full: std::ptr::null(),
            base: std::ptr::null(),
            out: std::ptr::null_mut(),
            in_row_scales: std::ptr::null(),
            num_tokens: 0,
            hidden_size: 0,
            block_size: 0,
            num_groups: 0,
            group_size: 0,
            taps: 0,
            delta_row_stride: 0,
            delta_side_offset: 0,
            output_scale: 0.0,
            in_residual_scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecRmsNormResDesc {
    pub x: *const c_void,
    pub residual_f32: *mut c_void,
    pub weight: *const c_void,
    pub out: *mut c_void,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub eps: f32,
    pub residual_scale: f32,
    pub has_residual: bool,
}

impl Default for OnecatSpecRmsNormResDesc {
    fn default() -> Self {
        Self {
            x: std::ptr::null(),
            residual_f32: std::ptr::null_mut(),
            weight: std::ptr::null(),
            out: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            eps: 0.0,
            residual_scale: 0.0,
            has_residual: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatConcat5WayDesc {
    pub src0: *const c_void,
    pub src1: *const c_void,
    pub src2: *const c_void,
    pub src3: *const c_void,
    pub src4: *const c_void,
    pub dst: *mut c_void,
    pub num_rows: i32,
    pub cols_per_src: i32,
}

impl Default for OnecatConcat5WayDesc {
    fn default() -> Self {
        Self {
            src0: std::ptr::null(),
            src1: std::ptr::null(),
            src2: std::ptr::null(),
            src3: std::ptr::null(),
            src4: std::ptr::null(),
            dst: std::ptr::null_mut(),
            num_rows: 0,
            cols_per_src: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatHcPack1HopDesc {
    pub w_down: *const c_void,
    pub w_inj: *const c_void,
    pub w_up: *const c_void,
    pub dst_wd_fp16: *mut c_void,
    pub dst_inj_w: *mut c_void,
    pub dst_wu_fp16: *mut c_void,
    pub rank: i32,
    pub world_size: i32,
    pub hidden_size: i32,
    pub lora_dim: i32,
    pub hc_count: i32,
}

impl Default for OnecatHcPack1HopDesc {
    fn default() -> Self {
        Self {
            w_down: std::ptr::null(),
            w_inj: std::ptr::null(),
            w_up: std::ptr::null(),
            dst_wd_fp16: std::ptr::null_mut(),
            dst_inj_w: std::ptr::null_mut(),
            dst_wu_fp16: std::ptr::null_mut(),
            rank: 0,
            world_size: 0,
            hidden_size: 0,
            lora_dim: 0,
            hc_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatHc1HopDesc {
    pub p2p_ll_handle: *mut c_void,
    pub partial: *const c_void,
    pub oproj_codes: *const c_void,
    pub oproj_scales: *const c_void,
    pub qpn8_mode: i32,
    pub res_in: *const c_void,
    pub inj_in: *const c_void,
    pub norm_w: *const c_void,
    pub wd_fp16: *const c_void,
    pub inj_w: *const c_void,
    pub wu_fp16: *const c_void,
    pub res_out: *mut c_void,
    pub blk_out: *mut c_void,
    pub inj_out: *mut c_void,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub lora_dim: i32,
    pub hc_count: i32,
    pub per_branch_norm: bool,
    pub prepushed: bool,
    pub eps: f32,
}

impl Default for OnecatHc1HopDesc {
    fn default() -> Self {
        Self {
            p2p_ll_handle: std::ptr::null_mut(),
            partial: std::ptr::null(),
            oproj_codes: std::ptr::null(),
            oproj_scales: std::ptr::null(),
            qpn8_mode: 0,
            res_in: std::ptr::null(),
            inj_in: std::ptr::null(),
            norm_w: std::ptr::null(),
            wd_fp16: std::ptr::null(),
            inj_w: std::ptr::null(),
            wu_fp16: std::ptr::null(),
            res_out: std::ptr::null_mut(),
            blk_out: std::ptr::null_mut(),
            inj_out: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            lora_dim: 0,
            hc_count: 0,
            per_branch_norm: false,
            prepushed: false,
            eps: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatHcMixesDesc {
    pub hidden_fp32: *const f32,
    pub fn_weight_fp16: *const c_void,
    pub scale_fp32: *const f32,
    pub base_fp32: *const f32,
    pub out_pre_fp32: *mut f32,
    pub out_post_fp32: *mut f32,
    pub out_comb_fp32: *mut f32,
    pub ws_mixes_fp32: *mut f32,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub norm_eps: f32,
    pub hc_eps: f32,
    pub sinkhorn_iters: i32,
}

impl Default for OnecatHcMixesDesc {
    fn default() -> Self {
        Self {
            hidden_fp32: std::ptr::null(),
            fn_weight_fp16: std::ptr::null(),
            scale_fp32: std::ptr::null(),
            base_fp32: std::ptr::null(),
            out_pre_fp32: std::ptr::null_mut(),
            out_post_fp32: std::ptr::null_mut(),
            out_comb_fp32: std::ptr::null_mut(),
            ws_mixes_fp32: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            norm_eps: 0.0,
            hc_eps: 0.0,
            sinkhorn_iters: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatHcCollapseExpandDesc {
    pub block_out: *const c_void,
    pub hidden_fp32: *const f32,
    pub hidden_inout_fp32: *mut f32,
    pub pre_fp32: *const f32,
    pub post_fp32: *const f32,
    pub comb_fp32: *const f32,
    pub norm_w_fp16: *const c_void,
    pub out_fp16: *mut c_void,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub eps: f32,
    pub block_out_fp32: bool,
}

impl Default for OnecatHcCollapseExpandDesc {
    fn default() -> Self {
        Self {
            block_out: std::ptr::null(),
            hidden_fp32: std::ptr::null(),
            hidden_inout_fp32: std::ptr::null_mut(),
            pre_fp32: std::ptr::null(),
            post_fp32: std::ptr::null(),
            comb_fp32: std::ptr::null(),
            norm_w_fp16: std::ptr::null(),
            out_fp16: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            eps: 0.0,
            block_out_fp32: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSliceCopyDesc {
    pub src: *const c_void,
    pub dst: *mut c_void,
    pub num_rows: i32,
    pub copy_cols: i32,
    pub src_stride: i32,
    pub src_col_off: i32,
    pub dst_stride: i32,
    pub dst_col_off: i32,
}

impl Default for OnecatSliceCopyDesc {
    fn default() -> Self {
        Self {
            src: std::ptr::null(),
            dst: std::ptr::null_mut(),
            num_rows: 0,
            copy_cols: 0,
            src_stride: 0,
            src_col_off: 0,
            dst_stride: 0,
            dst_col_off: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatHcTransitionDesc {
    pub prev_block_out: *const c_void,
    pub hidden_inout_fp32: *mut f32,
    pub prev_post_fp32: *const f32,
    pub prev_comb_fp32: *const f32,
    pub collapse_pre_fp32: *const f32,
    pub collapse_norm_w_fp16: *const c_void,
    pub collapse_out_fp16: *mut c_void,
    pub collapse_cbuf_fp32: *mut f32,
    pub collapse_inv_rms_fp32: *mut f32,
    pub next_fn_weight_fp16: *const c_void,
    pub next_scale_fp32: *const f32,
    pub next_base_fp32: *const f32,
    pub out_pre_fp32: *mut f32,
    pub out_post_fp32: *mut f32,
    pub out_comb_fp32: *mut f32,
    pub ws_mixes_fp32: *mut f32,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub prev_block_out_fp32: bool,
    pub norm_eps: f32,
    pub hc_eps: f32,
    pub sinkhorn_iters: i32,
}

impl Default for OnecatHcTransitionDesc {
    fn default() -> Self {
        Self {
            prev_block_out: std::ptr::null(),
            hidden_inout_fp32: std::ptr::null_mut(),
            prev_post_fp32: std::ptr::null(),
            prev_comb_fp32: std::ptr::null(),
            collapse_pre_fp32: std::ptr::null(),
            collapse_norm_w_fp16: std::ptr::null(),
            collapse_out_fp16: std::ptr::null_mut(),
            collapse_cbuf_fp32: std::ptr::null_mut(),
            collapse_inv_rms_fp32: std::ptr::null_mut(),
            next_fn_weight_fp16: std::ptr::null(),
            next_scale_fp32: std::ptr::null(),
            next_base_fp32: std::ptr::null(),
            out_pre_fp32: std::ptr::null_mut(),
            out_post_fp32: std::ptr::null_mut(),
            out_comb_fp32: std::ptr::null_mut(),
            ws_mixes_fp32: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            prev_block_out_fp32: false,
            norm_eps: 0.0,
            hc_eps: 0.0,
            sinkhorn_iters: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecConvPrepareDesc {
    pub input: *const c_void,
    pub weight: *const c_void,
    pub packed_weight: *const c_void,
    pub base_s0: *const c_void,
    pub conv_out: *mut c_void,
    pub coeff_side1: *mut c_void,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub num_groups: i32,
    pub block_size: i32,
    pub tile: i32,
    pub warps: i32,
    pub output_scale: f32,
}

impl Default for OnecatSpecConvPrepareDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            weight: std::ptr::null(),
            packed_weight: std::ptr::null(),
            base_s0: std::ptr::null(),
            conv_out: std::ptr::null_mut(),
            coeff_side1: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            num_groups: 0,
            block_size: 0,
            tile: 8,
            warps: 8,
            output_scale: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecGateUpSiluDesc {
    pub x: *const c_void,
    pub gate_up_weight: *const c_void,
    pub output: *mut c_void,
    pub output_scales: *mut f32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub inter_size: i32,
    pub k: i32,
    pub inv_input_scale: f32,
    pub gate_up_scale: f32,
}

impl Default for OnecatSpecGateUpSiluDesc {
    fn default() -> Self {
        Self {
            x: std::ptr::null(),
            gate_up_weight: std::ptr::null(),
            output: std::ptr::null_mut(),
            output_scales: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            inter_size: 0,
            k: 0,
            inv_input_scale: 1.0,
            gate_up_scale: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecGemmWmmaDesc {
    pub input: *const c_void,
    pub weight: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub inv_input_scale: f32,
}

impl Default for OnecatSpecGemmWmmaDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            weight: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            inv_input_scale: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OnecatSpecSelectorDesc {
    pub hidden_proj: *const c_void,
    pub unary_logits: *const f32,
    pub lookup_reduced: *const c_void,
    pub pred_table: *const c_void,
    pub succ_table: *const c_void,
    pub candidate_ids: *const i32,
    pub anchor_ids: *const i32,
    pub out_lookup: *mut c_void,
    pub out_scores: *mut f32,
    pub out_draft_ids: *mut i32,
    pub batch_size: i32,
    pub steps: i32,
    pub top_k: i32,
    pub rank_dim: i32,
    pub vocab_size: i32,
    pub vocab_start: i32,
    pub rows_per_rank: i32,
    pub anchor_stride: i32,
}

impl Default for OnecatSpecSelectorDesc {
    fn default() -> Self {
        Self {
            hidden_proj: std::ptr::null(),
            unary_logits: std::ptr::null(),
            lookup_reduced: std::ptr::null(),
            pred_table: std::ptr::null(),
            succ_table: std::ptr::null(),
            candidate_ids: std::ptr::null(),
            anchor_ids: std::ptr::null(),
            out_lookup: std::ptr::null_mut(),
            out_scores: std::ptr::null_mut(),
            out_draft_ids: std::ptr::null_mut(),
            batch_size: 0,
            steps: 0,
            top_k: 0,
            rank_dim: 0,
            vocab_size: 0,
            vocab_start: 0,
            rows_per_rank: 0,
            anchor_stride: 1,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatHcPeerReduceDesc {
    pub first: *const c_void,
    pub second: *const c_void,
    pub x_residual: *const c_void,
    pub inj_logits: *const c_void,
    pub norm_w: *const c_void,
    pub next_w_inj: *const c_void,
    pub out_hyper: *mut c_void,
    pub out_normed: *mut c_void,
    pub out_next_inj: *mut c_void,
    pub valid_rows: i32,
    pub stride_rows: i32,
    pub local_rows: i32,
    pub eps: f32,
    pub per_branch_weight: bool,
    pub skip_stage: bool,
    pub pre_scaled8: bool,
}

impl Default for OnecatHcPeerReduceDesc {
    fn default() -> Self {
        Self {
            first: std::ptr::null(),
            second: std::ptr::null(),
            x_residual: std::ptr::null(),
            inj_logits: std::ptr::null(),
            norm_w: std::ptr::null(),
            next_w_inj: std::ptr::null(),
            out_hyper: std::ptr::null_mut(),
            out_normed: std::ptr::null_mut(),
            out_next_inj: std::ptr::null_mut(),
            valid_rows: 0,
            stride_rows: 0,
            local_rows: 0,
            eps: 1e-6,
            per_branch_weight: false,
            skip_stage: false,
            pre_scaled8: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatHcPeerUpMixDesc {
    pub x_normed: *const c_void,
    pub lora: *const c_void,
    pub w_up: *const c_void,
    pub out_hidden: *mut c_void,
    pub stride_rows: i32,
    pub local_rows: i32,
    pub out_rows: i32,
}

impl Default for OnecatHcPeerUpMixDesc {
    fn default() -> Self {
        Self {
            x_normed: std::ptr::null(),
            lora: std::ptr::null(),
            w_up: std::ptr::null(),
            out_hidden: std::ptr::null_mut(),
            stride_rows: 0,
            local_rows: 0,
            out_rows: 0,
        }
    }
}

// ============================================================================
// ops_attention.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQkNormRopeKvDesc {
    pub q: *mut c_void,
    pub k: *mut c_void,
    pub v: *const c_void,
    pub q_norm_w: *const c_void,
    pub k_norm_w: *const c_void,
    pub cos_sin_cache: *const c_void,
    pub positions: *const i32,
    pub slot_mapping: *const i32,
    pub k_cache: *mut c_void,
    pub v_cache: *mut c_void,
    pub k_scales: *mut c_void,
    pub v_scales: *mut c_void,
    pub num_tokens: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub block_size: i32,
    pub rms_eps: f32,
    pub gemma_norm: bool,
    pub neox_style: bool,
    pub kv_codec: OnecatKvCodec,
}

impl Default for OnecatQkNormRopeKvDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null_mut(),
            k: std::ptr::null_mut(),
            v: std::ptr::null(),
            q_norm_w: std::ptr::null(),
            k_norm_w: std::ptr::null(),
            cos_sin_cache: std::ptr::null(),
            positions: std::ptr::null(),
            slot_mapping: std::ptr::null(),
            k_cache: std::ptr::null_mut(),
            v_cache: std::ptr::null_mut(),
            k_scales: std::ptr::null_mut(),
            v_scales: std::ptr::null_mut(),
            num_tokens: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            rotary_dim: 0,
            block_size: 0,
            rms_eps: 0.0,
            gemma_norm: false,
            neox_style: false,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQkNormMropeKvDesc {
    pub q: *mut c_void,
    pub k: *mut c_void,
    pub v: *const c_void,
    pub q_norm_w: *const c_void,
    pub k_norm_w: *const c_void,
    pub cos_sin_cache: *const c_void,
    pub mrope_positions: *const i32,
    pub slot_mapping: *const i32,
    pub k_cache: *mut c_void,
    pub v_cache: *mut c_void,
    pub k_scales: *mut c_void,
    pub v_scales: *mut c_void,
    pub rope_theta: f64,
    pub mrope_section: [i32; 3],
    pub num_tokens: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub qkv_stride: i32,
    pub kv_block_size: i32,
    pub eps: f32,
    pub kv_codec: OnecatKvCodec,
    pub gemma_norm: bool,
    pub neox_style: bool,
    pub interleaved_mrope: bool,
}

impl Default for OnecatQkNormMropeKvDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null_mut(),
            k: std::ptr::null_mut(),
            v: std::ptr::null(),
            q_norm_w: std::ptr::null(),
            k_norm_w: std::ptr::null(),
            cos_sin_cache: std::ptr::null(),
            mrope_positions: std::ptr::null(),
            slot_mapping: std::ptr::null(),
            k_cache: std::ptr::null_mut(),
            v_cache: std::ptr::null_mut(),
            k_scales: std::ptr::null_mut(),
            v_scales: std::ptr::null_mut(),
            rope_theta: 0.0,
            mrope_section: [0; 3],
            num_tokens: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            rotary_dim: 0,
            qkv_stride: 0,
            kv_block_size: 0,
            eps: 0.0,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
            gemma_norm: false,
            neox_style: false,
            interleaved_mrope: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatPagedAttnDesc {
    pub q: *const c_void,
    pub k_cache: *const c_void,
    pub v_cache: *const c_void,
    pub k_scales: *const c_void,
    pub v_scales: *const c_void,
    pub block_table: *const i32,
    pub seq_lens: *const i32,
    pub query_start_loc: *const i32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub max_blocks_per_seq: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub block_size: i32,
    pub sliding_window: i32,
    pub softmax_scale: f32,
    pub kv_codec: OnecatKvCodec,
    pub is_causal: bool,
}

impl Default for OnecatPagedAttnDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k_cache: std::ptr::null(),
            v_cache: std::ptr::null(),
            k_scales: std::ptr::null(),
            v_scales: std::ptr::null(),
            block_table: std::ptr::null(),
            seq_lens: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_seqs: 0,
            num_tokens: 0,
            max_q_len: 0,
            max_kv_len: 0,
            max_blocks_per_seq: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            block_size: 0,
            sliding_window: 0,
            softmax_scale: 0.0,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
            is_causal: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQsaScorerDesc {
    pub q_idx: *const c_void,
    pub k_idx_cache: *const c_void,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub seq_lens: *const i32,
    pub out_scores: *mut f32,
    pub out_topk_indices: *mut i32,
    pub num_rows: i32,
    pub idx_heads: i32,
    pub idx_dim: i32,
    pub page_size: i32,
    pub max_pages: i32,
    pub topk: i32,
}

impl Default for OnecatQsaScorerDesc {
    fn default() -> Self {
        Self {
            q_idx: std::ptr::null(),
            k_idx_cache: std::ptr::null(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            seq_lens: std::ptr::null(),
            out_scores: std::ptr::null_mut(),
            out_topk_indices: std::ptr::null_mut(),
            num_rows: 0,
            idx_heads: 0,
            idx_dim: 0,
            page_size: 0,
            max_pages: 0,
            topk: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQsaSparseAttnDesc {
    pub q: *const c_void,
    pub k_cache: *const c_void,
    pub v_cache: *const c_void,
    pub k_scales: *const c_void,
    pub v_scales: *const c_void,
    pub block_table: *const i32,
    pub topk_pages: *const i32,
    pub token_to_seq: *const i32,
    pub seq_lens: *const i32,
    pub query_positions: *const i32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub topk_num_pages: i32,
    pub max_blocks_per_seq: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub block_size: i32,
    pub softmax_scale: f32,
    pub kv_codec: OnecatKvCodec,
}

impl Default for OnecatQsaSparseAttnDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k_cache: std::ptr::null(),
            v_cache: std::ptr::null(),
            k_scales: std::ptr::null(),
            v_scales: std::ptr::null(),
            block_table: std::ptr::null(),
            topk_pages: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            seq_lens: std::ptr::null(),
            query_positions: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_seqs: 0,
            num_tokens: 0,
            topk_num_pages: 0,
            max_blocks_per_seq: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            block_size: 0,
            softmax_scale: 0.0,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQsaPreIndexDesc {
    pub qk_raw: *const c_void,
    pub q_norm_w: *const c_void,
    pub k_norm_w: *const c_void,
    pub cos_sin_cache: *const c_void,
    pub positions: *const i32,
    pub query_start_loc: *const i32,
    pub block_table: *const i32,
    pub state_slots: *const i32,
    pub out_state_slots: *const i32,
    pub raw_k_ring: *mut c_void,
    pub k_idx_cache: *mut c_void,
    pub q_idx_out: *mut c_void,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub idx_heads: i32,
    pub idx_dim: i32,
    pub rotary_dim: i32,
    pub page_size_idx: i32,
    pub max_pages: i32,
    pub rms_eps: f32,
    pub compute_q: bool,
    pub write_ring: bool,
}

impl Default for OnecatQsaPreIndexDesc {
    fn default() -> Self {
        Self {
            qk_raw: std::ptr::null(),
            q_norm_w: std::ptr::null(),
            k_norm_w: std::ptr::null(),
            cos_sin_cache: std::ptr::null(),
            positions: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            block_table: std::ptr::null(),
            state_slots: std::ptr::null(),
            out_state_slots: std::ptr::null(),
            raw_k_ring: std::ptr::null_mut(),
            k_idx_cache: std::ptr::null_mut(),
            q_idx_out: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            idx_heads: 0,
            idx_dim: 0,
            rotary_dim: 0,
            page_size_idx: 0,
            max_pages: 0,
            rms_eps: 0.0,
            compute_q: false,
            write_ring: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQsaTopkPagesDesc {
    pub scores: *const f32,
    pub token_to_seq: *const i32,
    pub query_positions: *const i32,
    pub seq_lens: *const i32,
    pub out_topk_pages: *mut i32,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_pages: i32,
    pub page_size_idx: i32,
    pub block_size: i32,
    pub topk_num_pages: i32,
    pub min_sparse_kv_len: i32,
}

impl Default for OnecatQsaTopkPagesDesc {
    fn default() -> Self {
        Self {
            scores: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            query_positions: std::ptr::null(),
            seq_lens: std::ptr::null(),
            out_topk_pages: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            max_pages: 0,
            page_size_idx: 0,
            block_size: 0,
            topk_num_pages: 0,
            min_sparse_kv_len: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQsaDenseDecodeDesc {
    pub q: *const c_void,
    pub k_cache: *const c_void,
    pub v_cache: *const c_void,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub seq_lens: *const i32,
    pub query_positions: *const i32,
    pub q_gate: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_blocks_per_seq: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub block_size: i32,
    pub softmax_scale: f32,
    pub max_dense_kv_len: i32,
}

impl Default for OnecatQsaDenseDecodeDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k_cache: std::ptr::null(),
            v_cache: std::ptr::null(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            seq_lens: std::ptr::null(),
            query_positions: std::ptr::null(),
            q_gate: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_seqs: 0,
            num_tokens: 0,
            max_blocks_per_seq: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            block_size: 0,
            softmax_scale: 0.0,
            max_dense_kv_len: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecPagedGqaDesc {
    pub q: *const c_void,
    pub k_cache: *const c_void,
    pub v_cache: *const c_void,
    pub block_table: *const i32,
    pub seq_lens: *const i32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_seqs: i32,
    pub max_blocks_per_seq: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub block_size: i32,
    pub sliding_window: i32,
    pub softmax_scale: f32,
    pub is_causal: bool,
}

impl Default for OnecatSpecPagedGqaDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k_cache: std::ptr::null(),
            v_cache: std::ptr::null(),
            block_table: std::ptr::null(),
            seq_lens: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_seqs: 0,
            max_blocks_per_seq: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            block_size: 0,
            sliding_window: 0,
            softmax_scale: 0.0,
            is_causal: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQsaFusedPrepDesc {
    pub q: *mut c_void,
    pub k: *mut c_void,
    pub v: *const c_void,
    pub q_norm_w: *const c_void,
    pub k_norm_w: *const c_void,
    pub cos_sin_cache: *const c_void,
    pub positions: *const i32,
    pub slot_mapping: *const i32,
    pub k_cache: *mut c_void,
    pub v_cache: *mut c_void,
    pub qk_raw: *const c_void,
    pub idx_q_norm_w: *const c_void,
    pub idx_k_norm_w: *const c_void,
    pub query_start_loc: *const i32,
    pub block_table: *const i32,
    pub state_slots: *const i32,
    pub out_state_slots: *const i32,
    pub raw_k_ring: *mut c_void,
    pub k_idx_cache: *mut c_void,
    pub q_idx_out: *mut c_void,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub idx_heads: i32,
    pub page_size_idx: i32,
    pub max_pages: i32,
    pub rms_eps: f32,
    pub gemma_norm: bool,
    pub compute_q: bool,
}

impl Default for OnecatQsaFusedPrepDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null_mut(),
            k: std::ptr::null_mut(),
            v: std::ptr::null(),
            q_norm_w: std::ptr::null(),
            k_norm_w: std::ptr::null(),
            cos_sin_cache: std::ptr::null(),
            positions: std::ptr::null(),
            slot_mapping: std::ptr::null(),
            k_cache: std::ptr::null_mut(),
            v_cache: std::ptr::null_mut(),
            qk_raw: std::ptr::null(),
            idx_q_norm_w: std::ptr::null(),
            idx_k_norm_w: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            block_table: std::ptr::null(),
            state_slots: std::ptr::null(),
            out_state_slots: std::ptr::null(),
            raw_k_ring: std::ptr::null_mut(),
            k_idx_cache: std::ptr::null_mut(),
            q_idx_out: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            idx_heads: 0,
            page_size_idx: 0,
            max_pages: 0,
            rms_eps: 0.0,
            gemma_norm: false,
            compute_q: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecCtxKvWriteDesc {
    pub ctx_kv_all: *const c_void,
    pub k_norm_ptrs: *const *const c_void,
    pub k_cache_ptrs: *const *mut c_void,
    pub v_cache_ptrs: *const *mut c_void,
    pub cos_sin_cache: *const c_void,
    pub positions: *const i32,
    pub slot_mapping: *const i32,
    pub num_layers: i32,
    pub num_tokens: i32,
    pub num_kv_heads: i32,
    pub rms_eps: f32,
}

impl Default for OnecatSpecCtxKvWriteDesc {
    fn default() -> Self {
        Self {
            ctx_kv_all: std::ptr::null(),
            k_norm_ptrs: std::ptr::null(),
            k_cache_ptrs: std::ptr::null(),
            v_cache_ptrs: std::ptr::null(),
            cos_sin_cache: std::ptr::null(),
            positions: std::ptr::null(),
            slot_mapping: std::ptr::null(),
            num_layers: 0,
            num_tokens: 0,
            num_kv_heads: 0,
            rms_eps: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaIndexerDesc {
    pub q_idx: *const c_void,
    pub k_idx_cache: *const c_void,
    pub q_weights: *const c_void,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub seq_lens: *const i32,
    pub out_scores: *mut f32,
    pub out_topk_indices: *mut i32,
    pub num_rows: i32,
    pub idx_heads: i32,
    pub idx_dim: i32,
    pub page_size: i32,
    pub max_pages: i32,
    pub max_kv_len: i32,
    pub topk: i32,
}

impl Default for OnecatMlaIndexerDesc {
    fn default() -> Self {
        Self {
            q_idx: std::ptr::null(),
            k_idx_cache: std::ptr::null(),
            q_weights: std::ptr::null(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            seq_lens: std::ptr::null(),
            out_scores: std::ptr::null_mut(),
            out_topk_indices: std::ptr::null_mut(),
            num_rows: 0,
            idx_heads: 0,
            idx_dim: 0,
            page_size: 0,
            max_pages: 0,
            max_kv_len: 0,
            topk: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatRopeTailDesc {
    pub x_inout: *mut c_void,
    pub cos_sin_cache: *const f32,
    pub positions: *const i32,
    pub num_tokens: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub max_position: i32,
    pub pos_offset: i32,
    pub inverse: bool,
}

impl Default for OnecatRopeTailDesc {
    fn default() -> Self {
        Self {
            x_inout: std::ptr::null_mut(),
            cos_sin_cache: std::ptr::null(),
            positions: std::ptr::null(),
            num_tokens: 0,
            num_heads: 0,
            head_dim: 0,
            max_position: 0,
            pos_offset: 0,
            inverse: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatC2PoolNormDesc {
    pub kv_fp32: *const f32,
    pub score_fp32: *const f32,
    pub norm_w_fp16: *const c_void,
    pub positions: *const i32,
    pub token_to_seq: *const i32,
    pub query_start_loc: *const i32,
    pub state_slots: *const i32,
    pub partial_state_fp32: *mut f32,
    pub out_fp16: *mut c_void,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub eps: f32,
}

impl Default for OnecatC2PoolNormDesc {
    fn default() -> Self {
        Self {
            kv_fp32: std::ptr::null(),
            score_fp32: std::ptr::null(),
            norm_w_fp16: std::ptr::null(),
            positions: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            state_slots: std::ptr::null(),
            partial_state_fp32: std::ptr::null_mut(),
            out_fp16: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            eps: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatPagedLatentWriteDesc {
    pub src_fp16: *const c_void,
    pub kv_cache_fp16: *mut c_void,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub positions: *const i32,
    pub num_tokens: i32,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
    pub ratio: i32,
    pub dim: i32,
}

impl Default for OnecatPagedLatentWriteDesc {
    fn default() -> Self {
        Self {
            src_fp16: std::ptr::null(),
            kv_cache_fp16: std::ptr::null_mut(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            positions: std::ptr::null(),
            num_tokens: 0,
            max_blocks_per_seq: 0,
            block_size: 0,
            ratio: 0,
            dim: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaIndexPartialDesc {
    pub q_idx_fp16: *const c_void,
    pub k_idx_cache_fp16: *const c_void,
    pub q_weights_fp32: *const f32,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub positions: *const i32,
    pub out_scores: *mut c_void,
    pub num_rows: i32,
    pub idx_heads: i32,
    pub page_size_comp: i32,
    pub max_blocks_per_seq: i32,
    pub ratio: i32,
    pub max_comp_len: i32,
}

impl Default for OnecatMlaIndexPartialDesc {
    fn default() -> Self {
        Self {
            q_idx_fp16: std::ptr::null(),
            k_idx_cache_fp16: std::ptr::null(),
            q_weights_fp32: std::ptr::null(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            positions: std::ptr::null(),
            out_scores: std::ptr::null_mut(),
            num_rows: 0,
            idx_heads: 0,
            page_size_comp: 0,
            max_blocks_per_seq: 0,
            ratio: 0,
            max_comp_len: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaTopkCausalDesc {
    pub scores: *const c_void,
    pub positions: *const i32,
    pub out_topk_i32: *mut i32,
    pub num_rows: i32,
    pub ratio: i32,
    pub max_comp_len: i32,
    pub max_pages_cap: i32,
    pub topk: i32,
}

impl Default for OnecatMlaTopkCausalDesc {
    fn default() -> Self {
        Self {
            scores: std::ptr::null(),
            positions: std::ptr::null(),
            out_topk_i32: std::ptr::null_mut(),
            num_rows: 0,
            ratio: 0,
            max_comp_len: 0,
            max_pages_cap: 0,
            topk: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaAttnDesc {
    pub q_fp16: *const c_void,
    pub win_cache_fp16: *const c_void,
    pub comp_cache_fp16: *const c_void,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub positions: *const i32,
    pub topk_indices: *const i32,
    pub attn_sink_fp32: *const f32,
    pub cos_sin_cache: *const f32,
    pub max_position: i32,
    pub out_fp16: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_q_heads: i32,
    pub head_dim: i32,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
    pub ratio: i32,
    pub window_size: i32,
    pub topk: i32,
    pub softmax_scale: f32,
}

impl Default for OnecatMlaAttnDesc {
    fn default() -> Self {
        Self {
            q_fp16: std::ptr::null(),
            win_cache_fp16: std::ptr::null(),
            comp_cache_fp16: std::ptr::null(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            positions: std::ptr::null(),
            topk_indices: std::ptr::null(),
            attn_sink_fp32: std::ptr::null(),
            cos_sin_cache: std::ptr::null(),
            max_position: 0,
            out_fp16: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_q_heads: 0,
            head_dim: 0,
            max_blocks_per_seq: 0,
            block_size: 0,
            ratio: 0,
            window_size: 0,
            topk: 0,
            softmax_scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaPrepDesc {
    pub q_inout: *mut c_void,
    pub kv_raw_fp16: *const c_void,
    pub kv_norm_w_fp16: *const c_void,
    pub win_cache_fp16: *mut c_void,
    pub cos_sin_cache: *const f32,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub positions: *const i32,
    pub num_tokens: i32,
    pub num_q_heads: i32,
    pub head_dim: i32,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
    pub max_position: i32,
    pub norm_eps: f32,
}

impl Default for OnecatMlaPrepDesc {
    fn default() -> Self {
        Self {
            q_inout: std::ptr::null_mut(),
            kv_raw_fp16: std::ptr::null(),
            kv_norm_w_fp16: std::ptr::null(),
            win_cache_fp16: std::ptr::null_mut(),
            cos_sin_cache: std::ptr::null(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            positions: std::ptr::null(),
            num_tokens: 0,
            num_q_heads: 0,
            head_dim: 0,
            max_blocks_per_seq: 0,
            block_size: 0,
            max_position: 0,
            norm_eps: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecDraftPrepDesc {
    pub q_inout: *mut c_void,
    pub kv_raw_fp16: *const c_void,
    pub kv_norm_w_fp16: *const c_void,
    pub out_kv_fp16: *mut c_void,
    pub cos_sin_cache: *const f32,
    pub state_slots: *const i32,
    pub positions: *const i32,
    pub count: i32,
    pub num_q_heads: i32,
    pub head_dim: i32,
    pub ring_len: i32,
    pub max_position: i32,
    pub norm_eps: f32,
}

impl Default for OnecatSpecDraftPrepDesc {
    fn default() -> Self {
        Self {
            q_inout: std::ptr::null_mut(),
            kv_raw_fp16: std::ptr::null(),
            kv_norm_w_fp16: std::ptr::null(),
            out_kv_fp16: std::ptr::null_mut(),
            cos_sin_cache: std::ptr::null(),
            state_slots: std::ptr::null(),
            positions: std::ptr::null(),
            count: 0,
            num_q_heads: 0,
            head_dim: 0,
            ring_len: 0,
            max_position: 0,
            norm_eps: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecDraftAttnDesc {
    pub q_fp16: *const c_void,
    pub ring_fp16: *const c_void,
    pub query_kv_fp16: *const c_void,
    pub state_slots: *const i32,
    pub anchor_positions: *const i32,
    pub attn_sink_fp32: *const f32,
    pub cos_sin_cache: *const f32,
    pub out_fp16: *mut c_void,
    pub num_seqs: i32,
    pub block_size: i32,
    pub ring_len: i32,
    pub num_q_heads: i32,
    pub head_dim: i32,
    pub max_position: i32,
    pub softmax_scale: f32,
}

impl Default for OnecatSpecDraftAttnDesc {
    fn default() -> Self {
        Self {
            q_fp16: std::ptr::null(),
            ring_fp16: std::ptr::null(),
            query_kv_fp16: std::ptr::null(),
            state_slots: std::ptr::null(),
            anchor_positions: std::ptr::null(),
            attn_sink_fp32: std::ptr::null(),
            cos_sin_cache: std::ptr::null(),
            out_fp16: std::ptr::null_mut(),
            num_seqs: 0,
            block_size: 0,
            ring_len: 0,
            num_q_heads: 0,
            head_dim: 0,
            max_position: 0,
            softmax_scale: 0.0,
        }
    }
}

// ============================================================================
// ops_moe.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeRouterDesc {
    pub logits: *const c_void,
    pub e_score_bias: *const c_void,
    pub out_expert_ids: *mut i32,
    pub out_expert_weights: *mut f32,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub scoring_func: i32,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub logits_fp32: bool,
}

impl Default for OnecatMoeRouterDesc {
    fn default() -> Self {
        Self {
            logits: std::ptr::null(),
            e_score_bias: std::ptr::null(),
            out_expert_ids: std::ptr::null_mut(),
            out_expert_weights: std::ptr::null_mut(),
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            scoring_func: 0,
            norm_topk_prob: false,
            routed_scaling_factor: 0.0,
            logits_fp32: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeFusedDesc {
    pub hidden_states: *const c_void,
    pub w13_codes: *const c_void,
    pub w13_scales: *const c_void,
    pub w2_codes: *const c_void,
    pub w2_scales: *const c_void,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub swiglu_limit: f32,
    pub layout: OnecatQuantLayout,
    pub block_n: i32,
    pub block_k: i32,
    pub per_expert_scale: *const f32,
    pub activation: OnecatMoeActivation,
}

impl Default for OnecatMoeFusedDesc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w13_codes: std::ptr::null(),
            w13_scales: std::ptr::null(),
            w2_codes: std::ptr::null(),
            w2_scales: std::ptr::null(),
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            swiglu_limit: 0.0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            block_n: 0,
            block_k: 0,
            per_expert_scale: std::ptr::null(),
            activation: OnecatMoeActivation::ONECAT_MOE_ACT_SWIGLU,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeSkinnyW13Desc {
    pub x: *const c_void,
    pub w13_qcodes: *const c_void,
    pub w13_scales_f16: *const c_void,
    pub perm: *const i32,
    pub gids: *const i32,
    pub goff: *const i32,
    pub inter_slots: *mut c_void,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub hidden_size: i32,
    pub inter_size: i32,
    pub top_k: i32,
    pub swiglu_limit: f32,
}

impl Default for OnecatMoeSkinnyW13Desc {
    fn default() -> Self {
        Self {
            x: std::ptr::null(),
            w13_qcodes: std::ptr::null(),
            w13_scales_f16: std::ptr::null(),
            perm: std::ptr::null(),
            gids: std::ptr::null(),
            goff: std::ptr::null(),
            inter_slots: std::ptr::null_mut(),
            num_tokens: 0,
            num_experts: 0,
            hidden_size: 0,
            inter_size: 0,
            top_k: 0,
            swiglu_limit: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeSkinnyW2Desc {
    pub p2p_ll_handle: *mut c_void,
    pub inter_slots: *const c_void,
    pub w2_qcodes: *const c_void,
    pub w2_scales_f16: *const c_void,
    pub topk_weights: *const f32,
    pub perm: *const i32,
    pub gids: *const i32,
    pub goff: *const i32,
    pub hidden_x: *const c_void,
    pub shared_act: *const c_void,
    pub shared_down_w: *const c_void,
    pub shared_gate_w: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub inter_size: i32,
    pub top_k: i32,
    pub num_experts: i32,
}

impl Default for OnecatMoeSkinnyW2Desc {
    fn default() -> Self {
        Self {
            p2p_ll_handle: std::ptr::null_mut(),
            inter_slots: std::ptr::null(),
            w2_qcodes: std::ptr::null(),
            w2_scales_f16: std::ptr::null(),
            topk_weights: std::ptr::null(),
            perm: std::ptr::null(),
            gids: std::ptr::null(),
            goff: std::ptr::null(),
            hidden_x: std::ptr::null(),
            shared_act: std::ptr::null(),
            shared_down_w: std::ptr::null(),
            shared_gate_w: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            hidden_size: 0,
            inter_size: 0,
            top_k: 0,
            num_experts: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeSkinnyPrefillDesc {
    pub x: *const c_void,
    pub w13_qcodes: *const c_void,
    pub w13_scales_f16: *const c_void,
    pub w2_qcodes: *const c_void,
    pub w2_scales_f16: *const c_void,
    pub topk_ids: *const i32,
    pub topk_weights: *const f32,
    pub shared_out: *const c_void,
    pub shared_gate_logits: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub inter_size: i32,
    pub swiglu_limit: f32,
}

impl Default for OnecatMoeSkinnyPrefillDesc {
    fn default() -> Self {
        Self {
            x: std::ptr::null(),
            w13_qcodes: std::ptr::null(),
            w13_scales_f16: std::ptr::null(),
            w2_qcodes: std::ptr::null(),
            w2_scales_f16: std::ptr::null(),
            topk_ids: std::ptr::null(),
            topk_weights: std::ptr::null(),
            shared_out: std::ptr::null(),
            shared_gate_logits: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            inter_size: 0,
            swiglu_limit: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeRouterPlanDesc {
    pub x: *const c_void,
    pub rw_packed: *const c_void,
    pub sw_packed: *const c_void,
    pub router_out: *mut c_void,
    pub shared_out: *mut c_void,
    pub weights: *mut f32,
    pub perm: *mut i32,
    pub gids: *mut i32,
    pub goff: *mut i32,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub hidden_size: i32,
    pub shared_inter: i32,
    pub top_k: i32,
}

impl Default for OnecatMoeRouterPlanDesc {
    fn default() -> Self {
        Self {
            x: std::ptr::null(),
            rw_packed: std::ptr::null(),
            sw_packed: std::ptr::null(),
            router_out: std::ptr::null_mut(),
            shared_out: std::ptr::null_mut(),
            weights: std::ptr::null_mut(),
            perm: std::ptr::null_mut(),
            gids: std::ptr::null_mut(),
            goff: std::ptr::null_mut(),
            num_tokens: 0,
            num_experts: 0,
            hidden_size: 0,
            shared_inter: 0,
            top_k: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeMxfp4PrepackDesc {
    pub codes_inout: *mut c_void,
    pub scales_inout: *mut c_void,
    pub gscales_out: *mut f32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_experts: i32,
    pub n_rows: i32,
    pub k_cols: i32,
}

impl Default for OnecatMoeMxfp4PrepackDesc {
    fn default() -> Self {
        Self {
            codes_inout: std::ptr::null_mut(),
            scales_inout: std::ptr::null_mut(),
            gscales_out: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_experts: 0,
            n_rows: 0,
            k_cols: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeMxfp4ForwardDesc {
    pub hidden_states: *const c_void,
    pub w13_qcodes: *const c_void,
    pub w13_qscales: *const c_void,
    pub w13_gscales: *const f32,
    pub w2_qcodes: *const c_void,
    pub w2_qscales: *const c_void,
    pub w2_gscales: *const f32,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub shared_out_fp16: *const c_void,
    pub shared_done_event: OnecatEvent,
    pub output_fp32: *mut f32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub swiglu_limit: f32,
}

impl Default for OnecatMoeMxfp4ForwardDesc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w13_qcodes: std::ptr::null(),
            w13_qscales: std::ptr::null(),
            w13_gscales: std::ptr::null(),
            w2_qcodes: std::ptr::null(),
            w2_qscales: std::ptr::null(),
            w2_gscales: std::ptr::null(),
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            shared_out_fp16: std::ptr::null(),
            shared_done_event: std::ptr::null_mut(),
            output_fp32: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            swiglu_limit: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeMxfp4LatentDesc {
    pub hidden_states: *const c_void,
    pub w1_qcodes: *const c_void,
    pub w1_qscales: *const c_void,
    pub w1_gscales: *const f32,
    pub w2_qcodes: *const c_void,
    pub w2_qscales: *const c_void,
    pub w2_gscales: *const f32,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub clamp_limit: f32,
    pub scale_mode: i32,
    pub out_fp32: bool,
    pub defer_route_sum: bool,
    pub router_logits_fp32: *const f32,
    pub router_biases: *const f32,
    pub out_expert_ids: *mut i32,
    pub out_expert_weights: *mut f32,
    pub routed_scale: f32,
}

impl Default for OnecatMoeMxfp4LatentDesc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w1_qcodes: std::ptr::null(),
            w1_qscales: std::ptr::null(),
            w1_gscales: std::ptr::null(),
            w2_qcodes: std::ptr::null(),
            w2_qscales: std::ptr::null(),
            w2_gscales: std::ptr::null(),
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            clamp_limit: 0.0,
            scale_mode: 0,
            out_fp32: false,
            defer_route_sum: false,
            router_logits_fp32: std::ptr::null(),
            router_biases: std::ptr::null(),
            out_expert_ids: std::ptr::null_mut(),
            out_expert_weights: std::ptr::null_mut(),
            routed_scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeRouterSqrtSpDesc {
    pub logits_fp32: *const f32,
    pub x_fp16: *const c_void,
    pub w_fp16: *const c_void,
    pub bias_fp32: *const f32,
    pub ws_scores_fp32: *mut f32,
    pub out_ids: *mut i32,
    pub out_weights: *mut f32,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub hidden_size: i32,
    pub top_k: i32,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
}

impl Default for OnecatMoeRouterSqrtSpDesc {
    fn default() -> Self {
        Self {
            logits_fp32: std::ptr::null(),
            x_fp16: std::ptr::null(),
            w_fp16: std::ptr::null(),
            bias_fp32: std::ptr::null(),
            ws_scores_fp32: std::ptr::null_mut(),
            out_ids: std::ptr::null_mut(),
            out_weights: std::ptr::null_mut(),
            num_tokens: 0,
            num_experts: 0,
            hidden_size: 0,
            top_k: 0,
            routed_scaling_factor: 0.0,
            norm_topk_prob: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeWna16Desc {
    pub hidden_states: *const c_void,
    pub w13_qweight: *const c_void,
    pub w13_scales: *const c_void,
    pub w13_qzeros: *const c_void,
    pub w2_qweight: *const c_void,
    pub w2_scales: *const c_void,
    pub w2_qzeros: *const c_void,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub bits: i32,
    pub group_size: i32,
    pub has_zero_point: bool,
    pub zeros_are_fp16: bool,
    pub swiglu_limit: f32,
    pub layout: OnecatQuantLayout,
    pub per_expert_scale: *const f32,
    pub activation: OnecatMoeActivation,
}

impl Default for OnecatMoeWna16Desc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w13_qweight: std::ptr::null(),
            w13_scales: std::ptr::null(),
            w13_qzeros: std::ptr::null(),
            w2_qweight: std::ptr::null(),
            w2_scales: std::ptr::null(),
            w2_qzeros: std::ptr::null(),
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            bits: 0,
            group_size: 0,
            has_zero_point: false,
            zeros_are_fp16: false,
            swiglu_limit: 0.0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            per_expert_scale: std::ptr::null(),
            activation: OnecatMoeActivation::ONECAT_MOE_ACT_SWIGLU,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeGgufDesc {
    pub hidden_states: *const c_void,
    pub w13_weight: *const c_void,
    pub w2_weight: *const c_void,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub swiglu_limit: f32,
    pub w13_type: OnecatGgmlType,
    pub w2_type: OnecatGgmlType,
}

impl Default for OnecatMoeGgufDesc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w13_weight: std::ptr::null(),
            w2_weight: std::ptr::null(),
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            swiglu_limit: 0.0,
            w13_type: OnecatGgmlType::ONECAT_GGML_Q4_0,
            w2_type: OnecatGgmlType::ONECAT_GGML_Q4_0,
        }
    }
}

/// One rank's W13 slice of a GGUF MoE (`onecat_moe_gguf_w13_q8`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeGgufW13Desc {
    pub hidden_states: *const c_void,
    pub w13_weight: *const c_void,
    pub expert_ids: *const i32,
    pub inter_q8: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub swiglu_limit: f32,
    pub w13_type: OnecatGgmlType,
    /// Optional device table `[num_experts]` of per-expert W13 bases (device bank or
    /// device-mapped pinned host memory); null = `w13_weight + e * expert bytes`.
    pub w13_expert_ptrs: *const *const c_void,
}

impl Default for OnecatMoeGgufW13Desc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w13_weight: std::ptr::null(),
            expert_ids: std::ptr::null(),
            inter_q8: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            swiglu_limit: 0.0,
            w13_type: OnecatGgmlType::ONECAT_GGML_Q4_0,
            w13_expert_ptrs: std::ptr::null(),
        }
    }
}

/// W2 rows of a GGUF MoE over an all-gathered Q8_1 intermediate
/// (`onecat_moe_gguf_w2_accum`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeGgufW2Desc {
    pub inter_q8: *const c_void,
    pub w2_weight: *const c_void,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub output: *mut c_void,
    pub num_tokens: i32,
    pub num_slots: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub out_rows: i32,
    pub out_ld: i32,
    pub out_col_offset: i32,
    pub intermediate_size: i32,
    pub inter_ranks: i32,
    pub output_fp32: i32,
    pub w2_type: OnecatGgmlType,
    /// Optional device table `[num_experts]` of per-expert W2 bases, as `w13_expert_ptrs`.
    pub w2_expert_ptrs: *const *const c_void,
}

impl Default for OnecatMoeGgufW2Desc {
    fn default() -> Self {
        Self {
            inter_q8: std::ptr::null(),
            w2_weight: std::ptr::null(),
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            output: std::ptr::null_mut(),
            num_tokens: 0,
            num_slots: 0,
            num_experts: 0,
            top_k: 0,
            out_rows: 0,
            out_ld: 0,
            out_col_offset: 0,
            intermediate_size: 0,
            inter_ranks: 1,
            output_fp32: 0,
            w2_type: OnecatGgmlType::ONECAT_GGML_Q4_0,
            w2_expert_ptrs: std::ptr::null(),
        }
    }
}

/// One step of a layer's GGUF MoE expert slot cache
/// (`onecat_moe_gguf_expert_cache_step`; layouts in `ops_moe.h`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeGgufExpertCacheDesc {
    pub expert_ids: *const i32,
    pub w13_table: *mut u64,
    pub w2_table: *mut u64,
    pub state: *mut i32,
    pub addrs: *mut u64,
    pub jobs: *mut i32,
    /// Optional `[4]` host mirror of the counters (plain stores; may be null).
    pub host_stats: *mut u64,
    pub w13_expert_bytes: u64,
    pub w2_expert_bytes: u64,
    pub num_routes: i32,
    pub num_experts: i32,
    pub num_slots: i32,
    pub num_host: i32,
    pub max_swaps: i32,
}

impl Default for OnecatMoeGgufExpertCacheDesc {
    fn default() -> Self {
        Self {
            expert_ids: std::ptr::null(),
            w13_table: std::ptr::null_mut(),
            w2_table: std::ptr::null_mut(),
            state: std::ptr::null_mut(),
            addrs: std::ptr::null_mut(),
            jobs: std::ptr::null_mut(),
            host_stats: std::ptr::null_mut(),
            w13_expert_bytes: 0,
            w2_expert_bytes: 0,
            num_routes: 0,
            num_experts: 0,
            num_slots: 0,
            num_host: 0,
            max_swaps: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeNvfp4PrepackDesc {
    pub raw_codes: *const c_void,
    pub raw_scales: *const c_void,
    pub dst_qcodes: *mut c_void,
    pub dst_qscales: *mut c_void,
    pub num_experts: i32,
    pub n_rows: i32,
    pub k_cols: i32,
    pub vec4_interleaved: bool,
    pub is_w13: bool,
}

impl Default for OnecatMoeNvfp4PrepackDesc {
    fn default() -> Self {
        Self {
            raw_codes: std::ptr::null(),
            raw_scales: std::ptr::null(),
            dst_qcodes: std::ptr::null_mut(),
            dst_qscales: std::ptr::null_mut(),
            num_experts: 0,
            n_rows: 0,
            k_cols: 0,
            vec4_interleaved: false,
            is_w13: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeSkinnyNvfp4W13Desc {
    pub x: *const c_void,
    pub w13_qcodes: *const c_void,
    pub w13_qscales: *const c_void,
    pub w13_gscales: *const f32,
    pub w13_global_scale_host: f32,
    pub perm: *const i32,
    pub gids: *const i32,
    pub goff: *const i32,
    pub inter_slots: *mut c_void,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub hidden_size: i32,
    pub inter_size: i32,
    pub top_k: i32,
    pub swiglu_limit: f32,
    pub vec4_interleaved: bool,
}

impl Default for OnecatMoeSkinnyNvfp4W13Desc {
    fn default() -> Self {
        Self {
            x: std::ptr::null(),
            w13_qcodes: std::ptr::null(),
            w13_qscales: std::ptr::null(),
            w13_gscales: std::ptr::null(),
            w13_global_scale_host: 1.0,
            perm: std::ptr::null(),
            gids: std::ptr::null(),
            goff: std::ptr::null(),
            inter_slots: std::ptr::null_mut(),
            num_tokens: 0,
            num_experts: 0,
            hidden_size: 0,
            inter_size: 0,
            top_k: 0,
            swiglu_limit: 0.0,
            vec4_interleaved: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeSkinnyNvfp4W2Desc {
    pub p2p_ll_handle: *mut c_void,
    pub inter_slots: *const c_void,
    pub w2_qcodes: *const c_void,
    pub w2_qscales: *const c_void,
    pub w2_gscales: *const f32,
    pub w2_global_scale_host: f32,
    pub topk_weights: *const f32,
    pub perm: *const i32,
    pub gids: *const i32,
    pub goff: *const i32,
    pub hidden_x: *const c_void,
    pub shared_act: *const c_void,
    pub shared_down_w: *const c_void,
    pub shared_gate_w: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub inter_size: i32,
    pub top_k: i32,
    pub num_experts: i32,
    pub vec4_packed: bool,
}

impl Default for OnecatMoeSkinnyNvfp4W2Desc {
    fn default() -> Self {
        Self {
            p2p_ll_handle: std::ptr::null_mut(),
            inter_slots: std::ptr::null(),
            w2_qcodes: std::ptr::null(),
            w2_qscales: std::ptr::null(),
            w2_gscales: std::ptr::null(),
            w2_global_scale_host: 1.0,
            topk_weights: std::ptr::null(),
            perm: std::ptr::null(),
            gids: std::ptr::null(),
            goff: std::ptr::null(),
            hidden_x: std::ptr::null(),
            shared_act: std::ptr::null(),
            shared_down_w: std::ptr::null(),
            shared_gate_w: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            hidden_size: 0,
            inter_size: 0,
            top_k: 0,
            num_experts: 0,
            vec4_packed: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeNvfp4GroupedDesc {
    pub hidden_states: *const c_void,
    pub w13_codes: *const c_void,
    pub w13_scales: *const c_void,
    pub w13_gscales: *const f32,
    pub w13_global_scale_host: f32,
    pub w2_codes: *const c_void,
    pub w2_scales: *const c_void,
    pub w2_gscales: *const f32,
    pub w2_global_scale_host: f32,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub shared_out: *const c_void,
    pub shared_gate_logits: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub swiglu_limit: f32,
    pub layout: OnecatQuantLayout,
    pub vec4_interleaved: bool,
    pub per_expert_scale: *const f32,
    pub activation: OnecatMoeActivation,
}

impl Default for OnecatMoeNvfp4GroupedDesc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w13_codes: std::ptr::null(),
            w13_scales: std::ptr::null(),
            w13_gscales: std::ptr::null(),
            w13_global_scale_host: 1.0,
            w2_codes: std::ptr::null(),
            w2_scales: std::ptr::null(),
            w2_gscales: std::ptr::null(),
            w2_global_scale_host: 1.0,
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            shared_out: std::ptr::null(),
            shared_gate_logits: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            swiglu_limit: 0.0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
            vec4_interleaved: false,
            per_expert_scale: std::ptr::null(),
            activation: OnecatMoeActivation::ONECAT_MOE_ACT_SWIGLU,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeDenseDesc {
    pub hidden_states: *const c_void,
    pub w13_weight: *const c_void,
    pub w2_weight: *const c_void,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub swiglu_limit: f32,
    pub weight_dtype: OnecatDtype,
    pub out_fp32: bool,
}

impl Default for OnecatMoeDenseDesc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w13_weight: std::ptr::null(),
            w2_weight: std::ptr::null(),
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            swiglu_limit: 0.0,
            weight_dtype: OnecatDtype::ONECAT_DTYPE_FP16,
            out_fp32: false,
        }
    }
}

// ============================================================================
// ops_ssm.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGdnStepDesc {
    pub qkv: *const c_void,
    pub z: *const c_void,
    pub b: *const c_void,
    pub a: *const c_void,
    pub conv_weight: *const c_void,
    pub conv_bias: *const c_void,
    pub a_log: *const c_void,
    pub dt_bias: *const c_void,
    pub norm_weight: *const c_void,
    pub conv_state: *mut c_void,
    pub ssm_state: *mut c_void,
    pub state_slots: *const i32,
    pub out_state_slots: *const i32,
    pub query_start_loc: *const i32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub num_k_heads: i32,
    pub num_v_heads: i32,
    pub k_head_dim: i32,
    pub v_head_dim: i32,
    pub conv_kernel: i32,
    pub rms_eps: f32,
    pub dt_bias_fp32: bool,
    pub gemma_norm: bool,
}

impl Default for OnecatGdnStepDesc {
    fn default() -> Self {
        Self {
            qkv: std::ptr::null(),
            z: std::ptr::null(),
            b: std::ptr::null(),
            a: std::ptr::null(),
            conv_weight: std::ptr::null(),
            conv_bias: std::ptr::null(),
            a_log: std::ptr::null(),
            dt_bias: std::ptr::null(),
            norm_weight: std::ptr::null(),
            conv_state: std::ptr::null_mut(),
            ssm_state: std::ptr::null_mut(),
            state_slots: std::ptr::null(),
            out_state_slots: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_seqs: 0,
            num_tokens: 0,
            num_k_heads: 0,
            num_v_heads: 0,
            k_head_dim: 0,
            v_head_dim: 0,
            conv_kernel: 0,
            rms_eps: 0.0,
            dt_bias_fp32: false,
            gemma_norm: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGdnSplitDesc {
    pub mixed_qkvz: *const c_void,
    pub mixed_ba: *const c_void,
    pub out_qkv: *mut c_void,
    pub out_z: *mut c_void,
    pub out_b: *mut c_void,
    pub out_a: *mut c_void,
    pub num_tokens: i32,
    pub qkv_dim: i32,
    pub z_dim: i32,
    pub ba_dim: i32,
}

impl Default for OnecatGdnSplitDesc {
    fn default() -> Self {
        Self {
            mixed_qkvz: std::ptr::null(),
            mixed_ba: std::ptr::null(),
            out_qkv: std::ptr::null_mut(),
            out_z: std::ptr::null_mut(),
            out_b: std::ptr::null_mut(),
            out_a: std::ptr::null_mut(),
            num_tokens: 0,
            qkv_dim: 0,
            z_dim: 0,
            ba_dim: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSconvStepDesc {
    pub input: *const c_void,
    pub weight: *const c_void,
    pub bias: *const c_void,
    pub conv_state: *mut c_void,
    pub state_slots: *const i32,
    pub query_start_loc: *const i32,
    pub output: *mut c_void,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub channels: i32,
    pub kernel_size: i32,
    pub apply_silu: bool,
}

impl Default for OnecatSconvStepDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            weight: std::ptr::null(),
            bias: std::ptr::null(),
            conv_state: std::ptr::null_mut(),
            state_slots: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            output: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            channels: 0,
            kernel_size: 0,
            apply_silu: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGdnVerify3In1Desc {
    pub qkv_ptr: *const c_void,
    pub z_ptr: *const c_void,
    pub b_ptr: *const c_void,
    pub a_ptr: *const c_void,
    pub conv_weight: *const c_void,
    pub conv_bias: *const c_void,
    pub a_log: *const c_void,
    pub dt_bias: *const c_void,
    pub norm_weight: *const c_void,
    pub conv_state: *mut c_void,
    pub ssm_state: *mut c_void,
    pub rbuf: *mut c_void,
    pub conv_hist: *mut c_void,
    pub state_slots: *const i32,
    pub query_start_loc: *const i32,
    pub replay_lens: *const i32,
    pub rmap: *const i32,
    pub output: *mut c_void,
    pub out_k16: *mut c_void,
    pub o_f32_scratch: *mut f32,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub num_k_heads: i32,
    pub num_v_heads: i32,
    pub num_slots: i32,
    pub rbuf_nmax: i32,
    pub qkv_row_stride: i32,
    pub z_row_stride: i32,
    pub ba_row_stride: i32,
    pub rms_eps: f32,
    pub dt_bias_fp32: bool,
    pub gemma_norm: bool,
}

impl Default for OnecatGdnVerify3In1Desc {
    fn default() -> Self {
        Self {
            qkv_ptr: std::ptr::null(),
            z_ptr: std::ptr::null(),
            b_ptr: std::ptr::null(),
            a_ptr: std::ptr::null(),
            conv_weight: std::ptr::null(),
            conv_bias: std::ptr::null(),
            a_log: std::ptr::null(),
            dt_bias: std::ptr::null(),
            norm_weight: std::ptr::null(),
            conv_state: std::ptr::null_mut(),
            ssm_state: std::ptr::null_mut(),
            rbuf: std::ptr::null_mut(),
            conv_hist: std::ptr::null_mut(),
            state_slots: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            replay_lens: std::ptr::null(),
            rmap: std::ptr::null(),
            output: std::ptr::null_mut(),
            out_k16: std::ptr::null_mut(),
            o_f32_scratch: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            num_k_heads: 0,
            num_v_heads: 0,
            num_slots: 0,
            rbuf_nmax: 0,
            qkv_row_stride: 0,
            z_row_stride: 0,
            ba_row_stride: 0,
            rms_eps: 0.0,
            dt_bias_fp32: false,
            gemma_norm: false,
        }
    }
}

// ============================================================================
// ops_spec_decode.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSplit4WayDesc {
    pub src: *const c_void,
    pub out0: *mut c_void,
    pub out1: *mut c_void,
    pub out2: *mut c_void,
    pub out3: *mut c_void,
    pub num_tokens: i32,
    pub d0: i32,
    pub d1: i32,
    pub d2: i32,
    pub d3: i32,
}

impl Default for OnecatSplit4WayDesc {
    fn default() -> Self {
        Self {
            src: std::ptr::null(),
            out0: std::ptr::null_mut(),
            out1: std::ptr::null_mut(),
            out2: std::ptr::null_mut(),
            out3: std::ptr::null_mut(),
            num_tokens: 0,
            d0: 0,
            d1: 0,
            d2: 0,
            d3: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSampleDesc {
    pub logits: *const c_void,
    pub out_token_ids: *mut i32,
    pub temperatures: *const f32,
    pub top_ps: *const f32,
    pub top_ks: *const i32,
    pub seed: u64,
    pub step_offset: u64,
    pub batch_size: i32,
    pub vocab_size: i32,
    pub logits_fp32: bool,
    pub min_ps: *const f32,
    pub seeds: *const u64,
    pub out_token_logprobs: *mut f32,
    pub out_top_logprob_vals: *mut f32,
    pub out_top_logprob_ids: *mut i32,
    pub top_logprobs_n: i32,
}

impl Default for OnecatSampleDesc {
    fn default() -> Self {
        Self {
            logits: std::ptr::null(),
            out_token_ids: std::ptr::null_mut(),
            temperatures: std::ptr::null(),
            top_ps: std::ptr::null(),
            top_ks: std::ptr::null(),
            seed: 0,
            step_offset: 0,
            batch_size: 0,
            vocab_size: 0,
            logits_fp32: false,
            min_ps: std::ptr::null(),
            seeds: std::ptr::null(),
            out_token_logprobs: std::ptr::null_mut(),
            out_top_logprob_vals: std::ptr::null_mut(),
            out_top_logprob_ids: std::ptr::null_mut(),
            top_logprobs_n: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMtpPrepRoundDesc {
    pub meta: *const i32,
    pub d_token_ids: *mut i32,
    pub d_positions: *mut i32,
    pub d_slot_mapping: *mut i32,
    pub d_seq_lens: *mut i32,
    pub d_query_start_loc: *mut i32,
    pub d_state_slots: *mut i32,
    pub mtp_d_out_state_slots: *mut i32,
    pub mtp_d_token_ids: *mut i32,
    pub mtp_d_positions: *mut i32,
    pub mtp_d_slot_mapping: *mut i32,
    pub mtp_d_seq_lens: *mut i32,
    pub mtp_d_query_start_loc: *mut i32,
    pub mtp_d_draft_out: *mut i32,
    pub mtp_d_seq_hidden: *const c_void,
    pub mtp_d_seq_draft0: *const i32,
    pub mtp_d_in_hidden: *mut c_void,
    pub actual_b: i32,
    pub eff_b: i32,
    pub k: i32,
    pub hidden_size: i32,
}

impl Default for OnecatMtpPrepRoundDesc {
    fn default() -> Self {
        Self {
            meta: std::ptr::null(),
            d_token_ids: std::ptr::null_mut(),
            d_positions: std::ptr::null_mut(),
            d_slot_mapping: std::ptr::null_mut(),
            d_seq_lens: std::ptr::null_mut(),
            d_query_start_loc: std::ptr::null_mut(),
            d_state_slots: std::ptr::null_mut(),
            mtp_d_out_state_slots: std::ptr::null_mut(),
            mtp_d_token_ids: std::ptr::null_mut(),
            mtp_d_positions: std::ptr::null_mut(),
            mtp_d_slot_mapping: std::ptr::null_mut(),
            mtp_d_seq_lens: std::ptr::null_mut(),
            mtp_d_query_start_loc: std::ptr::null_mut(),
            mtp_d_draft_out: std::ptr::null_mut(),
            mtp_d_seq_hidden: std::ptr::null(),
            mtp_d_seq_draft0: std::ptr::null(),
            mtp_d_in_hidden: std::ptr::null_mut(),
            actual_b: 0,
            eff_b: 0,
            k: 0,
            hidden_size: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMtpAdvanceDesc {
    pub meta: *const i32,
    pub mtp_d_draft_next_tok: *const i32,
    pub mtp_d_token_ids: *mut i32,
    pub d_token_ids: *mut i32,
    pub mtp_d_draft_out: *mut i32,
    pub mtp_d_positions: *mut i32,
    pub mtp_d_slot_mapping: *mut i32,
    pub mtp_d_seq_lens: *mut i32,
    pub actual_b: i32,
    pub eff_b: i32,
    pub k: i32,
    pub step_s: i32,
}

impl Default for OnecatMtpAdvanceDesc {
    fn default() -> Self {
        Self {
            meta: std::ptr::null(),
            mtp_d_draft_next_tok: std::ptr::null(),
            mtp_d_token_ids: std::ptr::null_mut(),
            d_token_ids: std::ptr::null_mut(),
            mtp_d_draft_out: std::ptr::null_mut(),
            mtp_d_positions: std::ptr::null_mut(),
            mtp_d_slot_mapping: std::ptr::null_mut(),
            mtp_d_seq_lens: std::ptr::null_mut(),
            actual_b: 0,
            eff_b: 0,
            k: 0,
            step_s: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMtpCommitSyncDesc {
    pub sync_meta: *const i32,
    pub d_last_hidden: *const c_void,
    pub mtp_d_draft_next_tok: *const i32,
    pub mtp_d_seq_hidden: *mut c_void,
    pub mtp_d_seq_draft0: *mut i32,
    pub slots_offset: i32,
    pub actual_b: i32,
    pub hidden_size: i32,
}

impl Default for OnecatMtpCommitSyncDesc {
    fn default() -> Self {
        Self {
            sync_meta: std::ptr::null(),
            d_last_hidden: std::ptr::null(),
            mtp_d_draft_next_tok: std::ptr::null(),
            mtp_d_seq_hidden: std::ptr::null_mut(),
            mtp_d_seq_draft0: std::ptr::null_mut(),
            slots_offset: 0,
            actual_b: 0,
            hidden_size: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecMarkovDesc {
    pub base_logits_fp16: *const c_void,
    pub markov_embed_fp16: *const c_void,
    pub markov_head_bf16: *const c_void,
    pub prev_or_anchor_tokens: *const i32,
    pub gathered_pairs_fp32: *const f32,
    pub out_pair_fp32: *mut f32,
    pub prev_tokens_inout: *mut i32,
    pub draft_out: *mut i32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub p2p_ll_handle: *mut c_void,
    pub num_seqs: i32,
    pub tp_size: i32,
    pub block_size: i32,
    pub step: i32,
    pub local_vocab: i32,
    pub full_vocab: i32,
    pub vocab_start: i32,
    pub rank_dim: i32,
}

impl Default for OnecatSpecMarkovDesc {
    fn default() -> Self {
        Self {
            base_logits_fp16: std::ptr::null(),
            markov_embed_fp16: std::ptr::null(),
            markov_head_bf16: std::ptr::null(),
            prev_or_anchor_tokens: std::ptr::null(),
            gathered_pairs_fp32: std::ptr::null(),
            out_pair_fp32: std::ptr::null_mut(),
            prev_tokens_inout: std::ptr::null_mut(),
            draft_out: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            p2p_ll_handle: std::ptr::null_mut(),
            num_seqs: 0,
            tp_size: 0,
            block_size: 0,
            step: 0,
            local_vocab: 0,
            full_vocab: 0,
            vocab_start: 0,
            rank_dim: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatPenaltyMaskDesc {
    pub logits: *mut c_void,
    pub num_rows: i32,
    pub local_vocab_size: i32,
    pub vocab_offset: i32,
    pub full_vocab_size: i32,
    pub logits_fp32: bool,
    pub row_to_seq: *const i32,
    pub num_seqs: i32,
    pub repetition_penalties: *const f32,
    pub presence_penalties: *const f32,
    pub frequency_penalties: *const f32,
    pub hist_offsets: *const i32,
    pub hist_token_ids: *const i32,
    pub hist_token_counts: *const i32,
    pub spec_draft_tokens: *const i32,
    pub verify_k: i32,
    pub draft_row_stride: i32,
    pub draft_col_offset: i32,
    pub bias_offsets: *const i32,
    pub bias_token_ids: *const i32,
    pub bias_values: *const f32,
    pub grammar_bitmask: *const u32,
    pub row_bitmask_indices: *const i32,
    pub bitmask_words: i32,
}

impl Default for OnecatPenaltyMaskDesc {
    fn default() -> Self {
        Self {
            logits: std::ptr::null_mut(),
            num_rows: 0,
            local_vocab_size: 0,
            vocab_offset: 0,
            full_vocab_size: 0,
            logits_fp32: false,
            row_to_seq: std::ptr::null(),
            num_seqs: 0,
            repetition_penalties: std::ptr::null(),
            presence_penalties: std::ptr::null(),
            frequency_penalties: std::ptr::null(),
            hist_offsets: std::ptr::null(),
            hist_token_ids: std::ptr::null(),
            hist_token_counts: std::ptr::null(),
            spec_draft_tokens: std::ptr::null(),
            verify_k: 1,
            draft_row_stride: 0,
            draft_col_offset: 0,
            bias_offsets: std::ptr::null(),
            bias_token_ids: std::ptr::null(),
            bias_values: std::ptr::null(),
            grammar_bitmask: std::ptr::null(),
            row_bitmask_indices: std::ptr::null(),
            bitmask_words: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatLocalTopkDesc {
    pub logits: *const c_void,
    pub temperatures: *const f32,
    pub probe_token_ids: *const i32,
    pub out_topk_vals: *mut f32,
    pub out_topk_ids: *mut i32,
    pub out_local_lse: *mut f32,
    pub out_probe_vals: *mut f32,
    pub out_packed: *mut u32,
    pub num_rows: i32,
    pub local_vocab_size: i32,
    pub vocab_offset: i32,
    pub k: i32,
    pub rows_per_seq: i32,
    pub logits_fp32: bool,
}

impl Default for OnecatLocalTopkDesc {
    fn default() -> Self {
        Self {
            logits: std::ptr::null(),
            temperatures: std::ptr::null(),
            probe_token_ids: std::ptr::null(),
            out_topk_vals: std::ptr::null_mut(),
            out_topk_ids: std::ptr::null_mut(),
            out_local_lse: std::ptr::null_mut(),
            out_probe_vals: std::ptr::null_mut(),
            out_packed: std::ptr::null_mut(),
            num_rows: 0,
            local_vocab_size: 0,
            vocab_offset: 0,
            k: 64,
            rows_per_seq: 1,
            logits_fp32: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatTpMergeSampleDesc {
    pub gathered_packed: *const u32,
    pub gathered_vals: *const f32,
    pub gathered_ids: *const i32,
    pub gathered_lse: *const f32,
    pub temperatures: *const f32,
    pub top_ps: *const f32,
    pub top_ks: *const i32,
    pub min_ps: *const f32,
    pub out_token_ids: *mut i32,
    pub out_token_logprobs: *mut f32,
    pub out_top_logprob_vals: *mut f32,
    pub out_top_logprob_ids: *mut i32,
    pub out_merged_vals: *mut f32,
    pub out_merged_ids: *mut i32,
    pub out_global_lse: *mut f32,
    pub seed: u64,
    pub step_offset: u64,
    pub tp_size: i32,
    pub num_rows: i32,
    pub k: i32,
    pub top_logprobs_n: i32,
    pub seeds: *const u64,
}

impl Default for OnecatTpMergeSampleDesc {
    fn default() -> Self {
        Self {
            gathered_packed: std::ptr::null(),
            gathered_vals: std::ptr::null(),
            gathered_ids: std::ptr::null(),
            gathered_lse: std::ptr::null(),
            temperatures: std::ptr::null(),
            top_ps: std::ptr::null(),
            top_ks: std::ptr::null(),
            min_ps: std::ptr::null(),
            out_token_ids: std::ptr::null_mut(),
            out_token_logprobs: std::ptr::null_mut(),
            out_top_logprob_vals: std::ptr::null_mut(),
            out_top_logprob_ids: std::ptr::null_mut(),
            out_merged_vals: std::ptr::null_mut(),
            out_merged_ids: std::ptr::null_mut(),
            out_global_lse: std::ptr::null_mut(),
            seed: 0,
            step_offset: 0,
            tp_size: 1,
            num_rows: 0,
            k: 64,
            top_logprobs_n: 0,
            seeds: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecRejectionTopkDesc {
    pub gathered_packed: *const u32,
    pub gathered_vals: *const f32,
    pub gathered_ids: *const i32,
    pub gathered_lse: *const f32,
    pub gathered_probe_vals: *const f32,
    pub draft_tokens: *const i32,
    pub draft_probs: *const f32,
    pub temperatures: *const f32,
    pub top_ps: *const f32,
    pub top_ks: *const i32,
    pub min_ps: *const f32,
    pub out_accepted_counts: *mut i32,
    pub out_accepted_tokens: *mut i32,
    pub out_accepted_logprobs: *mut f32,
    pub seed: u64,
    pub step_offset: u64,
    pub tp_size: i32,
    pub num_seqs: i32,
    pub verify_k: i32,
    pub k: i32,
    pub draft_row_stride: i32,
    pub draft_col_offset: i32,
    pub seeds: *const u64,
}

impl Default for OnecatSpecRejectionTopkDesc {
    fn default() -> Self {
        Self {
            gathered_packed: std::ptr::null(),
            gathered_vals: std::ptr::null(),
            gathered_ids: std::ptr::null(),
            gathered_lse: std::ptr::null(),
            gathered_probe_vals: std::ptr::null(),
            draft_tokens: std::ptr::null(),
            draft_probs: std::ptr::null(),
            temperatures: std::ptr::null(),
            top_ps: std::ptr::null(),
            top_ks: std::ptr::null(),
            min_ps: std::ptr::null(),
            out_accepted_counts: std::ptr::null_mut(),
            out_accepted_tokens: std::ptr::null_mut(),
            out_accepted_logprobs: std::ptr::null_mut(),
            seed: 0,
            step_offset: 0,
            tp_size: 1,
            num_seqs: 0,
            verify_k: 1,
            k: 64,
            draft_row_stride: 0,
            draft_col_offset: 0,
            seeds: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDecodeRingAdvanceDesc {
    pub d_sampled_tokens: *const i32,
    pub d_positions: *const i32,
    pub d_seq_lens: *const i32,
    pub block_table: *const i32,
    pub d_next_token_ids: *mut i32,
    pub d_next_positions: *mut i32,
    pub d_next_seq_lens: *mut i32,
    pub d_next_slot_mapping: *mut i32,
    pub batch_size: i32,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
}

impl Default for OnecatDecodeRingAdvanceDesc {
    fn default() -> Self {
        Self {
            d_sampled_tokens: std::ptr::null(),
            d_positions: std::ptr::null(),
            d_seq_lens: std::ptr::null(),
            block_table: std::ptr::null(),
            d_next_token_ids: std::ptr::null_mut(),
            d_next_positions: std::ptr::null_mut(),
            d_next_seq_lens: std::ptr::null_mut(),
            d_next_slot_mapping: std::ptr::null_mut(),
            batch_size: 0,
            max_blocks_per_seq: 0,
            block_size: 0,
        }
    }
}

// ============================================================================
// ops_vision.h structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatVisionPatchifyDesc {
    pub src_rgb_u8: *const u8,
    pub dst_fp16: *mut c_void,
    pub num_patches: i32,
    pub patch_dim: i32,
    pub mean_r: f32,
    pub mean_g: f32,
    pub mean_b: f32,
    pub std_r: f32,
    pub std_g: f32,
    pub std_b: f32,
    pub dst_channel_first: bool,
}

impl Default for OnecatVisionPatchifyDesc {
    fn default() -> Self {
        Self {
            src_rgb_u8: std::ptr::null(),
            dst_fp16: std::ptr::null_mut(),
            num_patches: 0,
            patch_dim: 0,
            mean_r: 0.0,
            mean_g: 0.0,
            mean_b: 0.0,
            std_r: 0.0,
            std_g: 0.0,
            std_b: 0.0,
            dst_channel_first: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatVisionLayerNormDesc {
    pub input: *const c_void,
    pub residual_in: *const c_void,
    pub gamma: *const c_void,
    pub beta: *const c_void,
    pub output: *mut c_void,
    pub residual_out: *mut c_void,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub eps: f32,
}

impl Default for OnecatVisionLayerNormDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            residual_in: std::ptr::null(),
            gamma: std::ptr::null(),
            beta: std::ptr::null(),
            output: std::ptr::null_mut(),
            residual_out: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            eps: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatVisionRope2dDesc {
    pub q_inout: *mut c_void,
    pub k_inout: *mut c_void,
    pub rotary_pos_cos: *const f32,
    pub rotary_pos_sin: *const f32,
    pub total_tokens: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub neox_style: bool,
}

impl Default for OnecatVisionRope2dDesc {
    fn default() -> Self {
        Self {
            q_inout: std::ptr::null_mut(),
            k_inout: std::ptr::null_mut(),
            rotary_pos_cos: std::ptr::null(),
            rotary_pos_sin: std::ptr::null(),
            total_tokens: 0,
            num_heads: 0,
            head_dim: 0,
            neox_style: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatVisionSdpaDesc {
    pub q: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub cu_seqlens: *const i32,
    pub output: *mut c_void,
    pub total_tokens: i32,
    pub num_images: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub softmax_scale: f32,
}

impl Default for OnecatVisionSdpaDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k: std::ptr::null(),
            v: std::ptr::null(),
            cu_seqlens: std::ptr::null(),
            output: std::ptr::null_mut(),
            total_tokens: 0,
            num_images: 0,
            num_heads: 0,
            head_dim: 0,
            softmax_scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatVisionSpatialMergeDesc {
    pub input: *const c_void,
    pub output: *mut c_void,
    pub grid_hw: *const i32,
    pub cu_seqlens: *const i32,
    pub num_images: i32,
    pub num_patches: i32,
    pub hidden_size: i32,
    pub merge_size: i32,
}

impl Default for OnecatVisionSpatialMergeDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            output: std::ptr::null_mut(),
            grid_hw: std::ptr::null(),
            cu_seqlens: std::ptr::null(),
            num_images: 0,
            num_patches: 0,
            hidden_size: 0,
            merge_size: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSconvResidualDesc {
    pub input: *const c_void,
    pub weight: *const c_void,
    pub residual: *const c_void,
    pub addend: *const c_void,
    pub conv_state: *mut c_void,
    pub state_slots: *const i32,
    pub query_start_loc: *const i32,
    pub output: *mut c_void,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub channels: i32,
    pub kernel_size: i32,
    pub output_scale: f32,
}

impl Default for OnecatSconvResidualDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            weight: std::ptr::null(),
            residual: std::ptr::null(),
            addend: std::ptr::null(),
            conv_state: std::ptr::null_mut(),
            state_slots: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            output: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            channels: 0,
            kernel_size: 0,
            output_scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSconvDynamicDesc {
    pub input: *const c_void,
    pub static_weight: *const c_void,
    pub dyn_weight: *const c_void,
    pub conv_state: *mut c_void,
    pub state_slots: *const i32,
    pub query_start_loc: *const i32,
    pub output: *mut c_void,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub kernel_size: i32,
    pub output_scale: f32,
}

impl Default for OnecatSconvDynamicDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            static_weight: std::ptr::null(),
            dyn_weight: std::ptr::null(),
            conv_state: std::ptr::null_mut(),
            state_slots: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            output: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            num_heads: 0,
            head_dim: 0,
            kernel_size: 0,
            output_scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatAttnResStackDesc {
    pub stack: *const c_void,
    pub last: *const c_void,
    pub addend: *const c_void,
    pub queries_fp32: *const f32,
    pub norm_weight: *const c_void,
    pub output: *mut c_void,
    pub num_tokens: i32,
    pub num_stack: i32,
    pub num_queries: i32,
    pub hidden_size: i32,
    pub stack_stride_tokens: i32,
    pub eps: f32,
    pub norm_eps: f32,
    pub normalize_values: bool,
}

impl Default for OnecatAttnResStackDesc {
    fn default() -> Self {
        Self {
            stack: std::ptr::null(),
            last: std::ptr::null(),
            addend: std::ptr::null(),
            queries_fp32: std::ptr::null(),
            norm_weight: std::ptr::null(),
            output: std::ptr::null_mut(),
            num_tokens: 0,
            num_stack: 0,
            num_queries: 0,
            hidden_size: 0,
            stack_stride_tokens: 0,
            eps: 1e-6,
            norm_eps: 1e-6,
            normalize_values: true,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatLoopControllerDesc {
    pub dest_fp32: *const f32,
    pub msg_fp32: *const f32,
    pub gain_forget_fp32: *const f32,
    pub norm_weight: *const c_void,
    pub output_fp16: *mut c_void,
    pub num_streams: i32,
    pub num_dest_streams: i32,
    pub num_norm_streams: i32,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub eps: f32,
    pub norm_eps: f32,
}

impl Default for OnecatLoopControllerDesc {
    fn default() -> Self {
        Self {
            dest_fp32: std::ptr::null(),
            msg_fp32: std::ptr::null(),
            gain_forget_fp32: std::ptr::null(),
            norm_weight: std::ptr::null(),
            output_fp16: std::ptr::null_mut(),
            num_streams: 0,
            num_dest_streams: 0,
            num_norm_streams: 0,
            num_tokens: 0,
            hidden_size: 0,
            eps: 1e-6,
            norm_eps: 1e-6,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatQrClipScaleDesc {
    pub q_inout: *mut c_void,
    pub r_inout: *mut c_void,
    pub q_scale: *const c_void,
    pub r_scale: *const c_void,
    pub tau_fp32: *const f32,
    pub num_tokens: i32,
    pub num_q_heads: i32,
    pub head_dim: i32,
    pub d_rel: i32,
    pub qk_clip_threshold: f32,
    pub rel_clip_threshold: f32,
    pub eps: f32,
    pub q_scale_per_head_only: bool,
    pub r_scale_per_head_only: bool,
}

impl Default for OnecatQrClipScaleDesc {
    fn default() -> Self {
        Self {
            q_inout: std::ptr::null_mut(),
            r_inout: std::ptr::null_mut(),
            q_scale: std::ptr::null(),
            r_scale: std::ptr::null(),
            tau_fp32: std::ptr::null(),
            num_tokens: 0,
            num_q_heads: 0,
            head_dim: 0,
            d_rel: 0,
            qk_clip_threshold: 0.0,
            rel_clip_threshold: 0.0,
            eps: 1e-6,
            q_scale_per_head_only: false,
            r_scale_per_head_only: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatKvClipNormWriteDesc {
    pub k: *const c_void,
    pub v: *const c_void,
    pub slot_mapping: *const i32,
    pub k_cache: *mut c_void,
    pub v_cache: *mut c_void,
    pub k_scales: *mut f32,
    pub v_scales: *mut f32,
    pub num_tokens: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub block_size: i32,
    pub qk_clip_threshold: f32,
    pub eps: f32,
    pub normalize_v_no_gamma: bool,
    pub kv_codec: OnecatKvCodec,
}

impl Default for OnecatKvClipNormWriteDesc {
    fn default() -> Self {
        Self {
            k: std::ptr::null(),
            v: std::ptr::null(),
            slot_mapping: std::ptr::null(),
            k_cache: std::ptr::null_mut(),
            v_cache: std::ptr::null_mut(),
            k_scales: std::ptr::null_mut(),
            v_scales: std::ptr::null_mut(),
            num_tokens: 0,
            num_kv_heads: 0,
            head_dim: 0,
            block_size: 0,
            qk_clip_threshold: 0.0,
            eps: 1e-6,
            normalize_v_no_gamma: true,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatRelPagedAttnDesc {
    pub q: *const c_void,
    pub r: *const c_void,
    pub rel_logits_proj: *const c_void,
    pub k_cache: *const c_void,
    pub v_cache: *const c_void,
    pub k_scales: *const f32,
    pub v_scales: *const f32,
    pub block_table: *const i32,
    pub seq_lens: *const i32,
    pub query_start_loc: *const i32,
    pub gate: *const c_void,
    pub sinks: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub max_blocks_per_seq: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub d_rel: i32,
    pub rel_extent: i32,
    pub block_size: i32,
    pub sliding_window: i32,
    pub softmax_scale: f32,
    pub kv_codec: OnecatKvCodec,
}

impl Default for OnecatRelPagedAttnDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            r: std::ptr::null(),
            rel_logits_proj: std::ptr::null(),
            k_cache: std::ptr::null(),
            v_cache: std::ptr::null(),
            k_scales: std::ptr::null(),
            v_scales: std::ptr::null(),
            block_table: std::ptr::null(),
            seq_lens: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            gate: std::ptr::null(),
            sinks: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_seqs: 0,
            num_tokens: 0,
            max_q_len: 0,
            max_kv_len: 0,
            max_blocks_per_seq: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            d_rel: 0,
            rel_extent: 0,
            block_size: 0,
            sliding_window: 0,
            softmax_scale: 0.0,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDcpSlotMapDesc {
    pub virtual_slots: *const i32,
    pub phys_slots: *mut i32,
    pub num_tokens: i32,
    pub block_size: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
}

impl Default for OnecatDcpSlotMapDesc {
    fn default() -> Self {
        Self {
            virtual_slots: std::ptr::null(),
            phys_slots: std::ptr::null_mut(),
            num_tokens: 0,
            block_size: 16,
            dcp_size: 2,
            dcp_rank: 0,
            virtual_dummy_block: 0,
            phys_dummy_block: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDcpPagedLseDesc {
    pub q: *const c_void,
    pub k_cache: *const c_void,
    pub v_cache: *const c_void,
    pub k_scales: *const f32,
    pub v_scales: *const f32,
    pub block_table: *const i32,
    pub topk_pages: *const i32,
    pub seq_lens: *const i32,
    pub query_start_loc: *const i32,
    pub query_positions: *const i32,
    pub out_local: *mut c_void,
    pub lse_local: *mut f32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub peer_stride_bytes: i64,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub max_blocks_per_seq: i32,
    pub topk_num_pages: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
    pub local_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub block_size: i32,
    pub softmax_scale: f32,
    pub kv_codec: OnecatKvCodec,
    pub is_causal: bool,
}

impl Default for OnecatDcpPagedLseDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k_cache: std::ptr::null(),
            v_cache: std::ptr::null(),
            k_scales: std::ptr::null(),
            v_scales: std::ptr::null(),
            block_table: std::ptr::null(),
            topk_pages: std::ptr::null(),
            seq_lens: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            query_positions: std::ptr::null(),
            out_local: std::ptr::null_mut(),
            lse_local: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            peer_stride_bytes: 0,
            num_seqs: 0,
            num_tokens: 0,
            max_q_len: 0,
            max_kv_len: 0,
            max_blocks_per_seq: 0,
            topk_num_pages: 0,
            dcp_size: 2,
            dcp_rank: 0,
            virtual_dummy_block: 0,
            phys_dummy_block: 0,
            local_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            block_size: 16,
            softmax_scale: 0.0,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
            is_causal: true,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDcpLseCombineDesc {
    pub out_partials: *const c_void,
    pub lse_partials: *const f32,
    pub peer_out_base: *const c_void,
    pub peer_lse_base: *const f32,
    pub q_gate: *const c_void,
    pub output: *mut c_void,
    pub peer_stride_bytes: i64,
    pub num_tokens: i32,
    pub num_q_heads: i32,
    pub head_dim: i32,
    pub num_shards: i32,
}

impl Default for OnecatDcpLseCombineDesc {
    fn default() -> Self {
        Self {
            out_partials: std::ptr::null(),
            lse_partials: std::ptr::null(),
            peer_out_base: std::ptr::null(),
            peer_lse_base: std::ptr::null(),
            q_gate: std::ptr::null(),
            output: std::ptr::null_mut(),
            peer_stride_bytes: 0,
            num_tokens: 0,
            num_q_heads: 0,
            head_dim: 0,
            num_shards: 2,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaRingPrepDesc {
    pub q_inout: *mut c_void,
    pub kv_raw_fp16: *const c_void,
    pub kv_norm_w_fp16: *const c_void,
    pub kv_normed_out_fp16: *mut c_void,
    pub win_ring_fp16: *mut c_void,
    pub cos_sin_cache: *const f32,
    pub token_to_seq: *const i32,
    pub state_slots: *const i32,
    pub positions: *const i32,
    pub num_tokens: i32,
    pub num_q_heads: i32,
    pub head_dim: i32,
    pub win_ring_len: i32,
    pub max_position: i32,
    pub norm_eps: f32,
    pub direct_ring_write: i32,
}

impl Default for OnecatMlaRingPrepDesc {
    fn default() -> Self {
        Self {
            q_inout: std::ptr::null_mut(),
            kv_raw_fp16: std::ptr::null(),
            kv_norm_w_fp16: std::ptr::null(),
            kv_normed_out_fp16: std::ptr::null_mut(),
            win_ring_fp16: std::ptr::null_mut(),
            cos_sin_cache: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            state_slots: std::ptr::null(),
            positions: std::ptr::null(),
            num_tokens: 0,
            num_q_heads: 0,
            head_dim: 512,
            win_ring_len: 144,
            max_position: 0,
            norm_eps: 1e-20,
            direct_ring_write: 1,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaRingCommitDesc {
    pub kv_normed_fp16: *const c_void,
    pub win_ring_fp16: *mut c_void,
    pub query_start_loc: *const i32,
    pub state_slots: *const i32,
    pub positions: *const i32,
    pub num_seqs: i32,
    pub window_size: i32,
    pub win_ring_len: i32,
}

impl Default for OnecatMlaRingCommitDesc {
    fn default() -> Self {
        Self {
            kv_normed_fp16: std::ptr::null(),
            win_ring_fp16: std::ptr::null_mut(),
            query_start_loc: std::ptr::null(),
            state_slots: std::ptr::null(),
            positions: std::ptr::null(),
            num_seqs: 0,
            window_size: 128,
            win_ring_len: 144,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatPagedLatentInt8WriteDesc {
    pub src_fp16: *const c_void,
    pub kv_cache_i8: *mut c_void,
    pub kv_scales_fp32: *mut f32,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub positions: *const i32,
    pub num_tokens: i32,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
    pub ratio: i32,
    pub dim: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
}

impl Default for OnecatPagedLatentInt8WriteDesc {
    fn default() -> Self {
        Self {
            src_fp16: std::ptr::null(),
            kv_cache_i8: std::ptr::null_mut(),
            kv_scales_fp32: std::ptr::null_mut(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            positions: std::ptr::null(),
            num_tokens: 0,
            max_blocks_per_seq: 0,
            block_size: 16,
            ratio: 1,
            dim: 512,
            dcp_size: 1,
            dcp_rank: 0,
            virtual_dummy_block: -1,
            phys_dummy_block: -1,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaIndexInt8Desc {
    pub q_idx_fp16: *const c_void,
    pub k_idx_cache_i8: *const c_void,
    pub k_idx_scales_fp32: *const f32,
    pub q_weights_fp32: *const f32,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub positions: *const i32,
    pub cand_blocks: *const i32,
    pub out_scores_fp16: *mut c_void,
    pub out_blk_max_fp16: *mut c_void,
    pub out_owned_lb: *mut i32,
    pub out_owned_counts: *mut i32,
    pub num_seqs: i32,
    pub num_rows: i32,
    pub idx_heads: i32,
    pub page_size_comp: i32,
    pub max_blocks_per_seq: i32,
    pub max_owned_blocks: i32,
    pub ratio: i32,
    pub max_comp_len: i32,
    pub score_stride: i32,
    pub num_cand_blocks: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
    pub q_is_ag_layout: i32,
}

impl Default for OnecatMlaIndexInt8Desc {
    fn default() -> Self {
        Self {
            q_idx_fp16: std::ptr::null(),
            k_idx_cache_i8: std::ptr::null(),
            k_idx_scales_fp32: std::ptr::null(),
            q_weights_fp32: std::ptr::null(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            positions: std::ptr::null(),
            cand_blocks: std::ptr::null(),
            out_scores_fp16: std::ptr::null_mut(),
            out_blk_max_fp16: std::ptr::null_mut(),
            out_owned_lb: std::ptr::null_mut(),
            out_owned_counts: std::ptr::null_mut(),
            num_seqs: 0,
            num_rows: 0,
            idx_heads: 32,
            page_size_comp: 16,
            max_blocks_per_seq: 0,
            max_owned_blocks: 0,
            ratio: 1,
            max_comp_len: 0,
            score_stride: 0,
            num_cand_blocks: 0,
            dcp_size: 1,
            dcp_rank: 0,
            virtual_dummy_block: -1,
            phys_dummy_block: -1,
            q_is_ag_layout: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaTopkLocalDesc {
    pub scores_fp16: *const c_void,
    pub token_to_seq: *const i32,
    pub positions: *const i32,
    pub owned_lb: *const i32,
    pub owned_counts: *const i32,
    pub cand_blocks: *const i32,
    pub out_topk_i32: *mut i32,
    pub out_pairs_u64: *mut u64,
    pub num_rows: i32,
    pub score_stride: i32,
    pub max_owned_blocks: i32,
    pub page_size_comp: i32,
    pub ratio: i32,
    pub elem_group_size: i32,
    pub num_cand_blocks: i32,
    pub topk: i32,
}

impl Default for OnecatMlaTopkLocalDesc {
    fn default() -> Self {
        Self {
            scores_fp16: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            positions: std::ptr::null(),
            owned_lb: std::ptr::null(),
            owned_counts: std::ptr::null(),
            cand_blocks: std::ptr::null(),
            out_topk_i32: std::ptr::null_mut(),
            out_pairs_u64: std::ptr::null_mut(),
            num_rows: 0,
            score_stride: 0,
            max_owned_blocks: 0,
            page_size_comp: 16,
            ratio: 1,
            elem_group_size: 1,
            num_cand_blocks: 0,
            topk: 512,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaTopkMergeDesc {
    pub gathered_pairs_u64: *const u64,
    pub out_topk_i32: *mut i32,
    pub num_rows: i32,
    pub dcp_size: i32,
    pub topk: i32,
    pub sort_ascending: i32,
}

impl Default for OnecatMlaTopkMergeDesc {
    fn default() -> Self {
        Self {
            gathered_pairs_u64: std::ptr::null(),
            out_topk_i32: std::ptr::null_mut(),
            num_rows: 0,
            dcp_size: 4,
            topk: 512,
            sort_ascending: 1,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaDcpInt8AttnDesc {
    pub q_fp16: *const c_void,
    pub win_ring_fp16: *const c_void,
    pub kv_normed_fp16: *const c_void,
    pub comp_cache_i8: *const c_void,
    pub comp_scales_fp32: *const f32,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub query_start_loc: *const i32,
    pub state_slots: *const i32,
    pub positions: *const i32,
    pub topk_indices: *const i32,
    pub out_local_fp16: *mut c_void,
    pub lse_local_fp32: *mut f32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub peer_stride_bytes: i64,
    pub num_tokens: i32,
    pub token_offset: i32,
    pub local_q_heads: i32,
    pub head_dim: i32,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
    pub ratio: i32,
    pub window_size: i32,
    pub win_ring_len: i32,
    pub topk: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
    pub softmax_scale: f32,
}

impl Default for OnecatMlaDcpInt8AttnDesc {
    fn default() -> Self {
        Self {
            q_fp16: std::ptr::null(),
            win_ring_fp16: std::ptr::null(),
            kv_normed_fp16: std::ptr::null(),
            comp_cache_i8: std::ptr::null(),
            comp_scales_fp32: std::ptr::null(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            state_slots: std::ptr::null(),
            positions: std::ptr::null(),
            topk_indices: std::ptr::null(),
            out_local_fp16: std::ptr::null_mut(),
            lse_local_fp32: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            peer_stride_bytes: 0,
            num_tokens: 0,
            token_offset: 0,
            local_q_heads: 16,
            head_dim: 512,
            max_blocks_per_seq: 0,
            block_size: 16,
            ratio: 0,
            window_size: 128,
            win_ring_len: 144,
            topk: 512,
            dcp_size: 1,
            dcp_rank: 0,
            virtual_dummy_block: -1,
            phys_dummy_block: -1,
            softmax_scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMlaDcpCombineDesc {
    pub out_partials_fp16: *const c_void,
    pub lse_partials_fp32: *const f32,
    pub attn_sink_fp32: *const f32,
    pub cos_sin_cache: *const f32,
    pub positions: *const i32,
    pub out_fp16: *mut c_void,
    pub peer_stride_bytes: i64,
    pub num_tokens: i32,
    pub num_q_heads: i32,
    pub head_dim: i32,
    pub num_shards: i32,
    pub max_position: i32,
    pub group2_layout: i32,
    pub out_group_stride_tokens: i32,
    pub out_token_offset: i32,
}

impl Default for OnecatMlaDcpCombineDesc {
    fn default() -> Self {
        Self {
            out_partials_fp16: std::ptr::null(),
            lse_partials_fp32: std::ptr::null(),
            attn_sink_fp32: std::ptr::null(),
            cos_sin_cache: std::ptr::null(),
            positions: std::ptr::null(),
            out_fp16: std::ptr::null_mut(),
            peer_stride_bytes: 0,
            num_tokens: 0,
            num_q_heads: 16,
            head_dim: 512,
            num_shards: 1,
            max_position: 0,
            group2_layout: 1,
            out_group_stride_tokens: 0,
            out_token_offset: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDcpTokenSparseMqaDesc {
    pub q: *const c_void,
    pub k_cache: *const c_void,
    pub v_cache: *const c_void,
    pub k_scales: *const f32,
    pub v_scales: *const f32,
    pub block_table: *const i32,
    pub topk_tokens: *const i32,
    pub token_to_seq: *const i32,
    pub seq_lens: *const i32,
    pub query_positions: *const i32,
    pub out_local: *mut c_void,
    pub lse_local: *mut f32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub peer_stride_bytes: i64,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub top_k: i32,
    pub topk_stride: i32,
    pub max_blocks_per_seq: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub block_size: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
    pub q_is_ag_layout: i32,
    pub softmax_scale: f32,
    pub kv_codec: OnecatKvCodec,
}

impl Default for OnecatDcpTokenSparseMqaDesc {
    fn default() -> Self {
        Self {
            q: std::ptr::null(),
            k_cache: std::ptr::null(),
            v_cache: std::ptr::null(),
            k_scales: std::ptr::null(),
            v_scales: std::ptr::null(),
            block_table: std::ptr::null(),
            topk_tokens: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            seq_lens: std::ptr::null(),
            query_positions: std::ptr::null(),
            out_local: std::ptr::null_mut(),
            lse_local: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            peer_stride_bytes: 0,
            num_seqs: 0,
            num_tokens: 0,
            max_q_len: 0,
            top_k: 0,
            topk_stride: 0,
            max_blocks_per_seq: 0,
            num_q_heads: 0,
            num_kv_heads: 1,
            head_dim: 256,
            block_size: 16,
            dcp_size: 1,
            dcp_rank: 0,
            virtual_dummy_block: -1,
            phys_dummy_block: -1,
            q_is_ag_layout: 0,
            softmax_scale: 0.0,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGdpStepDesc {
    pub qkv_raw: *const c_void,
    pub gate_z: *const c_void,
    pub decay_raw: *const c_void,
    pub beta_raw: *const c_void,
    pub conv_weight: *const c_void,
    pub conv_bias: *const c_void,
    pub a_log: *const c_void,
    pub dt_bias: *const c_void,
    pub o_norm_weight: *const c_void,
    pub conv_state: *mut c_void,
    pub ssm_state: *mut c_void,
    pub state_slots: *const i32,
    pub out_state_slots: *const i32,
    pub query_start_loc: *const i32,
    pub qkv_conv_scratch: *mut c_void,
    pub o_f32_scratch: *mut f32,
    pub output: *mut c_void,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub num_k_heads: i32,
    pub num_v_heads: i32,
    pub k_head_dim: i32,
    pub v_head_dim: i32,
    pub householder_rank: i32,
    pub conv_kernel: i32,
    pub qkv_row_stride: i32,
    pub z_row_stride: i32,
    pub decay_row_stride: i32,
    pub beta_row_stride: i32,
    pub out_row_stride: i32,
    pub rms_eps: f32,
    pub qk_l2_eps: f32,
    pub decay_lower_bound: f32,
    pub dt_bias_fp32: bool,
    pub norm_before_gate: bool,
    pub per_channel_norm_weight: bool,
}

impl Default for OnecatGdpStepDesc {
    fn default() -> Self {
        Self {
            qkv_raw: std::ptr::null(),
            gate_z: std::ptr::null(),
            decay_raw: std::ptr::null(),
            beta_raw: std::ptr::null(),
            conv_weight: std::ptr::null(),
            conv_bias: std::ptr::null(),
            a_log: std::ptr::null(),
            dt_bias: std::ptr::null(),
            o_norm_weight: std::ptr::null(),
            conv_state: std::ptr::null_mut(),
            ssm_state: std::ptr::null_mut(),
            state_slots: std::ptr::null(),
            out_state_slots: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            qkv_conv_scratch: std::ptr::null_mut(),
            o_f32_scratch: std::ptr::null_mut(),
            output: std::ptr::null_mut(),
            num_seqs: 0,
            num_tokens: 0,
            num_k_heads: 0,
            num_v_heads: 0,
            k_head_dim: 128,
            v_head_dim: 64,
            householder_rank: 3,
            conv_kernel: 4,
            qkv_row_stride: 0,
            z_row_stride: 0,
            decay_row_stride: 0,
            beta_row_stride: 0,
            out_row_stride: 0,
            rms_eps: 1e-5,
            qk_l2_eps: 1e-6,
            decay_lower_bound: 0.0,
            dt_bias_fp32: true,
            norm_before_gate: false,
            per_channel_norm_weight: true,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatWideResDesc {
    pub streams_in: *const c_void,
    pub streams_out: *mut c_void,
    pub update: *const c_void,
    pub extra_update: *const c_void,
    pub write_logit: *const f32,
    pub retention_logit: *const f32,
    pub read_logit1: *const f32,
    pub norm_weight1: *const c_void,
    pub out1: *mut c_void,
    pub read_logit2: *const f32,
    pub norm_weight2: *const c_void,
    pub out2: *mut c_void,
    pub num_tokens: i32,
    pub num_streams: i32,
    pub hidden_size: i32,
    pub max_forget: f32,
    pub eps1: f32,
    pub eps2: f32,
}

impl Default for OnecatWideResDesc {
    fn default() -> Self {
        Self {
            streams_in: std::ptr::null(),
            streams_out: std::ptr::null_mut(),
            update: std::ptr::null(),
            extra_update: std::ptr::null(),
            write_logit: std::ptr::null(),
            retention_logit: std::ptr::null(),
            read_logit1: std::ptr::null(),
            norm_weight1: std::ptr::null(),
            out1: std::ptr::null_mut(),
            read_logit2: std::ptr::null(),
            norm_weight2: std::ptr::null(),
            out2: std::ptr::null_mut(),
            num_tokens: 0,
            num_streams: 3,
            hidden_size: 0,
            max_forget: 0.1,
            eps1: 1e-5,
            eps2: 1e-5,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeSigmoidTopkDesc {
    pub hidden_fp16: *const c_void,
    pub gate_weight_fp16: *const c_void,
    pub logits_fp32: *const f32,
    pub router_biases: *const f32,
    pub logits_scratch: *mut f32,
    pub out_topk_ids: *mut i32,
    pub out_topk_weights: *mut f32,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub routed_scale: f32,
    pub bias_on_logits: bool,
}

impl Default for OnecatMoeSigmoidTopkDesc {
    fn default() -> Self {
        Self {
            hidden_fp16: std::ptr::null(),
            gate_weight_fp16: std::ptr::null(),
            logits_fp32: std::ptr::null(),
            router_biases: std::ptr::null(),
            logits_scratch: std::ptr::null_mut(),
            out_topk_ids: std::ptr::null_mut(),
            out_topk_weights: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            num_experts: 0,
            top_k: 0,
            routed_scale: 1.0,
            bias_on_logits: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatLayerNormDesc {
    pub input: *const c_void,
    pub weight: *const c_void,
    pub bias: *const c_void,
    pub output: *mut c_void,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub eps: f32,
}

impl Default for OnecatLayerNormDesc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            weight: std::ptr::null(),
            bias: std::ptr::null(),
            output: std::ptr::null_mut(),
            num_tokens: 0,
            hidden_size: 0,
            eps: 1e-6,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDsaIndexerPrepDesc {
    pub k_raw_fp16: *const c_void,
    pub k_norm_weight_fp16: *const c_void,
    pub k_norm_bias_fp16: *const c_void,
    pub weights_raw_fp16: *const c_void,
    pub k_cache_i8: *mut c_void,
    pub k_scales_fp32: *mut f32,
    pub q_weights_out_fp32: *mut f32,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub positions: *const i32,
    pub num_tokens: i32,
    pub idx_heads: i32,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
    pub norm_eps: f32,
    pub weights_scale: f32,
}

impl Default for OnecatDsaIndexerPrepDesc {
    fn default() -> Self {
        Self {
            k_raw_fp16: std::ptr::null(),
            k_norm_weight_fp16: std::ptr::null(),
            k_norm_bias_fp16: std::ptr::null(),
            weights_raw_fp16: std::ptr::null(),
            k_cache_i8: std::ptr::null_mut(),
            k_scales_fp32: std::ptr::null_mut(),
            q_weights_out_fp32: std::ptr::null_mut(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            positions: std::ptr::null(),
            num_tokens: 0,
            idx_heads: 4,
            max_blocks_per_seq: 0,
            block_size: 16,
            dcp_size: 1,
            dcp_rank: 0,
            virtual_dummy_block: -1,
            phys_dummy_block: -1,
            norm_eps: 1e-6,
            weights_scale: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatDcpMqaKvWriteDesc {
    pub k_src_fp16: *const c_void,
    pub v_src_fp16: *const c_void,
    pub k_cache: *mut c_void,
    pub v_cache: *mut c_void,
    pub k_scales: *mut f32,
    pub v_scales: *mut f32,
    pub block_table: *const i32,
    pub token_to_seq: *const i32,
    pub positions: *const i32,
    pub num_tokens: i32,
    pub k_row_stride: i32,
    pub v_row_stride: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
    pub kv_codec: i32,
    pub fp8_amax_floor: f32,
}

impl Default for OnecatDcpMqaKvWriteDesc {
    fn default() -> Self {
        Self {
            k_src_fp16: std::ptr::null(),
            v_src_fp16: std::ptr::null(),
            k_cache: std::ptr::null_mut(),
            v_cache: std::ptr::null_mut(),
            k_scales: std::ptr::null_mut(),
            v_scales: std::ptr::null_mut(),
            block_table: std::ptr::null(),
            token_to_seq: std::ptr::null(),
            positions: std::ptr::null(),
            num_tokens: 0,
            k_row_stride: 0,
            v_row_stride: 0,
            num_kv_heads: 1,
            head_dim: 256,
            max_blocks_per_seq: 0,
            block_size: 16,
            dcp_size: 1,
            dcp_rank: 0,
            virtual_dummy_block: -1,
            phys_dummy_block: -1,
            kv_codec: 0,
            fp8_amax_floor: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatKvBlockTransferDesc {
    pub cache_bytes: *mut c_void,
    pub linear_bytes: *mut c_void,
    pub phys_blocks: *const i32,
    pub num_blocks: i32,
    pub bytes_per_block: i32,
    pub is_scatter: i32,
}

impl Default for OnecatKvBlockTransferDesc {
    fn default() -> Self {
        Self {
            cache_bytes: std::ptr::null_mut(),
            linear_bytes: std::ptr::null_mut(),
            phys_blocks: std::ptr::null(),
            num_blocks: 0,
            bytes_per_block: 0,
            is_scatter: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeNvfp4SoftcapDesc {
    pub hidden_states: *const c_void,
    pub w13_codes: *const c_void,
    pub w13_scales: *const c_void,
    pub w13_gscales: *const f32,
    pub w13_global_scale_host: f32,
    pub w2_codes: *const c_void,
    pub w2_scales: *const c_void,
    pub w2_gscales: *const f32,
    pub w2_global_scale_host: f32,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub layout: OnecatQuantLayout,
}

impl Default for OnecatMoeNvfp4SoftcapDesc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w13_codes: std::ptr::null(),
            w13_scales: std::ptr::null(),
            w13_gscales: std::ptr::null(),
            w13_global_scale_host: 1.0,
            w2_codes: std::ptr::null(),
            w2_scales: std::ptr::null(),
            w2_gscales: std::ptr::null(),
            w2_global_scale_host: 1.0,
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            gate_softcap: 0.0,
            up_softcap: 0.0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeDenseSoftcapDesc {
    pub hidden_states: *const c_void,
    pub w13_weight: *const c_void,
    pub w2_weight: *const c_void,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub weight_dtype: OnecatDtype,
    pub out_fp32: bool,
}

impl Default for OnecatMoeDenseSoftcapDesc {
    fn default() -> Self {
        Self {
            hidden_states: std::ptr::null(),
            w13_weight: std::ptr::null(),
            w2_weight: std::ptr::null(),
            expert_ids: std::ptr::null(),
            expert_weights: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_size: 0,
            intermediate_size: 0,
            gate_softcap: 0.0,
            up_softcap: 0.0,
            weight_dtype: OnecatDtype::ONECAT_DTYPE_FP16,
            out_fp32: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatLogitSoftcapDesc {
    pub logits: *mut c_void,
    pub num_rows: i32,
    pub local_vocab_size: i32,
    pub vocab_offset: i32,
    pub unpadded_vocab_size: i32,
    pub softcap: f32,
    pub logits_fp32: bool,
}

impl Default for OnecatLogitSoftcapDesc {
    fn default() -> Self {
        Self {
            logits: std::ptr::null_mut(),
            num_rows: 0,
            local_vocab_size: 0,
            vocab_offset: 0,
            unpadded_vocab_size: 0,
            softcap: 0.0,
            logits_fp32: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecMixRmsNormDesc {
    pub taps: *const c_void,
    pub row_indices: *const i32,
    pub alpha_fp32: *const f32,
    pub norm_weight: *const c_void,
    pub output: *mut c_void,
    pub num_rows: i32,
    pub num_taps: i32,
    pub tap_stride_tokens: i32,
    pub hidden_size: i32,
    pub eps: f32,
}

impl Default for OnecatSpecMixRmsNormDesc {
    fn default() -> Self {
        Self {
            taps: std::ptr::null(),
            row_indices: std::ptr::null(),
            alpha_fp32: std::ptr::null(),
            norm_weight: std::ptr::null(),
            output: std::ptr::null_mut(),
            num_rows: 0,
            num_taps: 0,
            tap_stride_tokens: 0,
            hidden_size: 0,
            eps: 1e-6,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatSpecRnnMarkovDesc {
    pub ctx_fp32: *const f32,
    pub w_state_fp16: *const c_void,
    pub markov_w1_fp16: *const c_void,
    pub prev_tokens: *const i32,
    pub state_inout_fp32: *mut f32,
    pub latent_out_fp16: *mut c_void,
    pub base_logits: *const c_void,
    pub fold_weight_fp16: *const c_void,
    pub fold_bias_fp32: *const f32,
    pub out_max_vals: *mut f32,
    pub out_max_ids: *mut i32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub num_seqs: i32,
    pub rank_dim: i32,
    pub local_vocab_size: i32,
    pub vocab_offset: i32,
    pub unpadded_vocab_size: i32,
    pub base_row_stride: i32,
    pub softcap: f32,
    pub base_logits_fp32: bool,
}

impl Default for OnecatSpecRnnMarkovDesc {
    fn default() -> Self {
        Self {
            ctx_fp32: std::ptr::null(),
            w_state_fp16: std::ptr::null(),
            markov_w1_fp16: std::ptr::null(),
            prev_tokens: std::ptr::null(),
            state_inout_fp32: std::ptr::null_mut(),
            latent_out_fp16: std::ptr::null_mut(),
            base_logits: std::ptr::null(),
            fold_weight_fp16: std::ptr::null(),
            fold_bias_fp32: std::ptr::null(),
            out_max_vals: std::ptr::null_mut(),
            out_max_ids: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            num_seqs: 0,
            rank_dim: 0,
            local_vocab_size: 0,
            vocab_offset: 0,
            unpadded_vocab_size: 0,
            base_row_stride: 0,
            softcap: 0.0,
            base_logits_fp32: false,
        }
    }
}

// ============================================================================
// C ABI Functions (1:1 exact match with csrc/sm70/include/onecat/*.h)
// ============================================================================

unsafe extern "C" {

    // --- types.h ---
    pub fn onecat_abi_version() -> u32;
    pub fn onecat_last_error() -> *const c_char;
    pub fn onecat_clear_error();

    // --- runtime.h ---
    pub fn onecat_query_backend_info(out: *mut OnecatBackendInfo) -> OnecatStatus;
    pub fn onecat_device_count(out_count: *mut i32) -> OnecatStatus;
    pub fn onecat_device_query(device_id: i32, out_info: *mut OnecatDeviceInfo) -> OnecatStatus;
    pub fn onecat_device_pci_bus_id(device_id: i32, out: *mut c_char, len: i32) -> OnecatStatus;
    pub fn onecat_session_create(device_id: i32, out_sess: *mut OnecatSession) -> OnecatStatus;
    pub fn onecat_session_destroy(sess: OnecatSession);
    pub fn onecat_session_device_id(sess: OnecatSession) -> i32;
    pub fn onecat_session_compute_stream(sess: OnecatSession) -> OnecatStream;
    pub fn onecat_session_copy_stream(sess: OnecatSession) -> OnecatStream;
    pub fn onecat_session_comm_stream(sess: OnecatSession) -> OnecatStream;
    pub fn onecat_session_bind_thread(sess: OnecatSession) -> OnecatStatus;
    pub fn onecat_session_sync(sess: OnecatSession) -> OnecatStatus;
    pub fn onecat_stream_create(
        sess: OnecatSession,
        high_priority: i32,
        out_stream: *mut OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_stream_destroy(stream: OnecatStream);
    pub fn onecat_stream_sync(stream: OnecatStream) -> OnecatStatus;
    pub fn onecat_event_create(
        sess: OnecatSession,
        enable_timing: bool,
        out_event: *mut OnecatEvent,
    ) -> OnecatStatus;
    pub fn onecat_event_destroy(event: OnecatEvent);
    pub fn onecat_event_record(event: OnecatEvent, stream: OnecatStream) -> OnecatStatus;
    pub fn onecat_stream_wait_event(stream: OnecatStream, event: OnecatEvent) -> OnecatStatus;
    pub fn onecat_event_sync(event: OnecatEvent) -> OnecatStatus;
    pub fn onecat_event_query(event: OnecatEvent, out_ready: *mut bool) -> OnecatStatus;
    pub fn onecat_event_elapsed_us(
        start: OnecatEvent,
        end: OnecatEvent,
        out_us: *mut f32,
    ) -> OnecatStatus;
    pub fn onecat_vram_alloc(
        sess: OnecatSession,
        nbytes: usize,
        out_ptr: *mut *mut c_void,
    ) -> OnecatStatus;
    pub fn onecat_vram_free(sess: OnecatSession, ptr: *mut c_void);
    pub fn onecat_memcpy_h2d_async(
        dst_dev: *mut c_void,
        src_host: *const c_void,
        nbytes: usize,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_memcpy_d2h_async(
        dst_host: *mut c_void,
        src_dev: *const c_void,
        nbytes: usize,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_memcpy_d2d_async(
        dst_dev: *mut c_void,
        src_dev: *const c_void,
        nbytes: usize,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_memset_async(
        dst_dev: *mut c_void,
        value: i32,
        nbytes: usize,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_vram_pool_create(
        sess: OnecatSession,
        capacity_bytes: usize,
        out_pool: *mut OnecatVramPool,
    ) -> OnecatStatus;
    pub fn onecat_vram_pool_destroy(pool: OnecatVramPool);
    pub fn onecat_vram_pool_alloc(
        pool: OnecatVramPool,
        nbytes: usize,
        alignment: usize,
        out_ptr: *mut *mut c_void,
    ) -> OnecatStatus;
    pub fn onecat_vram_pool_free(pool: OnecatVramPool, ptr: *mut c_void) -> OnecatStatus;
    pub fn onecat_vram_pool_reset(pool: OnecatVramPool) -> OnecatStatus;
    pub fn onecat_vram_pool_stats(
        pool: OnecatVramPool,
        out_stats: *mut OnecatVramPoolStats,
    ) -> OnecatStatus;
    pub fn onecat_pinned_ring_create(
        sess: OnecatSession,
        num_slots: u32,
        slot_bytes: usize,
        out_ring: *mut OnecatPinnedRing,
    ) -> OnecatStatus;
    pub fn onecat_pinned_ring_destroy(ring: OnecatPinnedRing);
    pub fn onecat_pinned_ring_acquire(
        ring: OnecatPinnedRing,
        out_slot_idx: *mut u32,
        out_host_ptr: *mut *mut c_void,
    ) -> OnecatStatus;
    pub fn onecat_pinned_ring_submit_h2d(
        ring: OnecatPinnedRing,
        slot_idx: u32,
        dst_dev: *mut c_void,
        nbytes: usize,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_pinned_ring_sync_all(ring: OnecatPinnedRing) -> OnecatStatus;
    pub fn onecat_pinned_alloc(out_ptr: *mut *mut c_void, bytes: usize) -> OnecatStatus;
    pub fn onecat_pinned_alloc_mapped(
        out_host: *mut *mut c_void,
        out_dev: *mut *mut c_void,
        bytes: usize,
    ) -> OnecatStatus;
    pub fn onecat_pinned_free(ptr: *mut c_void) -> OnecatStatus;
    pub fn onecat_graph_cache_create(
        sess: OnecatSession,
        out_cache: *mut OnecatGraphCache,
    ) -> OnecatStatus;
    pub fn onecat_graph_cache_destroy(cache: OnecatGraphCache);
    pub fn onecat_graph_begin_capture(
        cache: OnecatGraphCache,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_graph_end_capture(
        cache: OnecatGraphCache,
        bucket_key: u64,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_graph_has(cache: OnecatGraphCache, bucket_key: u64) -> bool;
    pub fn onecat_graph_launch(
        cache: OnecatGraphCache,
        bucket_key: u64,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_graph_count(cache: OnecatGraphCache) -> u32;
    pub fn onecat_abort_create(
        shm_name: *const c_char,
        rank: u32,
        world_size: u32,
        out_coord: *mut OnecatAbortCoord,
    ) -> OnecatStatus;
    pub fn onecat_abort_destroy(coord: OnecatAbortCoord);
    pub fn onecat_abort_heartbeat(coord: OnecatAbortCoord);
    pub fn onecat_abort_trigger(coord: OnecatAbortCoord, reason_code: i32);
    pub fn onecat_abort_is_triggered(coord: OnecatAbortCoord) -> bool;
    pub fn onecat_abort_check_peers(coord: OnecatAbortCoord, timeout_ms: u64) -> bool;
    pub fn onecat_sm_partition_supported(
        device_id: i32,
        out_driver_version: *mut i32,
        out_min_sm_granularity: *mut i32,
        out_supported: *mut bool,
    ) -> OnecatStatus;
    pub fn onecat_sm_partition_create(
        sess: OnecatSession,
        requested_sms: i32,
        out_part: *mut OnecatSmPartition,
    ) -> OnecatStatus;
    pub fn onecat_sm_partition_create_pair(
        sess: OnecatSession,
        primary_sms: i32,
        out_primary: *mut OnecatSmPartition,
        out_remainder: *mut OnecatSmPartition,
    ) -> OnecatStatus;
    pub fn onecat_sm_partition_destroy(part: OnecatSmPartition);
    pub fn onecat_sm_partition_stream(part: OnecatSmPartition) -> OnecatStream;
    pub fn onecat_sm_partition_query(
        part: OnecatSmPartition,
        out_info: *mut OnecatSmPartitionInfo,
    ) -> OnecatStatus;
    pub fn onecat_abi_layout_table(out_count: *mut usize) -> *const OnecatAbiLayoutEntry;

    // --- comm.h ---
    pub fn onecat_comm_get_nccl_unique_id(out_id: *mut u8) -> OnecatStatus;
    pub fn onecat_comm_create(
        sess: OnecatSession,
        rank: i32,
        world_size: i32,
        local_rank: i32,
        local_world_size: i32,
        unique_id_128b: *const u8,
        ipc_shm_prefix: *const c_char,
        out_comm: *mut OnecatComm,
    ) -> OnecatStatus;
    pub fn onecat_comm_create_local_p2p(
        sessions: *const OnecatSession,
        world_size: i32,
        out_comms: *mut OnecatComm,
    ) -> OnecatStatus;
    pub fn onecat_comm_destroy(comm: OnecatComm);
    pub fn onecat_comm_rank(comm: OnecatComm) -> i32;
    pub fn onecat_comm_world_size(comm: OnecatComm) -> i32;
    pub fn onecat_comm_has_nvlink_p2p(comm: OnecatComm) -> bool;
    pub fn onecat_comm_all_reduce(
        comm: OnecatComm,
        send_buf: *const c_void,
        recv_buf: *mut c_void,
        count: usize,
        dtype: OnecatDtype,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_broadcast(
        comm: OnecatComm,
        buf: *mut c_void,
        nbytes: usize,
        root_rank: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_all_gather(
        comm: OnecatComm,
        send_buf: *const c_void,
        recv_buf: *mut c_void,
        send_count: usize,
        dtype: OnecatDtype,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_all_to_all(
        comm: OnecatComm,
        send_buf: *const c_void,
        recv_buf: *mut c_void,
        slice_count: usize,
        dtype: OnecatDtype,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_pair_exchange(
        comm: OnecatComm,
        send_buf: *const c_void,
        recv_buf: *mut c_void,
        self_dst: *mut c_void,
        nbytes: usize,
        peer_rank: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_send(
        comm: OnecatComm,
        buf: *const c_void,
        nbytes: usize,
        peer_rank: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_recv(
        comm: OnecatComm,
        buf: *mut c_void,
        nbytes: usize,
        peer_rank: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_all_reduce_rms_norm_fp16(
        comm: OnecatComm,
        desc: *const OnecatCommRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_barrier(comm: OnecatComm, stream: OnecatStream) -> OnecatStatus;
    pub fn onecat_comm_get_direct_push_mailbox(
        comm: OnecatComm,
        out_slot0_peers: *mut *mut c_void,
        out_slot1_peers: *mut *mut c_void,
        out_push_gen: *mut *mut u32,
        out_world_size: *mut i32,
        out_rank: *mut i32,
        out_max_elems: *mut i64,
    ) -> OnecatStatus;
    pub fn onecat_comm_1stage_push_rms_norm_fp16(
        comm: OnecatComm,
        desc: *const OnecatCommRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_prefill_push_rs_rms_norm_ag_fp16(
        comm: OnecatComm,
        desc: *const OnecatCommRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(
        comm: OnecatComm,
        desc: *const OnecatCommRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_1stage_push_wide_res_rmsnorm_fp16(
        comm: OnecatComm,
        desc: *const OnecatCommWideResDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(
        comm: OnecatComm,
        desc: *const OnecatCommWideResDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(
        comm: OnecatComm,
        desc: *const OnecatCommMoeRouteSumRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_top1x_argmax(
        comm: OnecatComm,
        local_packed: *const c_void,
        out_ids: *mut i32,
        num_rows: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_p2p_ll_init(comm: OnecatComm, out_handle: *mut *mut c_void) -> OnecatStatus;
    pub fn onecat_p2p_ll_release(handle: *mut c_void);
    pub fn onecat_p2p_ll_get_bufs(handle: *mut c_void, out_bufs: *mut c_void) -> OnecatStatus;
    pub fn onecat_p2p_ll_top1x(
        handle: *mut c_void,
        local_vals_or_packed: *const c_void,
        local_ids: *const i32,
        out_ids: *mut i32,
        out_gather_packed: *mut c_void,
        num_rows: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_p2p_ll_ar_conv_rmsnorm(
        handle: *mut c_void,
        desc: *const OnecatP2pArConvRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;

    // --- ops_gemm.h ---
    pub fn onecat_gemm_fp16(
        sess: OnecatSession,
        desc: *const OnecatGemmFp16Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_nvfp4(
        sess: OnecatSession,
        desc: *const OnecatGemmNvfp4Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_repack_nvfp4_to_qpn2(
        sess: OnecatSession,
        raw_codes: *const c_void,
        raw_scales: *const c_void,
        out_qpn2_codes: *mut c_void,
        out_qpn2_scales: *mut c_void,
        n: i32,
        k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_dequant_nvfp4_to_fp16(
        sess: OnecatSession,
        desc: *const OnecatDequantNvfp4Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_fp8(
        sess: OnecatSession,
        desc: *const OnecatGemmFp8Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_fp8_grouped2_sm70(
        sess: OnecatSession,
        desc: *const OnecatGemmFp8Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_fp16_absmax(
        data: *const c_void,
        numel: i64,
        dev_out_max: *mut f32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_quantize_fp16_to_nvfp4_raw(
        desc: *const OnecatQuantizeNvfp4Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gather_rows_fp16(
        src: *const c_void,
        indices: *const i32,
        dst: *mut c_void,
        num_seqs: i32,
        stride_rows: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_remap_ids_i32(
        ids: *mut i32,
        vocab_map: *const i32,
        count: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_quantize_fp16_to_int8_g128_bounded(
        w_fp16: *const c_void,
        w_i8: *mut c_void,
        s_g128_fp16: *mut c_void,
        e_row_l2: *mut f32,
        n: i32,
        k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_bounded_int8_lm_head_phase1(
        desc: *const OnecatBoundedLmHeadDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_bounded_int8_lm_head_phase2(
        desc: *const OnecatBoundedLmHeadDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_nvfp4_gemm_qpn2_ex(
        sess: OnecatSession,
        desc: *const OnecatNvfp4Qpn2ExDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_nvfp4_gemm_direct_push(
        sess: OnecatSession,
        desc: *const OnecatNvfp4DirectPushDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_fp16_hmma_sm70(
        sess: OnecatSession,
        desc: *const OnecatGemmFp16HmmaDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_fp16_multi5_sm70(
        desc: *const OnecatGemmFp16MultiDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_fp16_pack_m8_concat(
        srcs: *const *const c_void,
        n_list: *const i32,
        num_srcs: i32,
        dst_packed: *mut c_void,
        k: i32,
        tile: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_fp16_m8_packed(
        desc: *const OnecatGemmFp16M8PackedDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_fp16_m8_packed_split(
        desc: *const OnecatGemmFp16M8PackedDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_nvfp4_gemm_qkvz_ba_m8(
        sess: OnecatSession,
        desc: *const OnecatNvfp4QkvzBaDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_nvfp4_gemm_qpn2_split4(
        sess: OnecatSession,
        desc: *const OnecatNvfp4Qpn2Split4Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_nvfp4_gemm_qpn2_m1_argmax_remap(
        sess: OnecatSession,
        desc: *const OnecatNvfp4ArgmaxRemapDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_int8_qpn8_quant_pack_fp16(
        srcs: *const *const c_void,
        n_list: *const i32,
        num_srcs: i32,
        dst_codes: *mut c_void,
        dst_scales_f16: *mut c_void,
        k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_int8_qpn8_sm70(
        desc: *const OnecatGemmInt8Qpn8Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_int4_qpn4_sm70(
        desc: *const OnecatGemmInt8Qpn8Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_lm_head_int8_qpn8_argmax_sm70(
        desc: *const OnecatLmHeadQpnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_lm_head_int8_qpn8_certify_fp16_sm70(
        desc: *const OnecatLmHeadQpnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_int4_qpn4_quant_pack_fp16(
        src_fp16: *const c_void,
        dst_codes: *mut c_void,
        dst_scales_f16: *mut c_void,
        n: i32,
        k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_lm_head_int4_qpn4_argmax_sm70(
        desc: *const OnecatLmHeadQpnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_lm_head_int4_qpn4_hot_argmax_sm70(
        desc: *const OnecatLmHeadQpnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_lm_head_int8_qpn8_hot_argmax_sm70(
        desc: *const OnecatLmHeadQpnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qpn_gather_rows_fp16(
        src: *const c_void,
        row_ids: *const i32,
        dst: *mut c_void,
        num_rows: i32,
        k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_lm_head_int4_qpn4_certify_fp16_sm70(
        desc: *const OnecatLmHeadQpnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_lm_head_int4_qpn4_topk_sm70(
        desc: *const OnecatLmHeadQpnDesc,
        top_k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_lm_head_int8_qpn8_topk_sm70(
        desc: *const OnecatLmHeadQpnDesc,
        top_k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_wna16(
        sess: OnecatSession,
        desc: *const OnecatGemmWna16Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_repack_wna16_to_qpn(
        sess: OnecatSession,
        src_qweight: *const c_void,
        src_scales: *const c_void,
        src_qzeros: *const c_void,
        dst_qweight: *mut c_void,
        dst_scales: *mut c_void,
        dst_qzeros: *mut c_void,
        n: i32,
        k: i32,
        bits: i32,
        group_size: i32,
        has_zero_point: bool,
        zeros_are_fp16: bool,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_dequant_wna16_to_fp16(
        sess: OnecatSession,
        desc: *const OnecatDequantWna16Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gguf_quantize_q8_1(
        input_fp16: *const c_void,
        out_q8_1: *mut c_void,
        m: i32,
        k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_gguf(
        sess: OnecatSession,
        desc: *const OnecatGemmGgufDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_dequant_gguf_to_fp16(
        weight: *const c_void,
        out_fp16: *mut c_void,
        n: i32,
        k: i32,
        ggml_type: OnecatGgmlType,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_bf16_forward(
        sess: OnecatSession,
        desc: *const OnecatGemmBf16Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_dense_linear_ex(
        sess: OnecatSession,
        desc: *const OnecatDenseLinearExDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_lora_bgmv_add_fp16(
        desc: *const OnecatLoraBgmvDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;

    // --- ops_norm_quant.h ---
    pub fn onecat_embedding_lookup_fp16(
        token_ids: *const i32,
        embed_table: *const c_void,
        output: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
        vocab_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_rms_norm_fp16(
        desc: *const OnecatRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_fused_add_rms_norm_fp16(
        desc: *const OnecatRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_rms_norm_gated_fp16(
        desc: *const OnecatRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_silu_and_mul_fp16(
        gate_up: *const c_void,
        output: *mut c_void,
        num_tokens: i32,
        intermediate_size: i32,
        limit: f32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_sigmoid_mul_fp16(
        x: *const c_void,
        gate: *const c_void,
        output: *mut c_void,
        numel: i64,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_add_fp16(
        a: *const c_void,
        b: *const c_void,
        output: *mut c_void,
        numel: i64,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_rms_norm_fp16(
        desc: *const OnecatHcNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_silu_scale_fp16(
        x: *const c_void,
        output: *mut c_void,
        numel: i64,
        scale: f32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_mix_epilogue_fp16(
        x_normed: *const c_void,
        gate_logits: *const c_void,
        out_mixed: *mut c_void,
        num_tokens: i32,
        hc_count: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_combine_fp16(
        desc: *const OnecatHcCombineDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_ngram_embed_gate_mul_fp16(
        desc: *const OnecatNgramGateDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_ngram_embed_dilated_conv_add_fp16(
        desc: *const OnecatNgramDilatedConvDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_grouped_conv_fp16(
        desc: *const OnecatSpecGroupedConvDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_rmsnorm_f32_res(
        desc: *const OnecatSpecRmsNormResDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_silu_mul_sm70(
        gate_up: *const c_void,
        out: *mut c_void,
        out_row_scales: *mut c_void,
        num_tokens: i32,
        n_cols: i32,
        gate_up_scale: f32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_scale_rows_fp16(
        x_inout: *mut c_void,
        row_scales: *const c_void,
        num_tokens: i32,
        hidden_size: i32,
        residual_scale: f32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_ssm_gdn_sigmoid_gate_fp16(
        out_inout: *mut c_void,
        z: *const c_void,
        numel: i64,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_combine_rms_norm_fp16(
        desc: *const OnecatHcCombineDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_down_silu_inj(
        x_normed: *const c_void,
        w_down: *const c_void,
        w_inj: *const c_void,
        out_lora: *mut c_void,
        out_inj: *mut c_void,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_up_mix(
        lora: *const c_void,
        w_up: *const c_void,
        x_normed: *const c_void,
        out_hidden: *mut c_void,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_concat_5way_fp16(
        desc: *const OnecatConcat5WayDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_ngram_embed_gate_norm_fp16(
        desc: *const OnecatNgramGateDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_combine_rms_norm_inj_fp16(
        desc: *const OnecatHcCombineDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_rms_norm_inj_fp16(
        desc: *const OnecatHcNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_pack_m8_weights(
        w_down: *const c_void,
        w_inj: *const c_void,
        dst_down_packed: *mut c_void,
        w_up: *const c_void,
        dst_up_packed: *mut c_void,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_down_silu_inj_m8_packed(
        x_normed: *const c_void,
        w_down_packed: *const c_void,
        out_lora: *mut c_void,
        out_inj: *mut c_void,
        num_tokens: i32,
        has_inj: bool,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_up_mix_m8_packed(
        lora: *const c_void,
        w_up_packed: *const c_void,
        x_normed: *const c_void,
        out_hidden: *mut c_void,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_pack_1hop_fp16_weights(
        desc: *const OnecatHcPack1HopDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_1hop_ex(desc: *const OnecatHc1HopDesc, stream: OnecatStream) -> OnecatStatus;
    pub fn onecat_hc_1hop_ar_combine(
        desc: *const OnecatHc1HopDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_1hop(desc: *const OnecatHc1HopDesc, stream: OnecatStream) -> OnecatStatus;
    pub fn onecat_hc_init_fp32(
        embed_fp16: *const c_void,
        hidden_fp32: *mut f32,
        pre_fp32: *mut f32,
        num_tokens: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_mixes_fp32(
        desc: *const OnecatHcMixesDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_collapse_norm_fp16(
        desc: *const OnecatHcCollapseExpandDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_expand_fp32(
        desc: *const OnecatHcCollapseExpandDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_ngram_embed_decode_rows_fp16(
        raw_rows: *const u8,
        out_fp16: *mut c_void,
        num_rows: i32,
        row_bias: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_ngram_embed_decode_rows_iq4nl_fp16(
        raw_rows: *const u8,
        out_fp16: *mut c_void,
        num_rows: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_ngram_embed_gate_fp32(
        desc: *const OnecatNgramGateDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_tensor_slice_copy_fp16(
        desc: *const OnecatSliceCopyDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_tensor_add_fp32_fp16(
        a_fp32: *const f32,
        b_fp16: *const c_void,
        out_fp32: *mut f32,
        numel: i64,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_expand_and_mixes_fp32(
        desc: *const OnecatHcTransitionDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_mixes_split80_fp32(
        desc: *const OnecatHcMixesDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_tensor_concat2_fp16(
        src0: *const c_void,
        src1: *const c_void,
        dst: *mut c_void,
        num_rows: i32,
        half_cols: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_transition_fp32(
        desc: *const OnecatHcTransitionDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_comm_ll_ar_mhc_transition_fp32(
        comm: OnecatComm,
        desc: *const OnecatHcTransitionDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_tensor_aux_capture_fp16(
        hidden_fp32: *const f32,
        src_tok_indices: *const i32,
        out_aux_fp16: *mut c_void,
        count: i32,
        slot_idx: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_tensor_pack_fp32_to_fp16_scaled(
        src_fp32: *const f32,
        dst_fp16: *mut c_void,
        dst_scales: *mut f32,
        num_rows: i32,
        cols: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_tensor_unpack_fp16_scaled_to_fp32(
        src_fp16: *const c_void,
        src_scales: *const f32,
        dst_fp32: *mut f32,
        num_rows: i32,
        cols: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_conv_prepare_pack(
        weight: *const c_void,
        dst_packed: *mut c_void,
        num_groups: i32,
        hidden_size: i32,
        tile: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_conv_prepare_fp16(
        desc: *const OnecatSpecConvPrepareDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_gate_up_silu_fp16(
        desc: *const OnecatSpecGateUpSiluDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_gemm_fp16_wmma_scaled(
        desc: *const OnecatSpecGemmWmmaDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_prefill_peer_create(
        sess: OnecatSession,
        comm: OnecatComm,
        max_rows: i32,
        hidden_size: i32,
        stream: OnecatStream,
        out_pool: *mut OnecatHcPeerPool,
    ) -> OnecatStatus;
    pub fn onecat_hc_prefill_peer_destroy(pool: OnecatHcPeerPool);
    pub fn onecat_hc_prefill_peer_rs_slot_ptr(
        pool: OnecatHcPeerPool,
        out_ptr: *mut *mut c_void,
    ) -> OnecatStatus;
    pub fn onecat_hc_prefill_peer_reduce_combine_norm(
        pool: OnecatHcPeerPool,
        desc: *const OnecatHcPeerReduceDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_prefill_peer_up_mix_allgather(
        pool: OnecatHcPeerPool,
        desc: *const OnecatHcPeerUpMixDesc,
        out_ag_ptr: *mut *mut c_void,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_hc_stream_mean_fp16(
        hyper_in: *const c_void,
        out_fp16: *mut c_void,
        num_tokens: i32,
        hc_count: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_topk_pack_pairs_u64(
        vals: *const f32,
        ids: *const i32,
        out_packed: *mut u64,
        count: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_topk_merge_packed_u64(
        gathered_packed: *const u64,
        out_vals: *mut f32,
        out_ids: *mut i32,
        tp_size: i32,
        num_rows: i32,
        top_k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_selector_lookup_sharded(
        desc: *const OnecatSpecSelectorDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_selector_score_and_walk_greedy(
        desc: *const OnecatSpecSelectorDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;

    // --- ops_attention.h ---
    pub fn onecat_rope_init_fp64_cache(
        cos_sin_cache_fp32: *mut c_void,
        max_position: i32,
        rotary_dim: i32,
        rope_theta: f64,
        yarn_factor: f64,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qk_norm_rope_kv_write(
        desc: *const OnecatQkNormRopeKvDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_qk_norm_mrope_kv_write(
        desc: *const OnecatQkNormMropeKvDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_paged_attention(
        sess: OnecatSession,
        desc: *const OnecatPagedAttnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_paged_attention_gated_fp16(
        sess: OnecatSession,
        desc: *const OnecatPagedAttnDesc,
        gate: *const c_void,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_index_score(
        sess: OnecatSession,
        desc: *const OnecatQsaScorerDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_index_score_gated(
        sess: OnecatSession,
        desc: *const OnecatQsaScorerDesc,
        min_sparse_cblocks: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_index_score_sharded(
        sess: OnecatSession,
        desc: *const OnecatQsaScorerDesc,
        min_sparse_cblocks: i32,
        shard_rank: i32,
        shard_count: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_sparse_attention(
        sess: OnecatSession,
        desc: *const OnecatQsaSparseAttnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_qsa_pre_index_fp16(
        desc: *const OnecatQsaPreIndexDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_qsa_scores_to_topk_pages(
        desc: *const OnecatQsaTopkPagesDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_scores_to_topk_pages_gated(
        desc: *const OnecatQsaTopkPagesDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_topk_pages_local_sharded(
        desc: *const OnecatQsaTopkPagesDesc,
        out_local_pairs: *mut c_void,
        shard_rank: i32,
        shard_count: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_topk_pages_merge_sharded(
        desc: *const OnecatQsaTopkPagesDesc,
        gathered_pairs: *const c_void,
        shard_count: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_sparse_decode_gated(
        sess: OnecatSession,
        desc: *const OnecatQsaSparseAttnDesc,
        q_gate: *const c_void,
        min_sparse_kv_len: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_sparse_prefill_union_d256_fp16(
        sess: OnecatSession,
        desc: *const OnecatQsaSparseAttnDesc,
        q_gate: *const c_void,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_dense_decode_g4_m8_fp16(
        desc: *const OnecatQsaDenseDecodeDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_paged_gqa_fp16(
        desc: *const OnecatSpecPagedGqaDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_qk_norm_rope_kv_write_and_pre_index_fp16(
        desc: *const OnecatQsaFusedPrepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
        desc: *const OnecatQsaFusedPrepDesc,
        kv_codec: OnecatKvCodec,
        k_scales: *mut f32,
        v_scales: *mut f32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_ctx_kv_norm_rope_write(
        desc: *const OnecatSpecCtxKvWriteDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_mla_index_score(
        sess: OnecatSession,
        desc: *const OnecatMlaIndexerDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_rope_init_cache(
        cos_sin_cache_fp32: *mut f32,
        max_position: i32,
        compressed: bool,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_rope_apply_tail64_fp16(
        desc: *const OnecatRopeTailDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_c2_pool_norm_fp16(
        desc: *const OnecatC2PoolNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_paged_latent_write_fp16(
        desc: *const OnecatPagedLatentWriteDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_index_score_partial(
        sess: OnecatSession,
        desc: *const OnecatMlaIndexPartialDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_index_topk_causal(
        desc: *const OnecatMlaTopkCausalDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_fp16(
        sess: OnecatSession,
        desc: *const OnecatMlaAttnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_invrope_fp16(
        sess: OnecatSession,
        desc: *const OnecatMlaAttnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_index_score_partial_fp16(
        sess: OnecatSession,
        desc: *const OnecatMlaIndexPartialDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_index_topk_causal_fp16(
        desc: *const OnecatMlaTopkCausalDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_prep_fp16(
        desc: *const OnecatMlaPrepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_ctx_prep_ring_fp16(
        desc: *const OnecatSpecDraftPrepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_draft_prep_fp16(
        desc: *const OnecatSpecDraftPrepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_draft_attn_invrope_fp16(
        sess: OnecatSession,
        desc: *const OnecatSpecDraftAttnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_c2_save_verify_fp32(
        kv_fp32: *const f32,
        score_fp32: *const f32,
        hist_fp32: *mut f32,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_c2_commit_accept_fp32(
        hist_fp32: *const f32,
        state_slots: *const i32,
        accept_idx: *const i32,
        partial_state_fp32: *mut f32,
        num_seqs: i32,
        verify_k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_kv_block_copy_fp16(
        cache_fp16: *mut c_void,
        src_blocks: *const i32,
        dst_blocks: *const i32,
        num_pairs: i32,
        elems_per_block: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_log_scaling_tau(
        positions: *const i32,
        out_tau_fp32: *mut f32,
        num_tokens: i32,
        n_floor: i32,
        alpha: f32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_qr_l2_clip_scale(
        desc: *const OnecatQrClipScaleDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_kv_clip_norm_write(
        desc: *const OnecatKvClipNormWriteDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_rel_paged_attention(
        sess: OnecatSession,
        desc: *const OnecatRelPagedAttnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_dcp_map_slots(
        desc: *const OnecatDcpSlotMapDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_dcp_paged_lse(
        sess: OnecatSession,
        desc: *const OnecatDcpPagedLseDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_dcp_lse_combine(
        desc: *const OnecatDcpLseCombineDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;

    // --- ops_attention_mla.h ---
    pub fn onecat_attn_mla_ring_prep_fp16(
        desc: *const OnecatMlaRingPrepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_ring_commit_fp16(
        desc: *const OnecatMlaRingCommitDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_paged_latent_write_int8(
        desc: *const OnecatPagedLatentInt8WriteDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_kv_block_copy_bytes(
        cache_bytes: *mut c_void,
        src_vblocks: *const i32,
        dst_vblocks: *const i32,
        num_pairs: i32,
        bytes_per_block: i32,
        dcp_size: i32,
        dcp_rank: i32,
        virtual_dummy_block: i32,
        phys_dummy_block: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_kv_block_transfer_bytes(
        desc: *const OnecatKvBlockTransferDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_index_score_int8_dcp(
        sess: OnecatSession,
        desc: *const OnecatMlaIndexInt8Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_index_topk_local(
        desc: *const OnecatMlaTopkLocalDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_index_topk_merge(
        desc: *const OnecatMlaTopkMergeDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_dcp_int8(
        sess: OnecatSession,
        desc: *const OnecatMlaDcpInt8AttnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_dcp_int8_p2p(
        sess: OnecatSession,
        comm: OnecatComm,
        desc: *const OnecatMlaDcpInt8AttnDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_mla_dcp_combine_invrope(
        desc: *const OnecatMlaDcpCombineDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_dcp_token_sparse_mqa(
        desc: *const OnecatDcpTokenSparseMqaDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_layernorm_fp16(
        desc: *const OnecatLayerNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_dsa_indexer_prep_int8(
        desc: *const OnecatDsaIndexerPrepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_dcp_mqa_kv_write(
        desc: *const OnecatDcpMqaKvWriteDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gdp_forward(
        sess: OnecatSession,
        desc: *const OnecatGdpStepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_wide_res_init_fp16(
        hidden_in: *const c_void,
        streams_out: *mut c_void,
        num_tokens: i32,
        num_streams: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_wide_res_write_read_rmsnorm_fp16(
        desc: *const OnecatWideResDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_clamped_relu2_fp16(
        input: *const c_void,
        output: *mut c_void,
        numel: i64,
        clamp_scale: f32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_sigmoid_bias_topk_fp32(
        desc: *const OnecatMoeSigmoidTopkDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_gate_sigmoid_bias_topk_fp16(
        desc: *const OnecatMoeSigmoidTopkDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;

    // --- ops_moe.h ---
    pub fn onecat_moe_router_topk(
        desc: *const OnecatMoeRouterDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_fused_forward(
        sess: OnecatSession,
        desc: *const OnecatMoeFusedDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_fused_forward_fp32(
        sess: OnecatSession,
        desc: *const OnecatMoeFusedDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_fp8_block128_prefill(
        sess: OnecatSession,
        desc: *const OnecatMoeFusedDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_fp8_qpn8_prepack(
        src_qweight: *const c_void,
        dst_qcodes: *mut c_void,
        num_experts: i32,
        n: i32,
        k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_fp8_prescale_f32_to_f16(
        src_scale_inv: *const f32,
        dst_scale_f16: *mut c_void,
        count: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_skinny_fp8_w13_silu(
        desc: *const OnecatMoeSkinnyW13Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_skinny_fp8_w2_fused(
        desc: *const OnecatMoeSkinnyW2Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_skinny_fp8_prefill(
        desc: *const OnecatMoeSkinnyPrefillDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_router_pack_fp16_weights(
        src_rw: *const c_void,
        dst_rw: *mut c_void,
        src_sw: *const c_void,
        dst_sw: *mut c_void,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_router_plan_shared_up(
        desc: *const OnecatMoeRouterPlanDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_skinny_fp8_w2_fused_hcx(
        desc: *const OnecatMoeSkinnyW2Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_mxfp4_qpn_prepack(
        sess: OnecatSession,
        desc: *const OnecatMoeMxfp4PrepackDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_mxfp4_qpn_forward_fp32(
        sess: OnecatSession,
        desc: *const OnecatMoeMxfp4ForwardDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_mxfp4_qpn_forward_overlap_fp32(
        sess: OnecatSession,
        desc: *const OnecatMoeMxfp4ForwardDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_router_topk_sqrtsoftplus_fp32(
        desc: *const OnecatMoeRouterSqrtSpDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(
        desc: *const OnecatMoeRouterSqrtSpDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_wna16_forward(
        sess: OnecatSession,
        desc: *const OnecatMoeWna16Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_gguf_forward(
        sess: OnecatSession,
        desc: *const OnecatMoeGgufDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_gguf_w13_q8(
        sess: OnecatSession,
        desc: *const OnecatMoeGgufW13Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_gguf_w2_accum(
        sess: OnecatSession,
        desc: *const OnecatMoeGgufW2Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_gguf_expert_cache_step(
        sess: OnecatSession,
        desc: *const OnecatMoeGgufExpertCacheDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_gguf_expert_table_rebase(
        src: *const u64,
        dst: *mut u64,
        n: i32,
        lo: u64,
        len: u64,
        to: u64,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_nvfp4_qpn_prepack(
        desc: *const OnecatMoeNvfp4PrepackDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_skinny_nvfp4_w13_swiglu(
        desc: *const OnecatMoeSkinnyNvfp4W13Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_skinny_nvfp4_w2(
        desc: *const OnecatMoeSkinnyNvfp4W2Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_nvfp4_grouped_forward(
        sess: OnecatSession,
        desc: *const OnecatMoeNvfp4GroupedDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_dense_forward(
        sess: OnecatSession,
        desc: *const OnecatMoeDenseDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_fp16_geglu_forward(
        sess: OnecatSession,
        desc: *const OnecatMoeDenseDesc,
        per_expert_scale: *const f32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_nvfp4_softcap_forward(
        sess: OnecatSession,
        desc: *const OnecatMoeNvfp4SoftcapDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_dense_softcap_forward(
        sess: OnecatSession,
        desc: *const OnecatMoeDenseSoftcapDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_moe_mxfp4_qpn_latent_forward(
        desc: *const OnecatMoeMxfp4LatentDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;

    // --- ops_ssm.h ---
    pub fn onecat_gdn_forward(
        sess: OnecatSession,
        desc: *const OnecatGdnStepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gdn_split_qkvz_ba(
        desc: *const OnecatGdnSplitDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_sconv_forward(
        sess: OnecatSession,
        desc: *const OnecatSconvStepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_res_blend_fp16(
        prev: *const c_void,
        cur: *const c_void,
        alpha: *const c_void,
        out: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gdn_forward_vk(
        sess: OnecatSession,
        desc: *const OnecatGdnStepDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gdn_verify_fused_3in1(
        sess: OnecatSession,
        desc: *const OnecatGdnVerify3In1Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_sconv_residual_forward(
        sess: OnecatSession,
        desc: *const OnecatSconvResidualDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_sconv_residual_verify(
        sess: OnecatSession,
        desc: *const OnecatSconvResidualDesc,
        out_state_slots: *const i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_sconv_dynamic_forward(
        sess: OnecatSession,
        desc: *const OnecatSconvDynamicDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_sconv_dynamic_verify(
        sess: OnecatSession,
        desc: *const OnecatSconvDynamicDesc,
        out_state_slots: *const i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_attn_res_stack_mix(
        desc: *const OnecatAttnResStackDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_loop_controller_pair_norm(
        desc: *const OnecatLoopControllerDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_loop_controller_blend_norm(
        desc: *const OnecatLoopControllerDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;

    // --- ops_spec_decode.h ---
    pub fn onecat_argmax_fp16(
        logits: *const c_void,
        out_token_ids: *mut i32,
        batch_size: i32,
        vocab_size: i32,
        logits_fp32: bool,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_local_argmax_fp16(
        logits: *const c_void,
        out_max_vals: *mut f32,
        out_max_ids: *mut i32,
        batch_size: i32,
        local_vocab_size: i32,
        vocab_offset: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_reduce_local_argmax(
        gathered_vals: *const f32,
        gathered_ids: *const i32,
        out_token_ids: *mut i32,
        world_size: i32,
        batch_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_split_4way_fp16(
        desc: *const OnecatSplit4WayDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_concat_2way_fp16(
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        num_tokens: i32,
        da: i32,
        db: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_sample_tokens(
        desc: *const OnecatSampleDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_local_argmax_remap_fp16(
        logits: *const c_void,
        vocab_map: *const i32,
        out_packed: *mut c_void,
        num_rows: i32,
        vocab_local: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_reduce_packed_argmax(
        gather_packed: *const c_void,
        out_ids: *mut i32,
        tp_size: i32,
        num_rows: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_mtp_prep_round(
        desc: *const OnecatMtpPrepRoundDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_mtp_advance_draft(
        desc: *const OnecatMtpAdvanceDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_mtp_prep_sync(
        sync_meta: *const i32,
        mtp_d_token_ids: *mut i32,
        mtp_d_accept_indices: *mut i32,
        total_toks: i32,
        eff_b: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_mtp_greedy_prep_sync(
        round_meta: *const i32,
        round_out: *const i32,
        sync_meta: *mut i32,
        draft_out_cap: i32,
        eff_b: i32,
        k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_mtp_compact_sync_rows(
        q_inout: *mut c_void,
        gate_inout: *mut c_void,
        residual_inout: *mut c_void,
        verify_seq_lens: *const i32,
        accept_indices: *const i32,
        out_sync_seq_lens: *mut i32,
        out_sync_q_start: *mut i32,
        eff_b: i32,
        k: i32,
        q_dim: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_mtp_commit_sync(
        desc: *const OnecatMtpCommitSyncDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_scatter_draft_tokens(
        draft_ids: *const i32,
        ver_tokens: *mut i32,
        num_seqs: i32,
        k: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_markov_step_local_argmax_bf16(
        desc: *const OnecatSpecMarkovDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_markov_pick_global_argmax(
        desc: *const OnecatSpecMarkovDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_markov_multi_step_bf16(
        desc: *const OnecatSpecMarkovDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_greedy_pack_draft_meta(
        verify_tokens: *const i32,
        input_tokens: *const i32,
        positions: *const i32,
        state_slots: *const i32,
        out_draft_meta: *mut i32,
        actual_b: i32,
        run_b: i32,
        verify_k: i32,
        draft_block_size: i32,
        max_draft_batch: i32,
        dummy_state_slot: i32,
        noise_token_id: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_apply_penalties_and_mask_fp16(
        desc: *const OnecatPenaltyMaskDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_local_topk_fp16(
        desc: *const OnecatLocalTopkDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_tp_merge_topk_and_sample(
        desc: *const OnecatTpMergeSampleDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_rejection_sample_topk(
        desc: *const OnecatSpecRejectionTopkDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_advance_decode_ring(
        desc: *const OnecatDecodeRingAdvanceDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_logit_softcap_mask_fp16(
        desc: *const OnecatLogitSoftcapDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_mix_rmsnorm_fp16(
        desc: *const OnecatSpecMixRmsNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_markov_rnn_step(
        desc: *const OnecatSpecRnnMarkovDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_spec_markov_vocab_argmax(
        desc: *const OnecatSpecRnnMarkovDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;

    // --- ops_vision.h ---
    pub fn onecat_vision_normalize_patchify_fp16(
        desc: *const OnecatVisionPatchifyDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_vision_layernorm_fp16(
        desc: *const OnecatVisionLayerNormDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_vision_gelu_fp16(
        input: *const c_void,
        output: *mut c_void,
        numel: i64,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_vision_rope_2d_fp16(
        desc: *const OnecatVisionRope2dDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_vision_varlen_sdpa_fp16(
        desc: *const OnecatVisionSdpaDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_vision_spatial_merge_fp16(
        desc: *const OnecatVisionSpatialMergeDesc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_vision_scatter_embed_fp16(
        vision_embeds: *const c_void,
        vision_positions: *const i32,
        text_embeds_inout: *mut c_void,
        num_vision_tokens: i32,
        num_text_tokens: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_vision_layerscale_add_fp16(
        residual_inout: *mut c_void,
        x: *const c_void,
        gamma: *const c_void,
        num_tokens: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;

    // --- trace.h ---
    pub fn onecat_tracer_create(
        sess: OnecatSession,
        max_spans: u32,
        out_tracer: *mut OnecatTracer,
    ) -> OnecatStatus;
    pub fn onecat_tracer_destroy(tracer: OnecatTracer);
    pub fn onecat_tracer_begin(
        tracer: OnecatTracer,
        category: *const c_char,
        name: *const c_char,
        stream: OnecatStream,
        out_span_id: *mut u32,
    ) -> OnecatStatus;
    pub fn onecat_tracer_end(
        tracer: OnecatTracer,
        span_id: u32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_tracer_flush_json(tracer: OnecatTracer, path: *const c_char) -> OnecatStatus;
    pub fn onecat_tracer_reset(tracer: OnecatTracer);
}
