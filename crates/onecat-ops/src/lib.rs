// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe, typed Rust primitive layer over lib1cat_sm70.so.
//
// All raw CUDA/C ABI `unsafe` blocks live inside `onecat-ops` and `onecat-sys`
// so `onecat-models` and `onecat-engine` execute every SM70 kernel, VRAM op,
// pinned buffer, and NVLink/NCCL collective with zero `unsafe` and zero `extern "C"`.

pub mod attention;
pub mod comm;
pub mod host;
pub mod linear;
pub mod lm_head;
pub mod mapped;
pub mod mem;
pub mod mhc;
pub mod mla;
pub mod moe;
pub mod norm_hc;
pub mod runtime;
pub mod spec;
pub mod ssm;
pub mod tensor;
pub mod vision;

pub use comm::{DirectPushMailbox, P2pLlHandle};
pub use host::{HostMutPtr, HostPtr, MmapReadOnly};
pub use mapped::MappedHostArena;
pub use mem::{DeviceMutPtr, DevicePtr, PinnedBuf};
pub use norm_hc::HcPeerPool;

pub use runtime::{
    AbortCoord, BackendInfo, Comm, DeviceBuffer, DeviceInfo, Event, GraphCache, ONECAT_ABI_VERSION,
    OnecatBackendCaps, OnecatBackendInfo, OnecatError, OnecatSmPartitionInfo, OnecatVramPoolStats,
    PinnedRing, Session, SmPartition, SmPartitionSupport, Stream, Tracer, VramPool, abi_version,
    device_count, device_query, last_error_message, probe_all_devices, query_backend_info,
    stream_sync, stream_wait_event, verify_abi_version,
};

/// Configures `CUDA_MODULE_LOADING=EAGER` once before the first CUDA driver/runtime call when
/// the caller did not already specify `CUDA_MODULE_LOADING`.
///
/// Single-node TP (`pp == 1`) calls this before `probe_all_devices()` / `Session::new()` so
/// CUDA 12 lazy module loading (`cuLibraryGetModule`) never acquires `libcudart`/context locks
/// while concurrent TP or Mini-PD NVLink P2P collectives are spinning on the same GPU.
/// Intentionally skipped for multi-node `pp > 1` (which dynamically loads `libnccl.so.2`).
pub fn ensure_eager_cuda_module_loading() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
            // SAFETY: Invoked once during process startup before CUDA context creation.
            unsafe {
                std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
            }
        }
    });
}

pub use onecat_sys::ffi::{
    ONECAT_NCCL_ID_BYTES, OnecatAttnResStackDesc, OnecatBoundedLmHeadDesc, OnecatC2PoolNormDesc,
    OnecatCommMoeRouteSumRmsNormDesc, OnecatCommRmsNormDesc, OnecatCommWideResDesc,
    OnecatConcat5WayDesc, OnecatDcpLseCombineDesc, OnecatDcpMqaKvWriteDesc, OnecatDcpPagedLseDesc,
    OnecatDcpSlotMapDesc, OnecatDcpTokenSparseMqaDesc, OnecatDecodeRingAdvanceDesc,
    OnecatDenseLinearExDesc, OnecatDequantNvfp4Desc, OnecatDequantWna16Desc,
    OnecatDsaIndexerPrepDesc, OnecatDtype, OnecatGdnSplitDesc, OnecatGdnStepDesc,
    OnecatGdnVerify3In1Desc, OnecatGdpStepDesc, OnecatGemmBf16Desc, OnecatGemmFp8Desc,
    OnecatGemmFp16Desc, OnecatGemmFp16HmmaDesc, OnecatGemmFp16M8PackedDesc,
    OnecatGemmFp16MultiDesc, OnecatGemmGgufDesc, OnecatGemmInt8Qpn8Desc, OnecatGemmNvfp4Desc,
    OnecatGemmWna16Desc, OnecatGgmlType, OnecatHc1HopDesc, OnecatHcCollapseExpandDesc,
    OnecatHcCombineDesc, OnecatHcMixesDesc, OnecatHcNormDesc, OnecatHcPack1HopDesc,
    OnecatHcPeerReduceDesc, OnecatHcPeerUpMixDesc, OnecatHcTransitionDesc,
    OnecatKvBlockTransferDesc, OnecatKvClipNormWriteDesc, OnecatKvCodec, OnecatLayerNormDesc,
    OnecatLmHeadQpnDesc, OnecatLocalTopkDesc, OnecatLogitSoftcapDesc, OnecatLoopControllerDesc,
    OnecatLoraBgmvDesc, OnecatMlaAttnDesc, OnecatMlaDcpCombineDesc, OnecatMlaDcpInt8AttnDesc,
    OnecatMlaIndexInt8Desc, OnecatMlaIndexPartialDesc, OnecatMlaIndexerDesc, OnecatMlaPrepDesc,
    OnecatMlaRingCommitDesc, OnecatMlaRingPrepDesc, OnecatMlaTopkCausalDesc,
    OnecatMlaTopkLocalDesc, OnecatMlaTopkMergeDesc, OnecatMoeActivation, OnecatMoeDenseDesc,
    OnecatMoeDenseSoftcapDesc, OnecatMoeFusedDesc, OnecatMoeGgufDesc, OnecatMoeGgufExpertCacheDesc,
    OnecatMoeGgufW2Desc, OnecatMoeGgufW13Desc, OnecatMoeMxfp4ForwardDesc, OnecatMoeMxfp4LatentDesc,
    OnecatMoeMxfp4PrepackDesc, OnecatMoeNvfp4GroupedDesc, OnecatMoeNvfp4PrepackDesc,
    OnecatMoeNvfp4SoftcapDesc, OnecatMoeRouterDesc, OnecatMoeRouterPlanDesc,
    OnecatMoeRouterSqrtSpDesc, OnecatMoeSigmoidTopkDesc, OnecatMoeSkinnyNvfp4W2Desc,
    OnecatMoeSkinnyNvfp4W13Desc, OnecatMoeSkinnyPrefillDesc, OnecatMoeSkinnyW2Desc,
    OnecatMoeSkinnyW13Desc, OnecatMoeWna16Desc, OnecatMtpAdvanceDesc, OnecatMtpCommitSyncDesc,
    OnecatMtpPrepRoundDesc, OnecatNgramDilatedConvDesc, OnecatNgramGateDesc,
    OnecatNvfp4ArgmaxRemapDesc, OnecatNvfp4DirectPushDesc, OnecatNvfp4QkvzBaDesc,
    OnecatNvfp4Qpn2ExDesc, OnecatNvfp4Qpn2Split4Desc, OnecatP2pArConvRmsNormDesc,
    OnecatPagedAttnDesc, OnecatPagedLatentInt8WriteDesc, OnecatPagedLatentWriteDesc,
    OnecatPenaltyMaskDesc, OnecatQkNormMropeKvDesc, OnecatQkNormRopeKvDesc, OnecatQrClipScaleDesc,
    OnecatQsaDenseDecodeDesc, OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc, OnecatQsaScorerDesc,
    OnecatQsaSparseAttnDesc, OnecatQsaTopkPagesDesc, OnecatQuantLayout, OnecatQuantizeNvfp4Desc,
    OnecatRelPagedAttnDesc, OnecatRmsNormDesc, OnecatRopeTailDesc, OnecatSampleDesc,
    OnecatSconvDynamicDesc, OnecatSconvResidualDesc, OnecatSconvStepDesc, OnecatSliceCopyDesc,
    OnecatSpecConvPrepareDesc, OnecatSpecCtxKvWriteDesc, OnecatSpecDraftAttnDesc,
    OnecatSpecDraftPrepDesc, OnecatSpecGateUpSiluDesc, OnecatSpecGemmWmmaDesc,
    OnecatSpecGroupedConvDesc, OnecatSpecMarkovDesc, OnecatSpecMixRmsNormDesc,
    OnecatSpecPagedGqaDesc, OnecatSpecRejectionTopkDesc, OnecatSpecRmsNormResDesc,
    OnecatSpecRnnMarkovDesc, OnecatSpecSelectorDesc, OnecatSplit4WayDesc, OnecatStatus,
    OnecatStream, OnecatTpMergeSampleDesc, OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc,
    OnecatVisionRope2dDesc, OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc, OnecatWideResDesc,
};

#[cfg(test)]
mod tests {
    use super::ensure_eager_cuda_module_loading;

    #[test]
    fn ensure_eager_cuda_module_loading_sets_value_when_unset() {
        ensure_eager_cuda_module_loading();
        assert!(std::env::var_os("CUDA_MODULE_LOADING").is_some());
    }
}
