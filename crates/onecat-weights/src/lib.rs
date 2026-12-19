// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unified Weight Container Format (.1cw, Safetensors, GGUF),
// Streaming Loader, Pure-Rust Auto-Packer, Qwen4/DeepSeek-V4.1/Vision/PP4 Packers,
// CPU Dequantizers, and Transparent Disk Pack Cache.

pub mod auto_pack;
pub mod cache;
pub mod expert_offload;
mod expert_offload_load;
pub mod format;
pub mod gguf;
pub mod gguf_dequant;
mod gguf_dequant_iq;
pub mod gguf_meta;
pub mod gguf_pack;
mod hf_attn;
mod hf_fp8;
mod hf_linear;
pub mod loader;
mod loader_io;
pub mod lora;
pub mod onecw_writer;
pub mod pack_dflash2;
pub mod pack_dsv41;
mod pack_dsv41_dspark;
pub mod pack_dsv41_gguf;
mod pack_dsv41_gguf_emit;
mod pack_dsv41_gguf_spec;
mod pack_dsv41_layers;
pub mod pack_engram;
pub mod pack_engram_gguf;
pub mod pack_gemma4;
pub mod pack_inkling2;
pub mod pack_mistral5;
mod pack_mistral5_layers;
mod pack_mistral5_moe;
mod pack_mistral5_vision;
pub mod pack_ops;
pub mod pack_qwen4;
mod pack_qwen4_aux;
mod pack_qwen4_layers;
pub mod pack_vision;
pub mod pack_wna16;
mod pack_wna16_pack;
mod pack_wna16_unpack;
pub mod preflight;
pub mod rebalance_pp;
pub mod safetensors;
mod slice_io;
pub mod source;
mod st_reader;
mod stream_writer;

pub use auto_pack::{
    HfPackOptions, PackSummary, pack_hf_safetensors_to_onecw, pack_hf_safetensors_with_options,
    resolve_or_prepare_pack_dir, resolve_or_prepare_pack_dir_with_options,
};
pub use cache::{PackCache, PackCacheKey, TempPackDir};
pub use expert_offload::ExpertOffloadConfig;
pub use expert_offload_load::ExpertColdBlock;
pub use format::{
    ONECW_DATA_ALIGN, ONECW_FLAG_QPN2_PREPACKED, ONECW_FLAG_REPLICATED_OMITTED, ONECW_HEADER_BYTES,
    ONECW_MAGIC, ONECW_TENSOR_ALIGN, ONECW_VERSION, OnecwHeader, OnecwManifest, OnecwTensorMeta,
    align_up, fnv1a_64,
};
pub use gguf::{
    GgufMetadata, GgufSource, GgufValue, bf16_to_f16, bf16_to_f32, dequant_iq1_m_to_f16,
    dequant_iq2_s_to_f16, dequant_iq2_xs_to_f16, dequant_iq2_xxs_to_f16, dequant_iq3_s_to_f16,
    dequant_iq3_xxs_to_f16, dequant_iq4_nl_to_f16, dequant_iq4_xs_to_f16, dequant_q2_k_to_f16,
    dequant_q3_k_to_f16, dequant_q4_0_to_f16, dequant_q4_k_to_f16, dequant_q5_k_to_f16,
    dequant_q6_k_to_f16, dequant_q8_0_to_f16, dequant_to_f16, f16_to_f32, f32_to_f16,
};
pub use gguf_pack::{
    GGUF_TOKENIZER_SCHEMA_VERSION, detect_stale_gguf_tokenizer_pack,
    is_gguf_pack_tokenizer_current, pack_gguf_to_onecw, pack_gguf_to_onecw_with_dflash2,
    refresh_gguf_tokenizer_in_pack, synthesize_gguf_config_json, synthesize_gguf_tokenizer_json,
};
pub use loader::{
    LoadOptions, LoadTimings, LoadedTensor, WeightArena, resolve_local_ple_sidecar_path,
    validate_local_ple_sidecar,
};
pub use lora::{
    LoadedPeftLora, MAX_PEFT_LORA_RANK, PeftLoraConfig, PeftLoraLayerWeights, PeftLoraTarget,
    load_peft_lora_dir, parse_peft_adapter_config,
};
pub use onecw_writer::{ONECW_RESERVED_PREFIX, OnecwFile, OnecwWriteStats, OnecwWriter};
pub use pack_dflash2::{
    DFLASH2_META_LEN, DFlash2SourceKind, DFlash2Spec, DmtpSpec, OnecwTensorSink,
    detect_dflash2_source, detect_dmtp_source, inspect_dflash2_spec, pack_dflash2_replicated_phase,
    pack_dflash2_sharded_phase, pack_dflash2_sidecar, pack_dmtp_replicated_phase,
    pack_dmtp_sharded_phase, pack_dmtp_sidecar,
};
pub use pack_dsv41::{
    DsparkPackOptions, Dsv41PackOptions, compute_stage_layer_range, pack_deepseek_v41_dspark,
    pack_deepseek_v41_stage, resolve_pp_partition,
};
pub use pack_dsv41_gguf::{
    DSV41_GGUF_ARCH, Dsv41GgufPackOptions, is_deepseek41_gguf, pack_deepseek_v41_gguf_all_stages,
    pack_deepseek_v41_gguf_stage,
};
pub use pack_engram::{
    ENGRAM_ROW_BYTES, EngramLayerStats, EngramPackOptions, EngramPackStats, pack_engram_sidecars,
};
pub use pack_engram_gguf::{
    ENGRAM_IQ4NL_ROW_BYTES, dsv41_engram_wkv_gguf_name, write_dsv41_engram_sidecars_from_gguf,
};
pub use pack_gemma4::{Gemma4PackMeta, Gemma4PackOptions, pack_gemma4_to_onecw};
pub use pack_inkling2::{Inkling2PackOptions, pack_inkling2_to_onecw};
pub use pack_mistral5::{Mistral5PackOptions, pack_mistral5_to_onecw, shard_gdp_householder_rows};
pub use pack_qwen4::{Qwen4PackOptions, pack_qwen4_to_onecw, pack_qwen4_to_onecw_with_mtp};
pub use pack_vision::{
    VisionTensorEntry, collect_vision_tensors, emit_vision_tensors_for_rank,
    pack_vision_tensors_to_writers,
};
pub use pack_wna16::{
    Wna16Config, Wna16Linear, Wna16Method, detect_wna16_config, extract_wna16_linear,
    pack_wna16_to_onecw, prepack_wna16_to_qpn,
};
pub use preflight::{
    ExternalDraftKind, ValidatedOverlays, format_pack_mismatch_error, validate_onecw_pack_for_plan,
    validate_overlays_for_source,
};
pub use rebalance_pp::{
    RebalanceRankSummary, RebalanceStageRequest, RebalanceSummary, rebalance_onecw_pp4,
    tensor_layer_idx,
};
pub use safetensors::{
    SafetensorsSource, bf16_to_fp16_slice, bf16_to_fp16_vec, f32_to_fp16_slice, f32_to_fp16_vec,
};
pub use source::{SourceDtype, SourceFormat, SourceTensorMeta, WeightSource};
