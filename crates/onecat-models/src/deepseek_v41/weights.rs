// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 per-stage layer weight binding and SM70 QPN / QPN8 prepacking.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatMoeMxfp4PrepackDesc, OnecatQuantLayout,
    OnecatStream, Session,
};
use onecat_weights::WeightArena;

use crate::LinearWeight;

use super::EngramChannel;
use super::engram::load_engram_gpu_weights;
use super::types::{
    CompressorWeights, DeepseekV41Layer, MhcWeights, MlaIndexerWeights, MoeWeights,
    dsv41_compress_ratio, dsv41_is_index_source, dsv41_is_kv_source, dsv41_kv_source_of,
    prepack_fp8_qpn8_in_place,
};

pub(super) struct BoundStageLayers {
    pub(super) layers: Vec<DeepseekV41Layer>,
    pub(super) num_c2_states: usize,
    pub(super) local_idx_heads: i32,
    pub(super) idx_dim: i32,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_stage_layers(
    sess: &Session,
    arena: &WeightArena,
    start_layer: usize,
    end_layer: usize,
    rank: usize,
    tp_size: usize,
    hidden_size: i32,
    num_experts: i32,
    moe_inter_local: i32,
    engram_channels: &[EngramChannel],
    comp_cache_ratios: &mut Vec<i32>,
    kv_source_to_slot: &mut Vec<(usize, usize)>,
    stream: OnecatStream,
) -> Result<BoundStageLayers> {
    let mut layers = Vec::with_capacity(end_layer - start_layer);
    let mut num_c2_states = 0usize;
    let mut local_idx_heads: i32 = 8;
    let mut idx_dim: i32 = 128;

    for (local_i, l) in (start_layer..end_layer).enumerate() {
        let lp = format!("layers.{l}");
        let ratio = dsv41_compress_ratio(l);
        let attn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn_norm.weight"))?.1);
        let ffn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn_norm.weight"))?.1);
        let q_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.q_norm.weight"))?.1);
        let kv_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.kv_norm.weight"))?.1);
        let attn_sink = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.attn_sink"))?.1);

        let hc_attn = MhcWeights {
            fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_fn.weight"))?.1),
            base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_base"))?.1),
            scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_scale"))?.1),
        };
        let hc_ffn = MhcWeights {
            fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_fn.weight"))?.1),
            base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_base"))?.1),
            scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_scale"))?.1),
        };

        let engram = if let Some((ch, channel)) = engram_channels
            .iter()
            .enumerate()
            .find(|(_, c)| c.layer == l)
        {
            let host = &channel.host;
            Some(load_engram_gpu_weights(
                sess,
                &host.small_path,
                l,
                ch,
                host.row_bias,
                rank,
                tp_size,
                hidden_size as usize,
                stream,
            )?)
        } else {
            None
        };

        let compressor = if dsv41_is_kv_source(l) {
            let wkv_w =
                DevicePtr::from_raw(arena.get(&format!("{lp}.attn.compressor.wkv.weight"))?.1);
            let norm_w =
                DevicePtr::from_raw(arena.get(&format!("{lp}.attn.compressor.norm.weight"))?.1);
            let wgate_w = arena
                .get_opt(&format!("{lp}.attn.compressor.wgate.weight"))
                .map(|(_, p)| DevicePtr::from_raw(p));
            let c2_slot = if ratio == 2 {
                let s = num_c2_states;
                num_c2_states += 1;
                Some(s)
            } else {
                None
            };
            let slot = comp_cache_ratios.len();
            comp_cache_ratios.push(ratio);
            kv_source_to_slot.push((l, slot));
            Some(CompressorWeights {
                wkv_weight: wkv_w,
                wgate_weight: wgate_w,
                norm_weight: norm_w,
                c2_state_slot: c2_slot,
                comp_cache_slot: slot,
            })
        } else {
            None
        };

        let comp_cache_slot = dsv41_kv_source_of(l).and_then(|src_l| {
            kv_source_to_slot
                .iter()
                .find(|&&(k, _)| k == src_l)
                .map(|&(_, slot)| slot)
        });

        let indexer = if dsv41_is_index_source(l) {
            if let Some(idx_wqb) =
                LinearWeight::resolve_opt(arena, &format!("{lp}.attn.indexer.wq_b"))
            {
                let (wp_meta, wp_ptr) =
                    arena.get(&format!("{lp}.attn.indexer.weights_proj.weight"))?;
                local_idx_heads = wp_meta.shape.first().copied().unwrap_or(8) as i32;
                idx_dim = (idx_wqb.out_features() / local_idx_heads.max(1)).max(1);
                let wk = LinearWeight::resolve_opt(arena, &format!("{lp}.attn.indexer.wk"));
                let k_norm = arena
                    .get_opt(&format!("{lp}.attn.indexer.k_norm.weight"))
                    .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
                let idx_slot = comp_cache_slot.unwrap_or(0);
                Some(MlaIndexerWeights {
                    wq_b: idx_wqb,
                    weights_proj: DevicePtr::from_raw(wp_ptr),
                    wk,
                    k_norm,
                    idx_cache_slot: idx_slot,
                })
            } else {
                None
            }
        } else {
            None
        };

        let gate_weight = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.gate.weight"))?.1);
        let gate_bias = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.gate.bias"))?.1);
        let (w13_meta, w13_codes_raw) = arena.get(&format!("{lp}.ffn.experts.w13.weight"))?;
        let w13_codes = DevicePtr::from_raw(w13_codes_raw);
        let w13_scales = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.experts.w13.scale"))?.1);
        let w2_codes = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.experts.w2.weight"))?.1);
        let w2_scales = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.experts.w2.scale"))?.1);
        let can_qpn = w13_meta.layout == OnecatQuantLayout::ONECAT_LAYOUT_MXFP4_V41
            && (hidden_size % 64) == 0
            && (moe_inter_local % 64) == 0;
        let w13_gscales = if can_qpn {
            sess.alloc_buffer((num_experts as usize) * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let w2_gscales = if can_qpn {
            sess.alloc_buffer((num_experts as usize) * 4)?
        } else {
            sess.alloc_buffer(0)?
        };

        let moe = MoeWeights {
            gate_weight,
            gate_bias,
            w13_codes,
            w13_scales,
            w13_gscales,
            w2_codes,
            w2_scales,
            w2_gscales,
            qpn_prepacked: can_qpn,
            moe_layout: w13_meta.layout,
            shared_gate_up: LinearWeight::resolve(
                arena,
                &format!("{lp}.ffn.shared_experts.gate_up_proj"),
            )?,
            shared_down: LinearWeight::resolve(
                arena,
                &format!("{lp}.ffn.shared_experts.down_proj"),
            )?,
        };

        layers.push(DeepseekV41Layer {
            global_id: l,
            ratio,
            attn_norm,
            ffn_norm,
            hc_attn,
            hc_ffn,
            engram,
            wq_a: LinearWeight::resolve(arena, &format!("{lp}.attn.wq_a"))?,
            q_norm,
            wq_b: LinearWeight::resolve(arena, &format!("{lp}.attn.wq_b"))?,
            wkv: LinearWeight::resolve(arena, &format!("{lp}.attn.wkv"))?,
            kv_norm,
            wo_a: LinearWeight::resolve(arena, &format!("{lp}.attn.wo_a"))?,
            wo_b: LinearWeight::resolve(arena, &format!("{lp}.attn.wo_b"))?,
            attn_sink,
            compressor,
            indexer,
            win_cache_slot: local_i,
            comp_cache_slot,
            moe,
        });
    }

    Ok(BoundStageLayers {
        layers,
        num_c2_states,
        local_idx_heads,
        idx_dim,
    })
}

/// In-place GPU MXFP4 -> QPN + Dense FP8_BLOCK32 -> QPN8 Volta TensorCore prepack
/// (zero extra persistent VRAM; ~3x faster HMMA884 for decode/verify M<=48).
#[allow(clippy::too_many_arguments)]
pub(super) fn prepack_stage_weights(
    sess: &Session,
    layers: &mut [DeepseekV41Layer],
    d_workspace: &DeviceBuffer,
    local_o_groups: i32,
    o_lora_rank: i32,
    num_experts: i32,
    hidden_size: i32,
    moe_inter_local: i32,
    stream: OnecatStream,
) -> Result<usize> {
    let can_qpn8_wo_a = local_o_groups <= 1 || (o_lora_rank % 32) == 0;
    let mut qpn8_prepacked_count = 0usize;

    for layer in layers {
        if prepack_fp8_qpn8_in_place(&mut layer.wq_a, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.wq_b, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.wkv, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if can_qpn8_wo_a && prepack_fp8_qpn8_in_place(&mut layer.wo_a, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.wo_b, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.moe.shared_gate_up, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.moe.shared_down, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if let Some(idx) = &mut layer.indexer {
            if prepack_fp8_qpn8_in_place(&mut idx.wq_b, d_workspace, stream)? {
                qpn8_prepacked_count += 1;
            }
            if let Some(wk) = &mut idx.wk
                && prepack_fp8_qpn8_in_place(wk, d_workspace, stream)?
            {
                qpn8_prepacked_count += 1;
            }
        }
        if let Some(engram) = &mut layer.engram {
            let nbytes = (engram.local_cols as usize) * 6144;
            if (engram.local_cols % 32) == 0 && nbytes > 0 && nbytes <= d_workspace.len() {
                ops_moe::moe_fp8_qpn8_prepack(
                    DevicePtr::from_buf(&engram.wkv_codes_fp8),
                    DeviceMutPtr::from_buf(d_workspace),
                    1,
                    engram.local_cols,
                    6144,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&engram.wkv_codes_fp8),
                    DevicePtr::from_buf(d_workspace),
                    nbytes,
                    stream,
                )?;
                engram.wkv_qpn8 = true;
                qpn8_prepacked_count += 1;
            }
        }
        if layer.moe.qpn_prepacked {
            ops_moe::moe_mxfp4_qpn_prepack(
                sess,
                &OnecatMoeMxfp4PrepackDesc {
                    codes_inout: DeviceMutPtr::from_raw_u64(layer.moe.w13_codes.as_u64())
                        .as_mut_ptr(),
                    scales_inout: DeviceMutPtr::from_raw_u64(layer.moe.w13_scales.as_u64())
                        .as_mut_ptr(),
                    gscales_out: DeviceMutPtr::from_buf(&layer.moe.w13_gscales)
                        .as_typed_mut_ptr::<f32>(),
                    workspace: d_workspace.as_mut_ptr(),
                    workspace_bytes: d_workspace.len(),
                    num_experts,
                    n_rows: 2 * moe_inter_local,
                    k_cols: hidden_size,
                },
                stream,
            )?;
            ops_moe::moe_mxfp4_qpn_prepack(
                sess,
                &OnecatMoeMxfp4PrepackDesc {
                    codes_inout: DeviceMutPtr::from_raw_u64(layer.moe.w2_codes.as_u64())
                        .as_mut_ptr(),
                    scales_inout: DeviceMutPtr::from_raw_u64(layer.moe.w2_scales.as_u64())
                        .as_mut_ptr(),
                    gscales_out: DeviceMutPtr::from_buf(&layer.moe.w2_gscales)
                        .as_typed_mut_ptr::<f32>(),
                    workspace: d_workspace.as_mut_ptr(),
                    workspace_bytes: d_workspace.len(),
                    num_experts,
                    n_rows: hidden_size,
                    k_cols: moe_inter_local,
                },
                stream,
            )?;
        }
    }

    Ok(qpn8_prepacked_count)
}
