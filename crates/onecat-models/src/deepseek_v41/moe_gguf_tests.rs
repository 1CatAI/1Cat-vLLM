// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GGUF routed-expert pass at TP1 against the fused GGUF MoE kernel.

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, MappedHostArena, OnecatGgmlType, OnecatMoeGgufDesc,
    Session,
};
use onecat_weights::{ExpertColdBlock, f16_to_f32, f32_to_f16};

use super::super::moe_gguf_offload::{
    ColdStaging, GGUF_STAGE_MIN_TOKENS, StagePipe, upload_tables,
};
use super::super::types::{DSV41_SWIGLU_LIMIT, GgufExpertTables, GgufMoeExperts};
use super::{GgufRoutedPass, gguf_routed_forward};

const H: usize = 256;
const I: usize = 64;
const E: usize = 4;
const K: usize = 2;
const T: usize = 5;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

/// `rows` rows of `cols` Q8_0 values (34 B per 32).
fn q8_0_rows(rng: &mut Lcg, rows: usize, cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        out.extend_from_slice(&f32_to_f16(0.004 * (1 + rng.next() % 4) as f32).to_le_bytes());
        (0..32).for_each(|_| out.push(((rng.next() % 41) as i32 - 20) as i8 as u8));
    }
    out
}

fn upload(sess: &Session, bytes: &[u8]) -> Result<onecat_ops::DeviceBuffer> {
    let buf = sess.alloc_buffer(bytes.len().max(1))?;
    ops_mem::memcpy_h2d_raw_bytes(DeviceMutPtr::from_buf(&buf), bytes, sess.compute_stream())?;
    Ok(buf)
}

/// Splitting the GGUF MoE into W13 -> Q8_1 -> W2 (with the token loop cut into chunks by a
/// small workspace) gives the fused kernel's answer at TP1.
#[test]
#[ignore]
fn gguf_routed_pass_tp1_matches_fused_gguf_moe_gpu() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let mut rng = Lcg(7);
    let w13 = q8_0_rows(&mut rng, E * 2 * I, H);
    let w2 = q8_0_rows(&mut rng, E * H, I);
    let hidden: Vec<u8> = (0..T * H)
        .flat_map(|_| f32_to_f16((rng.next() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes())
        .collect();
    let ids: Vec<u8> = (0..T * K)
        .flat_map(|i| (((i * 3 + i / K) % E) as i32).to_le_bytes())
        .collect();
    let wts: Vec<u8> = (0..T * K)
        .flat_map(|i| (0.25 + 0.5 * (i % 2) as f32).to_le_bytes())
        .collect();
    let (d_w13, d_w2) = (upload(&sess, &w13)?, upload(&sess, &w2)?);
    let (d_x, d_ids, d_wts) = (
        upload(&sess, &hidden)?,
        upload(&sess, &ids)?,
        upload(&sess, &wts)?,
    );
    let d_ref = sess.alloc_buffer(T * H * 2)?;
    let d_out = sess.alloc_buffer(T * H * 4)?;
    let d_big_ws = sess.alloc_buffer(8 << 20)?;
    // 1024 B reserve + room for two tokens (288 B hidden Q8_1 + 144 B slots each): 3 chunks.
    let small_ws = 1024 + 2 * (H / 32 * 36 + K * I / 32 * 36) + 100;
    let d_small_ws = sess.alloc_buffer(small_ws)?;

    ops_moe::moe_gguf_forward(
        &sess,
        &OnecatMoeGgufDesc {
            hidden_states: DevicePtr::from_buf(&d_x).as_ptr(),
            w13_weight: DevicePtr::from_buf(&d_w13).as_ptr(),
            w2_weight: DevicePtr::from_buf(&d_w2).as_ptr(),
            expert_ids: DevicePtr::from_buf(&d_ids).as_typed_ptr::<i32>(),
            expert_weights: DevicePtr::from_buf(&d_wts).as_typed_ptr::<f32>(),
            output: DeviceMutPtr::from_buf(&d_ref).as_mut_ptr(),
            workspace: DeviceMutPtr::from_buf(&d_big_ws).as_mut_ptr(),
            workspace_bytes: d_big_ws.len(),
            num_tokens: T as i32,
            num_experts: E as i32,
            top_k: K as i32,
            hidden_size: H as i32,
            intermediate_size: I as i32,
            swiglu_limit: DSV41_SWIGLU_LIMIT,
            w13_type: OnecatGgmlType::ONECAT_GGML_Q8_0,
            w2_type: OnecatGgmlType::ONECAT_GGML_Q8_0,
        },
        stream,
    )?;
    let experts = GgufMoeExperts {
        w13: DevicePtr::from_buf(&d_w13),
        w2: DevicePtr::from_buf(&d_w2),
        w13_type: OnecatGgmlType::ONECAT_GGML_Q8_0,
        w2_type: OnecatGgmlType::ONECAT_GGML_Q8_0,
        tables: None,
    };
    let pass = GgufRoutedPass {
        experts: &experts,
        hidden_in: DevicePtr::from_buf(&d_x),
        expert_ids: DevicePtr::from_buf(&d_ids),
        expert_weights: DevicePtr::from_buf(&d_wts),
        out_fp32: DeviceMutPtr::from_buf(&d_out),
        workspace: DeviceMutPtr::from_buf(&d_small_ws),
        workspace_bytes: small_ws,
        tp: 1,
        rank: 0,
        hidden: H,
        inter_local: I,
        num_experts: E as i32,
        top_k: K as i32,
        num_tokens: T as i32,
    };
    gguf_routed_forward(&sess, None, &pass, stream)?;
    let want: Vec<u16> = ops_mem::read_device_vec(DevicePtr::from_buf(&d_ref), T * H, stream)?;
    let got: Vec<f32> = ops_mem::read_device_vec(DevicePtr::from_buf(&d_out), T * H, stream)?;
    let mut max_ref = 0f32;
    let mut max_err = 0f32;
    for (w, g) in want.iter().zip(&got) {
        let w = f16_to_f32(*w);
        max_ref = max_ref.max(w.abs());
        max_err = max_err.max((w - g).abs());
    }
    assert!(max_ref > 1e-3, "reference output is all zero");
    assert!(
        max_err <= 1e-2 * max_ref + 1e-3,
        "split GGUF MoE differs from fused: max_err={max_err} max_ref={max_ref}"
    );
    Ok(())
}

/// One projection's experts split: even ids in a device bank (stored in reverse order), odd ids
/// in device-mapped pinned host memory. Returns the bank, the host arena, the address table and
/// the cold run.
fn split_experts(
    sess: &Session,
    bytes: &[u8],
    experts: usize,
) -> Result<(DeviceBuffer, MappedHostArena, Vec<u64>, ExpertColdBlock)> {
    let eb = bytes.len() / experts;
    let hot: Vec<usize> = (0..experts).filter(|e| e % 2 == 0).collect();
    let cold: Vec<usize> = (0..experts).filter(|e| e % 2 == 1).collect();
    let bank = sess.alloc_buffer(hot.len() * eb)?;
    let host = MappedHostArena::new(cold.len() * eb)?;
    let mut table = vec![0u64; experts];
    for (slot, &e) in hot.iter().rev().enumerate() {
        let dst = DeviceMutPtr::from_buf_offset(&bank, slot * eb);
        ops_mem::memcpy_h2d_raw_bytes(dst, &bytes[e * eb..(e + 1) * eb], sess.compute_stream())?;
        table[e] = dst.as_u64();
    }
    for (slot, &e) in cold.iter().enumerate() {
        host.host_ptr(slot * eb)
            .copy_from_slice(&bytes[e * eb..(e + 1) * eb]);
        table[e] = host.device_ptr(slot * eb).as_u64();
    }
    onecat_ops::stream_sync(sess.compute_stream())?;
    let block = ExpertColdBlock {
        host_addr: host.host_ptr(0).as_u64(),
        device_addr: host.device_ptr(0).as_u64(),
        bytes: (cold.len() * eb) as u64,
    };
    Ok((bank, host, table, block))
}

/// Tokens of the offload test: above `GGUF_STAGE_MIN_TOKENS`, so the staged path runs.
const T_OFF: usize = 70;

/// Routed experts half in a device bank and half in mapped host memory give the resident
/// layout's answer bit for bit, read in place over PCIe through the per-expert tables and when
/// the pass first stages the cold experts in device memory.
#[test]
#[ignore]
fn gguf_routed_pass_tp1_offloaded_matches_resident_gpu() -> Result<()> {
    const { assert!(T_OFF >= GGUF_STAGE_MIN_TOKENS) };
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let mut rng = Lcg(11);
    let w13 = q8_0_rows(&mut rng, E * 2 * I, H);
    let w2 = q8_0_rows(&mut rng, E * H, I);
    let hidden: Vec<u8> = (0..T_OFF * H)
        .flat_map(|_| f32_to_f16((rng.next() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes())
        .collect();
    let ids: Vec<u8> = (0..T_OFF * K)
        .flat_map(|i| (((i * 3 + i / K) % E) as i32).to_le_bytes())
        .collect();
    let wts: Vec<u8> = (0..T_OFF * K)
        .flat_map(|i| (0.25 + 0.5 * (i % 2) as f32).to_le_bytes())
        .collect();
    let (d_w13, d_w2) = (upload(&sess, &w13)?, upload(&sess, &w2)?);
    let (d_x, d_ids, d_wts) = (
        upload(&sess, &hidden)?,
        upload(&sess, &ids)?,
        upload(&sess, &wts)?,
    );
    let (_bank13, _host13, t13, c13) = split_experts(&sess, &w13, E)?;
    let (_bank2, _host2, t2, c2) = split_experts(&sess, &w2, E)?;
    let pipe = one_layer_pipe(&sess, (c13, c2))?;
    let small_ws = 1024 + 2 * (H / 32 * 36 + K * I / 32 * 36) + 100;
    let d_ws = sess.alloc_buffer(small_ws)?;
    let mut outs = Vec::new();
    for mode in ["resident", "in place", "staged"] {
        let tables = match mode {
            "resident" => None,
            _ => {
                let (w13t, w2t) = upload_tables(&sess, &t13, &t2, stream)?;
                let staged = (mode == "staged")
                    .then(|| ColdStaging::new(&sess, (&t13, &t2), &pipe, 0, stream))
                    .transpose()?;
                Some(GgufExpertTables {
                    w13: w13t,
                    w2: w2t,
                    staged,
                    homes: None,
                    cache: None,
                })
            }
        };
        let experts = GgufMoeExperts {
            w13: DevicePtr::from_buf(&d_w13),
            w2: DevicePtr::from_buf(&d_w2),
            w13_type: OnecatGgmlType::ONECAT_GGML_Q8_0,
            w2_type: OnecatGgmlType::ONECAT_GGML_Q8_0,
            tables,
        };
        let d_out = sess.alloc_buffer(T_OFF * H * 4)?;
        let pass = GgufRoutedPass {
            experts: &experts,
            hidden_in: DevicePtr::from_buf(&d_x),
            expert_ids: DevicePtr::from_buf(&d_ids),
            expert_weights: DevicePtr::from_buf(&d_wts),
            out_fp32: DeviceMutPtr::from_buf(&d_out),
            workspace: DeviceMutPtr::from_buf(&d_ws),
            workspace_bytes: small_ws,
            tp: 1,
            rank: 0,
            hidden: H,
            inter_local: I,
            num_experts: E as i32,
            top_k: K as i32,
            num_tokens: T_OFF as i32,
        };
        gguf_routed_forward(&sess, None, &pass, stream)?;
        let got: Vec<u32> =
            ops_mem::read_device_vec(DevicePtr::from_buf(&d_out), T_OFF * H, stream)?;
        outs.push((mode, got));
    }
    let n = T_OFF * H;
    let nonzero = outs[0]
        .1
        .iter()
        .filter(|&&b| f32::from_bits(b) != 0.0)
        .count();
    assert!(nonzero > n / 2, "resident output is mostly zero");
    for (mode, got) in &outs[1..] {
        let differ = outs[0].1.iter().zip(got).filter(|(a, b)| a != b).count();
        assert_eq!(
            differ, 0,
            "{mode}: offloaded experts change {differ} of {n} outputs"
        );
    }
    Ok(())
}

/// Experts of the slot cache test: half in a device bank, half in mapped host memory, and one
/// spare device slot; three routes per token.
const E_C: usize = 12;
const K_C: usize = 3;

/// The routed pass with a slot cache gives the resident answer bit for bit over a run of
/// decode-sized passes (hits, swaps into the spare and LRU slots, and a pass routing every
/// expert, which leaves all but one host expert to be read in place), then for a staged pass
/// over the cache's moved experts; afterwards every expert reads back whole from its home.
#[test]
#[ignore]
fn gguf_routed_pass_tp1_slot_cache_matches_resident_gpu() -> Result<()> {
    use super::super::moe_gguf_cache::slot_bytes;
    use super::super::moe_gguf_cache::{CacheShared, ExpertHomes, ExpertSlotCache, cache_layout};

    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let mut rng = Lcg(23);
    let w13 = q8_0_rows(&mut rng, E_C * 2 * I, H);
    let w2 = q8_0_rows(&mut rng, E_C * H, I);
    let (d_w13, d_w2) = (upload(&sess, &w13)?, upload(&sess, &w2)?);
    let (_bank13, host13, t13, c13) = split_experts(&sess, &w13, E_C)?;
    let (_bank2, host2, t2, c2) = split_experts(&sess, &w2, E_C)?;
    let homes = ExpertHomes {
        w13: t13.clone(),
        w2: t2.clone(),
        cold: (c13, c2),
    };
    let pipe = one_layer_pipe(&sess, (c13, c2))?;
    let bytes = (w13.len() / E_C, w2.len() / E_C);
    let spare_bank = sess.alloc_buffer(slot_bytes((bytes.0 as u64, bytes.1 as u64)) as usize)?;
    let spare_base = DevicePtr::from_buf(&spare_bank).as_u64();
    let shared = CacheShared::new(&sess, Some(spare_bank), 1, stream)?;
    let lay = cache_layout(&homes, 1, spare_base)?;
    let (w13t, w2t) = upload_tables(&sess, &t13, &t2, stream)?;
    let cached = GgufMoeExperts {
        w13: DevicePtr::from_buf(&d_w13),
        w2: DevicePtr::from_buf(&d_w2),
        w13_type: OnecatGgmlType::ONECAT_GGML_Q8_0,
        w2_type: OnecatGgmlType::ONECAT_GGML_Q8_0,
        tables: Some(GgufExpertTables {
            w13: w13t,
            w2: w2t,
            staged: Some(ColdStaging::new(&sess, (&t13, &t2), &pipe, 0, stream)?),
            homes: None,
            cache: Some(ExpertSlotCache::upload(&sess, &lay, &shared, 0, stream)?),
        }),
    };
    let resident = cached_view(&cached);
    let small_ws = 4096 + T_OFF * (H / 32 * 36 + K_C * I / 32 * 36);
    let d_ws = sess.alloc_buffer(small_ws)?;
    // (tokens, first id): odd ids are the host experts; the 4-token pass routes all twelve and
    // reads the five evicted experts in place. The run ends with experts away from their homes.
    let passes = [
        (1, 1),
        (1, 1),
        (2, 3),
        (1, 5),
        (4, 0),
        (2, 7),
        (1, 9),
        (3, 3),
        (T_OFF, 4),
    ];
    for (step, &(t, first)) in passes.iter().enumerate() {
        let ids: Vec<u8> = (0..t * K_C)
            .flat_map(|i| (((first + i * if t == 4 { 1 } else { 2 }) % E_C) as i32).to_le_bytes())
            .collect();
        let wts: Vec<u8> = (0..t * K_C)
            .flat_map(|i| (0.25 + 0.25 * (i % 3) as f32).to_le_bytes())
            .collect();
        let hidden: Vec<u8> = (0..t * H)
            .flat_map(|_| f32_to_f16((rng.next() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes())
            .collect();
        let (d_x, d_ids, d_wts) = (
            upload(&sess, &hidden)?,
            upload(&sess, &ids)?,
            upload(&sess, &wts)?,
        );
        let mut outs = Vec::new();
        for experts in [&resident, &cached] {
            let d_out = sess.alloc_buffer(t * H * 4)?;
            let pass = GgufRoutedPass {
                experts,
                hidden_in: DevicePtr::from_buf(&d_x),
                expert_ids: DevicePtr::from_buf(&d_ids),
                expert_weights: DevicePtr::from_buf(&d_wts),
                out_fp32: DeviceMutPtr::from_buf(&d_out),
                workspace: DeviceMutPtr::from_buf(&d_ws),
                workspace_bytes: small_ws,
                tp: 1,
                rank: 0,
                hidden: H,
                inter_local: I,
                num_experts: E_C as i32,
                top_k: K_C as i32,
                num_tokens: t as i32,
            };
            gguf_routed_forward(&sess, None, &pass, stream)?;
            let got: Vec<u32> =
                ops_mem::read_device_vec(DevicePtr::from_buf(&d_out), t * H, stream)?;
            outs.push(got);
        }
        let differ = outs[0].iter().zip(&outs[1]).filter(|(a, b)| a != b).count();
        assert!(
            outs[0].iter().any(|&b| f32::from_bits(b) != 0.0),
            "step {step}: zero output"
        );
        assert_eq!(
            differ, 0,
            "step {step} ({t} tokens): the slot cache changes {differ} outputs"
        );
    }
    // hits, misses, swaps, read in place, summed over the decode passes (unique experts).
    let st = shared.stats(0);
    assert!(
        st[1] > 0 && st[2] > 0 && st[3] > 0 && st[0] > 0,
        "counters {st:?}"
    );
    assert_eq!(st[1], st[2] + st[3]);
    // Every expert reads back whole wherever the swaps left it.
    let t = cached.tables.as_ref().map(|t| (&t.w13, &t.w2));
    let Some((lw13, lw2)) = t else {
        anyhow::bail!("cached experts lost their tables");
    };
    let live13: Vec<u64> = ops_mem::read_device_vec(DevicePtr::from_buf(lw13), E_C, stream)?;
    let live2: Vec<u64> = ops_mem::read_device_vec(DevicePtr::from_buf(lw2), E_C, stream)?;
    let moved = live13.iter().zip(&t13).filter(|(a, b)| a != b).count();
    assert!(moved >= 2, "only {moved} experts moved: {st:?}");
    for e in 0..E_C {
        let homes = [
            (live13[e], &w13, bytes.0, c13, &host13),
            (live2[e], &w2, bytes.1, c2, &host2),
        ];
        for (addr, src, eb, cold, host) in homes {
            let off = addr.wrapping_sub(cold.device_addr);
            let got: Vec<u8> = if off < cold.bytes {
                host.host_ptr(off as usize).read_slice::<u8>(eb).to_vec()
            } else {
                ops_mem::read_device_vec(DevicePtr::from_raw_u64(addr), eb, stream)?
            };
            assert!(
                got == src[e * eb..(e + 1) * eb],
                "expert {e} is not whole at its home"
            );
        }
    }
    Ok(())
}

/// The same experts without the tables.
fn cached_view(g: &GgufMoeExperts) -> GgufMoeExperts {
    GgufMoeExperts {
        w13: g.w13,
        w2: g.w2,
        w13_type: g.w13_type,
        w2_type: g.w2_type,
        tables: None,
    }
}

fn one_layer_pipe(
    sess: &Session,
    cold: (ExpertColdBlock, ExpertColdBlock),
) -> Result<Arc<StagePipe>> {
    StagePipe::new(sess, 0, vec![Some(cold)])?
        .ok_or_else(|| anyhow::anyhow!("no staging for one layer of cold experts"))
}

/// Layers staged one after another get their own host runs in their buffers, whether the copy
/// stream staged them ahead or the layer copied them itself, and a layer without experts in
/// host memory is skipped.
#[test]
#[ignore]
fn stage_pipe_stages_each_layer_gpu() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let mut rng = Lcg(5);
    let mut runs = Vec::new();
    let mut keep = Vec::new();
    for l in 0..4 {
        if l == 2 {
            runs.push(None);
            continue;
        }
        let bytes: Vec<u8> = (0..8 * 4096 + 16 * l).map(|_| rng.next() as u8).collect();
        let (bank, host, _table, cold) = split_experts(&sess, &bytes, 8)?;
        let (bank2, host2, _table2, cold2) = split_experts(&sess, &bytes[..8 * 1024], 8)?;
        runs.push(Some((cold, cold2)));
        keep.push((bank, host, bank2, host2));
    }
    let Some(pipe) = StagePipe::new(&sess, 3, runs.clone())? else {
        anyhow::bail!("no staging buffers");
    };
    // 3 then 4 (staged ahead), 3 alone (4 queued ahead again), 6 (4 still queued), 4 (copied).
    for layer in [3usize, 4, 3, 6, 4] {
        pipe.stage(layer, stream)?;
        let Some((w13, w2)) = pipe.run(layer) else {
            anyhow::bail!("layer {layer} lost its run");
        };
        for (cold, dst) in [w13, w2] {
            let got: Vec<u8> = ops_mem::read_device_vec(
                DevicePtr::from_raw_u64(dst),
                cold.bytes as usize,
                stream,
            )?;
            let want = onecat_ops::HostPtr::from_raw_u64(cold.host_addr)
                .read_slice::<u8>(cold.bytes as usize)
                .to_vec();
            assert!(got == want, "layer {layer}: staged bytes differ");
        }
    }
    assert!(pipe.run(5).is_none() && pipe.run(2).is_none() && pipe.run(7).is_none());
    pipe.settle(stream)?;
    onecat_ops::stream_sync(stream)?;
    Ok(())
}
