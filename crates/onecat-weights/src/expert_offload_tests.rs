// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Tests of the routed-expert offload plan and arena layout.

use super::*;
use crate::format::align_up;

fn meta(name: &str, offset: u64, nbytes: u64, dtype: &str, shape: Vec<i64>) -> OnecwTensorMeta {
    OnecwTensorMeta {
        name: name.to_string(),
        offset,
        nbytes,
        dtype: dtype.to_string(),
        layout: if dtype.starts_with("gguf_") {
            "gguf_native".to_string()
        } else {
            "row_major".to_string()
        },
        shape,
        replicated: false,
        fnv64: 0,
        global_scale: 1.0,
    }
}

/// A rank file: a replicated prefix, then per layer a norm and its W13 / W2 experts.
/// Expert sizes are not multiples of 256, so the layout's alignment rounding is exercised.
fn manifest(file_data_offset: u64, experts: i64) -> OnecwManifest {
    let e = experts as u64;
    let (w13_eb, w2_eb) = (3 * 256 + 64, 2 * 256 + 128);
    let mut tensors = vec![meta("embed_tokens.weight", 0, 1000, "fp16", vec![500])];
    let mut off = 1024u64;
    for l in 0..2 {
        tensors.push(meta(
            &format!("layers.{l}.attn_norm.weight"),
            off,
            300,
            "fp16",
            vec![150],
        ));
        off = align_up(off + 300, 256);
        tensors.push(meta(
            &format!("layers.{l}.ffn.experts.w13.weight"),
            off,
            e * w13_eb,
            "gguf_iq2_xxs",
            vec![experts, 6, 256],
        ));
        off = align_up(off + e * w13_eb, 256);
        tensors.push(meta(
            &format!("layers.{l}.ffn.experts.w2.weight"),
            off,
            e * w2_eb,
            "gguf_iq1_m",
            vec![experts, 4, 256],
        ));
        off = align_up(off + e * w2_eb, 256);
    }
    tensors.push(meta("norm.weight", off, 100, "fp16", vec![50]));
    off = align_up(off + 100, 256);
    OnecwManifest {
        format: "1cw".into(),
        model_arch: "DeepseekV41ForCausalLM".into(),
        rank: 0,
        world_size: 4,
        tp_size: 4,
        pp_size: 1,
        arena_bytes: off,
        replicated_bytes: 1024,
        file_data_offset_in_arena: file_data_offset,
        data_bytes: off - file_data_offset,
        tensors,
    }
}

#[test]
fn cold_count_rounds_and_rejects_bad_fractions() {
    assert_eq!(cold_expert_count(384, 0.32).unwrap(), 123);
    assert_eq!(cold_expert_count(384, 0.25).unwrap(), 96);
    assert_eq!(cold_expert_count(384, 0.40).unwrap(), 154);
    assert_eq!(cold_expert_count(384, 0.0).unwrap(), 0);
    assert_eq!(cold_expert_count(384, 1.0).unwrap(), 384);
    for bad in [f64::NAN, -0.1, 1.5, f64::INFINITY] {
        assert!(cold_expert_count(384, bad).is_err(), "{bad}");
    }
}

#[test]
fn residency_prefers_most_routed_then_lowest_id() {
    assert_eq!(residency_order(4, None), vec![0, 1, 2, 3]);
    let counts = [5.0, 9.0, 5.0, 0.0];
    assert_eq!(residency_order(4, Some(&counts)), vec![1, 0, 2, 3]);
    // A profile row of the wrong length is ignored.
    assert_eq!(residency_order(3, Some(&counts)), vec![0, 1, 2]);
}

#[test]
fn routing_profile_parses_both_shapes() {
    let a = parse_routing_profile("[[1, 2], null, [3, 4.5]]").unwrap();
    assert_eq!(a.get(&0), Some(&vec![1.0, 2.0]));
    assert!(!a.contains_key(&1));
    assert_eq!(a.get(&2), Some(&vec![3.0, 4.5]));
    let o = parse_routing_profile(r#"{"7": [0, 1, 2]}"#).unwrap();
    assert_eq!(o.get(&7), Some(&vec![0.0, 1.0, 2.0]));
    assert!(parse_routing_profile("[[1, -2]]").is_err());
    assert!(parse_routing_profile(r#"{"x": [1]}"#).is_err());
    assert!(parse_routing_profile("3").is_err());
}

#[test]
fn plan_splits_each_layer_alike_and_off_is_empty() {
    let m = manifest(0, 8);
    let off = plan_expert_offload(&m.tensors, &ExpertOffloadConfig::default(), None).unwrap();
    assert!(off.is_empty() && off.splits.is_empty());

    let cfg = ExpertOffloadConfig {
        fraction: 0.25,
        profile: None,
    };
    let plan = plan_expert_offload(&m.tensors, &cfg, None).unwrap();
    assert_eq!(plan.splits.len(), 4);
    let s = &plan.splits["layers.1.ffn.experts.w13.weight"];
    assert_eq!(
        (s.hot.clone(), s.cold.clone()),
        ((0..6).collect(), vec![6, 7])
    );
    assert_eq!(s.expert_bytes, 3 * 256 + 64);
    assert_eq!(
        plan.host_bytes(),
        2 * 2 * ((3 * 256 + 64) + (2 * 256 + 128))
    );

    let mut profile = RoutingProfile::new();
    profile.insert(1, vec![0.0, 9.0, 1.0, 8.0, 2.0, 7.0, 3.0, 6.0]);
    let plan = plan_expert_offload(&m.tensors, &cfg, Some(&profile)).unwrap();
    for w in ["w13", "w2"] {
        let s = &plan.splits[&format!("layers.1.ffn.experts.{w}.weight")];
        assert_eq!(s.cold, vec![0, 2], "{w}: the two least routed go cold");
        assert_eq!(s.hot, vec![1, 3, 4, 5, 6, 7]);
    }
    assert_eq!(
        plan.splits["layers.0.ffn.experts.w2.weight"].cold,
        vec![6, 7]
    );
}

#[test]
fn plan_refuses_a_pack_without_ggml_experts() {
    let mut m = manifest(0, 8);
    for t in &mut m.tensors {
        t.dtype = "fp16".into();
    }
    let cfg = ExpertOffloadConfig {
        fraction: 0.5,
        profile: None,
    };
    assert!(plan_expert_offload(&m.tensors, &cfg, None).is_err());
    assert!(
        plan_expert_offload(&m.tensors, &ExpertOffloadConfig::default(), None)
            .unwrap()
            .is_empty()
    );
}

/// Routes a synthetic file through the layout and checks every tensor and expert lands intact.
fn check_layout(
    file_data_offset: u64,
    experts: i64,
    fraction: f64,
    profile: Option<&RoutingProfile>,
) {
    let m = manifest(file_data_offset, experts);
    let cfg = ExpertOffloadConfig {
        fraction,
        profile: None,
    };
    let plan = plan_expert_offload(&m.tensors, &cfg, profile).unwrap();
    let lay = offload_layout(&m, m.data_bytes, &plan).unwrap();
    let file: Vec<u8> = (0..m.data_bytes).map(|i| (i * 131 % 251) as u8).collect();
    let mut dev = vec![0u8; lay.device_bytes as usize];
    let mut host = vec![0u8; lay.host_bytes as usize];
    let mut covered = 0u64;
    let mut last_end = 0u64;
    for s in &lay.segments {
        assert_eq!(s.file_off, last_end, "segments cover the file in order");
        last_end = s.file_off + s.len;
        covered += s.len;
        let src = &file[s.file_off as usize..(s.file_off + s.len) as usize];
        match s.dest {
            ExpertHome::Device(o) => dev[o as usize..(o + s.len) as usize].copy_from_slice(src),
            ExpertHome::Host(o) => host[o as usize..(o + s.len) as usize].copy_from_slice(src),
        }
    }
    assert_eq!(covered, m.data_bytes);
    let removed: u64 = plan
        .splits
        .values()
        .map(|s| s.cold.len() as u64 * s.expert_bytes / 256 * 256)
        .sum();
    assert_eq!(lay.device_bytes, m.arena_bytes - removed);
    assert!(lay.host_bytes >= plan.host_bytes());
    for tm in &m.tensors {
        let new_off = lay.offsets[&tm.name];
        assert_eq!(new_off % 256, 0, "{} stays aligned", tm.name);
        if tm.offset < file_data_offset {
            continue; // replicated prefix not in this file
        }
        let src = |o: u64, n: u64| {
            let f = (o - file_data_offset) as usize;
            &file[f..f + n as usize]
        };
        match lay.homes.get(&tm.name) {
            None => {
                let n = tm.nbytes as usize;
                assert_eq!(
                    &dev[new_off as usize..new_off as usize + n],
                    src(tm.offset, tm.nbytes)
                );
            }
            Some(homes) => {
                let s = &plan.splits[&tm.name];
                for (e, h) in homes.iter().enumerate() {
                    let want = src(tm.offset + e as u64 * s.expert_bytes, s.expert_bytes);
                    let eb = s.expert_bytes as usize;
                    let got = match *h {
                        ExpertHome::Device(o) => {
                            assert!(s.hot.contains(&(e as u32)));
                            assert!(o >= new_off);
                            &dev[o as usize..o as usize + eb]
                        }
                        ExpertHome::Host(o) => {
                            assert!(s.cold.contains(&(e as u32)));
                            let (start, len) = lay.cold_spans[&tm.name];
                            assert!(o >= start && o + s.expert_bytes <= start + len);
                            &host[o as usize..o as usize + eb]
                        }
                    };
                    assert_eq!(got, want, "{} expert {e}", tm.name);
                }
            }
        }
    }
}

#[test]
fn layout_moves_every_byte_once_rank0_and_omitted_prefix() {
    check_layout(0, 8, 0.25, None);
    check_layout(1024, 8, 0.25, None);
    check_layout(0, 8, 1.0, None);
    check_layout(1024, 12, 0.32, None);
    let mut profile = RoutingProfile::new();
    profile.insert(0, (0..12).map(|e| ((e * 7) % 12) as f64).collect());
    check_layout(1024, 12, 0.5, Some(&profile));
}

#[test]
fn layout_without_offload_is_the_pack_arena() {
    let m = manifest(0, 8);
    let lay = offload_layout(&m, m.data_bytes, &ExpertOffloadPlan::default()).unwrap();
    assert_eq!(lay.device_bytes, m.arena_bytes);
    assert_eq!(lay.host_bytes, 0);
    assert_eq!(lay.segments.len(), 1);
    assert_eq!(lay.segments[0].dest, ExpertHome::Device(0));
    for tm in &m.tensors {
        assert_eq!(lay.offsets[&tm.name], tm.offset);
    }
}

/// A real rank file loaded with half of each layer's experts offloaded: every expert reads back
/// through its table address (device bank or mapped host memory) and every other tensor is
/// intact in the smaller arena.
#[test]
#[ignore]
fn offloaded_load_reads_every_expert_back_gpu() {
    use crate::loader::{LoadOptions, WeightArena};
    use crate::onecw_writer::OnecwWriter;
    use onecat_ops::{DevicePtr, Session, mem as ops_mem};

    let dir = std::env::temp_dir().join(format!("onecat_offload_load_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let experts = 6usize;
    let (w13_eb, w2_eb) = (3 * 256 + 64, 2 * 256 + 128);
    let fill = |n: usize, seed: usize| -> Vec<u8> {
        (0..n).map(|i| ((i * 31 + seed * 7) % 251) as u8).collect()
    };
    let mut tensors: Vec<(String, Vec<u8>, &str, Vec<i64>)> = Vec::new();
    for l in 0..2 {
        tensors.push((
            format!("layers.{l}.attn_norm.weight"),
            fill(300, l),
            "fp16",
            vec![150],
        ));
        tensors.push((
            format!("layers.{l}.ffn.experts.w13.weight"),
            fill(experts * w13_eb, 10 + l),
            "gguf_iq2_xxs",
            vec![experts as i64, 6, 256],
        ));
        tensors.push((
            format!("layers.{l}.ffn.experts.w2.weight"),
            fill(experts * w2_eb, 20 + l),
            "gguf_iq1_m",
            vec![experts as i64, 4, 256],
        ));
    }
    tensors.push(("norm.weight".into(), fill(100, 99), "fp16", vec![50]));
    let mut w = OnecwWriter::create(
        dir.join("rank0.1cw"),
        0,
        1,
        1,
        1,
        "DeepseekV41ForCausalLM",
        false,
        false,
    )
    .unwrap();
    w.finish_replicated_phase().unwrap();
    for (name, data, dtype, shape) in &tensors {
        let layout = if dtype.starts_with("gguf_") {
            "gguf_native"
        } else {
            "row_major"
        };
        w.add_tensor(
            name.clone(),
            Some(data),
            *dtype,
            layout,
            shape.clone(),
            data.len() as u64,
            false,
            1.0,
            false,
        )
        .unwrap();
    }
    w.finish().unwrap();

    let sess = Session::new(0).unwrap();
    sess.bind_thread().unwrap();
    let stream = sess.compute_stream();
    let opts = LoadOptions {
        repack_qpn2: false,
        expert_offload: Some(ExpertOffloadConfig {
            fraction: 0.5,
            profile: None,
        }),
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &dir, 0, 1, &opts).unwrap();
    assert!(arena.offloaded_bytes() >= 2 * 3 * (w13_eb + w2_eb) as u64);
    assert!(arena.arena_bytes() < arena.manifest.arena_bytes as usize);
    for (name, data, dtype, _) in &tensors {
        if dtype.starts_with("gguf_") {
            let table = arena.expert_table(name).unwrap();
            let eb = data.len() / experts;
            let cold = arena.expert_cold_block(name).unwrap();
            for (e, &addr) in table.iter().enumerate() {
                let in_host = (cold.device_addr..cold.device_addr + cold.bytes).contains(&addr);
                assert_eq!(
                    in_host,
                    e >= 3,
                    "{name} expert {e}: lowest ids stay on the GPU"
                );
                let got: Vec<u8> =
                    ops_mem::read_device_vec(DevicePtr::from_raw_u64(addr), eb, stream).unwrap();
                assert!(
                    got == data[e * eb..(e + 1) * eb],
                    "{name} expert {e} differs"
                );
            }
        } else {
            let (_, ptr) = arena.get(name).unwrap();
            let got: Vec<u8> =
                ops_mem::read_device_vec(DevicePtr::from_raw(ptr), data.len(), stream).unwrap();
            assert!(&got == data, "{name} differs after the offloaded load");
        }
    }
    drop(arena);
    let _ = std::fs::remove_dir_all(&dir);
}
