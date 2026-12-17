// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 integration-gate capture IO (child arms write
// per-step logits/hidden/greedy captures + manifests here; the parent test
// compares them bitwise). Test-only; part of the `integration_tests` module.

use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::Result;

use super::{ARM_MARKER_ENV, ARM_NAME_ENV, ArmCapture, REPLAY_MODE_ENV, ReplayMode};

/// Little-endian scalar IO for capture files (unsafe-free; onecat-models is
/// hygiene-forbidden from `unsafe`).
pub(super) trait LeScalar: Copy + Default {
    const WIDTH: usize;
    fn le_bytes(&self, out: &mut [u8]);
    fn from_le(bytes: &[u8]) -> Self;
}

impl LeScalar for u16 {
    const WIDTH: usize = 2;
    fn le_bytes(&self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    fn from_le(bytes: &[u8]) -> Self {
        let mut a = [0u8; 2];
        a.copy_from_slice(&bytes[..2]);
        u16::from_le_bytes(a)
    }
}

impl LeScalar for u32 {
    const WIDTH: usize = 4;
    fn le_bytes(&self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    fn from_le(bytes: &[u8]) -> Self {
        let mut a = [0u8; 4];
        a.copy_from_slice(&bytes[..4]);
        u32::from_le_bytes(a)
    }
}

impl LeScalar for i32 {
    const WIDTH: usize = 4;
    fn le_bytes(&self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    fn from_le(bytes: &[u8]) -> Self {
        let mut a = [0u8; 4];
        a.copy_from_slice(&bytes[..4]);
        i32::from_le_bytes(a)
    }
}

fn write_bin<T: LeScalar>(path: &Path, v: &[T]) -> Result<()> {
    let mut buf = vec![0u8; v.len() * T::WIDTH];
    for (i, &x) in v.iter().enumerate() {
        x.le_bytes(&mut buf[i * T::WIDTH..(i + 1) * T::WIDTH]);
    }
    std::fs::write(path, buf)?;
    Ok(())
}

pub(super) fn read_bin<T: LeScalar + Default>(path: &Path) -> Result<Vec<T>> {
    let bytes = std::fs::read(path)?;
    anyhow::ensure!(
        bytes.len() % T::WIDTH == 0,
        "{}: size not a multiple of {}",
        path.display(),
        T::WIDTH
    );
    Ok(bytes.chunks_exact(T::WIDTH).map(T::from_le).collect())
}

/// Writes per-rank capture files + a text manifest under `out_dir`.
pub(super) fn dump_arm_captures(out_dir: &Path, arm_name: &str, caps: &[ArmCapture]) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    for arm in caps {
        let prefix = format!("{arm_name}_rank{}", arm.rank);
        let mut manifest = format!(
            "arm={arm_name} rank={} blend={:?} pass_messages_cap={} num_core_layers={} bank_stacks={}\n",
            arm.rank, arm.blend_mode, arm.pass_messages_cap, arm.num_core_layers, arm.bank_stacks
        );
        for (phase, steps) in [("eager", &arm.eager), ("graph", &arm.graph)] {
            for (i, s) in steps.iter().enumerate() {
                let tag = format!("{prefix}_{phase}{i}");
                write_bin(&out_dir.join(format!("{tag}_logits.bin")), &s.logits_u16)?;
                write_bin(&out_dir.join(format!("{tag}_greedy.bin")), &s.greedy_ids)?;
                let logits_sum: u64 = s
                    .logits_u16
                    .iter()
                    .map(|&x| x as u64)
                    .fold(0u64, |acc, x| acc.wrapping_add(x));
                manifest.push_str(&format!(
                    "{phase}{i} num_tokens={} via_graph={} logits_elems={} logits_sum={:#x} hidden_elems={}\n",
                    s.num_tokens,
                    s.via_graph,
                    s.logits_u16.len(),
                    logits_sum,
                    s.hidden_bits.len()
                ));
                if !s.hidden_bits.is_empty() {
                    write_bin(&out_dir.join(format!("{tag}_hidden.bin")), &s.hidden_bits)?;
                }
            }
        }
        std::fs::write(out_dir.join(format!("{prefix}_manifest.txt")), manifest)?;
    }
    Ok(())
}

/// Parsed per-rank manifest (first line) written by a child arm.
pub(super) struct ManifestHead {
    pub(super) arm: String,
    pub(super) rank: usize,
    pub(super) blend: String,
    pub(super) pass_messages_cap: i32,
    pub(super) num_core_layers: usize,
    pub(super) bank_stacks: usize,
    pub(super) eager_steps: usize,
    pub(super) graph_steps: usize,
}

fn kv(head: &mut ManifestHead, tok: &str) -> Result<()> {
    let Some((k, v)) = tok.split_once('=') else {
        return Ok(());
    };
    match k {
        "arm" => head.arm = v.to_string(),
        "rank" => head.rank = v.parse()?,
        "blend" => head.blend = v.trim_matches('"').to_string(),
        "pass_messages_cap" => head.pass_messages_cap = v.parse()?,
        "num_core_layers" => head.num_core_layers = v.parse()?,
        "bank_stacks" => head.bank_stacks = v.parse()?,
        _ => {}
    }
    Ok(())
}

pub(super) fn parse_manifest(path: &Path) -> Result<ManifestHead> {
    let text = std::fs::read_to_string(path)?;
    let mut head = ManifestHead {
        arm: String::new(),
        rank: usize::MAX,
        blend: String::new(),
        pass_messages_cap: i32::MIN,
        num_core_layers: 0,
        bank_stacks: 0,
        eager_steps: 0,
        graph_steps: 0,
    };
    for (li, line) in text.lines().enumerate() {
        let first = line.split_whitespace().next().unwrap_or("");
        if li == 0 {
            for tok in line.split_whitespace() {
                kv(&mut head, tok)?;
            }
        } else if first.starts_with("eager") {
            head.eager_steps += 1;
        } else if first.starts_with("graph") {
            head.graph_steps += 1;
        }
    }
    anyhow::ensure!(
        head.rank != usize::MAX,
        "{}: no manifest head",
        path.display()
    );
    Ok(head)
}

/// Spawns one arm child (fresh process; env set per-arm, never mutated in this
/// process) and waits for it. The child's stdout/stderr are streamed straight
/// into `out_dir/<arm>_child.log` (not piped) so a hang is observable live as
/// per-step progress lines.
pub(super) fn spawn_arm_child(
    out_dir: &Path,
    arm_name: &str,
    pack: &Path,
    batch_all_messages: bool,
    blend: &str,
    replay_mode: ReplayMode,
) -> Result<()> {
    let exe = std::env::current_exe()?;
    let log_path = out_dir.join(format!("{arm_name}_child.log"));
    let log = std::fs::File::create(&log_path)?;
    let log_err = log.try_clone()?;
    let status = Command::new(exe)
        .env("ONECAT_INKLING_TEST_PACK", pack)
        .env("ONECAT_INKLING_TEST_OUT", out_dir)
        .env(ARM_MARKER_ENV, "1")
        .env(ARM_NAME_ENV, arm_name)
        .env(REPLAY_MODE_ENV, replay_mode.as_str())
        .env(
            "ONECAT_INKLING2_BATCH_ALL_MESSAGES",
            if batch_all_messages { "1" } else { "0" },
        )
        .env("ONECAT_INKLING2_LOOP_BLEND_MODE", blend)
        .arg("arm_captures_under_env")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err))
        .status()?;
    anyhow::ensure!(
        status.success(),
        "arm '{arm_name}' child failed (status {status}); log: {}",
        log_path.display()
    );
    Ok(())
}
