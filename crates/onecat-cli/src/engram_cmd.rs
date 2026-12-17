// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — `onecat engram`: generate the DeepSeek-V4.1 Engram sidecar set (#1887).

use std::path::Path;

use anyhow::Result;
use onecat_weights::{EngramPackOptions, pack_engram_sidecars};

pub(crate) fn run_engram(
    model: &Path,
    out: &Path,
    layers: &[usize],
    no_verify: bool,
) -> Result<()> {
    let stats = pack_engram_sidecars(&EngramPackOptions {
        model_dir: model.to_path_buf(),
        out_dir: out.to_path_buf(),
        layers: layers.to_vec(),
        verify: !no_verify,
    })?;
    println!(
        "Engram sidecars written to {} (engram_hash.safetensors + engram_small.safetensors):",
        stats.out_dir.display()
    );
    for l in &stats.layers {
        println!(
            "  engram-{:02}.rows: {} rows x {} B, row_bias {}, scales {}..{}, nan_codes {}, crc32 {:#010x}",
            l.layer,
            l.rows,
            onecat_weights::ENGRAM_ROW_BYTES,
            l.row_bias,
            l.scale_min,
            l.scale_max,
            l.nan_codes,
            l.crc32
        );
    }
    println!(
        "Place the output next to the model/pack directory (or its `engram/` subdirectory), \
         or point ONECAT_ENGRAM_DIR at it."
    );
    Ok(())
}
