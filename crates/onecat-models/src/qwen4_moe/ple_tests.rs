// SPDX-License-Identifier: Apache-2.0
// Unit tests for the Qwen4 PLE n-gram table decode.

use super::*;

#[test]
fn cold_parallel_ple_decode_matches_serial_and_direct_bit_for_bit() {
    let (num_rows, row_dim, eos, n) = (512usize, 128usize, 151_645i64, 2071usize);
    let bytes: Vec<u8> = (0..512 * 128).map(|i| (i % 251) as u8).collect();
    let name = format!("onecat_ple_par_{}.bin", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, &bytes).unwrap();
    let mmap = MmapReadOnly::open_random(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let table = PleTable {
        mmap,
        num_rows,
        row_dim,
        eos_token_id: eos,
        multipliers: [1_000_003, 1_000_033, 1_000_037],
        head_offsets: std::array::from_fn(|h| (h as i64) * 32),
        head_vocab_sizes: [32i64; 16],
        fp8_lut: build_ple_fp8_to_fp16_lut(0.5),
    };
    let (emb_dim, qsl) = (16 * row_dim, [0usize, 36, 548, n]);
    let (mut row_offs, mut direct) = (vec![0usize; n * 16], vec![0u16; n * emb_dim]);
    for win in qsl.windows(2) {
        let mut ctx = [eos, eos];
        for tok in win[0]..win[1] {
            let is_eos = tok.is_multiple_of(101);
            let cur = if is_eos { eos } else { tok as i64 + 7 };
            let out = &mut row_offs[tok * 16..(tok + 1) * 16];
            table.compute_token_row_offs(cur, ctx[1], ctx[0], out);
            let dst = &mut direct[tok * emb_dim..(tok + 1) * emb_dim];
            table.fill_token_embedding_into(dst, cur, ctx[1], ctx[0]);
            ctx = [ctx[1], cur];
        }
    }
    let (mut serial, mut par) = (vec![0u16; n * emb_dim], vec![0u16; n * emb_dim]);
    let raw = table.mmap.as_slice();
    decode_ple_rows_serial(raw, &row_offs, row_dim, &table.fp8_lut, &mut serial);
    decode_ple_rows_parallel(raw, &row_offs, row_dim, &table.fp8_lut, &mut par, n);
    assert!(par.iter().any(|&v| v != 0));
    assert_eq!(par, serial);
    assert_eq!(par, direct);
}
