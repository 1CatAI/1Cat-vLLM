// SPDX-License-Identifier: Apache-2.0
// Frozen RSI-0060 1077-token prefix-cache fixture and compact SHA-256 digest helper
// (zero external crate dependencies; matches `issues/RSI-0060/repro.sh` byte-for-byte).

/// Exact frozen 53-token INT8 suffix from `RSI-0060` (`repro.sh` / R17 archived records),
/// retaining the five `561` (" The") tokens at indices 1029/1040/1051/1062/1073.
pub(crate) const FROZEN_RSI0060_INT8_SUFFIX: [i64; 53] = [
    279, 15217, 5388, 13, 220, 561, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 220, 561,
    3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 220, 561, 3841, 13477, 37550, 33075, 888,
    279, 15217, 5388, 13, 220, 561, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 220, 561,
    3841, 13477, 37550,
];

/// Canonical SHA-256 of compact JSON array + trailing `\n` (`jq -c .prompt | sha256sum`)
/// for the frozen 1077-token `RSI-0060` INT8 fixture (`"Sample 3 context: "` + 1024-tok cycle
/// + `FROZEN_RSI0060_INT8_SUFFIX`).
pub(crate) const FROZEN_RSI0060_INT8_SHA256: &str =
    "d0999090c6d4c63d695bd918b09c3871814f160fc293b3f2efdb9983b54a80fa";

/// Expected Qwen3.5/Qwen4 tokenization of `"Sample 3 context: "` and `"The quick brown fox jumps over the lazy dog. "`.
pub(crate) const QWEN_SAMPLE3_PREFIX: [i64; 6] = [17047, 220, 18, 2193, 25, 220];
pub(crate) const QWEN_FOX_SEED: [i64; 11] = [
    760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 220,
];

/// Builds the 1077-token synthetic fixture: `(prefix + cycle(seed))[..1024] + suffix`.
/// When `prefix == QWEN_SAMPLE3_PREFIX` and `seed == QWEN_FOX_SEED`, attaches the exact
/// frozen 53-token `RSI-0060` suffix (SHA-256 `d0999090...`); otherwise falls back to
/// continuing the tokenized `seed` cycle so non-Qwen tokenizers remain valid.
pub(crate) fn build_frozen_rsi0060_fixture(prefix: &[i64], seed: &[i64]) -> (Vec<i64>, bool) {
    let mut ids = Vec::with_capacity(1077);
    ids.extend_from_slice(prefix);
    let mut j = 0usize;
    while ids.len() < 1024 && !seed.is_empty() {
        ids.push(seed[j % seed.len()]);
        j += 1;
    }
    ids.truncate(1024);
    let is_qwen_frozen = seed == QWEN_FOX_SEED;
    if is_qwen_frozen {
        ids.extend_from_slice(&FROZEN_RSI0060_INT8_SUFFIX);
    } else {
        while ids.len() < 1077 && !seed.is_empty() {
            ids.push(seed[j % seed.len()]);
            j += 1;
        }
    }
    (ids, is_qwen_frozen && prefix == QWEN_SAMPLE3_PREFIX)
}

/// Computes `sha256sum` hex digest matching `jq -c .prompt | sha256sum` (`[a,b,...]\n`).
pub(crate) fn sha256_compact_i64_line(ids: &[i64]) -> String {
    let mut buf = String::with_capacity(ids.len() * 6 + 4);
    buf.push('[');
    for (idx, id) in ids.iter().enumerate() {
        if idx > 0 {
            buf.push(',');
        }
        buf.push_str(&id.to_string());
    }
    buf.push_str("]\n");
    sha256_hex(buf.as_bytes())
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_hex(msg: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((msg.len() + 9).next_multiple_of(64));
    padded.extend_from_slice(msg);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for (i, slot) in w.iter_mut().take(16).enumerate() {
            let b = &chunk[i * 4..i * 4 + 4];
            *slot = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}
