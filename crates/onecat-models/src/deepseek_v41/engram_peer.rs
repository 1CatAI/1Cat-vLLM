// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Zero-unsafe Distributed RAM Slab & TCP IB Engram Peer Pool.
//
// Tiered row serving for DeepSeek-V4.1 Engram tables (~94.4 GiB/layer):
//   Tier 0: Local lock-free `OnceLock` RAM slab (`ONECAT_ENGRAM_LOCAL_ROWS`)
//   Tier 1: Direct-mapped 1M-row RAM cache (dedicated to unslotted middle gap)
//   Tier 2: Remote IB TCP peer RAM slab (`ONECAT_ENGRAM_PEER_{01,14}` <-> `ONECAT_ENGRAM_SERVE`)
//   Tier 3: Fallback concurrent `pread` from disk.

use std::fs::File;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use tracing::{info, warn};

use super::engram_io::{EngramRows, open_engram_rows};
use super::types::EngramRowCodec;

const ENGRAM_PEER_MAGIC: u32 = 0x454E_4752; // "ENGR"
const ENGRAM_RESP_ALL_HIT: u32 = 0;
const ENGRAM_RESP_PARTIAL: u32 = 1;
const ENGRAM_SLAB_ROWS_PER_CHUNK: usize = 262_144; // ~69.2 MiB per chunk
const ENGRAM_PEER_MAX_CONNS: usize = 8;
const ENGRAM_PEER_IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Lock-free chunked RAM slab populated asynchronously by a background sequential reader.
/// Zero `unsafe`: each 69.2 MiB chunk publishes once via `OnceLock::set`, allowing wait-free
/// concurrent reads from all Engram worker threads as chunks stream in.
pub(super) struct ChunkedRowSlab {
    start_row: u64,
    num_rows: u64,
    rows_per_chunk: usize,
    row_bytes: usize,
    /// Byte offset of row 0 in the file the slab is loaded from.
    base: u64,
    chunks: Vec<OnceLock<Vec<u8>>>,
    loaded_chunks: AtomicUsize,
}

impl ChunkedRowSlab {
    pub(super) fn new(
        start_row: u64,
        num_rows: u64,
        rows_per_chunk: usize,
        row_bytes: usize,
        base: u64,
    ) -> Self {
        let rpc = rows_per_chunk.max(1);
        let num_chunks = if num_rows == 0 {
            0
        } else {
            (num_rows as usize).div_ceil(rpc)
        };
        let mut chunks = Vec::with_capacity(num_chunks);
        for _ in 0..num_chunks {
            chunks.push(OnceLock::new());
        }
        Self {
            start_row,
            num_rows,
            rows_per_chunk: rpc,
            row_bytes,
            base,
            chunks,
            loaded_chunks: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(super) fn contains(&self, row_id: u64) -> bool {
        row_id >= self.start_row && (row_id - self.start_row) < self.num_rows
    }

    #[inline]
    pub(super) fn is_fully_loaded(&self) -> bool {
        !self.chunks.is_empty() && self.loaded_chunks.load(Ordering::Acquire) == self.chunks.len()
    }

    #[inline]
    pub(super) fn covers_range(&self, start: u64, end: u64) -> bool {
        self.start_row <= start && self.start_row.saturating_add(self.num_rows) >= end
    }

    #[inline]
    pub(super) fn get_row(&self, row_id: u64) -> Option<&[u8]> {
        if !self.contains(row_id) {
            return None;
        }
        let rel = (row_id - self.start_row) as usize;
        let cid = rel / self.rows_per_chunk;
        let off = (rel % self.rows_per_chunk) * self.row_bytes;
        let buf = self.chunks.get(cid)?.get()?;
        buf.get(off..off + self.row_bytes)
    }

    pub(super) fn spawn_background_loader(self: &Arc<Self>, path: PathBuf, label: String) {
        if self.chunks.is_empty() {
            return;
        }
        let slab = Arc::clone(self);
        let _ = thread::Builder::new()
            .name(format!("engram-slab-{label}"))
            .spawn(move || {
                if let Err(e) = slab.load_all_blocking(&path, &label) {
                    warn!(label, path = %path.display(), error = %e, "Engram RAM slab loader stopped");
                }
            });
    }

    fn load_all_blocking(&self, path: &Path, label: &str) -> Result<()> {
        if let Ok(raw) = std::env::var("ONECAT_ENGRAM_LOAD_DELAY_S")
            && let Ok(secs) = raw.trim().parse::<u64>()
            && secs > 0
        {
            info!(
                label,
                delay_s = secs,
                "deferring background Engram RAM slab load so cluster .1cw boot finishes first"
            );
            thread::sleep(Duration::from_secs(secs));
        }
        let file = File::open(path)
            .with_context(|| format!("failed to open Engram slab file {}", path.display()))?;
        let total_chunks = self.chunks.len();
        let total_gb = (self.num_rows as f64 * self.row_bytes as f64) / 1_073_741_824.0;
        let t0 = Instant::now();
        info!(
            label,
            start_row = self.start_row,
            num_rows = self.num_rows,
            total_gb = format_args!("{total_gb:.2}"),
            path = %path.display(),
            "starting background Engram RAM slab load"
        );
        let mut next_log_pct = 25usize;
        for cid in 0..total_chunks {
            let chunk_start_rel = (cid * self.rows_per_chunk) as u64;
            let rows_in_chunk = (self.num_rows - chunk_start_rel).min(self.rows_per_chunk as u64);
            let nbytes = (rows_in_chunk as usize) * self.row_bytes;
            let file_off = self.base + (self.start_row + chunk_start_rel) * (self.row_bytes as u64);
            let mut buf = vec![0u8; nbytes];
            file.read_exact_at(&mut buf, file_off).with_context(|| {
                format!("read_exact_at failed at chunk {cid} (off={file_off}, len={nbytes})")
            })?;
            // Immediately drop the raw file chunk from Linux page cache so 47 GiB anonymous RAM
            // slabs never collide with 47 GiB page cache and push slab pages into disk swap!
            onecat_ops::host::fadvise_dontneed(&file, file_off as i64, nbytes as i64);
            let _ = self.chunks[cid].set(buf);
            let done = self.loaded_chunks.fetch_add(1, Ordering::Release) + 1;
            let pct = (done * 100) / total_chunks;
            if pct >= next_log_pct || done == total_chunks {
                let loaded_gb = (done as f64 / total_chunks as f64) * total_gb;
                info!(
                    label,
                    pct,
                    loaded_gb = format_args!("{loaded_gb:.2}"),
                    total_gb = format_args!("{total_gb:.2}"),
                    elapsed_s = format_args!("{:.1}", t0.elapsed().as_secs_f64()),
                    "Engram RAM slab progress"
                );
                while next_log_pct <= pct {
                    next_log_pct += 25;
                }
            }
        }
        // Flush any trailing OS/NFS readahead pages once the full RAM slab is loaded. A table
        // inside a shared .gguf drops only its own range: the other layer's rows stay cached.
        if self.base == 0 {
            onecat_ops::host::fadvise_dontneed(&file, 0, 0);
        } else {
            let start = self.base + self.start_row * self.row_bytes as u64;
            let len = self.num_rows * self.row_bytes as u64;
            onecat_ops::host::fadvise_dontneed(&file, start as i64, len as i64);
        }
        Ok(())
    }
}

/// Persistent TCP client pooling `TCP_NODELAY` connections to a remote IB Engram RAM peer.
pub(super) struct EngramPeerClient {
    addr: String,
    pub(super) split_row: u64,
    row_bytes: usize,
    pool: Mutex<Vec<TcpStream>>,
}

impl EngramPeerClient {
    pub(super) fn new(addr: String, split_row: u64, row_bytes: usize) -> Self {
        Self {
            addr,
            split_row,
            row_bytes,
            pool: Mutex::new(Vec::new()),
        }
    }

    fn connect_new(&self) -> Result<TcpStream> {
        let conn = TcpStream::connect(&self.addr)
            .with_context(|| format!("connect Engram peer {}", self.addr))?;
        let _ = conn.set_nodelay(true);
        let _ = conn.set_read_timeout(Some(ENGRAM_PEER_IO_TIMEOUT));
        let _ = conn.set_write_timeout(Some(ENGRAM_PEER_IO_TIMEOUT));
        Ok(conn)
    }

    fn take_conn(&self) -> Result<(TcpStream, bool)> {
        if let Ok(mut guard) = self.pool.lock()
            && let Some(conn) = guard.pop()
        {
            return Ok((conn, true));
        }
        Ok((self.connect_new()?, false))
    }

    fn put_conn(&self, conn: TcpStream) {
        if let Ok(mut guard) = self.pool.lock()
            && guard.len() < ENGRAM_PEER_MAX_CONNS
        {
            guard.push(conn);
        }
    }

    /// Fetches `row_ids` into `dst` (`row_ids.len() * row_bytes` bytes). Returns indices within
    /// `row_ids` that were NOT satisfied (e.g. peer still loading or temporarily unreachable),
    /// which the caller transparently satisfies from local disk `pread`.
    pub(super) fn fetch_rows(&self, row_ids: &[u64], dst: &mut [u8]) -> Vec<usize> {
        let count = row_ids.len();
        if count == 0 {
            return Vec::new();
        }
        if count < 4096 {
            return self.fetch_rows_single(row_ids, dst);
        }
        let stripes = 4usize.min(ENGRAM_PEER_MAX_CONNS);
        let chunk = count.div_ceil(stripes);
        let mut stripe_misses: Vec<(usize, Vec<usize>)> = Vec::with_capacity(stripes);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(stripes);
            let mut rem_ids = row_ids;
            let mut rem_dst = dst;
            let mut base = 0usize;
            while !rem_ids.is_empty() {
                let take = rem_ids.len().min(chunk);
                let (id_part, rest_ids) = rem_ids.split_at(take);
                let (dst_part, rest_dst) = rem_dst.split_at_mut(take * self.row_bytes);
                rem_ids = rest_ids;
                rem_dst = rest_dst;
                let part_base = base;
                base += take;
                handles
                    .push(s.spawn(move || (part_base, self.fetch_rows_single(id_part, dst_part))));
            }
            for h in handles {
                if let Ok(res) = h.join() {
                    stripe_misses.push(res);
                }
            }
        });
        let mut misses = Vec::new();
        for (part_base, local_misses) in stripe_misses {
            for m in local_misses {
                misses.push(part_base + m);
            }
        }
        misses
    }

    fn fetch_rows_single(&self, row_ids: &[u64], dst: &mut [u8]) -> Vec<usize> {
        let count = row_ids.len();
        if count == 0 {
            return Vec::new();
        }
        let (conn, reused) = match self.take_conn() {
            Ok(c) => c,
            Err(e) => {
                warn!(addr = %self.addr, count, error = %e, "Engram peer connect failed; falling back to disk");
                return (0..count).collect();
            }
        };
        match self.fetch_rows_with_conn(conn, row_ids, dst) {
            Ok(misses) => misses,
            Err(first_err) => {
                // Pooled idle TCP socket closed by peer: reconnect once before falling back to disk.
                if reused
                    && let Ok(fresh) = self.connect_new()
                    && let Ok(misses) = self.fetch_rows_with_conn(fresh, row_ids, dst)
                {
                    return misses;
                }
                warn!(addr = %self.addr, count, error = %first_err, "Engram peer fetch failed; falling back to disk");
                (0..count).collect()
            }
        }
    }

    fn fetch_rows_with_conn(
        &self,
        mut conn: TcpStream,
        row_ids: &[u64],
        dst: &mut [u8],
    ) -> Result<Vec<usize>> {
        let count = row_ids.len();

        let rb = self.row_bytes;
        let peer_magic = peer_magic(rb);
        let mut req = Vec::with_capacity(8 + count * 8);
        req.extend_from_slice(&peer_magic.to_le_bytes());
        req.extend_from_slice(&(count as u32).to_le_bytes());
        for &rid in row_ids {
            req.extend_from_slice(&rid.to_le_bytes());
        }
        conn.write_all(&req)?;

        let mut hdr = [0u8; 12];
        conn.read_exact(&mut hdr)?;
        let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let resp_count = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let flags = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        if magic != peer_magic || resp_count != count {
            bail!("invalid Engram peer response header (magic={magic:#x}, count={resp_count})");
        }

        let misses = if flags == ENGRAM_RESP_ALL_HIT {
            conn.read_exact(&mut dst[..count * rb])?;
            Vec::new()
        } else if flags == ENGRAM_RESP_PARTIAL {
            let bmp_len = count.div_ceil(8);
            let mut bmp = vec![0u8; bmp_len];
            conn.read_exact(&mut bmp)?;
            let mut miss_indices = Vec::new();
            for i in 0..count {
                let hit = ((bmp[i >> 3] >> (i & 7)) & 1) != 0;
                if hit {
                    let off = i * rb;
                    conn.read_exact(&mut dst[off..off + rb])?;
                } else {
                    miss_indices.push(i);
                }
            }
            miss_indices
        } else {
            bail!("unsupported Engram peer response flags={flags}");
        };

        self.put_conn(conn);
        Ok(misses)
    }
}

/// Combined local RAM slab + remote IB peer pool attached to `SharedEngramHost`.
pub(super) struct EngramRamPool {
    pub(super) local_slab: Option<Arc<ChunkedRowSlab>>,
    pub(super) peer: Option<Arc<EngramPeerClient>>,
}

impl EngramRamPool {
    pub(super) fn from_env(layer: usize, rows: &EngramRows, total_rows: u64) -> Self {
        let local_rows = std::env::var("ONECAT_ENGRAM_LOCAL_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .min(total_rows);
        let local_slab = if local_rows > 0 {
            let slab = Arc::new(ChunkedRowSlab::new(
                0,
                local_rows,
                ENGRAM_SLAB_ROWS_PER_CHUNK,
                rows.row_bytes(),
                rows.base,
            ));
            slab.spawn_background_loader(rows.path.clone(), format!("local-L{layer:02}"));
            Some(slab)
        } else {
            None
        };

        let peer_key = format!("ONECAT_ENGRAM_PEER_{layer:02}");
        let peer = std::env::var(&peer_key)
            .ok()
            .and_then(|spec| parse_peer_client_spec(&spec))
            .map(|(addr, split_row)| {
                info!(layer, addr = %addr, split_row, "attached remote IB Engram RAM peer");
                Arc::new(EngramPeerClient::new(addr, split_row, rows.row_bytes()))
            });

        Self { local_slab, peer }
    }
}

/// Request/response magic for rows of `row_bytes`: the FP8 rows keep the original "ENGR", so a
/// client and a server that disagree on the row format refuse each other (the client then
/// reads from disk) instead of exchanging rows of the wrong width.
fn peer_magic(row_bytes: usize) -> u32 {
    let fp8 = EngramRowCodec::Fp8Rows264.row_bytes() as u32;
    ENGRAM_PEER_MAGIC ^ (((row_bytes as u32) ^ fp8) << 8)
}

/// Opens the rows an `engram-XX.json` describes, for serving: its own `layer` and `rows`.
fn open_served_rows(json: &Path) -> Result<(EngramRows, u64)> {
    let raw = std::fs::read(json).with_context(|| format!("cannot read {}", json.display()))?;
    let meta: serde_json::Value =
        serde_json::from_slice(&raw).with_context(|| format!("invalid {}", json.display()))?;
    let layer = meta["layer"].as_u64().and_then(|n| usize::try_from(n).ok());
    let rows = meta["rows"].as_u64();
    let (Some(layer), Some(rows)) = (layer, rows) else {
        bail!("missing layer or rows in {}", json.display());
    };
    Ok((
        open_engram_rows(&json.with_extension("rows"), layer, rows)?,
        rows,
    ))
}

fn parse_peer_client_spec(spec: &str) -> Option<(String, u64)> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (addr, split_str) = trimmed.split_once(';')?;
    let split_row = split_str.trim().parse::<u64>().ok()?;
    Some((addr.trim().to_string(), split_row))
}

fn parse_peer_serve_spec(spec: &str) -> Option<(String, PathBuf, u64, Option<u64>)> {
    let parts: Vec<&str> = spec.trim().split(';').map(str::trim).collect();
    if parts.len() < 3 {
        return None;
    }
    let addr = parts[0].to_string();
    let path = PathBuf::from(parts[1]);
    let start_row = parts[2].parse::<u64>().ok()?;
    let end_row = parts.get(3).and_then(|s| s.parse::<u64>().ok());
    Some((addr, path, start_row, end_row))
}

/// Starts a background IB TCP Engram RAM peer server ONCE per process when `ONECAT_ENGRAM_SERVE`
/// is set (`<bind_addr>;<rows_path>;<start_row>[;<end_row>]`). `rows_path` is an FP8
/// `engram-XX.rows` file, or an `engram-XX.json` (which serves the rows it describes, e.g.
/// IQ4_NL rows inside the Engram .gguf). Runs non-blocking so GPU init and
/// CUDA Graph capture proceed at full speed while the 44 GiB RAM slab streams in.
pub fn maybe_start_engram_peer_server() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let Ok(spec) = std::env::var("ONECAT_ENGRAM_SERVE") else {
            return;
        };
        let Some((bind_addr, rows_path, start_row, opt_end)) = parse_peer_serve_spec(&spec) else {
            warn!(spec = %spec, "invalid ONECAT_ENGRAM_SERVE format (expected bind_addr;rows_path;start_row[;end_row])");
            return;
        };
        if let Err(e) = start_peer_server_on(
            &bind_addr,
            rows_path,
            start_row,
            opt_end,
            ENGRAM_SLAB_ROWS_PER_CHUNK,
        ) {
            warn!(bind_addr = %bind_addr, error = %e, "failed to start Engram RAM peer server");
        }
    });
}

fn start_peer_server_on(
    bind_addr: &str,
    rows_path: PathBuf,
    start_row: u64,
    opt_end: Option<u64>,
    rows_per_chunk: usize,
) -> Result<std::net::SocketAddr> {
    let (rows_path, row_bytes, base, total_rows) =
        if rows_path.extension().is_some_and(|e| e == "json") {
            let (rows, total_rows) = open_served_rows(&rows_path)?;
            (rows.path.clone(), rows.row_bytes(), rows.base, total_rows)
        } else {
            let meta = std::fs::metadata(&rows_path)
                .with_context(|| format!("missing Engram serve file {}", rows_path.display()))?;
            let rb = EngramRowCodec::Fp8Rows264.row_bytes();
            (rows_path, rb, 0, meta.len() / rb as u64)
        };
    let end_row = opt_end.unwrap_or(total_rows).min(total_rows);
    let num_rows = end_row.saturating_sub(start_row);
    if num_rows == 0 {
        bail!("ONECAT_ENGRAM_SERVE empty slice [{start_row}..{end_row})");
    }

    let listener = TcpListener::bind(bind_addr)
        .with_context(|| format!("bind Engram peer listener on {bind_addr}"))?;
    let local_addr = listener.local_addr()?;

    let slab = Arc::new(ChunkedRowSlab::new(
        start_row,
        num_rows,
        rows_per_chunk,
        row_bytes,
        base,
    ));
    slab.spawn_background_loader(rows_path, format!("peer-{}", local_addr.port()));

    let gather_pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .thread_name(|i| format!("engram-peer-gather-{i}"))
            .build()?,
    );

    info!(
        addr = %local_addr,
        start_row,
        end_row,
        num_rows,
        "Engram IB TCP RAM peer server listening"
    );

    thread::Builder::new()
        .name(format!("engram-peer-accept-{}", local_addr.port()))
        .spawn(move || {
            for incoming in listener.incoming() {
                let Ok(stream) = incoming else {
                    continue;
                };
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(None);
                let _ = stream.set_write_timeout(Some(ENGRAM_PEER_IO_TIMEOUT));
                let slab_c = Arc::clone(&slab);
                let pool_c = Arc::clone(&gather_pool);
                let _ = thread::Builder::new()
                    .name("engram-peer-conn".to_string())
                    .spawn(move || {
                        let _ = handle_peer_connection(stream, &slab_c, &pool_c, row_bytes);
                    });
            }
        })?;

    Ok(local_addr)
}

fn handle_peer_connection(
    mut stream: TcpStream,
    slab: &ChunkedRowSlab,
    gather_pool: &rayon::ThreadPool,
    rb: usize,
) -> Result<()> {
    let peer_magic = peer_magic(rb);
    let mut hdr = [0u8; 8];
    let mut id_bytes: Vec<u8> = Vec::new();
    let mut ids: Vec<u64> = Vec::new();
    let mut out_buf: Vec<u8> = Vec::new();

    loop {
        if stream.read_exact(&mut hdr).is_err() {
            return Ok(());
        }
        let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let count = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if magic != peer_magic || count > 2_097_152 {
            bail!("invalid Engram peer request header (magic={magic:#x}, count={count})");
        }
        id_bytes.resize(count * 8, 0);
        if count > 0 {
            stream.read_exact(&mut id_bytes)?;
        }
        ids.clear();
        ids.reserve(count);
        for &chunk in id_bytes.as_chunks::<8>().0 {
            ids.push(u64::from_le_bytes(chunk));
        }

        let all_hit = if slab.is_fully_loaded() {
            ids.iter().all(|&rid| slab.contains(rid))
        } else {
            ids.iter().all(|&rid| slab.get_row(rid).is_some())
        };
        if all_hit {
            let payload_bytes = count * rb;
            out_buf.resize(12 + payload_bytes, 0);
            out_buf[0..4].copy_from_slice(&peer_magic.to_le_bytes());
            out_buf[4..8].copy_from_slice(&(count as u32).to_le_bytes());
            out_buf[8..12].copy_from_slice(&ENGRAM_RESP_ALL_HIT.to_le_bytes());
            let body = &mut out_buf[12..];
            if count >= 512 {
                gather_pool.install(|| {
                    body.par_chunks_mut(rb)
                        .zip(ids.par_iter())
                        .for_each(|(dst, &rid)| {
                            if let Some(src) = slab.get_row(rid) {
                                dst.copy_from_slice(src);
                            }
                        });
                });
            } else {
                for (dst, &rid) in body.chunks_mut(rb).zip(&ids) {
                    if let Some(src) = slab.get_row(rid) {
                        dst.copy_from_slice(src);
                    }
                }
            }
            stream.write_all(&out_buf)?;
        } else {
            let bmp_len = count.div_ceil(8);
            let mut bmp = vec![0u8; bmp_len];
            let mut hit_count = 0usize;
            for (i, &rid) in ids.iter().enumerate() {
                if slab.get_row(rid).is_some() {
                    bmp[i >> 3] |= 1u8 << (i & 7);
                    hit_count += 1;
                }
            }
            out_buf.clear();
            out_buf.reserve(12 + bmp_len + hit_count * rb);
            out_buf.extend_from_slice(&peer_magic.to_le_bytes());
            out_buf.extend_from_slice(&(count as u32).to_le_bytes());
            out_buf.extend_from_slice(&ENGRAM_RESP_PARTIAL.to_le_bytes());
            out_buf.extend_from_slice(&bmp);
            for &rid in &ids {
                if let Some(src) = slab.get_row(rid) {
                    out_buf.extend_from_slice(src);
                }
            }
            stream.write_all(&out_buf)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DSV41_ENGRAM_ROW_BYTES: usize = EngramRowCodec::Fp8Rows264.row_bytes();

    #[test]
    fn engram_peer_and_local_slab_roundtrip_bit_exact() -> Result<()> {
        let dir =
            std::env::temp_dir().join(format!("onecat_engram_peer_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("engram-01.rows");

        let total_rows = 256u64;
        let mut raw = vec![0u8; (total_rows as usize) * DSV41_ENGRAM_ROW_BYTES];
        for r in 0..total_rows {
            let base = (r as usize) * DSV41_ENGRAM_ROW_BYTES;
            for b in 0..DSV41_ENGRAM_ROW_BYTES {
                raw[base + b] = ((r.wrapping_mul(31) + (b as u64)) & 0xFF) as u8;
            }
        }
        {
            let mut f = File::create(&path)?;
            f.write_all(&raw)?;
        }

        // Start loopback peer serving [140..256) in 32-row chunks.
        let addr = start_peer_server_on("127.0.0.1:0", path.clone(), 140, None, 32)?;
        // Wait briefly for the tiny 67 KB synthetic file to load into RAM slab.
        let client = EngramPeerClient::new(addr.to_string(), 140, DSV41_ENGRAM_ROW_BYTES);
        let query_ids: Vec<u64> = (140..256).step_by(3).collect();
        let mut dst = vec![0u8; query_ids.len() * DSV41_ENGRAM_ROW_BYTES];
        let mut misses = vec![0usize];
        for _ in 0..50 {
            misses = client.fetch_rows(&query_ids, &mut dst);
            if misses.is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            misses.is_empty(),
            "peer should serve all rows in [140..256)"
        );
        for (i, &rid) in query_ids.iter().enumerate() {
            let got = &dst[i * DSV41_ENGRAM_ROW_BYTES..(i + 1) * DSV41_ENGRAM_ROW_BYTES];
            let exp = &raw[(rid as usize) * DSV41_ENGRAM_ROW_BYTES
                ..(rid as usize + 1) * DSV41_ENGRAM_ROW_BYTES];
            assert_eq!(got, exp, "row {rid} mismatch");
        }

        // Local slab covering [0..100).
        let local = Arc::new(ChunkedRowSlab::new(0, 100, 32, DSV41_ENGRAM_ROW_BYTES, 0));
        local.load_all_blocking(&path, "test-local")?;
        for rid in 0..100u64 {
            let got = local.get_row(rid).context("local slab hit expected")?;
            let exp = &raw[(rid as usize) * DSV41_ENGRAM_ROW_BYTES
                ..(rid as usize + 1) * DSV41_ENGRAM_ROW_BYTES];
            assert_eq!(got, exp);
        }
        assert!(local.get_row(100).is_none());

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn engram_peer_serves_iq4nl_rows_inside_a_gguf_from_their_json() -> Result<()> {
        const RB: usize = 144;
        let dir = std::env::temp_dir().join(format!(
            "onecat_engram_peer_iq4_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let gguf = dir.join("engram.gguf");
        let (base, total_rows) = (4096u64, 64u64);
        let mut raw = vec![0xEEu8; base as usize];
        raw.extend((0..total_rows as usize * RB).map(|i| (i * 7 % 251) as u8));
        File::create(&gguf)?.write_all(&raw)?;
        let json = dir.join("engram-14.json");
        std::fs::write(
            &json,
            serde_json::json!({
                "layer": 14, "codec": "iq4_nl", "file": "engram.gguf", "offset": base,
                "rows": total_rows, "row_bytes": RB,
            })
            .to_string(),
        )?;
        let row = |rid: u64| &raw[(base + rid * RB as u64) as usize..][..RB];

        let addr = start_peer_server_on("127.0.0.1:0", json, 10, None, 16)?;
        let ids: Vec<u64> = (10..64).step_by(5).collect();
        let mut dst = vec![0u8; ids.len() * RB];
        let client = EngramPeerClient::new(addr.to_string(), 10, RB);
        let mut misses = vec![0usize];
        for _ in 0..50 {
            misses = client.fetch_rows(&ids, &mut dst);
            if misses.is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(misses.is_empty());
        for (got, &rid) in dst.chunks(RB).zip(&ids) {
            assert_eq!(got, row(rid), "row {rid} mismatch");
        }
        // A client expecting FP8 rows is refused by the IQ4_NL server and falls back to disk.
        let fp8 = EngramPeerClient::new(addr.to_string(), 10, DSV41_ENGRAM_ROW_BYTES);
        let mut fp8_dst = vec![0u8; DSV41_ENGRAM_ROW_BYTES];
        assert_eq!(fp8.fetch_rows(&[10], &mut fp8_dst), vec![0]);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
