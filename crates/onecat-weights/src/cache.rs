// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Transparent `.1cw` disk pack cache with deterministic 128-bit
// FNV-1a fingerprinting, header validation, and atomic commit staging directories.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, bail};

use crate::auto_pack::HfPackOptions;
use crate::format::{OnecwHeader, fnv1a_64};
use crate::loader::WeightArena;

const FNV1A_128_OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const FNV1A_128_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct Fnv1a128(u128);
impl Fnv1a128 {
    fn new() -> Self {
        Self(FNV1A_128_OFFSET)
    }
    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ (b as u128)).wrapping_mul(FNV1A_128_PRIME);
        }
    }
    fn update_lp(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }
}

/// Deterministic cache key describing a packed `.1cw` artifact for a source model and topology.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackCacheKey {
    pub model_path: PathBuf,
    pub tp_size: u32,
    pub pp_size: u32,
    pub pp_stage: u32,
    pub quant_tag: String,
    pub format_version: u32,
}

impl PackCacheKey {
    /// Deterministic 128-bit FNV-1a fingerprint hashing `config.json` bytes + sorted shard
    /// filenames, sizes, and modification times (SipHash-free).
    pub fn fingerprint(&self) -> Result<u128> {
        let mut h = Fnv1a128::new();
        h.update(b"1cat-pack-cache-v1\0");
        h.update(&self.tp_size.to_le_bytes());
        h.update(&self.pp_size.to_le_bytes());
        h.update(&self.pp_stage.to_le_bytes());
        h.update(&self.format_version.to_le_bytes());
        h.update_lp(self.quant_tag.as_bytes());
        hash_source(&self.model_path, &mut h)?;
        Ok(h.0)
    }

    pub fn fingerprint_hex(&self) -> Result<String> {
        Ok(format!("{:032x}", self.fingerprint()?))
    }
}

fn hash_source(path: &Path, h: &mut Fnv1a128) -> Result<()> {
    if path.is_dir() {
        hash_model_dir(path, h)
    } else {
        hash_single_file(path, h)
    }
}

/// Include every overlay in its role, using the same cheap fingerprint as the main weights.
pub(crate) fn pack_tag(base: &str, opts: &HfPackOptions) -> Result<String> {
    let sources = [&opts.dflash2_dir, &opts.dspark_dir, &opts.embed_from];
    if sources.iter().all(|p| p.is_none()) && opts.dedup_replicated && opts.layer_split.is_none() {
        // Preserve the original cache identity for ordinary packs without overlays.
        return Ok(if opts.prepack_qpn2 {
            format!("{base}_{:016x}", fnv1a_64(b"|||1"))
        } else {
            base.to_owned()
        });
    }
    let mut h = Fnv1a128::new();
    h.update(&[u8::from(opts.prepack_qpn2), u8::from(opts.dedup_replicated)]);
    h.update_lp(opts.layer_split.as_deref().unwrap_or_default().as_bytes());
    for source in sources {
        h.update(&[u8::from(source.is_some())]);
        if let Some(path) = source {
            let path = fs::canonicalize(path)
                .with_context(|| format!("cannot resolve pack overlay '{}'", path.display()))?;
            h.update_lp(path.as_os_str().as_encoded_bytes());
            hash_source(&path, &mut h)?;
        }
    }
    Ok(format!("{base}_{:032x}", h.0))
}

fn hash_file_stat(name: &str, path: &Path, h: &mut Fnv1a128) -> Result<()> {
    let md = fs::metadata(path).with_context(|| format!("failed to stat '{}'", path.display()))?;
    h.update_lp(name.as_bytes());
    h.update(&md.len().to_le_bytes());
    let (secs, nanos) = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or((0u64, 0u32), |d| (d.as_secs(), d.subsec_nanos()));
    h.update(&secs.to_le_bytes());
    h.update(&nanos.to_le_bytes());
    Ok(())
}

fn hash_model_dir(dir: &Path, h: &mut Fnv1a128) -> Result<()> {
    let cfg = dir.join("config.json");
    if cfg.is_file() {
        h.update(b"config.json\0");
        h.update_lp(
            &fs::read(&cfg).with_context(|| format!("failed to read '{}'", cfg.display()))?,
        );
    }
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("failed to scan '{}'", dir.display()))? {
        let entry = entry?;
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let l = name.to_ascii_lowercase();
        if l.ends_with(".safetensors")
            || l.ends_with(".safetensors.index.json")
            || l.ends_with(".gguf")
            || l.ends_with(".1cw")
            || l == "generation_config.json"
        {
            files.push((name, p));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    h.update(&(files.len() as u64).to_le_bytes());
    for (name, p) in files {
        hash_file_stat(&name, &p, h)?;
    }
    Ok(())
}

fn hash_single_file(path: &Path, h: &mut Fnv1a128) -> Result<()> {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    hash_file_stat(&name, path, h)?;
    if !name
        .to_ascii_lowercase()
        .ends_with(".safetensors.index.json")
    {
        return Ok(());
    }
    let raw = fs::read(path).with_context(|| format!("failed to read '{}'", path.display()))?;
    h.update_lp(&raw);
    let Some(parent) = path.parent() else {
        return Ok(());
    };
    let cfg = parent.join("config.json");
    if cfg.is_file() {
        h.update(b"config.json\0");
        h.update_lp(&fs::read(&cfg)?);
    }
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw)
        && let Some(map) = val.get("weight_map").and_then(|v| v.as_object())
    {
        let mut shards: Vec<String> = map
            .values()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        shards.sort();
        shards.dedup();
        for s in shards {
            let sp = parent.join(&s);
            if sp.is_file() {
                hash_file_stat(&s, &sp, h)?;
            }
        }
    }
    Ok(())
}

/// Transparent on-disk `.1cw` pack cache manager.
#[derive(Debug, Clone)]
pub struct PackCache {
    root: PathBuf,
}

impl PackCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Resolves default root: `$ONECAT_CACHE_DIR` -> `$HOME/.cache/1cat/packs` -> temp fallback.
    pub fn default_location() -> Self {
        let env_dir = std::env::var_os("ONECAT_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let home_dir = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::new(Self::resolve_root(env_dir.as_deref(), home_dir.as_deref()))
    }

    pub fn resolve_root(env_override: Option<&Path>, home: Option<&Path>) -> PathBuf {
        if let Some(dir) = env_override.filter(|d| !d.as_os_str().is_empty()) {
            return dir.to_path_buf();
        }
        if let Some(h) = home.filter(|d| !d.as_os_str().is_empty()) {
            return h.join(".cache").join("1cat").join("packs");
        }
        std::env::temp_dir().join("1cat-packs")
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn entry_dir(&self, key: &PackCacheKey) -> Result<PathBuf> {
        Ok(self.root.join(key.fingerprint_hex()?))
    }

    /// Returns the cached pack dir iff `rank0.1cw..rank{tp-1}.1cw` all exist and pass header checks.
    pub fn lookup(&self, key: &PackCacheKey) -> Result<Option<PathBuf>> {
        if key.tp_size == 0 {
            return Ok(None);
        }
        let dir = self.entry_dir(key)?;
        if !dir.is_dir() {
            return Ok(None);
        }
        if (key.format_version != 0 && key.format_version != crate::format::ONECW_VERSION)
            || WeightArena::validate_pack(
                &dir,
                key.tp_size as usize,
                key.pp_size as usize,
                key.pp_stage as usize,
            )
            .is_err()
        {
            return Ok(None);
        }
        Ok(Some(dir))
    }

    /// Acquires an exclusive cross-process file lock for `key` so concurrent `onecat` launches
    /// targeting the same unpacked HF/GGUF model serialize cleanly and reuse the committed pack.
    pub fn acquire_lock(&self, key: &PackCacheKey) -> Result<PackCacheLock> {
        fs::create_dir_all(&self.root)?;
        let file = self.lock_file(&key.fingerprint_hex()?)?;
        file.lock()?;
        Ok(PackCacheLock { _file: file })
    }

    fn lock_file(&self, hex: &str) -> Result<File> {
        let lock_path = self.root.join(format!(".lock-{hex}"));
        fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("failed to open pack lock '{}'", lock_path.display()))
    }

    /// Only committed fingerprint directories with a real rank-0 header belong to this cache.
    pub fn entries(&self) -> Result<Vec<PathBuf>> {
        let mut packs = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let name = entry.file_name();
            let hex = name.as_encoded_bytes();
            if hex.len() != 32
                || !hex.iter().all(u8::is_ascii_hexdigit)
                || !entry.file_type()?.is_dir()
            {
                continue;
            }
            let rank = entry.path().join("rank0.1cw");
            if rank.symlink_metadata().is_ok_and(|m| m.is_file())
                && OnecwHeader::open(&rank).is_ok_and(|(_, hdr)| hdr.rank == 0)
            {
                packs.push(entry.path());
            }
        }
        Ok(packs)
    }

    /// Skip concurrent writers instead of deleting their newly committed output.
    pub fn clear(&self) -> Result<(usize, u64, usize)> {
        let (mut removed, mut freed, mut busy) = (0, 0, 0);
        for dir in self.entries()? {
            let Some(hex) = dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let file = self.lock_file(hex)?;
            match file.try_lock() {
                Ok(()) => (),
                Err(fs::TryLockError::WouldBlock) => {
                    busy += 1;
                    continue;
                }
                Err(fs::TryLockError::Error(e)) => return Err(e.into()),
            }
            let mut bytes = 0;
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                if entry.file_type()?.is_file() {
                    bytes += entry.metadata()?.len();
                }
            }
            fs::remove_dir_all(&dir)
                .with_context(|| format!("failed to remove '{}'", dir.display()))?;
            removed += 1;
            freed += bytes;
        }
        Ok((removed, freed, busy))
    }

    /// Pre-flight free disk space check before writing a `.1cw` pack into `self.root`.
    /// Requires `source_weight_bytes + 2 GiB` headroom so auto-packing never fills `/` silently.
    pub fn check_disk_space(&self, model_path: &Path) -> Result<()> {
        fs::create_dir_all(&self.root)?;
        let Some(avail) = available_disk_bytes(&self.root) else {
            return Ok(());
        };
        let src_bytes = estimate_source_weight_bytes(model_path);
        const HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;
        let needed = src_bytes.saturating_add(HEADROOM_BYTES);
        if src_bytes > 0 && avail < needed {
            let gib = (1024u64 * 1024 * 1024) as f64;
            bail!(
                "insufficient disk space in pack cache '{}': {:.2} GiB free, need ~{:.2} GiB ({:.2} GiB weights + 2.00 GiB headroom). Pass `--cache-dir /path/on/larger/disk` or set ONECAT_CACHE_DIR.",
                self.root.display(),
                avail as f64 / gib,
                needed as f64 / gib,
                src_bytes as f64 / gib,
            );
        }
        Ok(())
    }

    /// Creates a unique staging directory for writing `.1cw` rank files atomically.
    pub fn begin_write(&self, key: &PackCacheKey) -> Result<TempPackDir> {
        fs::create_dir_all(&self.root)?;
        let hex = key.fingerprint_hex()?;
        let target_dir = self.root.join(&hex);
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_dir = self
            .root
            .join(format!(".tmp-{hex}-{}-{seq}", std::process::id()));
        fs::create_dir_all(&temp_dir)?;
        Ok(TempPackDir {
            temp_dir,
            target_dir,
            committed: false,
        })
    }

    pub fn invalidate(&self, key: &PackCacheKey) -> Result<bool> {
        let dir = self.entry_dir(key)?;
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// Exclusive cross-process lock guard held while packing a cache key into `.1cw`.
pub struct PackCacheLock {
    _file: File,
}

#[cfg(unix)]
pub(crate) fn available_disk_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    let frsize = if stat.f_frsize > 0 {
        stat.f_frsize as u64
    } else {
        stat.f_bsize as u64
    };
    Some((stat.f_bavail as u64).saturating_mul(frsize))
}

#[cfg(not(unix))]
pub(crate) fn available_disk_bytes(_path: &Path) -> Option<u64> {
    None
}

fn estimate_source_weight_bytes(model_path: &Path) -> u64 {
    if model_path.is_file() {
        return fs::metadata(model_path).map_or(0, |m| m.len());
    }
    let mut total = 0u64;
    if let Ok(rd) = fs::read_dir(model_path) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() {
                let l = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if l.ends_with(".safetensors") || l.ends_with(".gguf") || l.ends_with(".bin") {
                    total = total.saturating_add(fs::metadata(&p).map_or(0, |m| m.len()));
                }
            }
        }
    }
    total
}

/// Staging directory returned by [`PackCache::begin_write`]; auto-cleaned on drop unless committed.
pub struct TempPackDir {
    temp_dir: PathBuf,
    target_dir: PathBuf,
    committed: bool,
}

impl TempPackDir {
    pub fn path(&self) -> &Path {
        &self.temp_dir
    }
    pub fn target_path(&self) -> &Path {
        &self.target_dir
    }
    pub fn rank_path(&self, rank: u32) -> PathBuf {
        self.temp_dir.join(format!("rank{rank}.1cw"))
    }

    /// Atomically publishes the staged directory into the cache under its fingerprint key.
    pub fn commit(mut self) -> Result<PathBuf> {
        if let Err(first_err) = fs::rename(&self.temp_dir, &self.target_dir) {
            if !self.target_dir.exists() {
                return Err(first_err).with_context(|| {
                    format!(
                        "failed to rename '{}' -> '{}'",
                        self.temp_dir.display(),
                        self.target_dir.display()
                    )
                });
            }
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let backup = self
                .target_dir
                .with_file_name(format!(".old-{}-{seq}", std::process::id()));
            fs::rename(&self.target_dir, &backup)?;
            if let Err(e) = fs::rename(&self.temp_dir, &self.target_dir) {
                let _ = fs::rename(&backup, &self.target_dir);
                return Err(e.into());
            }
            let _ = fs::remove_dir_all(&backup);
        }
        self.committed = true;
        Ok(self.target_dir.clone())
    }
}

impl Drop for TempPackDir {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_dir_all(&self.temp_dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{ONECW_DATA_ALIGN, ONECW_HEADER_BYTES, ONECW_MAGIC, ONECW_VERSION};

    struct TempRoot(PathBuf);
    impl TempRoot {
        fn new(tag: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir()
                .join(format!("onecat_cache_{tag}_{}_{seq}", std::process::id()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_dummy_1cw(path: &Path, rank: u32, tp_size: u32, pp_size: u32) {
        let hdr = OnecwHeader {
            magic: ONECW_MAGIC,
            version: ONECW_VERSION,
            header_bytes: ONECW_HEADER_BYTES,
            manifest_offset: 80,
            manifest_bytes: 2,
            data_offset: ONECW_DATA_ALIGN,
            data_bytes: 16,
            manifest_fnv64: 0,
            rank,
            world_size: tp_size * pp_size,
            tp_size,
            pp_size,
            flags: 0,
            reserved: 0,
        };
        let mut buf = vec![0u8; (ONECW_DATA_ALIGN + 16) as usize];
        buf[0..80].copy_from_slice(&hdr.to_bytes());
        buf[80..82].copy_from_slice(b"{}");
        fs::write(path, buf).unwrap();
    }

    #[test]
    fn pack_preflight_identifies_the_offending_shard_before_tp_startup() {
        let tmp = TempRoot::new("preflight");
        let dir = &tmp.0;
        let path = dir.join("rank1.1cw");
        write_dummy_1cw(&dir.join("rank0.1cw"), 0, 2, 1);
        let check = || WeightArena::validate_pack(dir, 2, 1, 0);
        assert!(check().unwrap_err().to_string().contains("rank1.1cw"));
        write_dummy_1cw(&path, 0, 2, 1);
        assert!(check().unwrap_err().to_string().contains("expected rank 1"));
        write_dummy_1cw(&path, 1, 2, 1);
        check().unwrap();
        assert!(WeightArena::validate_pack(dir, 2, 4, 1).is_err());
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(ONECW_DATA_ALIGN)
            .unwrap();
        assert!(check().unwrap_err().to_string().contains("truncated"));
    }

    #[test]
    fn overlays_and_packing_options_participate_in_cache_identity() {
        let tmp = TempRoot::new("overlay");
        let mut opts = HfPackOptions::default();
        let tag = |o: &HfPackOptions| pack_tag("hf", o).unwrap();
        assert_eq!(tag(&opts), "hf");
        opts.dflash2_dir = Some(tmp.0.clone());
        let shard = tmp.0.join("model.safetensors");
        fs::write(&shard, b"v1").unwrap();
        let original = tag(&opts);
        fs::write(&shard, b"new weights").unwrap();
        let updated = tag(&opts);
        assert_ne!(original, updated);
        assert_eq!(updated, tag(&opts));
        opts.dspark_dir = opts.dflash2_dir.take();
        assert_ne!(updated, tag(&opts));
        let dspark = tag(&opts);
        opts.layer_split = Some("10,12".into());
        assert_ne!(dspark, tag(&opts));
        fs::remove_file(&shard).unwrap();
        opts.embed_from = Some(shard);
        assert!(pack_tag("hf", &opts).is_err());
    }

    #[test]
    fn clear_preserves_user_data_staging_and_busy_entries() {
        let tmp = TempRoot::new("clear");
        let cache = PackCache::new(&tmp.0);
        let model = tmp.0.join("model");
        fs::create_dir(&model).unwrap();
        write_dummy_1cw(&model.join("rank0.1cw"), 0, 1, 1);
        let fake = tmp.0.join("a".repeat(32));
        fs::create_dir(&fake).unwrap();
        fs::write(fake.join("rank0.1cw"), b"user data").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&model, tmp.0.join("b".repeat(32))).unwrap();
        let key = PackCacheKey {
            model_path: model.clone(),
            tp_size: 1,
            pp_size: 1,
            pp_stage: 0,
            quant_tag: "test".into(),
            format_version: ONECW_VERSION,
        };
        let lock = cache.acquire_lock(&key).unwrap();
        let stage = cache.begin_write(&key).unwrap();
        write_dummy_1cw(&stage.rank_path(0), 0, 1, 1);
        let published = stage.commit().unwrap();
        let staging = cache.begin_write(&key).unwrap();
        assert_eq!(cache.entries().unwrap(), vec![published.clone()]);
        assert_eq!(cache.clear().unwrap(), (0, 0, 1));
        drop(lock);
        assert_eq!(cache.clear().unwrap().0, 1);
        assert!(!published.exists());
        assert!(staging.path().exists() && fake.exists() && model.exists());
    }

    #[test]
    fn pack_cache_roundtrip_atomic_commit_and_invalidation() {
        let tmp = TempRoot::new("rt");
        let model_dir = tmp.0.join("model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), br#"{"hidden_size":4096}"#).unwrap();
        fs::write(model_dir.join("model.safetensors"), b"dummy-shard-bytes").unwrap();

        let cache = PackCache::new(tmp.0.join("packs"));
        let key = PackCacheKey {
            model_path: model_dir.clone(),
            tp_size: 2,
            pp_size: 1,
            pp_stage: 0,
            quant_tag: "fp16".into(),
            format_version: ONECW_VERSION,
        };
        assert!(cache.lookup(&key).unwrap().is_none());

        let aborted = {
            let s = cache.begin_write(&key).unwrap();
            write_dummy_1cw(&s.rank_path(0), 0, 2, 1);
            s.path().to_path_buf()
        };
        assert!(!aborted.exists() && cache.lookup(&key).unwrap().is_none());

        let s = cache.begin_write(&key).unwrap();
        write_dummy_1cw(&s.rank_path(0), 0, 2, 1);
        write_dummy_1cw(&s.rank_path(1), 1, 2, 1);
        let published = s.commit().unwrap();
        assert_eq!(cache.lookup(&key).unwrap(), Some(published.clone()));

        let mut key_q = key.clone();
        key_q.quant_tag = "nvfp4".into();
        assert_ne!(key.fingerprint().unwrap(), key_q.fingerprint().unwrap());
        assert!(cache.lookup(&key_q).unwrap().is_none());

        fs::write(published.join("rank1.1cw"), b"BADMAGIC").unwrap();
        assert!(cache.lookup(&key).unwrap().is_none());

        let s2 = cache.begin_write(&key).unwrap();
        write_dummy_1cw(&s2.rank_path(0), 0, 2, 1);
        write_dummy_1cw(&s2.rank_path(1), 1, 2, 1);
        s2.commit().unwrap();
        assert!(cache.lookup(&key).unwrap().is_some());

        let fp0 = key.fingerprint().unwrap();
        fs::write(model_dir.join("config.json"), br#"{"hidden_size":5120}"#).unwrap();
        assert_ne!(key.fingerprint().unwrap(), fp0);
        assert!(cache.lookup(&key).unwrap().is_none());

        assert_eq!(
            PackCache::resolve_root(Some(Path::new("/tmp/custom")), Some(Path::new("/home/u"))),
            PathBuf::from("/tmp/custom")
        );
        assert_eq!(
            PackCache::resolve_root(None, Some(Path::new("/home/u"))),
            PathBuf::from("/home/u/.cache/1cat/packs")
        );

        let _lock = cache.acquire_lock(&key).unwrap();
        assert!(cache.check_disk_space(&model_dir).is_ok());
    }
}
