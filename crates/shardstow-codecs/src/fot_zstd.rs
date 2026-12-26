use std::ffi::CString;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use bytes::Bytes;
use futures_util::stream;
use shardstow_core::{manifest_id_from_bytes, BoxStream, CodecError, CodecId, ColdCodec};

#[repr(C)]
struct FotVocab {
    _private: [u8; 0],
}

#[repr(C)]
struct FotTable {
    _private: [u8; 0],
}

extern "C" {
    fn fot_vocab_load(path: *const std::ffi::c_char) -> *mut FotVocab;
    fn fot_vocab_free(v: *mut FotVocab);
    fn fot_table_load(path: *const std::ffi::c_char) -> *mut FotTable;
    fn fot_table_free(t: *mut FotTable);

    fn pl_fot_encode_default(
        v: *const FotVocab,
        t: *const FotTable,
        input: *const u8,
        n: usize,
        out: *mut *mut u8,
        out_n: *mut usize,
    ) -> std::ffi::c_int;
    fn pl_fot_decode_single(
        v: *const FotVocab,
        t: *const FotTable,
        input: *const u8,
        n: usize,
        out: *mut *mut u8,
        out_n: *mut usize,
    ) -> std::ffi::c_int;
    fn pl_fot_free(ptr: *mut std::ffi::c_void);
    fn pl_fot_hashes(v: *const FotVocab, t: *const FotTable, vh: *mut u32, th: *mut u32);
    fn pl_fot_vocab_n(v: *const FotVocab) -> u32;
    fn pl_fot_vocab_maxlen(v: *const FotVocab) -> u32;
}

/// Immutable loaded `cl100k_base` vocabulary and optional rank table for `avocardio/fot`.
///
/// Both `fot_encode` and `fot_decode` accept `const` pointers and allocate per-call scratch
/// state, so sharing across threads after construction is sound.
pub struct FotAssets {
    vocab: *mut FotVocab,
    table: *mut FotTable,
    vocab_hash: u32,
    table_hash: u32,
    vocab_n: u32,
    vocab_maxlen: u32,
    lens: Box<[u8]>,
    order: Option<Box<[u32]>>,
}

// Safety: `fot_vocab` and `fot_table` are never mutated after `fot_vocab_load`/`fot_table_load`.
unsafe impl Send for FotAssets {}
unsafe impl Sync for FotAssets {}

impl Drop for FotAssets {
    fn drop(&mut self) {
        unsafe {
            if !self.table.is_null() {
                fot_table_free(self.table);
            }
            if !self.vocab.is_null() {
                fot_vocab_free(self.vocab);
            }
        }
    }
}

impl std::fmt::Debug for FotAssets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FotAssets")
            .field("vocab_n", &self.vocab_n)
            .field("vocab_maxlen", &self.vocab_maxlen)
            .field("vocab_hash", &format_args!("{:#010x}", self.vocab_hash))
            .field("table_hash", &format_args!("{:#010x}", self.table_hash))
            .finish()
    }
}

fn validate_fotv(bytes: &[u8]) -> Result<Box<[u8]>, CodecError> {
    if bytes.len() < 8 || &bytes[..4] != b"FOTV" {
        return Err(CodecError::InvalidPayload(
            "invalid FOT vocab header".into(),
        ));
    }
    let n = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if n < 256 || (n as usize) > (bytes.len() - 8) / 2 {
        return Err(CodecError::InvalidPayload(
            "invalid FOT vocab token count".into(),
        ));
    }
    let mut lens = Vec::with_capacity(n as usize);
    let mut seen = [false; 256];
    let mut p = 8usize;
    for _ in 0..n {
        if p >= bytes.len() {
            return Err(CodecError::InvalidPayload("truncated FOT vocab".into()));
        }
        let l = bytes[p] as usize;
        p += 1;
        if l == 0 || p + l > bytes.len() {
            return Err(CodecError::InvalidPayload(
                "invalid FOT vocab token length".into(),
            ));
        }
        if l == 1 {
            seen[bytes[p] as usize] = true;
        }
        lens.push(l as u8);
        p += l;
    }
    if seen.iter().any(|&s| !s) {
        return Err(CodecError::InvalidPayload(
            "FOT vocab lacks one or more single-byte tokens".into(),
        ));
    }
    Ok(lens.into_boxed_slice())
}

fn validate_fott(bytes: &[u8], vocab_n: u32) -> Result<Box<[u32]>, CodecError> {
    if bytes.len() < 8 || &bytes[..4] != b"FOTT" {
        return Err(CodecError::InvalidPayload(
            "invalid FOT table header".into(),
        ));
    }
    let n = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if n != vocab_n || bytes.len() != 8 + (n as usize) * 4 {
        return Err(CodecError::InvalidPayload(
            "invalid FOT table size or token count mismatch".into(),
        ));
    }
    let mut order = Vec::with_capacity(n as usize);
    let mut seen = vec![false; n as usize];
    for i in 0..n as usize {
        let off = 8 + i * 4;
        let id = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        if id >= n || seen[id as usize] {
            return Err(CodecError::InvalidPayload(
                "FOT table is not a valid permutation".into(),
            ));
        }
        seen[id as usize] = true;
        order.push(id);
    }
    Ok(order.into_boxed_slice())
}

fn path_to_cstr(path: &Path) -> Result<CString, CodecError> {
    let s = path
        .to_str()
        .ok_or_else(|| CodecError::InvalidPayload("non-UTF-8 FOT asset path".into()))?;
    CString::new(s).map_err(|_| CodecError::InvalidPayload("NUL byte in FOT asset path".into()))
}

impl FotAssets {
    /// Load and validate a `FOTV` vocabulary and optional `FOTT` rank table.
    /// Returns `(assets, manifest_id)` where `manifest_id` hashes `vocab || table`.
    pub fn load(vocab_path: &Path, table_path: Option<&Path>) -> Result<(Arc<Self>, u64), CodecError> {
        let vocab_bytes = std::fs::read(vocab_path)
            .map_err(|e| CodecError::Decompress(format!("failed to read FOT vocab: {e}")))?;
        let lens = validate_fotv(&vocab_bytes)?;
        let vocab_n_checked = lens.len() as u32;

        let (order, manifest_id) = match table_path {
            Some(tp) => {
                let table_bytes = std::fs::read(tp)
                    .map_err(|e| CodecError::Decompress(format!("failed to read FOT table: {e}")))?;
                let ord = validate_fott(&table_bytes, vocab_n_checked)?;
                let mut combined = Vec::with_capacity(vocab_bytes.len() + table_bytes.len());
                combined.extend_from_slice(&vocab_bytes);
                combined.extend_from_slice(&table_bytes);
                (Some(ord), manifest_id_from_bytes(&combined))
            }
            None => (None, manifest_id_from_bytes(&vocab_bytes)),
        };

        let c_vocab = path_to_cstr(vocab_path)?;
        let c_table = match table_path {
            Some(tp) => Some(path_to_cstr(tp)?),
            None => None,
        };

        unsafe {
            let vocab = fot_vocab_load(c_vocab.as_ptr());
            if vocab.is_null() {
                return Err(CodecError::Decompress("fot_vocab_load returned null".into()));
            }
            let table = match &c_table {
                Some(ct) => {
                    let t = fot_table_load(ct.as_ptr());
                    if t.is_null() {
                        fot_vocab_free(vocab);
                        return Err(CodecError::Decompress("fot_table_load returned null".into()));
                    }
                    t
                }
                None => ptr::null_mut(),
            };
            let mut vocab_hash = 0u32;
            let mut table_hash = 0u32;
            pl_fot_hashes(vocab, table, &mut vocab_hash, &mut table_hash);
            let vocab_n = pl_fot_vocab_n(vocab);
            let vocab_maxlen = pl_fot_vocab_maxlen(vocab);
            if vocab_n != vocab_n_checked {
                if !table.is_null() {
                    fot_table_free(table);
                }
                fot_vocab_free(vocab);
                return Err(CodecError::InvalidPayload(
                    "FOT vocab count mismatch after load".into(),
                ));
            }
            Ok((
                Arc::new(Self {
                    vocab,
                    table,
                    vocab_hash,
                    table_hash,
                    vocab_n,
                    vocab_maxlen,
                    lens,
                    order,
                }),
                manifest_id,
            ))
        }
    }

    /// Look up `cl100k_base.vocab` (+ optional `cl100k_base.table`) in `dir` or `dir/fot`.
    /// Load and validate `FOTV`/`FOTT` directly from open `File` handles (e.g. Android SAF fds)
    /// without copying assets into app storage (uses `/proc/self/fd/<fd>` on Unix/Android).
    #[cfg(unix)]
    pub fn load_from_files(
        vocab_file: &mut File,
        table_file: Option<&mut File>,
    ) -> Result<(Arc<Self>, u64), CodecError> {
        use std::os::unix::io::AsRawFd;
        vocab_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| CodecError::Decompress(format!("seek FOT vocab fd: {e}")))?;
        let vocab_path = PathBuf::from(format!("/proc/self/fd/{}", vocab_file.as_raw_fd()));
        let table_path = match table_file {
            Some(tf) => {
                tf.seek(SeekFrom::Start(0))
                    .map_err(|e| CodecError::Decompress(format!("seek FOT table fd: {e}")))?;
                Some(PathBuf::from(format!("/proc/self/fd/{}", tf.as_raw_fd())))
            }
            None => None,
        };
        Self::load(&vocab_path, table_path.as_deref())
    }

    pub fn from_dir(dir: &Path) -> Result<(Arc<Self>, u64), CodecError> {
        let candidates = [dir.to_path_buf(), dir.join("fot")];
        for base in &candidates {
            let vocab_p = base.join("cl100k_base.vocab");
            if vocab_p.exists() {
                let table_p = base.join("cl100k_base.table");
                let table_opt = if table_p.exists() {
                    Some(table_p.as_path())
                } else {
                    None
                };
                return Self::load(&vocab_p, table_opt);
            }
        }
        Err(CodecError::Decompress(format!(
            "cl100k_base.vocab not found under {}",
            dir.display()
        )))
    }
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, CodecError> {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() || shift > 63 {
            return Err(CodecError::InvalidPayload("corrupt FOT1 varint".into()));
        }
        let byte = data[*pos];
        *pos += 1;
        v |= ((byte & 0x7f) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok(v);
        }
        shift += 7;
    }
}

/// Mirror every validation check in `fot.c::fot_decode` so corrupt input returns `CodecError`
/// instead of triggering `DIE()` / `exit(1)` inside C.
fn validate_fot1_stream(data: &[u8], assets: &FotAssets, expected_len: u32) -> Result<(), CodecError> {
    if data.len() < 14 || &data[..4] != b"FOT1" {
        return Err(CodecError::InvalidPayload("not a FOT1 stream".into()));
    }
    let vh = u32::from_le_bytes(data[4..8].try_into().unwrap());
    let th = u32::from_le_bytes(data[8..12].try_into().unwrap());
    if vh != assets.vocab_hash {
        return Err(CodecError::InvalidPayload("FOT1 vocab hash mismatch".into()));
    }
    let use_table = if th == 0 {
        false
    } else {
        if assets.table.is_null() || th != assets.table_hash {
            return Err(CodecError::InvalidPayload(
                "FOT1 static table hash mismatch".into(),
            ));
        }
        true
    };

    let t = data[12] as u32;
    let e = data[13] as u32;
    if t != 0 && (e < 1 || t + e > 255) {
        return Err(CodecError::InvalidPayload(
            "invalid FOT1 prefix parameters".into(),
        ));
    }
    let n2 = if t != 0 { (256 - t - e) * 256 } else { 0 };
    let v = assets.vocab_n as u64;
    let maxlen = assets.vocab_maxlen as u64;

    let mut pos = 14usize;
    let total = read_varint(data, &mut pos)?;
    let nb = read_varint(data, &mut pos)?;
    let k = read_varint(data, &mut pos)?;
    if total != expected_len as u64 {
        return Err(CodecError::InvalidPayload(format!(
            "FOT1 decoded length mismatch: expected {expected_len}, header says {total}"
        )));
    }
    let rem_hdr = (data.len() - pos) as u64;
    if k > v || k > rem_hdr || nb > rem_hdr / 3 {
        return Err(CodecError::InvalidPayload("corrupt FOT1 header".into()));
    }

    let mut seen = vec![false; assets.vocab_n as usize];
    let mut r2id = Vec::with_capacity(assets.vocab_n as usize);
    for _ in 0..k {
        let id = read_varint(data, &mut pos)?;
        if id >= v || seen[id as usize] {
            return Err(CodecError::InvalidPayload("corrupt FOT1 rank map".into()));
        }
        seen[id as usize] = true;
        r2id.push(id as u32);
    }
    if use_table {
        let order = assets.order.as_deref().unwrap();
        for &id in order {
            if !seen[id as usize] {
                r2id.push(id);
            }
        }
    } else {
        for id in 0..assets.vocab_n {
            if !seen[id as usize] {
                r2id.push(id);
            }
        }
    }

    struct BlockMeta {
        ntok: u64,
        slen: usize,
        nbytes: u64,
    }
    let mut blocks = Vec::with_capacity(nb as usize);
    let mut off = 0u64;
    for _ in 0..nb {
        let ntok = read_varint(data, &mut pos)?;
        let slen = read_varint(data, &mut pos)?;
        let nbytes = read_varint(data, &mut pos)?;
        let max_expand = ntok.saturating_mul(maxlen);
        if nbytes > total - off || ntok > slen || nbytes > max_expand {
            return Err(CodecError::InvalidPayload(
                "corrupt FOT1 block table".into(),
            ));
        }
        off += nbytes;
        blocks.push(BlockMeta {
            ntok,
            slen: slen as usize,
            nbytes,
        });
    }
    if off != total {
        return Err(CodecError::InvalidPayload(
            "FOT1 block sizes do not match total".into(),
        ));
    }

    let stream_rem = data.len() - pos;
    let mut so = 0usize;
    for blk in &blocks {
        if blk.slen > stream_rem - so {
            return Err(CodecError::InvalidPayload(
                "corrupt FOT1 stream length".into(),
            ));
        }
        so += blk.slen;
    }
    if so != stream_rem {
        return Err(CodecError::InvalidPayload(
            "FOT1 trailing bytes in stream".into(),
        ));
    }

    // Validate token prefix codes and decoded output byte counts per block.
    let mut cur = pos;
    for blk in &blocks {
        let end = cur + blk.slen;
        let mut s = cur;
        let mut produced = 0u64;
        for _ in 0..blk.ntok {
            if s >= end {
                return Err(CodecError::InvalidPayload("truncated FOT1 block".into()));
            }
            let r = if t == 0 {
                let mut val = 0u32;
                let mut sh = 0u32;
                loop {
                    if s >= end || sh > 21 {
                        return Err(CodecError::InvalidPayload(
                            "corrupt FOT1 LEB128 rank".into(),
                        ));
                    }
                    let c = data[s];
                    s += 1;
                    val |= ((c & 0x7f) as u32) << sh;
                    if (c & 0x80) == 0 {
                        break val;
                    }
                    sh += 7;
                }
            } else {
                let c = data[s] as u32;
                s += 1;
                let extra = if c < t {
                    0
                } else if c < 256 - e {
                    1
                } else {
                    2
                };
                if end - s < extra {
                    return Err(CodecError::InvalidPayload(
                        "truncated FOT1 prefix code".into(),
                    ));
                }
                if extra == 0 {
                    c
                } else if extra == 1 {
                    let b1 = data[s] as u32;
                    s += 1;
                    t + (((c - t) << 8) | b1)
                } else {
                    let b1 = data[s] as u32;
                    let b2 = data[s + 1] as u32;
                    s += 2;
                    t + n2 + (((c - (256 - e)) << 16) | (b1 << 8) | b2)
                }
            };
            if r >= assets.vocab_n {
                return Err(CodecError::InvalidPayload("FOT1 rank out of range".into()));
            }
            let id = r2id[r as usize];
            let l = assets.lens[id as usize] as u64;
            if l > blk.nbytes - produced {
                return Err(CodecError::InvalidPayload(
                    "FOT1 block expands beyond declared length".into(),
                ));
            }
            produced += l;
        }
        if produced != blk.nbytes || s != end {
            return Err(CodecError::InvalidPayload(
                "FOT1 block length mismatch".into(),
            ));
        }
        cur = end;
    }

    Ok(())
}

#[derive(Clone, Debug)]
enum FotSource {
    Unloaded,
    Loaded(Arc<FotAssets>, u64),
    Lazy {
        dir: PathBuf,
        cell: Arc<OnceLock<Result<(Arc<FotAssets>, u64), String>>>,
    },
    #[cfg(unix)]
    LazyFiles {
        files: Arc<Mutex<Option<(File, Option<File>)>>>,
        cell: Arc<OnceLock<Result<(Arc<FotAssets>, u64), String>>>,
    },
}

/// In-process `avocardio/fot` (Frequency-Ordered Tokenization) + bundled `zstd` codec (`codec_id = 2`).
/// Lazy-loads `cl100k_base.{vocab,table}` on first use so metadata commands stay instant.
#[derive(Clone, Debug)]
pub struct FotZstdCodec {
    source: FotSource,
    zstd_level: i32,
}

impl Default for FotZstdCodec {
    fn default() -> Self {
        Self::new_unloaded()
    }
}

impl FotZstdCodec {
    pub fn new_unloaded() -> Self {
        Self {
            source: FotSource::Unloaded,
            zstd_level: 19,
        }
    }

    pub fn with_assets(assets: Arc<FotAssets>, manifest_id: u64, zstd_level: i32) -> Self {
        Self {
            source: FotSource::Loaded(assets, manifest_id),
            zstd_level,
        }
    }

    pub fn lazy_from_dir(dir: PathBuf, zstd_level: i32) -> Self {
        Self {
            source: FotSource::Lazy {
                dir,
                cell: Arc::new(OnceLock::new()),
            },
            zstd_level,
        }
    }

    #[cfg(unix)]
    pub fn lazy_from_files(vocab_file: File, table_file: Option<File>, zstd_level: i32) -> Self {
        Self {
            source: FotSource::LazyFiles {
                files: Arc::new(Mutex::new(Some((vocab_file, table_file)))),
                cell: Arc::new(OnceLock::new()),
            },
            zstd_level,
        }
    }

    fn resolve_assets(&self) -> Result<(Arc<FotAssets>, u64), CodecError> {
        match &self.source {
            FotSource::Unloaded => Err(CodecError::Decompress(
                "FOT vocab/table assets not loaded".into(),
            )),
            FotSource::Loaded(a, mid) => Ok((Arc::clone(a), *mid)),
            FotSource::Lazy { dir, cell } => {
                let res = cell.get_or_init(|| FotAssets::from_dir(dir).map_err(|e| e.to_string()));
                match res {
                    Ok((a, mid)) => Ok((Arc::clone(a), *mid)),
                    Err(e) => Err(CodecError::Decompress(e.clone())),
                }
            }
            #[cfg(unix)]
            FotSource::LazyFiles { files, cell } => {
                let res = cell.get_or_init(|| {
                    let pair = files
                        .lock()
                        .unwrap()
                        .take()
                        .ok_or_else(|| "FOT asset fds already consumed".to_string())?;
                    let (mut vf, mut tf) = pair;
                    FotAssets::load_from_files(&mut vf, tf.as_mut()).map_err(|e| e.to_string())
                });
                match res {
                    Ok((a, mid)) => Ok((Arc::clone(a), *mid)),
                    Err(e) => Err(CodecError::Decompress(e.clone())),
                }
            }
        }
    }
}

impl ColdCodec for FotZstdCodec {
    fn codec_id(&self) -> CodecId {
        CodecId::FotZstd
    }

    fn pack(&self, input: &[u8], manifest_id: u64) -> Result<Bytes, CodecError> {
        let (assets, expected_mid) = self
            .resolve_assets()
            .map_err(|e| CodecError::Compress(e.to_string()))?;
        if manifest_id != expected_mid {
            return Err(CodecError::ManifestMismatch {
                expected: expected_mid,
                actual: manifest_id,
            });
        }

        let mut out_ptr: *mut u8 = ptr::null_mut();
        let mut out_len: usize = 0;
        let rc = unsafe {
            pl_fot_encode_default(
                assets.vocab,
                assets.table,
                input.as_ptr(),
                input.len(),
                &mut out_ptr,
                &mut out_len,
            )
        };
        if rc != 0 || out_ptr.is_null() {
            unsafe {
                if !out_ptr.is_null() {
                    pl_fot_free(out_ptr.cast());
                }
            }
            return Err(CodecError::Compress(format!("fot_encode failed ({rc})")));
        }

        let fot_slice = unsafe { std::slice::from_raw_parts(out_ptr, out_len) };
        let compressed = zstd::bulk::compress(fot_slice, self.zstd_level)
            .map_err(|e| CodecError::Compress(e.to_string()));
        unsafe {
            pl_fot_free(out_ptr.cast());
        }
        Ok(Bytes::from(compressed?))
    }

    fn unpack_stream(
        &self,
        payload: Bytes,
        manifest_id: u64,
        expected_len: u32,
    ) -> BoxStream<'static, Result<Bytes, CodecError>> {
        let (assets, expected_mid) = match self.resolve_assets() {
            Ok(pair) => pair,
            Err(err) => return Box::pin(stream::once(async move { Err(err) })),
        };
        if manifest_id != expected_mid {
            let err = CodecError::ManifestMismatch {
                expected: expected_mid,
                actual: manifest_id,
            };
            return Box::pin(stream::once(async move { Err(err) }));
        }

        let res = (|| -> Result<Bytes, CodecError> {
            let max_fot = (expected_len as u64)
                .saturating_mul(4)
                .saturating_add(4096)
                .clamp(64 * 1024, 64 * 1024 * 1024);
            let cursor = Cursor::new(payload);
            let dec = zstd::stream::Decoder::new(cursor)
                .map_err(|e| CodecError::Decompress(e.to_string()))?;
            let mut fot_raw = Vec::with_capacity(usize::min(expected_len as usize, 1 << 20));
            dec.take(max_fot + 1)
                .read_to_end(&mut fot_raw)
                .map_err(|e| CodecError::Decompress(e.to_string()))?;
            if (fot_raw.len() as u64) > max_fot {
                return Err(CodecError::InvalidPayload(
                    "FOT1 payload exceeds bounded expansion limit".into(),
                ));
            }

            validate_fot1_stream(&fot_raw, &assets, expected_len)?;

            let mut out_ptr: *mut u8 = ptr::null_mut();
            let mut out_len: usize = 0;
            let rc = unsafe {
                pl_fot_decode_single(
                    assets.vocab,
                    assets.table,
                    fot_raw.as_ptr(),
                    fot_raw.len(),
                    &mut out_ptr,
                    &mut out_len,
                )
            };
            if rc != 0 || out_ptr.is_null() {
                unsafe {
                    if !out_ptr.is_null() {
                        pl_fot_free(out_ptr.cast());
                    }
                }
                return Err(CodecError::Decompress(format!("fot_decode failed ({rc})")));
            }
            let out_bytes = unsafe {
                let slice = std::slice::from_raw_parts(out_ptr, out_len);
                let b = Bytes::copy_from_slice(slice);
                pl_fot_free(out_ptr.cast());
                b
            };
            Ok(out_bytes)
        })();

        match res {
            Ok(bytes) => {
                const SLICE: usize = 16 * 1024;
                if bytes.is_empty() {
                    return Box::pin(stream::empty());
                }
                let chunks: Vec<Result<Bytes, CodecError>> = (0..bytes.len())
                    .step_by(SLICE)
                    .map(|start| Ok(bytes.slice(start..(start + SLICE).min(bytes.len()))))
                    .collect();
                Box::pin(stream::iter(chunks))
            }
            Err(err) => Box::pin(stream::once(async move { Err(err) })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::Stream;
    use shardstow_core::{FrameHeader, VerifiedChapterStream};
    use std::path::PathBuf;

    fn vendor_vocab_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/vendor/fot/vocab")
    }

    #[test]
    fn fot_zstd_roundtrip_and_corrupt_guard() {
        let dir = vendor_vocab_dir();
        if !dir.join("cl100k_base.vocab").exists() {
            return;
        }
        let (assets, mid) = FotAssets::from_dir(&dir).unwrap();
        let codec = FotZstdCodec::with_assets(assets, mid, 19);

        let raw = b"Chapter I. It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered the rightful property of some one or other of their daughters.\n"
            .repeat(12);
        let packed = codec.pack(&raw, mid).unwrap();
        assert!(packed.len() < raw.len());
        assert!(matches!(
            codec.pack(&raw, mid ^ 1),
            Err(CodecError::ManifestMismatch { .. })
        ));

        let hdr = FrameHeader::new(CodecId::FotZstd, mid, &raw).unwrap();
        let mut s = VerifiedChapterStream::from_codec(&codec, hdr, packed, None);
        let mut out = Vec::new();
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        loop {
            match std::pin::Pin::new(&mut s).poll_next(&mut cx) {
                std::task::Poll::Ready(Some(chunk)) => out.extend_from_slice(&chunk.unwrap()),
                std::task::Poll::Ready(None) => break,
                std::task::Poll::Pending => panic!("fot-zstd stream should be ready synchronously"),
            }
        }
        assert_eq!(out, raw);

        // Corrupt FOT1 payload wrapped in valid zstd must return an Err instead of aborting the process.
        let bad_fot = zstd::bulk::compress(b"NOT_FOT1_GARBAGE_BYTES", 3).unwrap();
        let bad_hdr = FrameHeader::new(CodecId::FotZstd, mid, b"hello").unwrap();
        let mut bad_s = VerifiedChapterStream::from_codec(&codec, bad_hdr, Bytes::from(bad_fot), None);
        match std::pin::Pin::new(&mut bad_s).poll_next(&mut cx) {
            std::task::Poll::Ready(Some(Err(_))) => {}
            other => panic!("expected Err on corrupt FOT1 stream, got {other:?}"),
        }
    }
}
