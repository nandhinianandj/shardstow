use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

use bytes::Bytes;

use crate::error::CoreError;

pub const MEDIA_MAGIC: [u8; 4] = *b"NMP1";

#[derive(Debug, Clone)]
pub struct MediaEntry {
    pub hash_hex: String,
    pub offset: u64,
    pub len: u64,
    pub media_type: String,
}

/// Optional content-addressed `media.pack` reader via `Seek + Read` (no `mmap`).
///
/// Format:
/// `[0..4] "NMP1" | [4..8] u32 LE count | count * ([32] sha256, [8] offset LE, [8] len LE, [1] type_id)`
/// where type_id: `0=image/avif`, `1=image/jxl`, `2=image/png`, `3=image/jpeg`, `4=image/webp`.
pub struct MediaPack<R: Read + Seek> {
    inner: R,
    index: HashMap<String, MediaEntry>,
}

impl<R: Read + Seek> MediaPack<R> {
    pub fn open(mut inner: R) -> Result<Self, CoreError> {
        inner.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; 8];
        inner.read_exact(&mut hdr)?;
        if hdr[0..4] != MEDIA_MAGIC {
            return Err(CoreError::InvalidFrame("bad media.pack magic (expected NMP1)".into()));
        }
        let count = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let mut index = HashMap::with_capacity(count);
        let mut rec = [0u8; 49];
        for _ in 0..count {
            inner.read_exact(&mut rec)?;
            let hash_hex = to_hex(&rec[0..32]);
            let offset = u64::from_le_bytes(rec[32..40].try_into().unwrap());
            let len = u64::from_le_bytes(rec[40..48].try_into().unwrap());
            let media_type = match rec[48] {
                0 => "image/avif",
                1 => "image/jxl",
                2 => "image/png",
                3 => "image/jpeg",
                4 => "image/webp",
                _ => "application/octet-stream",
            }
            .to_string();
            index.insert(
                hash_hex.clone(),
                MediaEntry {
                    hash_hex,
                    offset,
                    len,
                    media_type,
                },
            );
        }
        Ok(Self { inner, index })
    }

    pub fn entry(&self, hash_hex: &str) -> Option<&MediaEntry> {
        self.index.get(hash_hex)
    }

    pub fn read_asset(&mut self, hash_hex: &str) -> Result<(MediaEntry, Bytes), CoreError> {
        let entry = self
            .index
            .get(hash_hex)
            .cloned()
            .ok_or_else(|| CoreError::MediaNotFound(hash_hex.to_string()))?;
        let len_usize = usize::try_from(entry.len)
            .map_err(|_| CoreError::InvalidFrame("media asset exceeds usize".into()))?;
        self.inner.seek(SeekFrom::Start(entry.offset))?;
        let mut buf = vec![0u8; len_usize];
        self.inner.read_exact(&mut buf)?;
        Ok((entry, Bytes::from(buf)))
    }
}

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}
