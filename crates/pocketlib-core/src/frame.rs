use bytes::Bytes;
use crc32fast::Hasher;

use crate::error::CoreError;

pub const FRAME_MAGIC: [u8; 4] = *b"NLB1";
pub const HEADER_LEN: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodecId {
    Raw,
    ZstdDict,
    FotZstd,
    IlogsQwen3,
    Nacrith135m,
    Custom,
    Unknown(u8),
}

impl CodecId {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Raw,
            1 => Self::ZstdDict,
            2 => Self::FotZstd,
            3 => Self::IlogsQwen3,
            4 => Self::Nacrith135m,
            255 => Self::Custom,
            other => Self::Unknown(other),
        }
    }

    pub fn as_u8(self) -> u8 {
        match self {
            Self::Raw => 0,
            Self::ZstdDict => 1,
            Self::FotZstd => 2,
            Self::IlogsQwen3 => 3,
            Self::Nacrith135m => 4,
            Self::Custom => 255,
            Self::Unknown(v) => v,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::ZstdDict => "zstd-dict",
            Self::FotZstd => "fot-zstd",
            Self::IlogsQwen3 => "ilogs-qwen3",
            Self::Nacrith135m => "nacrith-135m",
            Self::Custom => "custom",
            Self::Unknown(_) => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameFlags(pub u8);

impl FrameFlags {
    pub const IS_DELTA: u8 = 1 << 0;
    pub const CHUNKED_STREAM: u8 = 1 << 1;
    pub const HAS_MEDIA_REF: u8 = 1 << 2;

    pub fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Self-describing 24-byte `NLB1` frame header per Spec v1.0 Section 4.2.
///
/// ```text
/// [0..4]   magic       [u8; 4] = "NLB1"
/// [4]      codec_id    u8
/// [5]      flags       u8
/// [6..14]  manifest_id u64 LE
/// [14..18] raw_len     u32 LE
/// [18..22] crc32       u32 LE
/// [22..24] reserved    u16 LE
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub codec_id: CodecId,
    pub flags: FrameFlags,
    pub manifest_id: u64,
    pub raw_len: u32,
    pub crc32: u32,
    pub reserved: u16,
}

impl FrameHeader {
    pub fn new(codec_id: CodecId, manifest_id: u64, raw_bytes: &[u8]) -> Result<Self, CoreError> {
        let raw_len = u32::try_from(raw_bytes.len())
            .map_err(|_| CoreError::InvalidFrame("raw frame exceeds u32::MAX bytes".into()))?;
        let mut h = Hasher::new();
        h.update(raw_bytes);
        Ok(Self {
            codec_id,
            flags: FrameFlags::default(),
            manifest_id,
            raw_len,
            crc32: h.finalize(),
            reserved: 0,
        })
    }

    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut buf = [0u8; HEADER_LEN];
        buf[0..4].copy_from_slice(&FRAME_MAGIC);
        buf[4] = self.codec_id.as_u8();
        buf[5] = self.flags.0;
        buf[6..14].copy_from_slice(&self.manifest_id.to_le_bytes());
        buf[14..18].copy_from_slice(&self.raw_len.to_le_bytes());
        buf[18..22].copy_from_slice(&self.crc32.to_le_bytes());
        buf[22..24].copy_from_slice(&self.reserved.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self, CoreError> {
        if buf.len() < HEADER_LEN {
            return Err(CoreError::InvalidFrame(format!(
                "expected at least {HEADER_LEN} header bytes, got {}",
                buf.len()
            )));
        }
        if buf[0..4] != FRAME_MAGIC {
            return Err(CoreError::InvalidFrame(format!(
                "bad magic {:?}, expected {:?}",
                &buf[0..4],
                FRAME_MAGIC
            )));
        }
        Ok(Self {
            codec_id: CodecId::from_u8(buf[4]),
            flags: FrameFlags(buf[5]),
            manifest_id: u64::from_le_bytes(buf[6..14].try_into().unwrap()),
            raw_len: u32::from_le_bytes(buf[14..18].try_into().unwrap()),
            crc32: u32::from_le_bytes(buf[18..22].try_into().unwrap()),
            reserved: u16::from_le_bytes(buf[22..24].try_into().unwrap()),
        })
    }
}

pub fn build_frame(header: &FrameHeader, payload: &[u8]) -> Bytes {
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(&header.encode());
    out.extend_from_slice(payload);
    Bytes::from(out)
}

pub fn split_frame(frame: Bytes) -> Result<(FrameHeader, Bytes), CoreError> {
    let header = FrameHeader::decode(&frame)?;
    let payload = frame.slice(HEADER_LEN..);
    Ok((header, payload))
}

/// Compute `manifest_id` as the first 8 bytes of SHA-256 (little-endian `u64`).
pub fn manifest_id_from_bytes(data: &[u8]) -> u64 {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(data);
    u64::from_le_bytes(digest[0..8].try_into().unwrap())
}
