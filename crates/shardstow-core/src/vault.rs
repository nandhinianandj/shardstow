use std::io::{Read, Seek, SeekFrom, Write};

use bytes::Bytes;

use crate::error::CoreError;
use crate::frame::{build_frame, FrameHeader, HEADER_LEN};

/// Seek+Read reader for `vault.nlib` (Android SAF friendly — no mandatory `mmap`).
pub struct VaultReader<R: Read + Seek> {
    inner: R,
}

impl<R: Read + Seek> VaultReader<R> {
    pub fn new(inner: R) -> Self {
        Self { inner }
    }

    pub fn into_inner(self) -> R {
        self.inner
    }

    /// Seek to `(offset, frame_len)` and read a single self-describing `NLB1` frame.
    pub fn read_frame(&mut self, offset: u64, frame_len: u64) -> Result<(FrameHeader, Bytes), CoreError> {
        if frame_len < HEADER_LEN as u64 {
            return Err(CoreError::InvalidFrame(format!(
                "frame_len {frame_len} smaller than {HEADER_LEN}-byte header"
            )));
        }
        let len_usize = usize::try_from(frame_len)
            .map_err(|_| CoreError::InvalidFrame("frame_len exceeds addressable usize".into()))?;
        self.inner.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; len_usize];
        self.inner.read_exact(&mut buf)?;
        let header = FrameHeader::decode(&buf)?;
        let payload = Bytes::from(buf).slice(HEADER_LEN..);
        Ok((header, payload))
    }

    /// Read just the 24-byte `NLB1` header at `offset` (useful for verification/inspection).
    pub fn read_header(&mut self, offset: u64) -> Result<FrameHeader, CoreError> {
        self.inner.seek(SeekFrom::Start(offset))?;
        let mut hdr = [0u8; HEADER_LEN];
        self.inner.read_exact(&mut hdr)?;
        FrameHeader::decode(&hdr)
    }
}

/// Append-only writer for `vault.nlib` (used by packer tools and tests).
pub struct VaultWriter<W: Write + Seek> {
    inner: W,
}

impl<W: Write + Seek> VaultWriter<W> {
    pub fn new(inner: W) -> Self {
        Self { inner }
    }

    pub fn write_frame(&mut self, header: &FrameHeader, payload: &[u8]) -> Result<(u64, u64), CoreError> {
        let offset = self.inner.seek(SeekFrom::End(0))?;
        let frame = build_frame(header, payload);
        self.inner.write_all(&frame)?;
        Ok((offset, frame.len() as u64))
    }

    pub fn flush(&mut self) -> Result<(), CoreError> {
        self.inner.flush()?;
        Ok(())
    }

    pub fn into_inner(self) -> W {
        self.inner
    }
}
