use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::Bytes;
use crc32fast::Hasher;
use futures_core::Stream;
use futures_util::StreamExt;

use crate::cache::{ChapterCache, ChapterKey};
use crate::codec::{BoxStream, ColdCodec};
use crate::error::{CodecError, CoreError};
use crate::frame::FrameHeader;

/// CRC32 tee-streamer with strict cache-poisoning protection.
///
/// Chunks are emitted live as soon as the codec produces them (preserving <100 ms TTFB).
/// A staging buffer accumulates bytes solely to promote into `cache` **after** EOF succeeds
/// with both `bytes_seen == header.raw_len` and `crc32 == header.crc32`. Any stream error,
/// length overrun/underrun, CRC mismatch, or early drop discards the staging buffer cleanly.
pub struct VerifiedChapterStream {
    inner: BoxStream<'static, Result<Bytes, CodecError>>,
    expected_len: u64,
    expected_crc: u32,
    bytes_seen: u64,
    hasher: Hasher,
    cache_target: Option<(ChapterCache, ChapterKey)>,
    staging: Option<Vec<u8>>,
    finished: bool,
}

impl VerifiedChapterStream {
    pub fn new(
        inner: BoxStream<'static, Result<Bytes, CodecError>>,
        header: FrameHeader,
        cache_target: Option<(ChapterCache, ChapterKey)>,
    ) -> Self {
        let staging = cache_target
            .as_ref()
            .map(|_| Vec::with_capacity(usize::min(header.raw_len as usize, 1 << 20)));
        Self {
            inner,
            expected_len: header.raw_len as u64,
            expected_crc: header.crc32,
            bytes_seen: 0,
            hasher: Hasher::new(),
            cache_target,
            staging,
            finished: false,
        }
    }

    pub fn from_codec(
        codec: &dyn ColdCodec,
        header: FrameHeader,
        payload: Bytes,
        cache_target: Option<(ChapterCache, ChapterKey)>,
    ) -> Self {
        let stream = codec.unpack_stream(payload, header.manifest_id, header.raw_len);
        Self::new(stream, header, cache_target)
    }

    fn poison_and_finish(&mut self) {
        self.finished = true;
        self.staging = None;
        self.cache_target = None;
    }
}

impl Stream for VerifiedChapterStream {
    type Item = Result<Bytes, CoreError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.finished {
            return Poll::Ready(None);
        }

        match self.inner.as_mut().poll_next(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Err(err))) => {
                self.poison_and_finish();
                Poll::Ready(Some(Err(CoreError::Codec(err))))
            }
            Poll::Ready(Some(Ok(chunk))) => {
                let next_len = self.bytes_seen.saturating_add(chunk.len() as u64);
                if next_len > self.expected_len {
                    let expected = self.expected_len;
                    self.poison_and_finish();
                    return Poll::Ready(Some(Err(CoreError::LengthMismatch {
                        expected,
                        actual: next_len,
                    })));
                }
                self.bytes_seen = next_len;
                self.hasher.update(&chunk);
                if let Some(buf) = self.staging.as_mut() {
                    buf.extend_from_slice(&chunk);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(None) => {
                if self.bytes_seen != self.expected_len {
                    let err = CoreError::LengthMismatch {
                        expected: self.expected_len,
                        actual: self.bytes_seen,
                    };
                    self.poison_and_finish();
                    return Poll::Ready(Some(Err(err)));
                }
                let actual_crc = self.hasher.clone().finalize();
                if actual_crc != self.expected_crc {
                    let err = CoreError::CrcMismatch {
                        expected: self.expected_crc,
                        actual: actual_crc,
                    };
                    self.poison_and_finish();
                    return Poll::Ready(Some(Err(err)));
                }
                if let (Some((cache, key)), Some(buf)) = (self.cache_target.take(), self.staging.take()) {
                    cache.insert_verified(key, Bytes::from(buf));
                }
                self.finished = true;
                Poll::Ready(None)
            }
        }
    }
}

/// Collect a `VerifiedChapterStream` into a single verified `Bytes` buffer.
pub async fn collect_verified_bytes(mut stream: VerifiedChapterStream) -> Result<Bytes, CoreError> {
    let mut out = Vec::with_capacity(usize::min(stream.expected_len as usize, 1 << 20));
    while let Some(item) = stream.next().await {
        out.extend_from_slice(&item?);
    }
    Ok(Bytes::from(out))
}
