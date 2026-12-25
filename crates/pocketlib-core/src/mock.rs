use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread;
use std::time::Duration;

use bytes::Bytes;
use futures_core::Stream;

use crate::codec::{BoxStream, ColdCodec};
use crate::error::CodecError;
use crate::frame::CodecId;

/// Deterministic slow streaming codec for verifying TTFB streaming, HTTP live flush,
/// and CRC32 cache-poisoning protection without requiring neural weights.
#[derive(Debug, Clone)]
pub struct MockSlowCodec {
    pub chunk_size: usize,
    pub chunk_delay: Duration,
    pub fail_after_chunks: Option<usize>,
}

impl MockSlowCodec {
    pub fn new(chunk_size: usize, chunk_delay: Duration) -> Self {
        Self {
            chunk_size: chunk_size.max(1),
            chunk_delay,
            fail_after_chunks: None,
        }
    }

    pub fn failing_after(chunk_size: usize, chunk_delay: Duration, fail_after_chunks: usize) -> Self {
        Self {
            chunk_size: chunk_size.max(1),
            chunk_delay,
            fail_after_chunks: Some(fail_after_chunks),
        }
    }
}

impl ColdCodec for MockSlowCodec {
    fn codec_id(&self) -> CodecId {
        CodecId::Custom
    }

    fn pack(&self, input: &[u8], _manifest_id: u64) -> Result<Bytes, CodecError> {
        Ok(Bytes::copy_from_slice(input))
    }

    fn unpack_stream(
        &self,
        payload: Bytes,
        _manifest_id: u64,
        _expected_len: u32,
    ) -> BoxStream<'static, Result<Bytes, CodecError>> {
        Box::pin(SlowChunkStream {
            payload,
            offset: 0,
            emitted_chunks: 0,
            chunk_size: self.chunk_size,
            chunk_delay: self.chunk_delay,
            fail_after_chunks: self.fail_after_chunks,
            timer_armed: false,
            timer_done: Arc::new(AtomicBool::new(false)),
            waker_slot: Arc::new(Mutex::new(None)),
        })
    }
}

struct SlowChunkStream {
    payload: Bytes,
    offset: usize,
    emitted_chunks: usize,
    chunk_size: usize,
    chunk_delay: Duration,
    fail_after_chunks: Option<usize>,
    timer_armed: bool,
    timer_done: Arc<AtomicBool>,
    waker_slot: Arc<Mutex<Option<Waker>>>,
}

impl Stream for SlowChunkStream {
    type Item = Result<Bytes, CodecError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(limit) = self.fail_after_chunks {
            if self.emitted_chunks >= limit {
                return Poll::Ready(Some(Err(CodecError::Decompress(
                    "mock slow codec injected failure".into(),
                ))));
            }
        }
        if self.offset >= self.payload.len() {
            return Poll::Ready(None);
        }

        if !self.chunk_delay.is_zero() {
            if !self.timer_armed {
                self.timer_armed = true;
                let done = Arc::new(AtomicBool::new(false));
                let slot = Arc::new(Mutex::new(Some(cx.waker().clone())));
                self.timer_done = Arc::clone(&done);
                self.waker_slot = Arc::clone(&slot);
                let delay = self.chunk_delay;
                thread::spawn(move || {
                    thread::sleep(delay);
                    done.store(true, Ordering::Release);
                    if let Some(w) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                        w.wake();
                    }
                });
                return Poll::Pending;
            }
            if !self.timer_done.load(Ordering::Acquire) {
                *self.waker_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(cx.waker().clone());
                return Poll::Pending;
            }
            self.timer_armed = false;
        }

        let end = (self.offset + self.chunk_size).min(self.payload.len());
        let chunk = self.payload.slice(self.offset..end);
        self.offset = end;
        self.emitted_chunks += 1;
        Poll::Ready(Some(Ok(chunk)))
    }
}
