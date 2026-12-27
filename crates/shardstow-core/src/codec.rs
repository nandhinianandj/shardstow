use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use futures_core::Stream;
use futures_util::stream;

use crate::error::CodecError;
use crate::frame::CodecId;

pub type BoxStream<'a, T> = Pin<Box<dyn Stream<Item = T> + Send + 'a>>;

/// Progress snapshot reported during batched synchronous decoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeProgress {
    pub items_done: usize,
    pub items_total: usize,
    pub tokens_done: u64,
    pub tokens_total: u64,
}

/// Streaming codec contract per Spec v1.0 Section 4.3.
///
/// Reader binaries stay strictly decompression-only where appropriate and never require CUDA.
pub trait ColdCodec: Send + Sync {
    fn codec_id(&self) -> CodecId;

    fn pack(&self, input: &[u8], manifest_id: u64) -> Result<Bytes, CodecError>;

    fn unpack_stream(
        &self,
        payload: Bytes,
        manifest_id: u64,
        expected_len: u32,
    ) -> BoxStream<'static, Result<Bytes, CodecError>>;

    /// Optional cross-frame batched synchronous decode for DRAM-bandwidth-bound codecs (e.g. PLM1/PLM2).
    ///
    /// Advances up to `batch_size` frames per weight read under a shared `manifest_id`, cooperating
    /// across up to `max_threads` worker threads on disjoint output rows.
    /// Returns `None` when the codec does not implement batched decoding (default).
    /// When `Some(results)` is returned, `results.len()` must equal `items.len()` in matching order.
    fn unpack_batch_sync(
        &self,
        _items: &[(Bytes, u32)],
        _manifest_id: u64,
        _batch_size: usize,
        _max_threads: usize,
    ) -> Option<Vec<Result<Bytes, CodecError>>> {
        None
    }
    /// Optional cross-frame batched synchronous decode with live progress and cooperative cancellation.
    ///
    /// Returning `false` from `on_progress` requests immediate cancellation of the batch.
    fn unpack_batch_sync_with_progress(
        &self,
        items: &[(Bytes, u32)],
        manifest_id: u64,
        batch_size: usize,
        max_threads: usize,
        _on_progress: &mut dyn FnMut(DecodeProgress) -> bool,
    ) -> Option<Vec<Result<Bytes, CodecError>>> {
        self.unpack_batch_sync(items, manifest_id, batch_size, max_threads)
    }
}

/// Pass-through uncompressed codec (`codec_id = 0`).
#[derive(Debug, Default, Clone, Copy)]
pub struct RawCodec;

impl ColdCodec for RawCodec {
    fn codec_id(&self) -> CodecId {
        CodecId::Raw
    }

    fn pack(&self, input: &[u8], _manifest_id: u64) -> Result<Bytes, CodecError> {
        Ok(Bytes::copy_from_slice(input))
    }

    fn unpack_stream(
        &self,
        payload: Bytes,
        _manifest_id: u64,
        expected_len: u32,
    ) -> BoxStream<'static, Result<Bytes, CodecError>> {
        if payload.len() as u64 != expected_len as u64 {
            let err = CodecError::InvalidPayload(format!(
                "raw payload len {} != expected_len {}",
                payload.len(),
                expected_len
            ));
            return Box::pin(stream::once(async move { Err(err) }));
        }
        Box::pin(stream::once(async move { Ok(payload) }))
    }
}

/// Registry mapping `CodecId` byte tags to installed codec implementations.
#[derive(Default)]
pub struct CodecRegistry {
    codecs: HashMap<u8, Arc<dyn ColdCodec>>,
}

impl CodecRegistry {
    pub fn with_raw() -> Self {
        let mut reg = Self::default();
        reg.register(Arc::new(RawCodec));
        reg
    }

    pub fn register(&mut self, codec: Arc<dyn ColdCodec>) {
        self.codecs.insert(codec.codec_id().as_u8(), codec);
    }

    pub fn get(&self, id: CodecId) -> Result<Arc<dyn ColdCodec>, CodecError> {
        self.codecs
            .get(&id.as_u8())
            .cloned()
            .ok_or_else(|| CodecError::UnsupportedCodec(id.as_u8()))
    }

    pub fn registered_ids(&self) -> Vec<CodecId> {
        let mut ids: Vec<u8> = self.codecs.keys().copied().collect();
        ids.sort_unstable();
        ids.into_iter().map(CodecId::from_u8).collect()
    }
}
