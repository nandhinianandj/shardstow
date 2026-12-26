use bytes::Bytes;
use futures_util::stream;
use shardstow_core::{BoxStream, CodecError, CodecId, ColdCodec};

/// Gate 2 seam for 135M + CDF-24 + N-gram confidence-skip integer-only CPU decoder (`codec_id = 4`).
/// Zero CUDA/GPU dependencies; Gate 0 proved FP16 GPU->CPU diverges at byte 0, so Gate 2 must
/// use strict integer-only math (Spec Decision D3).
#[derive(Debug, Default, Clone, Copy)]
pub struct NacrithIntCodec;

impl ColdCodec for NacrithIntCodec {
    fn codec_id(&self) -> CodecId {
        CodecId::Nacrith135m
    }

    fn pack(&self, _input: &[u8], _manifest_id: u64) -> Result<Bytes, CodecError> {
        Err(CodecError::NotImplemented(
            "codec-nacrith integer encoder is offline GPU (encoder/pack_vault.py)",
        ))
    }

    fn unpack_stream(
        &self,
        _payload: Bytes,
        _manifest_id: u64,
        _expected_len: u32,
    ) -> BoxStream<'static, Result<Bytes, CodecError>> {
        Box::pin(stream::once(async {
            Err(CodecError::NotImplemented(
                "codec-nacrith deterministic integer CPU decoder lands in Gate 2",
            ))
        }))
    }
}
