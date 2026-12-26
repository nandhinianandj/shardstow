use bytes::Bytes;
use futures_util::stream;
use shardstow_core::{BoxStream, CodecError, CodecId, ColdCodec};

/// Trained-dictionary `zstd` codec (`codec_id = 1`, kebab-case feature `zstd-dict`).
pub struct ZstdDictCodec {
    dict: Option<Vec<u8>>,
    manifest_id: u64,
    level: i32,
}

impl ZstdDictCodec {
    pub fn with_dict(dict: Vec<u8>, manifest_id: u64, level: i32) -> Self {
        Self {
            dict: Some(dict),
            manifest_id,
            level,
        }
    }

    pub fn without_dict(level: i32) -> Self {
        Self {
            dict: None,
            manifest_id: 0,
            level,
        }
    }
}

impl ColdCodec for ZstdDictCodec {
    fn codec_id(&self) -> CodecId {
        CodecId::ZstdDict
    }

    fn pack(&self, input: &[u8], manifest_id: u64) -> Result<Bytes, CodecError> {
        if let Some(dict) = &self.dict {
            if manifest_id != self.manifest_id {
                return Err(CodecError::ManifestMismatch {
                    expected: self.manifest_id,
                    actual: manifest_id,
                });
            }
            let mut enc = zstd::stream::Encoder::with_dictionary(Vec::new(), self.level, dict)
                .map_err(|e| CodecError::Compress(e.to_string()))?;
            std::io::Write::write_all(&mut enc, input)
                .map_err(|e| CodecError::Compress(e.to_string()))?;
            let out = enc.finish().map_err(|e| CodecError::Compress(e.to_string()))?;
            Ok(Bytes::from(out))
        } else {
            let out = zstd::bulk::compress(input, self.level)
                .map_err(|e| CodecError::Compress(e.to_string()))?;
            Ok(Bytes::from(out))
        }
    }

    fn unpack_stream(
        &self,
        payload: Bytes,
        manifest_id: u64,
        expected_len: u32,
    ) -> BoxStream<'static, Result<Bytes, CodecError>> {
        if self.dict.is_some() && manifest_id != self.manifest_id {
            let err = CodecError::ManifestMismatch {
                expected: self.manifest_id,
                actual: manifest_id,
            };
            return Box::pin(stream::once(async move { Err(err) }));
        }

        let dict = self.dict.clone();
        let res = (|| -> Result<Bytes, CodecError> {
            let cursor = std::io::Cursor::new(payload);
            let mut out = Vec::with_capacity(usize::min(expected_len as usize, 1 << 20));
            match dict.as_deref() {
                Some(d) => {
                    let mut dec = zstd::stream::Decoder::with_dictionary(cursor, d)
                        .map_err(|e| CodecError::Decompress(e.to_string()))?;
                    std::io::Read::read_to_end(&mut dec, &mut out)
                        .map_err(|e| CodecError::Decompress(e.to_string()))?;
                }
                None => {
                    let mut dec = zstd::stream::Decoder::new(cursor)
                        .map_err(|e| CodecError::Decompress(e.to_string()))?;
                    std::io::Read::read_to_end(&mut dec, &mut out)
                        .map_err(|e| CodecError::Decompress(e.to_string()))?;
                }
            }
            Ok(Bytes::from(out))
        })();

        match res {
            Ok(bytes) => {
                // Emit in 16 KiB slices so HTTP/stream consumers observe progressive delivery.
                const SLICE: usize = 16 * 1024;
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
    use shardstow_core::{manifest_id_from_bytes, FrameHeader, VerifiedChapterStream};

    #[test]
    fn zstd_dict_roundtrip_and_manifest_guard() {
        let samples: Vec<&[u8]> = (0..16)
            .map(|_| b"It is a truth universally acknowledged, that a single man in possession of a good fortune. ".as_slice())
            .collect();
        let dict = zstd::dict::from_samples(&samples, 16 * 1024).unwrap();
        let mid = manifest_id_from_bytes(&dict);
        let codec = ZstdDictCodec::with_dict(dict, mid, 3);

        let raw = b"It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.";
        let packed = codec.pack(raw, mid).unwrap();
        assert!(matches!(
            codec.pack(raw, mid ^ 1),
            Err(CodecError::ManifestMismatch { .. })
        ));

        let hdr = FrameHeader::new(CodecId::ZstdDict, mid, raw).unwrap();
        let mut s = VerifiedChapterStream::from_codec(&codec, hdr, packed, None);
        let mut out = Vec::new();
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        loop {
            match std::pin::Pin::new(&mut s).poll_next(&mut cx) {
                std::task::Poll::Ready(Some(chunk)) => out.extend_from_slice(&chunk.unwrap()),
                std::task::Poll::Ready(None) => break,
                std::task::Poll::Pending => panic!("zstd stream should be ready synchronously"),
            }
        }
        assert_eq!(out.as_slice(), raw);
    }
}
