#![cfg(feature = "codec-ilogs")]

use std::sync::Arc;

use bytes::Bytes;
use sha2::{Digest, Sha256};
use shardstow_codecs::ilogs_int::{IlogsIntCodec, PlmModel};

const MANIFEST_ID: u64 = 0xBEEF;
const EXPECTED_SHA256: &str = "8c04d5c3c3479e7d96362464d8eda84bfef6c03411dc1610250138fb7313ae4a";
const EXPECTED_SKIPPED: usize = 10;

fn parse_frames(data: &[u8]) -> Vec<(Bytes, u32)> {
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let mut off = 4usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let expected_len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        off += 4;
        let payload_len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        let payload = Bytes::copy_from_slice(&data[off..off + payload_len]);
        off += payload_len;
        out.push((payload, expected_len));
    }
    assert_eq!(off, data.len(), "trailing bytes in golden frames fixture");
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn verify_golden(name: &str, model_bytes: &[u8], vocab_bytes: &[u8], frames_bytes: &[u8]) {
    let model = Arc::new(PlmModel::from_bytes(model_bytes, vocab_bytes).unwrap());
    let codec = IlogsIntCodec::with_model(model, MANIFEST_ID);
    let items = parse_frames(frames_bytes);

    let mut single_all = Vec::new();
    let mut single_skip = 0usize;
    for (payload, expected_len) in &items {
        let (bytes, skipped) = codec.decode_payload_sync(payload, MANIFEST_ID).unwrap();
        assert_eq!(bytes.len() as u32, *expected_len, "{name} single len mismatch");
        single_all.extend_from_slice(&bytes);
        single_skip += skipped;
    }
    assert_eq!(single_skip, EXPECTED_SKIPPED, "{name} skip count mismatch");
    assert_eq!(sha256_hex(&single_all), EXPECTED_SHA256, "{name} single SHA-256 mismatch");

    for (batch_size, threads) in [(1, 1), (2, 2), (4, 4)] {
        let batch_out = codec.decode_batch_sync(&items, MANIFEST_ID, batch_size, threads);
        assert_eq!(batch_out.len(), items.len());
        let mut batch_all = Vec::new();
        let mut batch_skip = 0usize;
        for (res, (_, expected_len)) in batch_out.into_iter().zip(items.iter()) {
            let (bytes, skipped) = res.unwrap();
            assert_eq!(bytes.len() as u32, *expected_len, "{name} B={batch_size} T={threads} len");
            batch_all.extend_from_slice(&bytes);
            batch_skip += skipped;
        }
        assert_eq!(batch_skip, EXPECTED_SKIPPED, "{name} B={batch_size} T={threads} skip");
        assert_eq!(
            sha256_hex(&batch_all),
            EXPECTED_SHA256,
            "{name} B={batch_size} T={threads} SHA-256 mismatch"
        );
    }
}

#[test]
fn golden_plm1_and_plm2_decode_bit_exact() {
    verify_golden(
        "plm1",
        include_bytes!("golden/plm1_model.bin"),
        include_bytes!("golden/plm1_vocab.bin"),
        include_bytes!("golden/plm1_frames.bin"),
    );
    verify_golden(
        "plm2",
        include_bytes!("golden/plm2_model.bin"),
        include_bytes!("golden/plm2_vocab.bin"),
        include_bytes!("golden/plm2_frames.bin"),
    );
}
