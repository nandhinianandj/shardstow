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

#[test]
fn multi_model_routes_by_manifest_id_and_rejects_unknown() {
    use shardstow_core::manifest_id_from_bytes;

    let m1_bytes = include_bytes!("golden/plm1_model.bin");
    let v1_bytes = include_bytes!("golden/plm1_vocab.bin");
    let f1 = parse_frames(include_bytes!("golden/plm1_frames.bin"));
    let m2_bytes = include_bytes!("golden/plm2_model.bin");
    let v2_bytes = include_bytes!("golden/plm2_vocab.bin");
    let f2 = parse_frames(include_bytes!("golden/plm2_frames.bin"));

    let id1 = 0x1111_1111_1111_1111u64;
    let id2 = 0x2222_2222_2222_2222u64;
    let m1 = Arc::new(PlmModel::from_bytes(m1_bytes, v1_bytes).unwrap());
    let m2 = Arc::new(PlmModel::from_bytes(m2_bytes, v2_bytes).unwrap());
    let codec = IlogsIntCodec::with_models([(id1, m1), (id2, m2)]);
    assert_eq!(codec.registered_manifest_ids(), vec![id1, id2]);

    for (label, id, items) in [("plm1", id1, &f1), ("plm2", id2, &f2)] {
        let out = codec.decode_batch_sync(items, id, 4, 2);
        let mut all = Vec::new();
        let mut skip = 0usize;
        for r in out {
            let (b, sk) = r.unwrap();
            all.extend_from_slice(&b);
            skip += sk;
        }
        assert_eq!(skip, EXPECTED_SKIPPED, "{label} multi skip");
        assert_eq!(sha256_hex(&all), EXPECTED_SHA256, "{label} multi SHA-256");
    }
    assert!(codec.decode_payload_sync(&f1[0].0, 0x9999).is_err());

    // Verify lazy discovery from `<root>/model.bin` + `<root>/models/plm2/model.bin`.
    let tmp = std::env::temp_dir().join(format!("shardstow_multimodel_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let extra = tmp.join("models").join("plm2");
    std::fs::create_dir_all(&extra).unwrap();
    let man1 = br#"{"name":"plm1-golden"}"#;
    let man2 = br#"{"name":"plm2-golden"}"#;
    std::fs::write(tmp.join("model.bin"), m1_bytes).unwrap();
    std::fs::write(tmp.join("vocab_bytes.bin"), v1_bytes).unwrap();
    std::fs::write(tmp.join("model_manifest.json"), man1).unwrap();
    std::fs::write(extra.join("model.bin"), m2_bytes).unwrap();
    std::fs::write(extra.join("vocab_bytes.bin"), v2_bytes).unwrap();
    std::fs::write(extra.join("model_manifest.json"), man2).unwrap();

    let lazy = IlogsIntCodec::lazy_from_dir_with_extras(tmp.clone());
    let lid1 = manifest_id_from_bytes(man1);
    let lid2 = manifest_id_from_bytes(man2);
    let mut expected_ids = vec![lid1, lid2];
    expected_ids.sort_unstable();
    assert_eq!(lazy.registered_manifest_ids(), expected_ids);
    let mut all1 = Vec::new();
    for (p, _) in &f1 {
        all1.extend_from_slice(&lazy.decode_payload_sync(p, lid1).unwrap().0);
    }
    assert_eq!(sha256_hex(&all1), EXPECTED_SHA256);
    let mut all2 = Vec::new();
    for (p, _) in &f2 {
        all2.extend_from_slice(&lazy.decode_payload_sync(p, lid2).unwrap().0);
    }
    assert_eq!(sha256_hex(&all2), EXPECTED_SHA256);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn multi_model_lazy_fds_route_by_manifest_id_and_reject_unknown() {
    use shardstow_core::manifest_id_from_bytes;
    use std::fs::File;

    let m1_bytes = include_bytes!("golden/plm1_model.bin");
    let v1_bytes = include_bytes!("golden/plm1_vocab.bin");
    let f1 = parse_frames(include_bytes!("golden/plm1_frames.bin"));
    let m2_bytes = include_bytes!("golden/plm2_model.bin");
    let v2_bytes = include_bytes!("golden/plm2_vocab.bin");
    let f2 = parse_frames(include_bytes!("golden/plm2_frames.bin"));

    let tmp = std::env::temp_dir().join(format!("shardstow_multifd_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let d1 = tmp.join("plm1");
    let d2 = tmp.join("plm2");
    std::fs::create_dir_all(&d1).unwrap();
    std::fs::create_dir_all(&d2).unwrap();
    let man1 = br#"{"name":"plm1-fd-golden"}"#;
    let man2 = br#"{"name":"plm2-fd-golden"}"#;
    std::fs::write(d1.join("model.bin"), m1_bytes).unwrap();
    std::fs::write(d1.join("vocab_bytes.bin"), v1_bytes).unwrap();
    std::fs::write(d1.join("model_manifest.json"), man1).unwrap();
    std::fs::write(d2.join("model.bin"), m2_bytes).unwrap();
    std::fs::write(d2.join("vocab_bytes.bin"), v2_bytes).unwrap();
    std::fs::write(d2.join("model_manifest.json"), man2).unwrap();

    let open_triple = |dir: &std::path::Path| -> (File, File, File) {
        (
            File::open(dir.join("model.bin")).unwrap(),
            File::open(dir.join("vocab_bytes.bin")).unwrap(),
            File::open(dir.join("model_manifest.json")).unwrap(),
        )
    };

    let lid1 = manifest_id_from_bytes(man1);
    let lid2 = manifest_id_from_bytes(man2);
    let mut expected_ids = vec![lid1, lid2];
    expected_ids.sort_unstable();

    // Case 1: root + extra (plus a duplicate of plm1 to confirm clean drop/dedup).
    let lazy_root = IlogsIntCodec::lazy_from_fds_with_extras(
        Some(open_triple(&d1)),
        vec![open_triple(&d2), open_triple(&d1)],
    );
    assert_eq!(lazy_root.registered_manifest_ids(), expected_ids);
    for (label, id, items) in [("plm1", lid1, &f1), ("plm2", lid2, &f2)] {
        let mut all = Vec::new();
        for (p, _) in items {
            all.extend_from_slice(&lazy_root.decode_payload_sync(p, id).unwrap().0);
        }
        assert_eq!(sha256_hex(&all), EXPECTED_SHA256, "{label} root+extra fd single");
        let batch = lazy_root.decode_batch_sync(items, id, 4, 2);
        let mut ball = Vec::new();
        for r in batch {
            ball.extend_from_slice(&r.unwrap().0);
        }
        assert_eq!(sha256_hex(&ball), EXPECTED_SHA256, "{label} root+extra fd batch");
    }
    let err = lazy_root
        .decode_payload_sync(&f1[0].0, 0xDEAD_BEEF_CAFE_BABEu64)
        .unwrap_err()
        .to_string();
    assert!(err.contains("0xdeadbeefcafebabe"), "unexpected error: {err}");

    // Case 2: root=None, all models in extras (models/ only vault).
    let lazy_extras_only =
        IlogsIntCodec::lazy_from_fds_with_extras(None, vec![open_triple(&d1), open_triple(&d2)]);
    assert_eq!(lazy_extras_only.registered_manifest_ids(), expected_ids);
    let mut all2 = Vec::new();
    for (p, _) in &f2 {
        all2.extend_from_slice(&lazy_extras_only.decode_payload_sync(p, lid2).unwrap().0);
    }
    assert_eq!(sha256_hex(&all2), EXPECTED_SHA256);

    // Case 3: single-model backward compatibility (lazy_from_fds_with_extras delegates to lazy_from_files).
    let single = IlogsIntCodec::lazy_from_fds_with_extras(Some(open_triple(&d1)), Vec::new());
    let mut single_all = Vec::new();
    for (p, _) in &f1 {
        single_all.extend_from_slice(&single.decode_payload_sync(p, lid1).unwrap().0);
    }
    assert_eq!(sha256_hex(&single_all), EXPECTED_SHA256);
    assert!(single.decode_payload_sync(&f1[0].0, lid2).is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}
