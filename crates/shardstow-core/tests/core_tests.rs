use std::io::{Cursor, Read};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::StreamExt;
use shardstow_core::mock::MockSlowCodec;
use shardstow_core::{
    build_frame, collect_verified_bytes, export_book, manifest_id_from_bytes, BookRecord, Catalog,
    ChapterCache, ChapterKey, ChapterRecord, CodecId, CodecRegistry, ColdCodec, CoreError,
    ExportFormat, FrameFlags, FrameHeader, MediaPack, RawCodec, VaultReader, VaultWriter,
    VerifiedChapterStream, HEADER_LEN,
};
use zip::ZipArchive;

#[test]
fn nlb1_header_roundtrip_and_validation() {
    let payload = b"Call me Ishmael. Some years ago--never mind how long precisely.";
    let manifest_id = manifest_id_from_bytes(b"manifest-v1");
    let mut hdr = FrameHeader::new(CodecId::ZstdDict, manifest_id, payload).unwrap();
    hdr.flags = FrameFlags(FrameFlags::CHUNKED_STREAM | FrameFlags::HAS_MEDIA_REF);
    hdr.reserved = 0;

    let encoded = hdr.encode();
    assert_eq!(encoded.len(), HEADER_LEN);
    assert_eq!(&encoded[0..4], b"NLB1");

    let decoded = FrameHeader::decode(&encoded).unwrap();
    assert_eq!(decoded, hdr);
    assert!(decoded.flags.has(FrameFlags::CHUNKED_STREAM));
    assert!(decoded.flags.has(FrameFlags::HAS_MEDIA_REF));
    assert!(!decoded.flags.has(FrameFlags::IS_DELTA));

    let mut bad = encoded;
    bad[0] = b'X';
    assert!(matches!(FrameHeader::decode(&bad), Err(CoreError::InvalidFrame(_))));
    assert!(matches!(FrameHeader::decode(&encoded[..10]), Err(CoreError::InvalidFrame(_))));
}

#[tokio::test]
async fn one_byte_crc32_flip_fails_and_does_not_poison_cache() {
    let original = b"It is a truth universally acknowledged, that a single man in possession of a good fortune.";
    let header = FrameHeader::new(CodecId::Raw, 0, original).unwrap();
    let mut corrupted = original.to_vec();
    let mid = corrupted.len() / 2;
    corrupted[mid] ^= 0x01; // flip exactly 1 bit in 1 byte

    let cache = ChapterCache::new(1024 * 1024);
    let key = ChapterKey { book_id: 42, chapter_index: 0 };
    let codec = RawCodec;

    let stream = VerifiedChapterStream::from_codec(
        &codec,
        header,
        Bytes::from(corrupted),
        Some((cache.clone(), key)),
    );
    let err = collect_verified_bytes(stream).await.expect_err("1-byte flip must fail CRC32");
    assert!(matches!(err, CoreError::CrcMismatch { .. }), "got {err:?}");
    assert!(!cache.contains(key), "cache MUST NOT be poisoned by failed CRC32 frame");
    assert_eq!(cache.used_bytes(), 0);

    // Valid frame populates cache after EOF verification
    let valid_stream = VerifiedChapterStream::from_codec(
        &codec,
        header,
        Bytes::from_static(original),
        Some((cache.clone(), key)),
    );
    let got = collect_verified_bytes(valid_stream).await.unwrap();
    assert_eq!(got.as_ref(), original);
    assert!(cache.contains(key));
    assert_eq!(cache.get(key).unwrap().as_ref(), original);
}

#[tokio::test]
async fn length_mismatch_and_midstream_error_never_poison_cache() {
    let original = b"Entropy increases in any isolated thermodynamic system.";
    let header = FrameHeader::new(CodecId::Custom, 0, original).unwrap();
    let cache = ChapterCache::new(1024 * 1024);

    // Truncated stream (underrun)
    let trunc_key = ChapterKey { book_id: 1, chapter_index: 0 };
    let trunc = VerifiedChapterStream::from_codec(
        &MockSlowCodec::new(8, Duration::ZERO),
        header,
        Bytes::from_static(&original[..20]),
        Some((cache.clone(), trunc_key)),
    );
    let err = collect_verified_bytes(trunc).await.unwrap_err();
    assert!(matches!(err, CoreError::LengthMismatch { .. }), "got {err:?}");
    assert!(!cache.contains(trunc_key));

    // Mid-stream codec error
    let fail_key = ChapterKey { book_id: 1, chapter_index: 1 };
    let failing = VerifiedChapterStream::from_codec(
        &MockSlowCodec::failing_after(8, Duration::ZERO, 2),
        header,
        Bytes::from_static(original),
        Some((cache.clone(), fail_key)),
    );
    let err = collect_verified_bytes(failing).await.unwrap_err();
    assert!(matches!(err, CoreError::Codec(_)), "got {err:?}");
    assert!(!cache.contains(fail_key));

    // Early client drop before EOF
    let drop_key = ChapterKey { book_id: 1, chapter_index: 2 };
    let mut dropped = VerifiedChapterStream::from_codec(
        &MockSlowCodec::new(8, Duration::ZERO),
        header,
        Bytes::from_static(original),
        Some((cache.clone(), drop_key)),
    );
    let first = dropped.next().await.unwrap().unwrap();
    assert_eq!(first.len(), 8);
    drop(dropped);
    assert!(!cache.contains(drop_key), "incomplete dropped stream must not populate cache");
}

#[tokio::test]
async fn mock_slow_codec_streams_incrementally_before_eof_and_promotes_after_crc() {
    let text = b"0123456789abcdef0123456789abcdef0123456789abcdef"; // 48 bytes -> 6 chunks of 8 B
    let header = FrameHeader::new(CodecId::Custom, 7, text).unwrap();
    let codec = MockSlowCodec::new(8, Duration::from_millis(25));
    let cache = ChapterCache::new(4096);
    let key = ChapterKey { book_id: 99, chapter_index: 3 };

    let mut stream = VerifiedChapterStream::from_codec(
        &codec,
        header,
        Bytes::from_static(text),
        Some((cache.clone(), key)),
    );

    let t0 = Instant::now();
    let first = stream.next().await.unwrap().unwrap();
    let ttfb = t0.elapsed();
    assert_eq!(first.as_ref(), &text[..8]);
    // First chunk must arrive well before full 6-chunk duration (~150 ms)
    assert!(
        ttfb < Duration::from_millis(120),
        "expected incremental TTFB before full decode, got {ttfb:?}"
    );
    // Cache must still be empty while stream is in flight
    assert!(!cache.contains(key));

    let mut acc = first.to_vec();
    while let Some(chunk) = stream.next().await {
        acc.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(acc.as_slice(), text);
    assert!(cache.contains(key), "cache must promote only after verified EOF");
}

#[test]
fn seek_read_vault_without_mmap_roundtrips_frames() {
    let ch0 = b"Chapter One content in pure UTF-8.";
    let ch1 = b"Chapter Two content, sought randomly without mmap.";
    let mut writer = VaultWriter::new(Cursor::new(Vec::<u8>::new()));
    let h0 = FrameHeader::new(CodecId::Raw, 1, ch0).unwrap();
    let h1 = FrameHeader::new(CodecId::Raw, 1, ch1).unwrap();
    let (off0, len0) = writer.write_frame(&h0, ch0).unwrap();
    let (off1, len1) = writer.write_frame(&h1, ch1).unwrap();

    let buf = writer.into_inner().into_inner();
    let mut reader = VaultReader::new(Cursor::new(buf));
    // Read in reverse order to prove random-access Seek + Read works
    let (rh1, rp1) = reader.read_frame(off1, len1).unwrap();
    let (rh0, rp0) = reader.read_frame(off0, len0).unwrap();
    assert_eq!(rh1, h1);
    assert_eq!(rp1.as_ref(), ch1);
    assert_eq!(rh0, h0);
    assert_eq!(rp0.as_ref(), ch0);

    // build_frame sanity
    let combined = build_frame(&h0, ch0);
    assert_eq!(combined.len(), HEADER_LEN + ch0.len());
}

#[tokio::test]
async fn catalog_metadata_fts_and_md_epub_checkout_export() {
    let dir = tempfile::tempdir().unwrap();
    let cat_path = dir.path().join("catalog.redb");
    let vault_path = dir.path().join("vault.nlib");
    let out_dir = dir.path().join("out");

    let catalog = Catalog::open_or_create(&cat_path).unwrap();
    let raw = RawCodec;
    let mut writer = VaultWriter::new(std::fs::File::create(&vault_path).unwrap());

    let c0 = b"Energy cannot be created or destroyed, only transformed between forms.";
    let c1 = b"Entropy measures the multiplicity of accessible microstates.";
    let h0 = FrameHeader::new(CodecId::Raw, 0, c0).unwrap();
    let h1 = FrameHeader::new(CodecId::Raw, 0, c1).unwrap();
    let p0 = raw.pack(c0, 0).unwrap();
    let p1 = raw.pack(c1, 0).unwrap();
    let (o0, l0) = writer.write_frame(&h0, &p0).unwrap();
    let (o1, l1) = writer.write_frame(&h1, &p1).unwrap();
    writer.flush().unwrap();

    let book = BookRecord {
        id: 1,
        title: "Principles of Thermodynamics".into(),
        author: "Sadi Carnot".into(),
        language: "en".into(),
        tags: vec!["physics".into(), "entropy".into()],
        chapter_count: 2,
        media_refs: vec![],
    };
    let chapters = vec![
        ChapterRecord {
            book_id: 1,
            chapter_index: 0,
            title: "First Law".into(),
            vault_offset: o0,
            frame_len: l0,
            raw_len: c0.len() as u32,
            media_refs: vec![],
        },
        ChapterRecord {
            book_id: 1,
            chapter_index: 1,
            title: "Second Law & Microstates".into(),
            vault_offset: o1,
            frame_len: l1,
            raw_len: c1.len() as u32,
            media_refs: vec![],
        },
    ];
    catalog.insert_book_with_chapters(&book, &chapters).unwrap();

    // Prefix search on metadata (title, author, tag, chapter TOC)
    let t0 = Instant::now();
    assert_eq!(catalog.search("thermo", 10).unwrap().len(), 1);
    assert_eq!(catalog.search("carnot microstates", 10).unwrap().len(), 1);
    // Body-only word must NOT match (enforces no body full-text index on USB)
    assert_eq!(catalog.search("transformed", 10).unwrap().len(), 0);
    assert!(t0.elapsed() < Duration::from_millis(50));

    let registry = CodecRegistry::with_raw();
    let mut vault = VaultReader::new(std::fs::File::open(&vault_path).unwrap());

    // Markdown checkout
    let md_path = export_book::<_, Cursor<&'static [u8]>>(
        &catalog,
        &mut vault,
        &registry,
        None::<&mut MediaPack<Cursor<&'static [u8]>>>,
        1,
        ExportFormat::Markdown,
        &out_dir,
    )
    .await
    .unwrap();
    let md = std::fs::read_to_string(&md_path).unwrap();
    assert!(md.contains("Principles of Thermodynamics"));
    assert!(md.contains("Energy cannot be created or destroyed"));
    assert!(md.contains("Entropy measures the multiplicity"));

    // EPUB checkout
    let epub_path = export_book::<_, Cursor<&'static [u8]>>(
        &catalog,
        &mut vault,
        &registry,
        None::<&mut MediaPack<Cursor<&'static [u8]>>>,
        1,
        ExportFormat::Epub,
        &out_dir,
    )
    .await
    .unwrap();
    let mut zip = ZipArchive::new(std::fs::File::open(&epub_path).unwrap()).unwrap();
    let mut mimetype = String::new();
    zip.by_index(0).unwrap().read_to_string(&mut mimetype).unwrap();
    assert_eq!(mimetype, "application/epub+zip");
    assert!(zip.by_name("META-INF/container.xml").is_ok());
    assert!(zip.by_name("OEBPS/content.opf").is_ok());
    assert!(zip.by_name("OEBPS/nav.xhtml").is_ok());
    let mut ch0_xhtml = String::new();
    zip.by_name("OEBPS/ch_0000.xhtml").unwrap().read_to_string(&mut ch0_xhtml).unwrap();
    assert!(ch0_xhtml.contains("Energy cannot be created or destroyed"));
}

#[tokio::test]
async fn fifty_chapter_roundtrip_seek_and_crc_verify() {
    let dir = tempfile::tempdir().unwrap();
    let cat_path = dir.path().join("catalog50.redb");
    let vault_path = dir.path().join("vault50.nlib");

    let catalog = Catalog::open_or_create(&cat_path).unwrap();
    let raw = RawCodec;
    let mut writer = VaultWriter::new(std::fs::File::create(&vault_path).unwrap());

    let mut expected = Vec::with_capacity(50);
    let mut chapters = Vec::with_capacity(50);
    for idx in 0u32..50 {
        let body = format!(
            "# Chapter {idx}\n\nParagraph {idx}: deterministic round-trip prose with UTF-8 check — αβγδ — slice #{idx}.\n"
        );
        let bytes = body.into_bytes();
        let hdr = FrameHeader::new(CodecId::Raw, 0, &bytes).unwrap();
        let packed = raw.pack(&bytes, 0).unwrap();
        let (off, len) = writer.write_frame(&hdr, &packed).unwrap();
        chapters.push(ChapterRecord {
            book_id: 7,
            chapter_index: idx,
            title: format!("Chapter {idx}"),
            vault_offset: off,
            frame_len: len,
            raw_len: bytes.len() as u32,
            media_refs: vec![],
        });
        expected.push(bytes);
    }
    writer.flush().unwrap();

    catalog
        .insert_book_with_chapters(
            &BookRecord {
                id: 7,
                title: "Fifty Chapter Round-Trip Anthology".into(),
                author: "Test Author".into(),
                language: "en".into(),
                tags: vec!["verification".into()],
                chapter_count: 50,
                media_refs: vec![],
            },
            &chapters,
        )
        .unwrap();

    let registry = CodecRegistry::with_raw();
    let cache = ChapterCache::new(1024 * 1024);
    let mut vault = VaultReader::new(std::fs::File::open(&vault_path).unwrap());

    // Read in reverse order to exercise random-access Seek+Read across all 50 chapters
    for idx in (0u32..50).rev() {
        let ch = catalog.get_chapter(7, idx).unwrap().unwrap();
        let (hdr, payload) = vault.read_frame(ch.vault_offset, ch.frame_len).unwrap();
        let codec = registry.get(hdr.codec_id).unwrap();
        let key = ChapterKey { book_id: 7, chapter_index: idx };
        let stream = VerifiedChapterStream::from_codec(codec.as_ref(), hdr, payload, Some((cache.clone(), key)));
        let decoded = collect_verified_bytes(stream).await.unwrap();
        assert_eq!(decoded.as_ref(), expected[idx as usize].as_slice(), "chapter {idx} mismatch");
        assert!(cache.contains(key));
    }
    assert_eq!(cache.len(), 50);
}

#[test]
fn readonly_catalog_fd_and_shared_vault_pread_parallel_export() {
    let dir = tempfile::tempdir().unwrap();
    let cat_path = dir.path().join("catalog_ro.redb");
    let vault_path = dir.path().join("vault_ro.nlib");
    let out_dir = dir.path().join("out_ro");

    let catalog = Catalog::open_or_create(&cat_path).unwrap();
    let raw = RawCodec;
    let mut writer = VaultWriter::new(std::fs::File::create(&vault_path).unwrap());
    let mut chapters = Vec::new();
    for idx in 0u32..8 {
        let body = format!("Zero-copy SAF pread chapter {idx} payload.").into_bytes();
        let hdr = FrameHeader::new(CodecId::Raw, 0, &body).unwrap();
        let packed = raw.pack(&body, 0).unwrap();
        let (off, len) = writer.write_frame(&hdr, &packed).unwrap();
        chapters.push(ChapterRecord {
            book_id: 9,
            chapter_index: idx,
            title: format!("Part {idx}"),
            vault_offset: off,
            frame_len: len,
            raw_len: body.len() as u32,
            media_refs: vec![],
        });
    }
    writer.flush().unwrap();
    catalog
        .insert_book_with_chapters(
            &BookRecord {
                id: 9,
                title: "Zero Copy SAF Manual".into(),
                author: "Tester".into(),
                language: "en".into(),
                tags: vec!["otg".into()],
                chapter_count: 8,
                media_refs: vec![],
            },
            &chapters,
        )
        .unwrap();
    drop(catalog);

    let orig_cat_bytes = std::fs::read(&cat_path).unwrap();
    // Open strictly read-only (`File::open` has zero write permission).
    let ro_cat = Catalog::open_existing_readonly_file(std::fs::File::open(&cat_path).unwrap()).unwrap();
    assert_eq!(ro_cat.count_books().unwrap(), 1);
    assert_eq!(ro_cat.search("zero copy", 10).unwrap().len(), 1);

    let shared_vault = shardstow_core::SharedVaultReader::open_path(&vault_path).unwrap();
    let registry = CodecRegistry::with_raw();
    let md_path = shardstow_core::export_book_parallel_shared::<Cursor<&'static [u8]>>(
        &ro_cat,
        &shared_vault,
        &registry,
        None,
        9,
        ExportFormat::Markdown,
        &out_dir,
        4,
    )
    .unwrap();
    let md = std::fs::read_to_string(&md_path).unwrap();
    for idx in 0..8 {
        assert!(md.contains(&format!("Zero-copy SAF pread chapter {idx} payload.")));
    }
    drop(ro_cat);
    // Underlying catalog file on disk must remain byte-for-byte untouched.
    assert_eq!(std::fs::read(&cat_path).unwrap(), orig_cat_bytes);
}

struct BatchSpyCodec {
    calls: std::sync::atomic::AtomicUsize,
}

impl ColdCodec for BatchSpyCodec {
    fn codec_id(&self) -> CodecId {
        CodecId::Custom
    }

    fn pack(&self, input: &[u8], _manifest_id: u64) -> Result<Bytes, shardstow_core::CodecError> {
        Ok(Bytes::copy_from_slice(input))
    }

    fn unpack_stream(
        &self,
        payload: Bytes,
        _manifest_id: u64,
        _expected_len: u32,
    ) -> shardstow_core::BoxStream<'static, Result<Bytes, shardstow_core::CodecError>> {
        Box::pin(futures_util::stream::once(async move { Ok(payload) }))
    }

    fn unpack_batch_sync(
        &self,
        items: &[(Bytes, u32)],
        _manifest_id: u64,
        batch_size: usize,
        _max_threads: usize,
    ) -> Option<Vec<Result<Bytes, shardstow_core::CodecError>>> {
        assert_eq!(batch_size, shardstow_core::default_export_tuning().0);
        self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(items.iter().map(|(p, _)| Ok(p.clone())).collect())
    }
}

#[test]
fn export_book_parallel_shared_batches_same_manifest_and_verifies_crc() {
    let dir = tempfile::tempdir().unwrap();
    let cat_path = dir.path().join("cat_batch.redb");
    let vault_path = dir.path().join("vault_batch.nlib");
    let out_dir = dir.path().join("out_batch");

    let catalog = Catalog::open_or_create(&cat_path).unwrap();
    let mut writer = VaultWriter::new(std::fs::File::create(&vault_path).unwrap());
    let mut chapters = Vec::new();
    for idx in 0u32..6 {
        let body = format!("Chapter {idx} content (mixed codecs + batch CRC check).").into_bytes();
        // Mix chapter 2 as Raw to ensure grouping separates codecs while preserving chapter order.
        let (cid, mid) = if idx == 2 {
            (CodecId::Raw, 0)
        } else {
            (CodecId::Custom, 0xCAFE)
        };
        let hdr = FrameHeader::new(cid, mid, &body).unwrap();
        let (off, len) = writer.write_frame(&hdr, &body).unwrap();
        chapters.push(ChapterRecord {
            book_id: 11,
            chapter_index: idx,
            title: format!("Sec {idx}"),
            vault_offset: off,
            frame_len: len,
            raw_len: body.len() as u32,
            media_refs: vec![],
        });
    }
    writer.flush().unwrap();
    catalog
        .insert_book_with_chapters(
            &BookRecord {
                id: 11,
                title: "Batched Export Verification".into(),
                author: "Tester".into(),
                language: "en".into(),
                tags: vec!["batch".into()],
                chapter_count: 6,
                media_refs: vec![],
            },
            &chapters,
        )
        .unwrap();

    let spy = std::sync::Arc::new(BatchSpyCodec {
        calls: std::sync::atomic::AtomicUsize::new(0),
    });
    let mut registry = CodecRegistry::with_raw();
    registry.register(spy.clone());
    let shared_vault = shardstow_core::SharedVaultReader::open_path(&vault_path).unwrap();

    let md_path = shardstow_core::export_book_parallel_shared::<Cursor<&'static [u8]>>(
        &catalog,
        &shared_vault,
        &registry,
        None,
        11,
        ExportFormat::Markdown,
        &out_dir,
        4,
    )
    .unwrap();
    assert_eq!(spy.calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    let md = std::fs::read_to_string(&md_path).unwrap();
    let mut prev_pos = 0usize;
    for idx in 0..6 {
        let needle = format!("Chapter {idx} content (mixed codecs + batch CRC check).");
        let pos = md.find(&needle).unwrap();
        assert!(pos >= prev_pos, "chapters out of order");
        prev_pos = pos;
    }

    // Flip 1 byte in a batched chapter frame and confirm CRC rejection aborts export cleanly.
    let mut corrupt_bytes = std::fs::read(&vault_path).unwrap();
    let ch1 = catalog.get_chapter(11, 1).unwrap().unwrap();
    corrupt_bytes[ch1.vault_offset as usize + HEADER_LEN + 2] ^= 0x01;
    let corrupt_vault_path = dir.path().join("vault_corrupt.nlib");
    std::fs::write(&corrupt_vault_path, corrupt_bytes).unwrap();
    let corrupt_vault = shardstow_core::SharedVaultReader::open_path(&corrupt_vault_path).unwrap();
    let err = shardstow_core::export_book_parallel_shared::<Cursor<&'static [u8]>>(
        &catalog,
        &corrupt_vault,
        &registry,
        None,
        11,
        ExportFormat::Markdown,
        &dir.path().join("out_bad"),
        4,
    )
    .unwrap_err();
    assert!(matches!(err, CoreError::CrcMismatch { .. }), "got {err:?}");
}
