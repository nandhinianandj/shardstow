use std::fs::{self, File};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::catalog::{BookRecord, Catalog, ChapterRecord};
use crate::codec::{CodecRegistry, DecodeProgress};
use crate::error::CoreError;
use crate::media::MediaPack;
use crate::stream::{collect_verified_bytes, VerifiedChapterStream};
use crate::vault::{SharedVaultReader, VaultReader};

/// Progress snapshot reported during single-book export.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExportProgress {
    pub chapters_done: usize,
    pub chapters_total: usize,
    pub tokens_done: u64,
    pub tokens_total: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Markdown,
    Epub,
}

impl ExportFormat {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Epub => "epub",
        }
    }
}

/// Single-book checkout exporter: decodes all chapters sequentially, verifies every frame's CRC32,
/// attaches optional `media.pack` assets, and atomically writes a standalone `.md` or `.epub`.
pub async fn export_book<R, M>(
    catalog: &Catalog,
    vault: &mut VaultReader<R>,
    registry: &CodecRegistry,
    mut media: Option<&mut MediaPack<M>>,
    book_id: u64,
    format: ExportFormat,
    out_dir: &Path,
) -> Result<PathBuf, CoreError>
where
    R: Read + Seek,
    M: Read + Seek,
{
    let book = catalog
        .get_book(book_id)?
        .ok_or(CoreError::BookNotFound(book_id))?;
    let chapters = catalog.list_chapters(book_id)?;
    if chapters.is_empty() {
        return Err(CoreError::Export(format!("book {book_id} has no chapters")));
    }

    fs::create_dir_all(out_dir)?;
    let slug = sanitize_filename(&book.title, book_id);
    let final_path = out_dir.join(format!("{slug}.{}", format.ext()));
    let tmp_path = out_dir.join(format!(".{slug}.{}.tmp", format.ext()));

    let res = match format {
        ExportFormat::Markdown => {
            write_markdown(&book, &chapters, vault, registry, &mut media, &tmp_path).await
        }
        ExportFormat::Epub => {
            write_epub(&book, &chapters, vault, registry, &mut media, &tmp_path).await
        }
    };

    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    fs::rename(&tmp_path, &final_path)?;
    Ok(final_path)
}

/// Default cross-chapter decode batch size for memory-constrained/mobile CPUs (`PLM1`/`PLM2`).
pub const DEFAULT_DECODE_BATCH_SIZE: usize = 4;

/// Hardware-aware `(batch_size, max_threads)` defaults for batched book export.
/// - Mobile (`android` / `ios`): conservative `(4, min(4, n_cpus))` to keep KV-cache RAM (~4 MB)
///   and thermal load bounded on big.LITTLE SoCs.
/// - Desktop/server with >= 8 logical cores: `(16, 8)` (measured +46.6% on Ryzen 9 `book 4544`,
///   ~16 MB KV cache for 41M `PLM2`).
/// - Smaller desktops: `(4, min(4, n_cpus))`.
pub fn default_export_tuning() -> (usize, usize) {
    let n_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    if cfg!(any(target_os = "android", target_os = "ios")) {
        (DEFAULT_DECODE_BATCH_SIZE, n_cpus.min(4))
    } else if n_cpus >= 8 {
        (16, 8)
    } else {
        (DEFAULT_DECODE_BATCH_SIZE, n_cpus.min(4))
    }
}

/// Parallel single-book checkout exporter for filesystem vaults (zero `mmap`, `std::thread::scope`).
///
/// Opens one shared `SharedVaultReader` (`pread` on Unix/Android), decodes & CRC32-verifies
/// chapters using cross-chapter batching (`DEFAULT_DECODE_BATCH_SIZE = 4`) when supported by the
/// codec (or parallel per-chapter decode otherwise), and commits the standalone `.md` or `.epub`
/// atomically in chapter order.
pub fn export_book_parallel_path<M: Read + Seek>(
    catalog: &Catalog,
    vault_path: &Path,
    registry: &CodecRegistry,
    media: Option<&mut MediaPack<M>>,
    book_id: u64,
    format: ExportFormat,
    out_dir: &Path,
    max_threads: usize,
) -> Result<PathBuf, CoreError> {
    export_book_parallel_path_batched(
        catalog,
        vault_path,
        registry,
        media,
        book_id,
        format,
        out_dir,
        max_threads,
        default_export_tuning().0,
    )
}

/// Configurable-batch counterpart to `export_book_parallel_path`.
#[allow(clippy::too_many_arguments)]
pub fn export_book_parallel_path_batched<M: Read + Seek>(
    catalog: &Catalog,
    vault_path: &Path,
    registry: &CodecRegistry,
    media: Option<&mut MediaPack<M>>,
    book_id: u64,
    format: ExportFormat,
    out_dir: &Path,
    max_threads: usize,
    batch_size: usize,
) -> Result<PathBuf, CoreError> {
    let vault = SharedVaultReader::open_path(vault_path)?;
    export_book_parallel_shared_batched(
        catalog,
        &vault,
        registry,
        media,
        book_id,
        format,
        out_dir,
        max_threads,
        batch_size,
    )
}

/// Parallel single-book checkout exporter over a shared `SharedVaultReader` (works with
/// zero-copy Android SAF detached fds — zero `File::open`, zero `mmap`).
/// Uses `DEFAULT_DECODE_BATCH_SIZE = 4` when supported by the chapter codec.
pub fn export_book_parallel_shared<M: Read + Seek>(
    catalog: &Catalog,
    vault: &SharedVaultReader,
    registry: &CodecRegistry,
    media: Option<&mut MediaPack<M>>,
    book_id: u64,
    format: ExportFormat,
    out_dir: &Path,
    max_threads: usize,
) -> Result<PathBuf, CoreError> {
    export_book_parallel_shared_batched(
        catalog,
        vault,
        registry,
        media,
        book_id,
        format,
        out_dir,
        max_threads,
        default_export_tuning().0,
    )
}

/// Configurable-batch counterpart to `export_book_parallel_shared`.
///
/// Groups chapters sharing `(codec_id, manifest_id)` and invokes `ColdCodec::unpack_batch_sync`
/// so DRAM-bandwidth-bound neural codecs (`PLM1`/`PLM2`) advance up to `batch_size` chapters per
/// weight read while cooperating across up to `max_threads` worker threads on disjoint output rows.
/// Non-batched codecs (and `batch_size <= 1` or singleton groups) fall back to parallel per-chapter
/// `decode_chapter_shared_sync`. Every decoded frame is strictly length-, CRC32-, and UTF-8-verified
/// before writing output.
#[allow(clippy::too_many_arguments)]
pub fn export_book_parallel_shared_batched<M: Read + Seek>(
    catalog: &Catalog,
    vault: &SharedVaultReader,
    registry: &CodecRegistry,
    media: Option<&mut MediaPack<M>>,
    book_id: u64,
    format: ExportFormat,
    out_dir: &Path,
    max_threads: usize,
    batch_size: usize,
) -> Result<PathBuf, CoreError> {
    export_book_parallel_shared_batched_with_progress(
        catalog,
        vault,
        registry,
        media,
        book_id,
        format,
        out_dir,
        max_threads,
        batch_size,
        &mut |_| true,
    )
}

/// Progress- and cancellation-aware counterpart to `export_book_parallel_shared_batched`.
///
/// Returning `false` from `on_progress` stops decoding promptly and returns `CoreError::Cancelled`
/// without creating or replacing the destination file.
#[allow(clippy::too_many_arguments)]
pub fn export_book_parallel_shared_batched_with_progress<M: Read + Seek>(
    catalog: &Catalog,
    vault: &SharedVaultReader,
    registry: &CodecRegistry,
    mut media: Option<&mut MediaPack<M>>,
    book_id: u64,
    format: ExportFormat,
    out_dir: &Path,
    max_threads: usize,
    batch_size: usize,
    on_progress: &mut dyn FnMut(ExportProgress) -> bool,
) -> Result<PathBuf, CoreError> {
    let book = catalog
        .get_book(book_id)?
        .ok_or(CoreError::BookNotFound(book_id))?;
    let chapters = catalog.list_chapters(book_id)?;
    if chapters.is_empty() {
        return Err(CoreError::Export(format!("book {book_id} has no chapters")));
    }

    let chapters_total = chapters.len();
    if !on_progress(ExportProgress {
        chapters_done: 0,
        chapters_total,
        tokens_done: 0,
        tokens_total: 0,
    }) {
        return Err(CoreError::Cancelled);
    }

    let workers = max_threads
        .max(1)
        .min(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    let eff_batch = batch_size.max(1);

    let mut results: Vec<Option<Result<String, CoreError>>> =
        (0..chapters_total).map(|_| None).collect();
    let mut chapters_done = 0usize;
    let mut tokens_done_base = 0u64;
    let mut tokens_total_seen = 0u64;

    if eff_batch > 1 && chapters_total > 1 {
        // Read compressed frames once so we can group batch-compatible `(codec_id, manifest_id)` runs.
        let mut frames = Vec::with_capacity(chapters_total);
        let mut groups: std::collections::BTreeMap<(u8, u64), Vec<usize>> =
            std::collections::BTreeMap::new();
        for (idx, ch) in chapters.iter().enumerate() {
            match vault.read_frame(ch.vault_offset, ch.frame_len) {
                Ok((header, payload)) => {
                    groups
                        .entry((header.codec_id.as_u8(), header.manifest_id))
                        .or_default()
                        .push(idx);
                    frames.push(Some((header, payload)));
                }
                Err(e) => {
                    results[idx] = Some(Err(e));
                    chapters_done += 1;
                    frames.push(None);
                }
            }
        }

        let mut unbatched: Vec<usize> = Vec::new();
        for ((codec_byte, manifest_id), indices) in groups {
            if indices.len() <= 1 {
                unbatched.extend(indices);
                continue;
            }
            let codec_id = crate::frame::CodecId::from_u8(codec_byte);
            let codec = match registry.get(codec_id) {
                Ok(c) => c,
                Err(e) => {
                    let msg = e.to_string();
                    for &idx in &indices {
                        results[idx] = Some(Err(CoreError::Codec(
                            crate::error::CodecError::Decompress(msg.clone()),
                        )));
                        chapters_done += 1;
                    }
                    // Preserve exact error variant for the first failing index in chapter order.
                    if let Some(&first_idx) = indices.first() {
                        results[first_idx] = Some(Err(CoreError::Codec(e)));
                    }
                    continue;
                }
            };
            let items: Vec<(bytes::Bytes, u32)> = indices
                .iter()
                .map(|&idx| {
                    let (hdr, payload) = frames[idx].as_ref().unwrap();
                    (payload.clone(), hdr.raw_len)
                })
                .collect();
            let mut group_tokens_done = 0u64;
            let mut group_tokens_total = 0u64;
            let mut group_cancelled = false;
            let mut adapter = |dp: DecodeProgress| -> bool {
                group_tokens_done = dp.tokens_done;
                group_tokens_total = dp.tokens_total;
                let keep = on_progress(ExportProgress {
                    chapters_done: (chapters_done + dp.items_done).min(chapters_total),
                    chapters_total,
                    tokens_done: tokens_done_base + dp.tokens_done,
                    tokens_total: (tokens_total_seen + dp.tokens_total)
                        .max(tokens_done_base + dp.tokens_done),
                });
                if !keep {
                    group_cancelled = true;
                }
                keep
            };
            match codec.unpack_batch_sync_with_progress(
                &items,
                manifest_id,
                eff_batch,
                workers,
                &mut adapter,
            ) {
                Some(batch_out) => {
                    if group_cancelled {
                        return Err(CoreError::Cancelled);
                    }
                    if batch_out.len() != indices.len() {
                        let msg = format!(
                            "codec {} returned {} batch outputs for {} inputs",
                            codec_id.name(),
                            batch_out.len(),
                            indices.len()
                        );
                        for &idx in &indices {
                            results[idx] = Some(Err(CoreError::Export(msg.clone())));
                        }
                        chapters_done += indices.len();
                        continue;
                    }
                    for (&idx, raw_res) in indices.iter().zip(batch_out.into_iter()) {
                        let (hdr, _) = frames[idx].take().unwrap();
                        let ch = &chapters[idx];
                        let verified = match raw_res {
                            Err(crate::error::CodecError::Cancelled) => {
                                return Err(CoreError::Cancelled);
                            }
                            Err(e) => Err(CoreError::Codec(e)),
                            Ok(raw) => verify_decoded_chapter(&hdr, ch, &raw),
                        };
                        results[idx] = Some(verified);
                    }
                    chapters_done += indices.len();
                    tokens_done_base += group_tokens_done;
                    tokens_total_seen += group_tokens_total;
                    if !on_progress(ExportProgress {
                        chapters_done: chapters_done.min(chapters_total),
                        chapters_total,
                        tokens_done: tokens_done_base,
                        tokens_total: tokens_total_seen.max(tokens_done_base),
                    }) {
                        return Err(CoreError::Cancelled);
                    }
                }
                None => unbatched.extend(indices),
            }
        }

        if !unbatched.is_empty() {
            let unbatched_workers = workers.min(unbatched.len());
            let next_pos = std::sync::atomic::AtomicUsize::new(0);
            let done_atomic = std::sync::atomic::AtomicUsize::new(chapters_done);
            let cancelled = std::sync::atomic::AtomicBool::new(false);
            let slots: Vec<std::sync::Mutex<Option<Result<String, CoreError>>>> =
                (0..unbatched.len()).map(|_| std::sync::Mutex::new(None)).collect();
            let run_unbatched = |report_cb: Option<&mut dyn FnMut(ExportProgress) -> bool>| {
                let mut cb = report_cb;
                loop {
                    if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    let pos = next_pos.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if pos >= unbatched.len() {
                        break;
                    }
                    let idx = unbatched[pos];
                    let ch = &chapters[idx];
                    let (hdr, payload) = frames[idx].as_ref().unwrap();
                    let res = decode_frame_sync(registry, *hdr, payload.clone(), ch);
                    *slots[pos].lock().unwrap() = Some(res);
                    let done = done_atomic.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if let Some(f) = cb.as_deref_mut() {
                        if !f(ExportProgress {
                            chapters_done: done.min(chapters_total),
                            chapters_total,
                            tokens_done: tokens_done_base,
                            tokens_total: tokens_total_seen,
                        }) {
                            cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                    }
                }
            };
            if unbatched_workers <= 1 {
                run_unbatched(Some(&mut *on_progress));
            } else {
                std::thread::scope(|scope| {
                    for _ in 1..unbatched_workers {
                        scope.spawn(|| loop {
                            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                                break;
                            }
                            let pos = next_pos.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if pos >= unbatched.len() {
                                break;
                            }
                            let idx = unbatched[pos];
                            let ch = &chapters[idx];
                            let (hdr, payload) = frames[idx].as_ref().unwrap();
                            let res = decode_frame_sync(registry, *hdr, payload.clone(), ch);
                            *slots[pos].lock().unwrap() = Some(res);
                            done_atomic.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        });
                    }
                    run_unbatched(Some(&mut *on_progress));
                });
            }
            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(CoreError::Cancelled);
            }
            for (pos, slot) in slots.into_iter().enumerate() {
                results[unbatched[pos]] = slot.into_inner().unwrap();
            }
        }
    } else {
        let per_ch_workers = workers.min(chapters_total);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let done_atomic = std::sync::atomic::AtomicUsize::new(0);
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let slots: Vec<std::sync::Mutex<Option<Result<String, CoreError>>>> =
            (0..chapters_total).map(|_| std::sync::Mutex::new(None)).collect();
        let run_single = |report_cb: Option<&mut dyn FnMut(ExportProgress) -> bool>| {
            let mut cb = report_cb;
            loop {
                if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= chapters_total {
                    break;
                }
                let ch = &chapters[idx];
                let res = decode_chapter_shared_sync(vault, registry, ch);
                *slots[idx].lock().unwrap() = Some(res);
                let done = done_atomic.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if let Some(f) = cb.as_deref_mut() {
                    if !f(ExportProgress {
                        chapters_done: done.min(chapters_total),
                        chapters_total,
                        tokens_done: 0,
                        tokens_total: 0,
                    }) {
                        cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                }
            }
        };
        if per_ch_workers <= 1 {
            run_single(Some(&mut *on_progress));
        } else {
            std::thread::scope(|scope| {
                for _ in 1..per_ch_workers {
                    scope.spawn(|| loop {
                        if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= chapters_total {
                            break;
                        }
                        let ch = &chapters[idx];
                        let res = decode_chapter_shared_sync(vault, registry, ch);
                        *slots[idx].lock().unwrap() = Some(res);
                        done_atomic.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    });
                }
                run_single(Some(&mut *on_progress));
            });
        }
        if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(CoreError::Cancelled);
        }
        for (idx, slot) in slots.into_iter().enumerate() {
            results[idx] = slot.into_inner().unwrap();
        }
    }

    let mut decoded = Vec::with_capacity(chapters_total);
    for (idx, slot) in results.into_iter().enumerate() {
        let item = slot
            .ok_or_else(|| CoreError::Export(format!("missing decoded chapter {idx}")))?;
        decoded.push(item?);
    }

    fs::create_dir_all(out_dir)?;
    let slug = sanitize_filename(&book.title, book_id);
    let final_path = out_dir.join(format!("{slug}.{}", format.ext()));
    let tmp_path = out_dir.join(format!(".{slug}.{}.tmp", format.ext()));

    let res = match format {
        ExportFormat::Markdown => write_markdown_predecoded(&book, &chapters, &decoded, &mut media, &tmp_path),
        ExportFormat::Epub => write_epub_predecoded(&book, &chapters, &decoded, &mut media, &tmp_path),
    };
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    fs::rename(&tmp_path, &final_path)?;
    Ok(final_path)
}

fn verify_decoded_chapter(
    header: &crate::frame::FrameHeader,
    ch: &ChapterRecord,
    raw: &[u8],
) -> Result<String, CoreError> {
    if raw.len() as u64 != header.raw_len as u64 {
        return Err(CoreError::LengthMismatch {
            expected: header.raw_len as u64,
            actual: raw.len() as u64,
        });
    }
    let actual_crc = crc32fast::hash(raw);
    if actual_crc != header.crc32 {
        return Err(CoreError::CrcMismatch {
            expected: header.crc32,
            actual: actual_crc,
        });
    }
    String::from_utf8(raw.to_vec())
        .map_err(|e| CoreError::Export(format!("chapter {} invalid UTF-8: {e}", ch.chapter_index)))
}

fn decode_frame_sync(
    registry: &CodecRegistry,
    header: crate::frame::FrameHeader,
    payload: bytes::Bytes,
    ch: &ChapterRecord,
) -> Result<String, CoreError> {
    let codec = registry.get(header.codec_id)?;
    let stream = VerifiedChapterStream::from_codec(codec.as_ref(), header, payload, None);
    let mut pinned = Box::pin(stream);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let mut raw = Vec::with_capacity(usize::min(header.raw_len as usize, 1 << 20));
    loop {
        match futures_core::Stream::poll_next(pinned.as_mut(), &mut cx) {
            std::task::Poll::Ready(Some(Ok(chunk))) => raw.extend_from_slice(&chunk),
            std::task::Poll::Ready(Some(Err(e))) => return Err(e),
            std::task::Poll::Ready(None) => break,
            std::task::Poll::Pending => std::thread::yield_now(),
        }
    }
    String::from_utf8(raw)
        .map_err(|e| CoreError::Export(format!("chapter {} invalid UTF-8: {e}", ch.chapter_index)))
}

fn decode_chapter_shared_sync(
    vault: &SharedVaultReader,
    registry: &CodecRegistry,
    ch: &ChapterRecord,
) -> Result<String, CoreError> {
    let (header, payload) = vault.read_frame(ch.vault_offset, ch.frame_len)?;
    decode_frame_sync(registry, header, payload, ch)
}

fn write_markdown_predecoded<M: Read + Seek>(
    book: &BookRecord,
    chapters: &[ChapterRecord],
    decoded: &[String],
    media: &mut Option<&mut MediaPack<M>>,
    tmp_path: &Path,
) -> Result<(), CoreError> {
    let mut file = File::create(tmp_path)?;
    writeln!(file, "---")?;
    writeln!(file, "id: {}", book.id)?;
    writeln!(file, "title: {}", yaml_escape(&book.title))?;
    writeln!(file, "author: {}", yaml_escape(&book.author))?;
    writeln!(file, "language: {}", yaml_escape(&book.language))?;
    if !book.tags.is_empty() {
        writeln!(file, "tags: [{}]", book.tags.iter().map(|t| yaml_escape(t)).collect::<Vec<_>>().join(", "))?;
    }
    writeln!(file, "---\n")?;
    writeln!(file, "# {}\n", book.title)?;

    for (ch, text) in chapters.iter().zip(decoded.iter()) {
        writeln!(file, "## {}\n", ch.title)?;
        writeln!(file, "{}\n", text.trim_end())?;
    }

    if let Some(pack) = media.as_deref_mut() {
        for hash in &book.media_refs {
            if pack.entry(hash).is_some() {
                writeln!(file, "<!-- media:{hash} -->")?;
            }
        }
    }
    file.flush()?;
    Ok(())
}

fn write_epub_predecoded<M: Read + Seek>(
    book: &BookRecord,
    chapters: &[ChapterRecord],
    decoded: &[String],
    media: &mut Option<&mut MediaPack<M>>,
    tmp_path: &Path,
) -> Result<(), CoreError> {
    let file = File::create(tmp_path)?;
    let mut zip = ZipWriter::new(file);
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    zip.start_file("mimetype", stored).map_err(|e| CoreError::Export(e.to_string()))?;
    zip.write_all(b"application/epub+zip")?;
    zip.start_file("META-INF/container.xml", deflated).map_err(|e| CoreError::Export(e.to_string()))?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"#,
    )?;

    let mut manifest_items = Vec::new();
    let mut spine_items = Vec::new();
    let mut nav_items = Vec::new();
    for (ch, md) in chapters.iter().zip(decoded.iter()) {
        let fname = format!("ch_{:04}.xhtml", ch.chapter_index);
        let id = format!("ch_{:04}", ch.chapter_index);
        let xhtml = render_chapter_xhtml(&ch.title, md, &book.language);
        zip.start_file(format!("OEBPS/{fname}"), deflated).map_err(|e| CoreError::Export(e.to_string()))?;
        zip.write_all(xhtml.as_bytes())?;
        manifest_items.push(format!(r#"    <item id="{id}" href="{fname}" media-type="application/xhtml+xml"/>"#));
        spine_items.push(format!(r#"    <itemref idref="{id}"/>"#));
        nav_items.push(format!(r#"      <li><a href="{fname}">{}</a></li>"#, xml_escape(&ch.title)));
    }
    if let Some(pack) = media.as_deref_mut() {
        for (idx, hash) in book.media_refs.iter().enumerate() {
            if pack.entry(hash).is_some() {
                let (entry, bytes) = pack.read_asset(hash)?;
                let ext = match entry.media_type.as_str() {
                    "image/avif" => "avif", "image/jxl" => "jxl", "image/png" => "png",
                    "image/jpeg" => "jpg", "image/webp" => "webp", _ => "bin",
                };
                let href = format!("media/{hash}.{ext}");
                zip.start_file(format!("OEBPS/{href}"), stored).map_err(|e| CoreError::Export(e.to_string()))?;
                zip.write_all(&bytes)?;
                manifest_items.push(format!(r#"    <item id="media_{idx}" href="{href}" media-type="{}"/>"#, entry.media_type));
            }
        }
    }
    let nav = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="{}">
  <head><title>{}</title></head>
  <body><nav epub:type="toc" id="toc"><h1>{}</h1><ol>
{}
      </ol></nav></body>
</html>"#,
        xml_escape(&book.language), xml_escape(&book.title), xml_escape(&book.title), nav_items.join("\n")
    );
    zip.start_file("OEBPS/nav.xhtml", deflated).map_err(|e| CoreError::Export(e.to_string()))?;
    zip.write_all(nav.as_bytes())?;
    let opf = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:shardstow:book:{}</dc:identifier>
    <dc:title>{}</dc:title><dc:creator>{}</dc:creator><dc:language>{}</dc:language>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
{}
  </manifest>
  <spine>
{}
  </spine>
</package>"#,
        book.id, xml_escape(&book.title), xml_escape(&book.author), xml_escape(&book.language),
        manifest_items.join("\n"), spine_items.join("\n")
    );
    zip.start_file("OEBPS/content.opf", deflated).map_err(|e| CoreError::Export(e.to_string()))?;
    zip.write_all(opf.as_bytes())?;
    zip.finish().map_err(|e| CoreError::Export(e.to_string()))?;
    Ok(())
}

async fn decode_chapter<R: Read + Seek>(
    vault: &mut VaultReader<R>,
    registry: &CodecRegistry,
    ch: &ChapterRecord,
) -> Result<String, CoreError> {
    let (header, payload) = vault.read_frame(ch.vault_offset, ch.frame_len)?;
    let codec = registry.get(header.codec_id)?;
    let stream = VerifiedChapterStream::from_codec(codec.as_ref(), header, payload, None);
    let raw = collect_verified_bytes(stream).await?;
    String::from_utf8(raw.to_vec())
        .map_err(|e| CoreError::Export(format!("chapter {} invalid UTF-8: {e}", ch.chapter_index)))
}

async fn write_markdown<R: Read + Seek, M: Read + Seek>(
    book: &BookRecord,
    chapters: &[ChapterRecord],
    vault: &mut VaultReader<R>,
    registry: &CodecRegistry,
    media: &mut Option<&mut MediaPack<M>>,
    tmp_path: &Path,
) -> Result<(), CoreError> {
    let mut file = File::create(tmp_path)?;
    writeln!(file, "---")?;
    writeln!(file, "id: {}", book.id)?;
    writeln!(file, "title: {}", yaml_escape(&book.title))?;
    writeln!(file, "author: {}", yaml_escape(&book.author))?;
    writeln!(file, "language: {}", yaml_escape(&book.language))?;
    if !book.tags.is_empty() {
        writeln!(file, "tags: [{}]", book.tags.iter().map(|t| yaml_escape(t)).collect::<Vec<_>>().join(", "))?;
    }
    writeln!(file, "---\n")?;
    writeln!(file, "# {}\n", book.title)?;

    for ch in chapters {
        let text = decode_chapter(vault, registry, ch).await?;
        writeln!(file, "## {}\n", ch.title)?;
        writeln!(file, "{}\n", text.trim_end())?;
    }

    if let Some(pack) = media.as_deref_mut() {
        for hash in &book.media_refs {
            if pack.entry(hash).is_some() {
                writeln!(file, "<!-- media:{hash} -->")?;
            }
        }
    }
    file.flush()?;
    Ok(())
}

async fn write_epub<R: Read + Seek, M: Read + Seek>(
    book: &BookRecord,
    chapters: &[ChapterRecord],
    vault: &mut VaultReader<R>,
    registry: &CodecRegistry,
    media: &mut Option<&mut MediaPack<M>>,
    tmp_path: &Path,
) -> Result<(), CoreError> {
    let file = File::create(tmp_path)?;
    let mut zip = ZipWriter::new(file);

    // EPUB requires `mimetype` stored uncompressed as the first entry.
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    zip.start_file("mimetype", stored)
        .map_err(|e| CoreError::Export(e.to_string()))?;
    zip.write_all(b"application/epub+zip")?;

    zip.start_file("META-INF/container.xml", deflated)
        .map_err(|e| CoreError::Export(e.to_string()))?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"#,
    )?;

    let mut manifest_items = Vec::new();
    let mut spine_items = Vec::new();
    let mut nav_items = Vec::new();

    for ch in chapters {
        let md = decode_chapter(vault, registry, ch).await?;
        let fname = format!("ch_{:04}.xhtml", ch.chapter_index);
        let id = format!("ch_{:04}", ch.chapter_index);
        let xhtml = render_chapter_xhtml(&ch.title, &md, &book.language);
        zip.start_file(format!("OEBPS/{fname}"), deflated)
            .map_err(|e| CoreError::Export(e.to_string()))?;
        zip.write_all(xhtml.as_bytes())?;

        manifest_items.push(format!(
            r#"    <item id="{id}" href="{fname}" media-type="application/xhtml+xml"/>"#
        ));
        spine_items.push(format!(r#"    <itemref idref="{id}"/>"#));
        nav_items.push(format!(
            r#"      <li><a href="{fname}">{}</a></li>"#,
            xml_escape(&ch.title)
        ));
    }

    // Attach any referenced media assets present in media.pack
    if let Some(pack) = media.as_deref_mut() {
        for (idx, hash) in book.media_refs.iter().enumerate() {
            if pack.entry(hash).is_some() {
                let (entry, bytes) = pack.read_asset(hash)?;
                let ext = match entry.media_type.as_str() {
                    "image/avif" => "avif",
                    "image/jxl" => "jxl",
                    "image/png" => "png",
                    "image/jpeg" => "jpg",
                    "image/webp" => "webp",
                    _ => "bin",
                };
                let href = format!("media/{hash}.{ext}");
                zip.start_file(format!("OEBPS/{href}"), stored)
                    .map_err(|e| CoreError::Export(e.to_string()))?;
                zip.write_all(&bytes)?;
                manifest_items.push(format!(
                    r#"    <item id="media_{idx}" href="{href}" media-type="{}"/>"#,
                    entry.media_type
                ));
            }
        }
    }

    let nav = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="{}">
  <head><title>{}</title></head>
  <body>
    <nav epub:type="toc" id="toc">
      <h1>{}</h1>
      <ol>
{}
      </ol>
    </nav>
  </body>
</html>"#,
        xml_escape(&book.language),
        xml_escape(&book.title),
        xml_escape(&book.title),
        nav_items.join("\n")
    );
    zip.start_file("OEBPS/nav.xhtml", deflated)
        .map_err(|e| CoreError::Export(e.to_string()))?;
    zip.write_all(nav.as_bytes())?;

    let opf = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:shardstow:book:{}</dc:identifier>
    <dc:title>{}</dc:title>
    <dc:creator>{}</dc:creator>
    <dc:language>{}</dc:language>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
{}
  </manifest>
  <spine>
{}
  </spine>
</package>"#,
        book.id,
        xml_escape(&book.title),
        xml_escape(&book.author),
        xml_escape(&book.language),
        manifest_items.join("\n"),
        spine_items.join("\n"),
    );
    zip.start_file("OEBPS/content.opf", deflated)
        .map_err(|e| CoreError::Export(e.to_string()))?;
    zip.write_all(opf.as_bytes())?;

    zip.finish().map_err(|e| CoreError::Export(e.to_string()))?;
    Ok(())
}

fn render_chapter_xhtml(title: &str, markdown: &str, lang: &str) -> String {
    let mut body = String::new();
    for para in markdown.split("\n\n") {
        let trimmed = para.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("# ") {
            body.push_str(&format!("<h1>{}</h1>\n", xml_escape(h)));
        } else if let Some(h) = trimmed.strip_prefix("## ") {
            body.push_str(&format!("<h2>{}</h2>\n", xml_escape(h)));
        } else if let Some(h) = trimmed.strip_prefix("### ") {
            body.push_str(&format!("<h3>{}</h3>\n", xml_escape(h)));
        } else {
            body.push_str(&format!(
                "<p>{}</p>\n",
                xml_escape(trimmed).replace('\n', "<br/>\n")
            ));
        }
    }
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" lang="{}">
  <head><title>{}</title></head>
  <body>
    <h1>{}</h1>
    {}
  </body>
</html>"#,
        xml_escape(lang),
        xml_escape(title),
        xml_escape(title),
        body
    )
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn yaml_escape(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn sanitize_filename(title: &str, book_id: u64) -> String {
    let cleaned: String = title
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        format!("book_{book_id}")
    } else {
        let short: String = trimmed.chars().take(48).collect();
        format!("{book_id}_{short}")
    }
}
