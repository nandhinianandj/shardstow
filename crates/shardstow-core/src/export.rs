use std::fs::{self, File};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::catalog::{BookRecord, Catalog, ChapterRecord};
use crate::codec::CodecRegistry;
use crate::error::CoreError;
use crate::media::MediaPack;
use crate::stream::{collect_verified_bytes, VerifiedChapterStream};
use crate::vault::{SharedVaultReader, VaultReader};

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

/// Parallel single-book checkout exporter for filesystem vaults (zero `mmap`, `std::thread::scope`).
///
/// Opens one shared `SharedVaultReader` (`pread` on Unix/Android), decodes & CRC32-verifies
/// chapters concurrently (up to `max_threads`), and commits the standalone `.md` or `.epub`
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
    let vault = SharedVaultReader::open_path(vault_path)?;
    export_book_parallel_shared(catalog, &vault, registry, media, book_id, format, out_dir, max_threads)
}

/// Parallel single-book checkout exporter over a shared `SharedVaultReader` (works with
/// zero-copy Android SAF detached fds — zero `File::open`, zero `mmap`).
pub fn export_book_parallel_shared<M: Read + Seek>(
    catalog: &Catalog,
    vault: &SharedVaultReader,
    registry: &CodecRegistry,
    mut media: Option<&mut MediaPack<M>>,
    book_id: u64,
    format: ExportFormat,
    out_dir: &Path,
    max_threads: usize,
) -> Result<PathBuf, CoreError> {
    let book = catalog
        .get_book(book_id)?
        .ok_or(CoreError::BookNotFound(book_id))?;
    let chapters = catalog.list_chapters(book_id)?;
    if chapters.is_empty() {
        return Err(CoreError::Export(format!("book {book_id} has no chapters")));
    }

    let workers = max_threads
        .max(1)
        .min(chapters.len())
        .min(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<Result<String, CoreError>>>> =
        (0..chapters.len()).map(|_| std::sync::Mutex::new(None)).collect();

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= chapters.len() {
                        break;
                    }
                    let ch = &chapters[idx];
                    let res = decode_chapter_shared_sync(vault, registry, ch);
                    *results[idx].lock().unwrap() = Some(res);
                }
            });
        }
    });

    let mut decoded = Vec::with_capacity(chapters.len());
    for (idx, slot) in results.into_iter().enumerate() {
        let item = slot
            .into_inner()
            .unwrap()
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

fn decode_chapter_shared_sync(
    vault: &SharedVaultReader,
    registry: &CodecRegistry,
    ch: &ChapterRecord,
) -> Result<String, CoreError> {
    let (header, payload) = vault.read_frame(ch.vault_offset, ch.frame_len)?;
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
