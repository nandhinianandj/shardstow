use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Mutex;

use redb::{Database, ReadableTable, ReadableTableMetadata, StorageBackend, TableDefinition};
use serde::{Deserialize, Serialize};

use crate::error::CoreError;

const BOOKS_TABLE: TableDefinition<u64, &str> = TableDefinition::new("books");
/// Schema v1 legacy per-chapter JSON table (read fallback for older vaults).
const CHAPTERS_TABLE_V1: TableDefinition<(u64, u32), &str> = TableDefinition::new("chapters");
/// Schema v2 compact binary slab: 1 row per book containing all chapters in order.
const CHAPTER_SLABS_V2: TableDefinition<u64, &[u8]> = TableDefinition::new("chapter_slabs_v2");
/// Schema v1 JSON posting lists (read fallback).
const TAGS_TABLE_V1: TableDefinition<&str, &str> = TableDefinition::new("tags");
const META_FTS_TABLE_V1: TableDefinition<&str, &str> = TableDefinition::new("meta_fts");
/// Schema v2 delta-varint `u64` posting lists (metadata-only, NEVER body text).
const TAGS_TABLE_V2: TableDefinition<&str, &[u8]> = TableDefinition::new("tags_v2");
const META_FTS_TABLE_V2: TableDefinition<&str, &[u8]> = TableDefinition::new("meta_fts_v2");
const META_INFO_TABLE: TableDefinition<&str, &str> = TableDefinition::new("meta_info");

const SCHEMA_V2: &str = "2";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BookRecord {
    pub id: u64,
    pub title: String,
    pub author: String,
    pub language: String,
    pub tags: Vec<String>,
    pub chapter_count: u32,
    #[serde(default)]
    pub media_refs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChapterRecord {
    pub book_id: u64,
    pub chapter_index: u32,
    pub title: String,
    pub vault_offset: u64,
    pub frame_len: u64,
    pub raw_len: u32,
    #[serde(default)]
    pub media_refs: Vec<String>,
}

pub struct Catalog {
    db: Database,
    schema_v2: bool,
}

const OVERLAY_PAGE_SIZE: usize = 4096;

/// Read-only `redb` `StorageBackend` backed by a single `File` / Android SAF detached fd.
///
/// `redb 2.x` marks `recovery_required = true` in the header page during `create_with_backend`.
/// This backend serves reads directly via atomic `pread` (`FileExt::read_exact_at`) and absorbs
/// header-only writes into a tiny in-memory 4 KiB page overlay — never requiring write permission,
/// never calling `flock`, never copying `catalog.redb`, and never mutating the underlying USB file.
#[derive(Debug)]
struct ReadOnlyOverlayBackend {
    file: File,
    overlay: Mutex<HashMap<u64, [u8; OVERLAY_PAGE_SIZE]>>,
}

impl ReadOnlyOverlayBackend {
    fn new(file: File) -> Self {
        Self {
            file,
            overlay: Mutex::new(HashMap::new()),
        }
    }

    fn read_base_exact(&self, offset: u64, dst: &mut [u8]) -> Result<(), io::Error> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(dst, offset)
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = self.file.try_clone()?;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(dst)
        }
    }

    fn read_base_page(&self, page_off: u64, file_len: u64) -> Result<[u8; OVERLAY_PAGE_SIZE], io::Error> {
        let mut page = [0u8; OVERLAY_PAGE_SIZE];
        if page_off < file_len {
            let avail = ((file_len - page_off) as usize).min(OVERLAY_PAGE_SIZE);
            self.read_base_exact(page_off, &mut page[..avail])?;
        }
        Ok(page)
    }
}

impl StorageBackend for ReadOnlyOverlayBackend {
    fn len(&self) -> Result<u64, io::Error> {
        Ok(self.file.metadata()?.len())
    }

    fn read(&self, offset: u64, len: usize) -> Result<Vec<u8>, io::Error> {
        let mut out = vec![0u8; len];
        let overlay = self.overlay.lock().unwrap();
        if overlay.is_empty() {
            drop(overlay);
            self.read_base_exact(offset, &mut out)?;
            return Ok(out);
        }
        let mut pos = 0usize;
        while pos < len {
            let cur = offset + pos as u64;
            let page_off = (cur / OVERLAY_PAGE_SIZE as u64) * OVERLAY_PAGE_SIZE as u64;
            let in_page = (cur - page_off) as usize;
            let take = (OVERLAY_PAGE_SIZE - in_page).min(len - pos);
            if let Some(page) = overlay.get(&page_off) {
                out[pos..pos + take].copy_from_slice(&page[in_page..in_page + take]);
            } else {
                self.read_base_exact(cur, &mut out[pos..pos + take])?;
            }
            pos += take;
        }
        Ok(out)
    }

    fn set_len(&self, _len: u64) -> Result<(), io::Error> {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "read-only SAF catalog cannot resize",
        ))
    }

    fn sync_data(&self, _eventual: bool) -> Result<(), io::Error> {
        Ok(())
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), io::Error> {
        let file_len = self.file.metadata()?.len();
        let mut overlay = self.overlay.lock().unwrap();
        let mut pos = 0usize;
        while pos < data.len() {
            let cur = offset + pos as u64;
            let page_off = (cur / OVERLAY_PAGE_SIZE as u64) * OVERLAY_PAGE_SIZE as u64;
            let in_page = (cur - page_off) as usize;
            let take = (OVERLAY_PAGE_SIZE - in_page).min(data.len() - pos);
            let page = match overlay.entry(page_off) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let loaded = self.read_base_page(page_off, file_len)?;
                    e.insert(loaded)
                }
            };
            page[in_page..in_page + take].copy_from_slice(&data[pos..pos + take]);
            pos += take;
        }
        Ok(())
    }
}

impl Catalog {
    pub fn open_or_create(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let db = Database::create(path)?;
        let tx = db.begin_write()?;
        let schema_v2 = {
            let _ = tx.open_table(BOOKS_TABLE)?;
            let _ = tx.open_table(CHAPTER_SLABS_V2)?;
            let _ = tx.open_table(TAGS_TABLE_V2)?;
            let _ = tx.open_table(META_FTS_TABLE_V2)?;
            let mut info = tx.open_table(META_INFO_TABLE)?;
            let existing_ver = info.get("schema_version")?.map(|v| v.value().to_string());
            let is_v2 = match existing_ver {
                Some(v) => v == SCHEMA_V2,
                None => {
                    info.insert("schema_version", SCHEMA_V2)?;
                    true
                }
            };
            is_v2
        };
        tx.commit()?;
        Ok(Self { db, schema_v2 })
    }

    pub fn open_existing(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let db = Database::open(path)?;
        let schema_v2 = {
            let tx = db.begin_read()?;
            let info = tx.open_table(META_INFO_TABLE)?;
            info.get("schema_version")?
                .is_some_and(|v| v.value() == SCHEMA_V2)
        };
        Ok(Self { db, schema_v2 })
    }

    /// Open an existing `catalog.redb` strictly read-only from a `File` / Android SAF detached fd.
    /// Zero copying, zero write permission required, zero disk mutation.
    pub fn open_existing_readonly_file(file: File) -> Result<Self, CoreError> {
        let backend = ReadOnlyOverlayBackend::new(file);
        let db = Database::builder().create_with_backend(backend)?;
        let schema_v2 = {
            let tx = db.begin_read()?;
            let info = tx.open_table(META_INFO_TABLE)?;
            info.get("schema_version")?
                .is_some_and(|v| v.value() == SCHEMA_V2)
        };
        Ok(Self { db, schema_v2 })
    }

    pub fn set_info(&self, key: &str, value: &str) -> Result<(), CoreError> {
        let tx = self.db.begin_write()?;
        {
            let mut info = tx.open_table(META_INFO_TABLE)?;
            info.insert(key, value)?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_info(&self, key: &str) -> Result<Option<String>, CoreError> {
        let tx = self.db.begin_read()?;
        let info = tx.open_table(META_INFO_TABLE)?;
        Ok(info.get(key)?.map(|v| v.value().to_string()))
    }

    pub fn insert_book_with_chapters(
        &self,
        book: &BookRecord,
        chapters: &[ChapterRecord],
    ) -> Result<(), CoreError> {
        self.insert_books_batch(&[(book.clone(), chapters.to_vec())])
    }

    /// Bulk-insert books and chapter slabs inside ONE ACID transaction, encoding tags and
    /// metadata-only FTS posting lists as delta-varint `u64` blobs (10x smaller, ~50x faster).
    pub fn insert_books_batch(
        &self,
        entries: &[(BookRecord, Vec<ChapterRecord>)],
    ) -> Result<(), CoreError> {
        if entries.is_empty() {
            return Ok(());
        }
        if !self.schema_v2 {
            return self.insert_books_batch_v1(entries);
        }

        let mut tag_postings: HashMap<String, Vec<u64>> = HashMap::new();
        let mut fts_postings: HashMap<String, Vec<u64>> = HashMap::new();
        let mut token_buf = BTreeSet::new();

        let tx = self.db.begin_write()?;
        {
            let mut books = tx.open_table(BOOKS_TABLE)?;
            let mut slabs = tx.open_table(CHAPTER_SLABS_V2)?;
            let mut tags = tx.open_table(TAGS_TABLE_V2)?;
            let mut fts = tx.open_table(META_FTS_TABLE_V2)?;

            for (book, chapters) in entries {
                books.insert(book.id, serde_json::to_string(book)?.as_str())?;
                let slab = encode_chapter_slab(chapters)?;
                slabs.insert(book.id, slab.as_slice())?;

                for tag in &book.tags {
                    let norm = tag.trim().to_ascii_lowercase();
                    if !norm.is_empty() {
                        tag_postings.entry(norm).or_default().push(book.id);
                    }
                }
                token_buf.clear();
                tokenize_into(&book.title, &mut token_buf);
                tokenize_into(&book.author, &mut token_buf);
                for tag in &book.tags {
                    tokenize_into(tag, &mut token_buf);
                }
                for ch in chapters {
                    tokenize_into(&ch.title, &mut token_buf);
                }
                for tok in &token_buf {
                    fts_postings.entry(tok.clone()).or_default().push(book.id);
                }
            }

            // Merge new book IDs once per term with any existing delta-varint posting list.
            for (tag, new_ids) in tag_postings {
                let existing = tags.get(tag.as_str())?.map(|v| v.value().to_vec());
                let merged = merge_postings_v2(existing.as_deref(), new_ids)?;
                tags.insert(tag.as_str(), merged.as_slice())?;
            }
            for (tok, new_ids) in fts_postings {
                let existing = fts.get(tok.as_str())?.map(|v| v.value().to_vec());
                let merged = merge_postings_v2(existing.as_deref(), new_ids)?;
                fts.insert(tok.as_str(), merged.as_slice())?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn insert_books_batch_v1(
        &self,
        entries: &[(BookRecord, Vec<ChapterRecord>)],
    ) -> Result<(), CoreError> {
        let tx = self.db.begin_write()?;
        {
            let mut books = tx.open_table(BOOKS_TABLE)?;
            let mut chs = tx.open_table(CHAPTERS_TABLE_V1)?;
            let mut tags = tx.open_table(TAGS_TABLE_V1)?;
            let mut fts = tx.open_table(META_FTS_TABLE_V1)?;
            for (book, chapters) in entries {
                books.insert(book.id, serde_json::to_string(book)?.as_str())?;
                for ch in chapters {
                    chs.insert((book.id, ch.chapter_index), serde_json::to_string(ch)?.as_str())?;
                }
                for tag in &book.tags {
                    let norm = tag.trim().to_ascii_lowercase();
                    if !norm.is_empty() {
                        append_id_v1(&mut tags, &norm, book.id)?;
                    }
                }
                let mut tokens = BTreeSet::new();
                tokenize_into(&book.title, &mut tokens);
                tokenize_into(&book.author, &mut tokens);
                for tag in &book.tags {
                    tokenize_into(tag, &mut tokens);
                }
                for ch in chapters {
                    tokenize_into(&ch.title, &mut tokens);
                }
                for tok in tokens {
                    append_id_v1(&mut fts, &tok, book.id)?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_book(&self, book_id: u64) -> Result<Option<BookRecord>, CoreError> {
        let tx = self.db.begin_read()?;
        let books = tx.open_table(BOOKS_TABLE)?;
        match books.get(book_id)? {
            Some(v) => Ok(Some(serde_json::from_str(v.value())?)),
            None => Ok(None),
        }
    }

    pub fn get_chapter(&self, book_id: u64, chapter_index: u32) -> Result<Option<ChapterRecord>, CoreError> {
        if self.schema_v2 {
            let tx = self.db.begin_read()?;
            let slabs = tx.open_table(CHAPTER_SLABS_V2)?;
            return match slabs.get(book_id)? {
                Some(v) => {
                    let chs = decode_chapter_slab(book_id, v.value())?;
                    Ok(chs.into_iter().find(|c| c.chapter_index == chapter_index))
                }
                None => Ok(None),
            };
        }
        let tx = self.db.begin_read()?;
        let chs = tx.open_table(CHAPTERS_TABLE_V1)?;
        match chs.get((book_id, chapter_index))? {
            Some(v) => Ok(Some(serde_json::from_str(v.value())?)),
            None => Ok(None),
        }
    }

    pub fn list_chapters(&self, book_id: u64) -> Result<Vec<ChapterRecord>, CoreError> {
        if self.schema_v2 {
            let tx = self.db.begin_read()?;
            let slabs = tx.open_table(CHAPTER_SLABS_V2)?;
            return match slabs.get(book_id)? {
                Some(v) => decode_chapter_slab(book_id, v.value()),
                None => Ok(Vec::new()),
            };
        }
        let tx = self.db.begin_read()?;
        let chs = tx.open_table(CHAPTERS_TABLE_V1)?;
        let mut out = Vec::new();
        for item in chs.range((book_id, 0u32)..=(book_id, u32::MAX))? {
            let (_, val) = item?;
            out.push(serde_json::from_str(val.value())?);
        }
        Ok(out)
    }

    pub fn list_books(&self, limit: usize) -> Result<Vec<BookRecord>, CoreError> {
        let tx = self.db.begin_read()?;
        let books = tx.open_table(BOOKS_TABLE)?;
        let mut out = Vec::new();
        for item in books.iter()?.take(limit) {
            let (_, val) = item?;
            out.push(serde_json::from_str(val.value())?);
        }
        Ok(out)
    }

    pub fn count_books(&self) -> Result<u64, CoreError> {
        let tx = self.db.begin_read()?;
        let books = tx.open_table(BOOKS_TABLE)?;
        Ok(books.len()?)
    }

    /// Sub-5ms metadata-only FTS query across title, author, tags, and chapter TOC titles.
    /// Supports prefix matching (e.g. `"thermo"` matches `"thermodynamics"`).
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<BookRecord>, CoreError> {
        let mut q_tokens = Vec::new();
        let mut seen = BTreeSet::new();
        tokenize_into(query, &mut seen);
        q_tokens.extend(seen);
        if q_tokens.is_empty() {
            return self.list_books(limit);
        }

        let tx = self.db.begin_read()?;
        let books = tx.open_table(BOOKS_TABLE)?;
        let mut candidate_scores: Option<HashMap<u64, usize>> = None;

        if self.schema_v2 {
            let fts = tx.open_table(META_FTS_TABLE_V2)?;
            for term in &q_tokens {
                let mut term_map: HashMap<u64, usize> = HashMap::new();
                let prefix_end = format!("{term}\u{10ffff}");
                for item in fts.range(term.as_str()..prefix_end.as_str())? {
                    let (k, v) = item?;
                    if !k.value().starts_with(term.as_str()) {
                        break;
                    }
                    let score = 1 + usize::from(k.value() == term.as_str());
                    for id in decode_postings_v2(v.value())? {
                        let e = term_map.entry(id).or_insert(0);
                        *e = (*e).max(score);
                    }
                }
                candidate_scores = Some(intersect_scores(candidate_scores, term_map));
                if candidate_scores.as_ref().is_some_and(HashMap::is_empty) {
                    return Ok(Vec::new());
                }
            }
        } else {
            let fts = tx.open_table(META_FTS_TABLE_V1)?;
            for term in &q_tokens {
                let mut term_map: HashMap<u64, usize> = HashMap::new();
                let prefix_end = format!("{term}\u{10ffff}");
                for item in fts.range(term.as_str()..prefix_end.as_str())? {
                    let (k, v) = item?;
                    if !k.value().starts_with(term.as_str()) {
                        break;
                    }
                    let score = 1 + usize::from(k.value() == term.as_str());
                    let ids: Vec<u64> = serde_json::from_str(v.value())?;
                    for id in ids {
                        let e = term_map.entry(id).or_insert(0);
                        *e = (*e).max(score);
                    }
                }
                candidate_scores = Some(intersect_scores(candidate_scores, term_map));
                if candidate_scores.as_ref().is_some_and(HashMap::is_empty) {
                    return Ok(Vec::new());
                }
            }
        }

        let mut ranked: Vec<(u64, usize)> = candidate_scores.unwrap_or_default().into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut out = Vec::with_capacity(ranked.len().min(limit));
        for (book_id, _) in ranked.into_iter().take(limit) {
            if let Some(val) = books.get(book_id)? {
                out.push(serde_json::from_str(val.value())?);
            }
        }
        Ok(out)
    }
}

fn intersect_scores(
    prev: Option<HashMap<u64, usize>>,
    term_map: HashMap<u64, usize>,
) -> HashMap<u64, usize> {
    match prev {
        None => term_map,
        Some(p) => p
            .into_iter()
            .filter_map(|(id, sc)| term_map.get(&id).map(|t| (id, sc + *t)))
            .collect(),
    }
}

fn encode_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn decode_varint_u64(data: &[u8], pos: &mut usize) -> Result<u64, CoreError> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() || shift > 63 {
            return Err(CoreError::Catalog("corrupt posting list varint".into()));
        }
        let b = data[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn encode_postings_v2(ids: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() * 2);
    let mut prev = 0u64;
    for &id in ids {
        encode_varint_u64(id - prev, &mut out);
        prev = id;
    }
    out
}

fn decode_postings_v2(data: &[u8]) -> Result<Vec<u64>, CoreError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut cur = 0u64;
    while pos < data.len() {
        cur = cur
            .checked_add(decode_varint_u64(data, &mut pos)?)
            .ok_or_else(|| CoreError::Catalog("posting id overflow".into()))?;
        out.push(cur);
    }
    Ok(out)
}

fn merge_postings_v2(existing: Option<&[u8]>, mut new_ids: Vec<u64>) -> Result<Vec<u8>, CoreError> {
    let mut ids = match existing {
        Some(raw) => decode_postings_v2(raw)?,
        None => Vec::new(),
    };
    ids.append(&mut new_ids);
    ids.sort_unstable();
    ids.dedup();
    Ok(encode_postings_v2(&ids))
}

fn encode_chapter_slab(chapters: &[ChapterRecord]) -> Result<Vec<u8>, CoreError> {
    let count = u32::try_from(chapters.len())
        .map_err(|_| CoreError::Catalog("too many chapters in book slab".into()))?;
    let mut buf = Vec::with_capacity(4 + chapters.len() * 32);
    buf.extend_from_slice(&count.to_le_bytes());
    for ch in chapters {
        buf.extend_from_slice(&ch.chapter_index.to_le_bytes());
        buf.extend_from_slice(&ch.vault_offset.to_le_bytes());
        buf.extend_from_slice(&ch.frame_len.to_le_bytes());
        buf.extend_from_slice(&ch.raw_len.to_le_bytes());
        let tb = ch.title.as_bytes();
        let tlen = tb.len().min(u16::MAX as usize);
        buf.extend_from_slice(&(tlen as u16).to_le_bytes());
        buf.extend_from_slice(&tb[..tlen]);
        let mcnt = ch.media_refs.len().min(u16::MAX as usize);
        buf.extend_from_slice(&(mcnt as u16).to_le_bytes());
        for m in ch.media_refs.iter().take(mcnt) {
            let mb = m.as_bytes();
            let mlen = mb.len().min(u16::MAX as usize);
            buf.extend_from_slice(&(mlen as u16).to_le_bytes());
            buf.extend_from_slice(&mb[..mlen]);
        }
    }
    Ok(buf)
}

fn decode_chapter_slab(book_id: u64, data: &[u8]) -> Result<Vec<ChapterRecord>, CoreError> {
    if data.len() < 4 {
        return Err(CoreError::Catalog("truncated chapter slab header".into()));
    }
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let mut pos = 4usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 28 > data.len() {
            return Err(CoreError::Catalog("truncated chapter slab entry".into()));
        }
        let chapter_index = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        let vault_offset = u64::from_le_bytes(data[pos + 4..pos + 12].try_into().unwrap());
        let frame_len = u64::from_le_bytes(data[pos + 12..pos + 20].try_into().unwrap());
        let raw_len = u32::from_le_bytes(data[pos + 20..pos + 24].try_into().unwrap());
        let tlen = u16::from_le_bytes(data[pos + 24..pos + 26].try_into().unwrap()) as usize;
        pos += 26;
        if pos + tlen + 2 > data.len() {
            return Err(CoreError::Catalog("truncated chapter slab title".into()));
        }
        let title = std::str::from_utf8(&data[pos..pos + tlen])
            .map_err(|_| CoreError::Catalog("invalid UTF-8 in chapter slab title".into()))?
            .to_string();
        pos += tlen;
        let mcnt = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        let mut media_refs = Vec::with_capacity(mcnt);
        for _ in 0..mcnt {
            if pos + 2 > data.len() {
                return Err(CoreError::Catalog("truncated chapter slab media len".into()));
            }
            let mlen = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            if pos + mlen > data.len() {
                return Err(CoreError::Catalog("truncated chapter slab media ref".into()));
            }
            let m = std::str::from_utf8(&data[pos..pos + mlen])
                .map_err(|_| CoreError::Catalog("invalid UTF-8 in chapter slab media".into()))?
                .to_string();
            pos += mlen;
            media_refs.push(m);
        }
        out.push(ChapterRecord {
            book_id,
            chapter_index,
            title,
            vault_offset,
            frame_len,
            raw_len,
            media_refs,
        });
    }
    Ok(out)
}

fn append_id_v1(
    table: &mut redb::Table<&str, &str>,
    key: &str,
    book_id: u64,
) -> Result<(), CoreError> {
    let mut ids: Vec<u64> = match table.get(key)? {
        Some(v) => serde_json::from_str(v.value())?,
        None => Vec::new(),
    };
    if let Err(pos) = ids.binary_search(&book_id) {
        ids.insert(pos, book_id);
        let enc = serde_json::to_string(&ids)?;
        table.insert(key, enc.as_str())?;
    }
    Ok(())
}

pub fn tokenize_into(text: &str, out: &mut BTreeSet<String>) {
    for raw in text.split(|c: char| !c.is_alphanumeric()) {
        if raw.len() >= 2 {
            out.insert(raw.to_lowercase());
        }
    }
}
