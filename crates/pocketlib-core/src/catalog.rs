use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use redb::{Database, ReadableTable, ReadableTableMetadata, TableDefinition};
use serde::{Deserialize, Serialize};

use crate::error::CoreError;

const BOOKS_TABLE: TableDefinition<u64, &str> = TableDefinition::new("books");
const CHAPTERS_TABLE: TableDefinition<(u64, u32), &str> = TableDefinition::new("chapters");
const TAGS_TABLE: TableDefinition<&str, &str> = TableDefinition::new("tags");
/// Metadata-only inverted index over title, author, tags, and chapter TOC titles.
/// Explicitly NEVER indexes book body text (Spec v1.0 Section 2 & D5).
const META_FTS_TABLE: TableDefinition<&str, &str> = TableDefinition::new("meta_fts");
const META_INFO_TABLE: TableDefinition<&str, &str> = TableDefinition::new("meta_info");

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
}

impl Catalog {
    pub fn open_or_create(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let db = Database::create(path)?;
        let tx = db.begin_write()?;
        {
            let _ = tx.open_table(BOOKS_TABLE)?;
            let _ = tx.open_table(CHAPTERS_TABLE)?;
            let _ = tx.open_table(TAGS_TABLE)?;
            let _ = tx.open_table(META_FTS_TABLE)?;
            let mut info = tx.open_table(META_INFO_TABLE)?;
            if info.get("schema_version")?.is_none() {
                info.insert("schema_version", "1")?;
            }
        }
        tx.commit()?;
        Ok(Self { db })
    }

    pub fn open_existing(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let db = Database::open(path)?;
        Ok(Self { db })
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
        let tx = self.db.begin_write()?;
        {
            let mut books = tx.open_table(BOOKS_TABLE)?;
            let mut chs = tx.open_table(CHAPTERS_TABLE)?;
            let mut tags = tx.open_table(TAGS_TABLE)?;
            let mut fts = tx.open_table(META_FTS_TABLE)?;

            books.insert(book.id, serde_json::to_string(book)?.as_str())?;
            for ch in chapters {
                chs.insert((book.id, ch.chapter_index), serde_json::to_string(ch)?.as_str())?;
            }

            for tag in &book.tags {
                let norm = tag.trim().to_ascii_lowercase();
                if norm.is_empty() {
                    continue;
                }
                append_id(&mut tags, &norm, book.id)?;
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
                append_id(&mut fts, &tok, book.id)?;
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
        let tx = self.db.begin_read()?;
        let chs = tx.open_table(CHAPTERS_TABLE)?;
        match chs.get((book_id, chapter_index))? {
            Some(v) => Ok(Some(serde_json::from_str(v.value())?)),
            None => Ok(None),
        }
    }

    pub fn list_chapters(&self, book_id: u64) -> Result<Vec<ChapterRecord>, CoreError> {
        let tx = self.db.begin_read()?;
        let chs = tx.open_table(CHAPTERS_TABLE)?;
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
        let fts = tx.open_table(META_FTS_TABLE)?;
        let books = tx.open_table(BOOKS_TABLE)?;

        // Intersect matching book ID sets across query terms (AND semantics), collecting prefix hits per term
        let mut candidate_scores: Option<HashMap<u64, usize>> = None;
        for term in &q_tokens {
            let mut term_hits = BTreeSet::new();
            let prefix_end = format!("{term}\u{10ffff}");
            for item in fts.range(term.as_str()..prefix_end.as_str())? {
                let (k, v) = item?;
                if !k.value().starts_with(term.as_str()) {
                    break;
                }
                let exact_bonus = usize::from(k.value() == term.as_str());
                let ids: Vec<u64> = serde_json::from_str(v.value())?;
                for id in ids {
                    term_hits.insert((id, exact_bonus));
                }
            }
            let mut term_map: HashMap<u64, usize> = HashMap::new();
            for (id, bonus) in term_hits {
                let entry = term_map.entry(id).or_insert(0);
                *entry = (*entry).max(1 + bonus);
            }

            candidate_scores = Some(match candidate_scores {
                None => term_map,
                Some(prev) => prev
                    .into_iter()
                    .filter_map(|(id, sc)| term_map.get(&id).map(|t| (id, sc + *t)))
                    .collect(),
            });
            if candidate_scores.as_ref().is_some_and(HashMap::is_empty) {
                return Ok(Vec::new());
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

fn append_id(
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
