use std::collections::HashMap;
use std::path::PathBuf;

use clap::Parser;
use shardstow_codecs::build_default_registry;
use shardstow_core::{BookRecord, Catalog, ChapterRecord};
use serde::Deserialize;

#[derive(Parser)]
#[command(name = "shardstow-server", version, about = "shardstow server-dual profile hooks & offline catalog builder")]
struct Args {
    #[arg(long, default_value = ".")]
    root: PathBuf,

    /// Optional catalog_seed.json emitted by encoder/pack_vault.py to build/update catalog.redb
    #[arg(long)]
    ingest_seed: Option<PathBuf>,
}

#[derive(Deserialize)]
struct CatalogSeed {
    codec: String,
    manifest_id: u64,
    books: Vec<BookRecord>,
    chapters: Vec<ChapterRecord>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let catalog_path = args.root.join("catalog.redb");

    if let Some(seed_path) = args.ingest_seed {
        std::fs::create_dir_all(&args.root)?;
        let raw = std::fs::read_to_string(&seed_path)?;
        let seed: CatalogSeed = serde_json::from_str(&raw)?;
        let catalog = Catalog::open_or_create(&catalog_path)?;
        catalog.set_info("codec", &seed.codec)?;
        catalog.set_info("manifest_id", &format!("{:#018x}", seed.manifest_id))?;

        let mut by_book: HashMap<u64, Vec<ChapterRecord>> = HashMap::new();
        for ch in seed.chapters {
            by_book.entry(ch.book_id).or_default().push(ch);
        }
        let mut batch = Vec::with_capacity(seed.books.len());
        for book in seed.books {
            let mut chs = by_book.remove(&book.id).unwrap_or_default();
            chs.sort_by_key(|c| c.chapter_index);
            batch.push((book, chs));
        }
        let book_count = batch.len();
        catalog.insert_books_batch(&batch)?;
        println!("ingested_books: {book_count}");
        println!("catalog: {}", catalog_path.display());
        return Ok(());
    }

    let registry = build_default_registry(None);
    let ids: Vec<&str> = registry.registered_ids().into_iter().map(|c| c.name()).collect();
    let count = if catalog_path.exists() {
        Catalog::open_existing(&catalog_path)?.count_books()?
    } else {
        0
    };
    println!("profile: server-dual (hook skeleton)");
    println!("books: {count}");
    println!("codecs: {}", ids.join(", "));
    println!("librarian_mode: {}", cfg!(feature = "server-dual"));
    Ok(())
}
