mod http;
mod i18n;

use std::fs::File;
use std::io::Cursor;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use shardstow_codecs::build_registry_with_root;
use shardstow_core::{
    collect_verified_bytes, default_export_tuning, export_book_parallel_path_batched, Catalog,
    ChapterCache, ExportFormat, MediaPack, VaultReader, VerifiedChapterStream,
};
use tokio::sync::Mutex;

#[derive(Parser)]
#[command(name = "shardstow", version, about = "shardstow / .nlib USB max-compression reader")]
struct Cli {
    /// Directory containing catalog.redb, vault.nlib, and optional media.pack / zstd.dict
    #[arg(long, default_value = ".")]
    root: PathBuf,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Sub-5ms metadata search (never loads model weights)
    Search {
        query: String,
        #[arg(long, default_value_t = 25)]
        limit: usize,
    },
    /// Show catalog summary and compiled codecs
    Info,
    /// Verify CRC32 integrity of every chapter frame in vault.nlib
    Verify,
    /// Single-book checkout to standalone .md or .epub
    Export {
        book_id: u64,
        #[arg(long, default_value = "epub")]
        fmt: String,
        #[arg(short, long, default_value = "./out")]
        out: PathBuf,
        /// Override cross-chapter decode batch size (default: hardware-aware)
        #[arg(long)]
        batch: Option<usize>,
        /// Override worker thread count (default: hardware-aware)
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Start minimal local HTTP chapter streamer & previewer
    Serve {
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
        #[arg(long, default_value_t = 64)]
        cache_mb: usize,
        #[arg(long, default_value = "./out")]
        export_dir: PathBuf,
    },
}

fn load_dict(root: &std::path::Path) -> Option<Vec<u8>> {
    let p = root.join("zstd.dict");
    std::fs::read(p).ok()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let catalog_path = cli.root.join("catalog.redb");
    let vault_path = cli.root.join("vault.nlib");
    let media_path = cli.root.join("media.pack");
    let media_opt = media_path.exists().then_some(media_path);

    let catalog = Arc::new(Catalog::open_existing(&catalog_path)?);
    let registry = Arc::new(build_registry_with_root(load_dict(&cli.root), Some(&cli.root)));

    match cli.cmd {
        Command::Search { query, limit } => {
            for book in catalog.search(&query, limit)? {
                println!(
                    "{}\t{}\t{}\t[{}]",
                    book.id,
                    book.title,
                    book.author,
                    book.tags.join(", ")
                );
            }
        }
        Command::Info => {
            let ids: Vec<&str> = registry.registered_ids().into_iter().map(|c| c.name()).collect();
            println!("books: {}", catalog.count_books()?);
            println!("profile: usb-maxcomp (decompression-only, no librarian mode)");
            println!("codecs: {}", ids.join(", "));
        }
        Command::Verify => {
            let mut vault = VaultReader::new(File::open(&vault_path)?);
            let mut checked = 0u64;
            for book in catalog.list_books(usize::MAX)? {
                for ch in catalog.list_chapters(book.id)? {
                    let (hdr, payload) = vault.read_frame(ch.vault_offset, ch.frame_len)?;
                    let codec = registry.get(hdr.codec_id)?;
                    let stream = VerifiedChapterStream::from_codec(codec.as_ref(), hdr, payload, None);
                    let _ = collect_verified_bytes(stream).await?;
                    checked += 1;
                }
            }
            println!("verified_frames: {checked}");
        }
        Command::Export {
            book_id,
            fmt,
            out,
            batch,
            threads,
        } => {
            let format = match fmt.to_ascii_lowercase().as_str() {
                "md" | "markdown" => ExportFormat::Markdown,
                "epub" => ExportFormat::Epub,
                other => return Err(format!("unsupported format: {other} (use md or epub)").into()),
            };
            let (def_batch, def_threads) = default_export_tuning();
            let eff_batch = batch.unwrap_or(def_batch).max(1);
            let eff_threads = threads.unwrap_or(def_threads).max(1);
            let path = match media_opt.as_deref() {
                Some(mp) => {
                    let mut pack = MediaPack::open(File::open(mp)?)?;
                    export_book_parallel_path_batched(
                        &catalog,
                        &vault_path,
                        &registry,
                        Some(&mut pack),
                        book_id,
                        format,
                        &out,
                        eff_threads,
                        eff_batch,
                    )?
                }
                None => export_book_parallel_path_batched::<Cursor<&'static [u8]>>(
                    &catalog,
                    &vault_path,
                    &registry,
                    None,
                    book_id,
                    format,
                    &out,
                    eff_threads,
                    eff_batch,
                )?,
            };
            println!("{}", path.display());
        }
        Command::Serve { bind, cache_mb, export_dir } => {
            let state = http::AppState {
                catalog,
                vault_path: Arc::new(vault_path),
                media_path: media_opt.map(Arc::new),
                registry,
                cache: ChapterCache::new(cache_mb * 1024 * 1024),
                export_dir: Arc::new(export_dir),
                export_lock: Arc::new(Mutex::new(())),
            };
            let app = http::build_router(state);
            let listener = tokio::net::TcpListener::bind(bind).await?;
            println!("listening on http://{bind}");
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await?;
        }
    }

    Ok(())
}
