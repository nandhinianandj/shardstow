use std::fs::File;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use bytes::Bytes;
use shardstow_core::{
    export_book_parallel_path_batched, default_export_tuning, BookRecord, Catalog, ChapterCache, ChapterKey, CodecRegistry,
    ExportFormat, MediaPack, VaultReader, VerifiedChapterStream,
};
use serde::Deserialize;
use tokio::sync::{mpsc, Mutex};

use crate::i18n::{t, t_count};

#[derive(Clone)]
pub struct AppState {
    pub catalog: Arc<Catalog>,
    pub vault_path: Arc<PathBuf>,
    pub media_path: Option<Arc<PathBuf>>,
    pub registry: Arc<CodecRegistry>,
    pub cache: ChapterCache,
    pub export_dir: Arc<PathBuf>,
    pub export_lock: Arc<Mutex<()>>,
}

#[derive(Deserialize)]
pub struct SearchParams {
    #[serde(default)]
    pub q: String,
    #[serde(default = "default_limit")]
    pub limit: usize,
}

fn default_limit() -> usize {
    50
}

#[derive(Deserialize)]
pub struct ExportParams {
    #[serde(default = "default_fmt")]
    pub fmt: String,
}

fn default_fmt() -> String {
    "epub".to_string()
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/search", get(search_handler))
        .route("/book/{id}/ch/{n}", get(chapter_stream_handler))
        .route("/book/{id}/export", get(export_handler))
        .route("/media/{hash}", get(media_handler))
        .with_state(state)
}

async fn index_handler(State(state): State<AppState>) -> Html<String> {
    let books = state.catalog.list_books(50).unwrap_or_default();
    Html(render_index_html(&books, ""))
}

async fn search_handler(
    State(state): State<AppState>,
    Query(params): Query<SearchParams>,
    headers: axum::http::HeaderMap,
) -> Response {
    let limit = params.limit.clamp(1, 200);
    let results = match state.catalog.search(&params.q, limit) {
        Ok(list) => list,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };

    let wants_html = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("text/html"));

    if wants_html {
        Html(render_index_html(&results, &params.q)).into_response()
    } else {
        Json(results).into_response()
    }
}

async fn chapter_stream_handler(
    State(state): State<AppState>,
    Path((book_id, chapter_index)): Path<(u64, u32)>,
) -> Response {
    let key = ChapterKey { book_id, chapter_index };
    if let Some(hit) = state.cache.get(key) {
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/markdown; charset=utf-8")
            .header("x-shardstow-cache", "hit")
            .body(Body::from(hit))
            .unwrap();
    }

    let ch = match state.catalog.get_chapter(book_id, chapter_index) {
        Ok(Some(c)) => c,
        Ok(None) => return (StatusCode::NOT_FOUND, t("errors.not_found")).into_response(),
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };

    let vault_path = state.vault_path.clone();
    let registry = state.registry.clone();
    let cache = state.cache.clone();
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);

    // Run vault I/O and blocking neural decode off Tokio async worker threads.
    tokio::task::spawn_blocking(move || {
        let file = match File::open(vault_path.as_ref()) {
            Ok(f) => f,
            Err(e) => {
                let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                return;
            }
        };
        let mut vault = VaultReader::new(file);
        let (hdr, payload) = match vault.read_frame(ch.vault_offset, ch.frame_len) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = tx.blocking_send(Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    e.to_string(),
                )));
                return;
            }
        };
        let codec = match registry.get(hdr.codec_id) {
            Ok(c) => c,
            Err(e) => {
                let _ = tx.blocking_send(Err(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    e.to_string(),
                )));
                return;
            }
        };
        let mut verified = Box::pin(VerifiedChapterStream::from_codec(
            codec.as_ref(),
            hdr,
            payload,
            Some((cache, key)),
        ));
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        loop {
            match futures_util::Stream::poll_next(verified.as_mut(), &mut cx) {
                std::task::Poll::Ready(Some(Ok(chunk))) => {
                    if tx.blocking_send(Ok(chunk)).is_err() {
                        break;
                    }
                }
                std::task::Poll::Ready(Some(Err(e))) => {
                    let _ = tx.blocking_send(Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        e.to_string(),
                    )));
                    break;
                }
                std::task::Poll::Ready(None) => break,
                std::task::Poll::Pending => std::thread::yield_now(),
            }
        }
    });

    let body_stream = futures_util::stream::unfold(rx, |mut r| async move {
        r.recv().await.map(|item| (item, r))
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/markdown; charset=utf-8")
        .header("x-shardstow-cache", "miss")
        .body(Body::from_stream(body_stream))
        .unwrap()
}

async fn export_handler(
    State(state): State<AppState>,
    Path(book_id): Path<u64>,
    Query(params): Query<ExportParams>,
) -> Response {
    let format = match params.fmt.to_ascii_lowercase().as_str() {
        "md" | "markdown" => ExportFormat::Markdown,
        "epub" => ExportFormat::Epub,
        _ => return (StatusCode::BAD_REQUEST, t("errors.invalid_format")).into_response(),
    };

    let _guard = state.export_lock.lock().await;
    let catalog = state.catalog.clone();
    let vault_path = state.vault_path.clone();
    let media_path = state.media_path.clone();
    let registry = state.registry.clone();
    let export_dir = state.export_dir.clone();

    let export_res = tokio::task::spawn_blocking(move || {
        let (batch, threads) = default_export_tuning();
        match media_path.as_deref() {
            Some(mp) => match File::open(mp).ok().and_then(|f| MediaPack::open(f).ok()) {
                Some(mut pack) => export_book_parallel_path_batched(
                    &catalog,
                    &vault_path,
                    &registry,
                    Some(&mut pack),
                    book_id,
                    format,
                    &export_dir,
                    threads,
                    batch,
                ),
                None => export_book_parallel_path_batched::<Cursor<&'static [u8]>>(
                    &catalog,
                    &vault_path,
                    &registry,
                    None,
                    book_id,
                    format,
                    &export_dir,
                    threads,
                    batch,
                ),
            },
            None => export_book_parallel_path_batched::<Cursor<&'static [u8]>>(
                &catalog,
                &vault_path,
                &registry,
                None,
                book_id,
                format,
                &export_dir,
                threads,
                batch,
            ),
        }
    })
    .await;

    let path = match export_res {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };

    let bytes = match tokio::fs::read(&path).await {
        Ok(b) => b,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("book.out");
    let ctype = match format {
        ExportFormat::Markdown => "text/markdown; charset=utf-8",
        ExportFormat::Epub => "application/epub+zip",
    };

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, ctype)
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{fname}\""),
        )
        .body(Body::from(bytes))
        .unwrap()
}

async fn media_handler(
    State(state): State<AppState>,
    Path(hash): Path<String>,
) -> Response {
    let Some(mp) = state.media_path.as_deref() else {
        return (StatusCode::NOT_FOUND, t("errors.not_found")).into_response();
    };
    let file = match File::open(mp) {
        Ok(f) => f,
        Err(_) => return (StatusCode::NOT_FOUND, t("errors.not_found")).into_response(),
    };
    let mut pack = match MediaPack::open(file) {
        Ok(p) => p,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    match pack.read_asset(&hash) {
        Ok((entry, bytes)) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, entry.media_type)
            .body(Body::from(bytes))
            .unwrap(),
        Err(_) => (StatusCode::NOT_FOUND, t("errors.not_found")).into_response(),
    }
}

fn render_index_html(books: &[BookRecord], query: &str) -> String {
    let mut items = String::new();
    if books.is_empty() {
        items.push_str(&format!("<p>{}</p>", html_escape(t("search.no_results"))));
    } else {
        items.push_str(&format!(
            "<p>{}</p><ul>",
            html_escape(&t_count("search.result_count", books.len()))
        ));
        for b in books {
            items.push_str(&format!(
                "<li><strong>{}</strong> {} {} — \
                 <a href=\"/book/{}/ch/0\">{} 0</a> | \
                 <a href=\"/book/{}/export?fmt=md\">{}</a> | \
                 <a href=\"/book/{}/export?fmt=epub\">{}</a></li>",
                html_escape(&b.title),
                html_escape(t("book.by_prefix")),
                html_escape(&b.author),
                b.id,
                html_escape(t("book.chapter_prefix")),
                b.id,
                html_escape(t("book.export_md")),
                b.id,
                html_escape(t("book.export_epub")),
            ));
        }
        items.push_str("</ul>");
    }

    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>{title}</title></head><body>\
         <h1>{title}</h1><p>{subtitle}</p>\
         <form method=\"get\" action=\"/search\">\
         <input type=\"search\" name=\"q\" value=\"{q}\" placeholder=\"{ph}\" size=\"44\">\
         <button type=\"submit\">{btn}</button></form>\
         <main>{items}</main>\
         <footer><small>{footer}</small></footer></body></html>",
        title = html_escape(t("app.title")),
        subtitle = html_escape(t("app.subtitle")),
        q = html_escape(query),
        ph = html_escape(t("search.placeholder")),
        btn = html_escape(t("search.submit")),
        items = items,
        footer = html_escape(t("footer.note")),
    )
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
