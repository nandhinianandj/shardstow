//! Thin C-ABI & optional JNI seam for Android APK / SAF OTG integration.
//! Zero GPU/CUDA deps, zero `tokio` bloat, zero mandatory `mmap`.

use std::ffi::{CStr, CString};
use std::fs::File;
use std::future::Future;
use std::io::Cursor;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::ptr;
use std::sync::Mutex;
use std::task::{Context, Poll, Waker};

use shardstow_codecs::build_registry_with_root;
use shardstow_core::{
    collect_verified_bytes, export_book_parallel_path, Catalog, ChapterCache, ChapterKey,
    CodecRegistry, ExportFormat, MediaPack, VaultReader, VerifiedChapterStream,
};

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

fn set_last_error(msg: impl Into<String>) {
    if let Ok(mut g) = LAST_ERROR.lock() {
        *g = msg.into();
    }
}

fn get_last_error() -> String {
    LAST_ERROR.lock().map(|g| g.clone()).unwrap_or_default()
}

/// Poll a synchronous core future to completion without pulling in a full async runtime.
fn block_on_sync<F: Future>(fut: F) -> F::Output {
    let mut pinned = Box::pin(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    loop {
        match Pin::as_mut(&mut pinned).poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

pub struct ShardstowHandle {
    root_dir: PathBuf,
    catalog: Catalog,
    registry: CodecRegistry,
    cache: ChapterCache,
    codec_names: Vec<&'static str>,
}

impl ShardstowHandle {
    pub fn open_root(root_dir: impl AsRef<Path>) -> Result<Self, String> {
        let root = root_dir.as_ref().to_path_buf();
        let cat_path = root.join("catalog.redb");
        let catalog = Catalog::open_existing(&cat_path)
            .map_err(|e| format!("open catalog {}: {e}", cat_path.display()))?;
        let dict = std::fs::read(root.join("zstd.dict")).ok();
        let registry = build_registry_with_root(dict, Some(&root));
        let codec_names = registry.registered_ids().into_iter().map(|c| c.name()).collect();
        Ok(Self {
            root_dir: root,
            catalog,
            registry,
            cache: ChapterCache::new(32 * 1024 * 1024),
            codec_names,
        })
    }

    pub fn info_json(&self) -> Result<String, String> {
        let count = self.catalog.count_books().map_err(|e| e.to_string())?;
        Ok(serde_json::json!({
            "book_count": count,
            "codecs": self.codec_names,
        })
        .to_string())
    }

    pub fn search_json(&self, query: &str, limit: usize) -> Result<String, String> {
        let books = self
            .catalog
            .search(query, limit.clamp(1, 200))
            .map_err(|e| e.to_string())?;
        serde_json::to_string(&books).map_err(|e| e.to_string())
    }

    pub fn chapters_json(&self, book_id: u64) -> Result<String, String> {
        let chs = self
            .catalog
            .list_chapters(book_id)
            .map_err(|e| e.to_string())?;
        serde_json::to_string(&chs).map_err(|e| e.to_string())
    }

    pub fn read_chapter_verified(&self, book_id: u64, chapter_index: u32) -> Result<String, String> {
        let key = ChapterKey {
            book_id,
            chapter_index,
        };
        if let Some(hit) = self.cache.get(key) {
            return String::from_utf8(hit.to_vec()).map_err(|e| e.to_string());
        }
        let ch = self
            .catalog
            .get_chapter(book_id, chapter_index)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("chapter not found: book={book_id} ch={chapter_index}"))?;
        let vault_path = self.root_dir.join("vault.nlib");
        let file = File::open(&vault_path).map_err(|e| format!("open vault: {e}"))?;
        let mut vault = VaultReader::new(file);
        let (hdr, payload) = vault
            .read_frame(ch.vault_offset, ch.frame_len)
            .map_err(|e| e.to_string())?;
        let codec = self.registry.get(hdr.codec_id).map_err(|e| e.to_string())?;
        let stream = VerifiedChapterStream::from_codec(
            codec.as_ref(),
            hdr,
            payload,
            Some((self.cache.clone(), key)),
        );
        let bytes = block_on_sync(collect_verified_bytes(stream)).map_err(|e| e.to_string())?;
        String::from_utf8(bytes.to_vec()).map_err(|e| e.to_string())
    }

    pub fn export_book_path(
        &self,
        book_id: u64,
        fmt: &str,
        out_dir: impl AsRef<Path>,
    ) -> Result<String, String> {
        let format = match fmt.to_ascii_lowercase().as_str() {
            "md" | "markdown" => ExportFormat::Markdown,
            "epub" => ExportFormat::Epub,
            other => return Err(format!("unsupported export format: {other}")),
        };
        let vault_path = self.root_dir.join("vault.nlib");
        let media_path = self.root_dir.join("media.pack");
        let res = if media_path.exists() {
            let mf = File::open(&media_path).map_err(|e| e.to_string())?;
            let mut pack = MediaPack::open(mf).map_err(|e| e.to_string())?;
            export_book_parallel_path(
                &self.catalog,
                &vault_path,
                &self.registry,
                Some(&mut pack),
                book_id,
                format,
                out_dir.as_ref(),
                4,
            )
        } else {
            export_book_parallel_path::<Cursor<&'static [u8]>>(
                &self.catalog,
                &vault_path,
                &self.registry,
                None,
                book_id,
                format,
                out_dir.as_ref(),
                4,
            )
        };
        res.map(|p| p.to_string_lossy().to_string())
            .map_err(|e| e.to_string())
    }
}

// ---------------------------------------------------------------------------
// C-ABI Exports
// ---------------------------------------------------------------------------

/// Open a vault directory containing `catalog.redb` and `vault.nlib`. Returns null on error.
///
/// # Safety
/// `root_dir` must be a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn shardstow_open(root_dir: *const c_char) -> *mut ShardstowHandle {
    if root_dir.is_null() {
        set_last_error("root_dir is null");
        return ptr::null_mut();
    }
    let Ok(path) = CStr::from_ptr(root_dir).to_str() else {
        set_last_error("root_dir is not valid UTF-8");
        return ptr::null_mut();
    };
    let target = Path::new(path);
    // Backward compatibility: allow passing direct catalog.redb path or root directory
    let dir = if target.is_file() {
        target.parent().unwrap_or(target)
    } else {
        target
    };
    match ShardstowHandle::open_root(dir) {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

/// # Safety
/// `handle` must come from `shardstow_open` and `query` must be a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn shardstow_search_json(
    handle: *const ShardstowHandle,
    query: *const c_char,
    limit: u32,
) -> *mut c_char {
    if handle.is_null() || query.is_null() {
        return ptr::null_mut();
    }
    let Ok(q) = CStr::from_ptr(query).to_str() else {
        return ptr::null_mut();
    };
    match (*handle).search_json(q, limit as usize) {
        Ok(s) => CString::new(s).map(CString::into_raw).unwrap_or(ptr::null_mut()),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

/// # Safety
/// `handle` must come from `shardstow_open`.
#[no_mangle]
pub unsafe extern "C" fn shardstow_codecs_json(handle: *const ShardstowHandle) -> *mut c_char {
    if handle.is_null() {
        return ptr::null_mut();
    }
    let Ok(json) = serde_json::to_string(&(*handle).codec_names) else {
        return ptr::null_mut();
    };
    CString::new(json).map(CString::into_raw).unwrap_or(ptr::null_mut())
}

/// # Safety
/// `s` must have been returned by a `shardstow_*` function and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn shardstow_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

/// # Safety
/// `handle` must have been returned by `shardstow_open` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn shardstow_close(handle: *mut ShardstowHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ---------------------------------------------------------------------------
// Android JNI Exports (`com.shardstow.app.NativeBridge`)
// ---------------------------------------------------------------------------

#[cfg(feature = "jni")]
mod jni_bridge {
    use super::*;
    use jni::objects::{JClass, JString};
    use jni::sys::{jint, jlong, jstring};
    use jni::JNIEnv;

    fn to_jstring(env: &JNIEnv<'_>, s: &str) -> jstring {
        match env.new_string(s) {
            Ok(js) => js.into_raw(),
            Err(_) => ptr::null_mut(),
        }
    }

    fn get_str(env: &mut JNIEnv<'_>, js: &JString<'_>) -> Result<String, String> {
        env.get_string(js)
            .map(|s| s.into())
            .map_err(|e| format!("invalid JNI string: {e}"))
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeOpenVault(
        mut env: JNIEnv<'_>,
        _class: JClass<'_>,
        root_dir: JString<'_>,
    ) -> jlong {
        let dir = match get_str(&mut env, &root_dir) {
            Ok(d) => d,
            Err(e) => {
                set_last_error(e);
                return 0;
            }
        };
        match ShardstowHandle::open_root(dir) {
            Ok(h) => Box::into_raw(Box::new(h)) as jlong,
            Err(e) => {
                set_last_error(e);
                0
            }
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeLastError(
        env: JNIEnv<'_>,
        _class: JClass<'_>,
    ) -> jstring {
        to_jstring(&env, &get_last_error())
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeInfoJson(
        env: JNIEnv<'_>,
        _class: JClass<'_>,
        handle: jlong,
    ) -> jstring {
        if handle == 0 {
            return ptr::null_mut();
        }
        let h = unsafe { &*(handle as *const ShardstowHandle) };
        match h.info_json() {
            Ok(s) => to_jstring(&env, &s),
            Err(e) => {
                set_last_error(e);
                ptr::null_mut()
            }
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeSearchJson(
        mut env: JNIEnv<'_>,
        _class: JClass<'_>,
        handle: jlong,
        query: JString<'_>,
        limit: jint,
    ) -> jstring {
        if handle == 0 {
            return ptr::null_mut();
        }
        let q = match get_str(&mut env, &query) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return ptr::null_mut();
            }
        };
        let h = unsafe { &*(handle as *const ShardstowHandle) };
        match h.search_json(&q, limit.max(1) as usize) {
            Ok(s) => to_jstring(&env, &s),
            Err(e) => {
                set_last_error(e);
                ptr::null_mut()
            }
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeChaptersJson(
        env: JNIEnv<'_>,
        _class: JClass<'_>,
        handle: jlong,
        book_id: jlong,
    ) -> jstring {
        if handle == 0 {
            return ptr::null_mut();
        }
        let h = unsafe { &*(handle as *const ShardstowHandle) };
        match h.chapters_json(book_id as u64) {
            Ok(s) => to_jstring(&env, &s),
            Err(e) => {
                set_last_error(e);
                ptr::null_mut()
            }
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeReadChapter(
        env: JNIEnv<'_>,
        _class: JClass<'_>,
        handle: jlong,
        book_id: jlong,
        chapter_index: jint,
    ) -> jstring {
        if handle == 0 {
            return ptr::null_mut();
        }
        let h = unsafe { &*(handle as *const ShardstowHandle) };
        match h.read_chapter_verified(book_id as u64, chapter_index.max(0) as u32) {
            Ok(s) => to_jstring(&env, &s),
            Err(e) => {
                set_last_error(e);
                ptr::null_mut()
            }
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeExportBook(
        mut env: JNIEnv<'_>,
        _class: JClass<'_>,
        handle: jlong,
        book_id: jlong,
        fmt: JString<'_>,
        out_dir: JString<'_>,
    ) -> jstring {
        if handle == 0 {
            return ptr::null_mut();
        }
        let f = match get_str(&mut env, &fmt) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return ptr::null_mut();
            }
        };
        let o = match get_str(&mut env, &out_dir) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return ptr::null_mut();
            }
        };
        let h = unsafe { &*(handle as *const ShardstowHandle) };
        match h.export_book_path(book_id as u64, &f, o) {
            Ok(s) => to_jstring(&env, &s),
            Err(e) => {
                set_last_error(e);
                ptr::null_mut()
            }
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeClose(
        _env: JNIEnv<'_>,
        _class: JClass<'_>,
        handle: jlong,
    ) {
        if handle != 0 {
            unsafe {
                drop(Box::from_raw(handle as *mut ShardstowHandle));
            }
        }
    }
}
