//! Thin C-ABI & optional JNI seam for Android APK / SAF OTG integration.
//! Zero GPU/CUDA deps, zero `tokio` bloat, zero mandatory `mmap`, zero-copy detached fds.

use std::ffi::{CStr, CString};
use std::fs::File;
use std::future::Future;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::ptr;
use std::sync::Mutex;
use std::task::{Context, Poll, Waker};

use futures_util::Stream;
use shardstow_codecs::{build_registry_from_files_with_extras, build_registry_with_root};
use shardstow_core::{
    default_export_tuning, export_book_parallel_shared_batched_with_progress, Catalog,
    ChapterCache, ChapterKey, CodecRegistry, ExportFormat, ExportProgress, MediaPack,
    SharedVaultReader, VerifiedChapterStream,
};

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

fn set_last_error(msg: impl Into<String>) {
    if let Ok(mut g) = LAST_ERROR.lock() {
        *g = msg.into();
    }
}

#[cfg(feature = "jni")]
fn get_last_error() -> String {
    LAST_ERROR.lock().map(|g| g.clone()).unwrap_or_default()
}

/// Poll a synchronous core future to completion without pulling in a full async runtime.
#[allow(dead_code)]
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

fn drain_valid_utf8(pending: &mut Vec<u8>, chunk: &[u8], is_eof: bool) -> String {
    pending.extend_from_slice(chunk);
    if pending.is_empty() {
        return String::new();
    }
    match std::str::from_utf8(pending) {
        Ok(s) => {
            let out = s.to_owned();
            pending.clear();
            out
        }
        Err(err) => {
            if is_eof || err.error_len().is_some() {
                let out = String::from_utf8_lossy(pending).into_owned();
                pending.clear();
                out
            } else {
                let valid = err.valid_up_to();
                let out = std::str::from_utf8(&pending[..valid])
                    .unwrap_or("")
                    .to_owned();
                pending.drain(..valid);
                out
            }
        }
    }
}

enum VaultSource {
    RootDir(PathBuf),
    SharedFd(SharedVaultReader),
}

enum MediaSource {
    None,
    Path(PathBuf),
    Pack(Mutex<MediaPack<File>>),
}

pub struct ShardstowHandle {
    vault: VaultSource,
    media: MediaSource,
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
        let media_path = root.join("media.pack");
        let media = if media_path.exists() {
            MediaSource::Path(media_path)
        } else {
            MediaSource::None
        };
        Ok(Self {
            vault: VaultSource::RootDir(root),
            media,
            catalog,
            registry,
            cache: ChapterCache::new(32 * 1024 * 1024),
            codec_names,
        })
    }

    /// Open a vault directly from detached Unix/Android SAF file descriptors (zero copy to disk).
    /// Takes ownership of EVERY non-negative fd passed in (closing them automatically on error/drop).
    ///
    /// # Safety
    /// Every non-negative fd must be a valid, uniquely-owned open file descriptor.
    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_fds(
        catalog_fd: i32,
        vault_fd: i32,
        zstd_dict_fd: i32,
        media_fd: i32,
        model_fd: i32,
        vocab_fd: i32,
        manifest_fd: i32,
        fot_vocab_fd: i32,
        fot_table_fd: i32,
    ) -> Result<Self, String> {
        Self::open_fds_with_extras(
            catalog_fd,
            vault_fd,
            zstd_dict_fd,
            media_fd,
            model_fd,
            vocab_fd,
            manifest_fd,
            &[],
            fot_vocab_fd,
            fot_table_fd,
        )
    }

    /// Multi-model variant of `open_fds` taking extra `(model_fd, vocab_fd, manifest_fd)` triples
    /// discovered under `models/<name>/` (zero `mmap`, zero disk copies).
    /// Takes ownership of EVERY non-negative fd passed in (both root and extras), wrapping them
    /// immediately into `File` so none leak on early error returns or drop.
    ///
    /// # Safety
    /// Every non-negative fd (root and extras) must be a valid, uniquely-owned open fd.
    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_fds_with_extras(
        catalog_fd: i32,
        vault_fd: i32,
        zstd_dict_fd: i32,
        media_fd: i32,
        model_fd: i32,
        vocab_fd: i32,
        manifest_fd: i32,
        extra_plm_fds: &[(i32, i32, i32)],
        fot_vocab_fd: i32,
        fot_table_fd: i32,
    ) -> Result<Self, String> {
        use std::os::unix::io::FromRawFd;
        let opt_file = |fd: i32| -> Option<File> {
            (fd >= 0).then(|| File::from_raw_fd(fd))
        };

        // Wrap EVERY non-negative fd immediately (root + extras) so none leak on early errors.
        let cat_file = opt_file(catalog_fd);
        let vault_file = opt_file(vault_fd);
        let mut dict_file = opt_file(zstd_dict_fd);
        let media_file = opt_file(media_fd);
        let model_file = opt_file(model_fd);
        let vocab_file = opt_file(vocab_fd);
        let manifest_file = opt_file(manifest_fd);
        let mut extra_plm_files: Vec<(File, File, File)> = Vec::with_capacity(extra_plm_fds.len());
        for &(m_fd, v_fd, man_fd) in extra_plm_fds {
            let mf = opt_file(m_fd);
            let vf = opt_file(v_fd);
            let manf = opt_file(man_fd);
            if let (Some(m), Some(v), Some(man)) = (mf, vf, manf) {
                extra_plm_files.push((m, v, man));
            }
        }
        let fot_vocab_file = opt_file(fot_vocab_fd);
        let fot_table_file = opt_file(fot_table_fd);

        let cat_file = cat_file.ok_or_else(|| "catalog.redb fd missing".to_string())?;
        let vault_file = vault_file.ok_or_else(|| "vault.nlib fd missing".to_string())?;

        let catalog = Catalog::open_existing_readonly_file(cat_file)
            .map_err(|e| format!("open read-only catalog fd: {e}"))?;
        let vault = VaultSource::SharedFd(SharedVaultReader::new(vault_file));

        let zstd_dict = match dict_file.as_mut() {
            Some(df) => {
                let mut buf = Vec::new();
                df.seek(SeekFrom::Start(0))
                    .and_then(|_| df.read_to_end(&mut buf))
                    .map_err(|e| format!("read zstd.dict fd: {e}"))?;
                Some(buf)
            }
            None => None,
        };

        let media = match media_file {
            Some(mf) => match MediaPack::open(mf) {
                Ok(pack) => MediaSource::Pack(Mutex::new(pack)),
                Err(e) => return Err(format!("open media.pack fd: {e}")),
            },
            None => MediaSource::None,
        };

        let plm_files = match (model_file, vocab_file, manifest_file) {
            (Some(m), Some(v), Some(man)) => Some((m, v, man)),
            _ => None,
        };
        let fot_files = fot_vocab_file.map(|fv| (fv, fot_table_file));

        let registry =
            build_registry_from_files_with_extras(zstd_dict, plm_files, extra_plm_files, fot_files);
        let codec_names = registry.registered_ids().into_iter().map(|c| c.name()).collect();

        Ok(Self {
            vault,
            media,
            catalog,
            registry,
            cache: ChapterCache::new(32 * 1024 * 1024),
            codec_names,
        })
    }

    pub fn info_json(&self) -> Result<String, String> {
        let count = self.catalog.count_books().map_err(|e| e.to_string())?;
        let mode = match self.vault {
            VaultSource::RootDir(_) => "path",
            VaultSource::SharedFd(_) => "saf-fd-zero-copy",
        };
        Ok(serde_json::json!({
            "book_count": count,
            "codecs": self.codec_names,
            "io_mode": mode,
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

    /// Progressive streaming verified chapter decode.
    /// Invokes `on_chunk(utf8_slice)` as each verified stream chunk arrives; returning `false`
    /// cancels decoding immediately without promoting partial bytes into cache.
    pub fn read_chapter_stream<F>(
        &self,
        book_id: u64,
        chapter_index: u32,
        mut on_chunk: F,
    ) -> Result<(), String>
    where
        F: FnMut(&str) -> bool,
    {
        let key = ChapterKey {
            book_id,
            chapter_index,
        };
        if let Some(hit) = self.cache.get(key) {
            let text = String::from_utf8(hit.to_vec()).map_err(|e| e.to_string())?;
            let _ = on_chunk(&text);
            return Ok(());
        }
        let ch = self
            .catalog
            .get_chapter(book_id, chapter_index)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("chapter not found: book={book_id} ch={chapter_index}"))?;

        let (hdr, payload) = match &self.vault {
            VaultSource::RootDir(root) => {
                let vault_path = root.join("vault.nlib");
                let reader = SharedVaultReader::open_path(&vault_path)
                    .map_err(|e| format!("open vault: {e}"))?;
                reader
                    .read_frame(ch.vault_offset, ch.frame_len)
                    .map_err(|e| e.to_string())?
            }
            VaultSource::SharedFd(reader) => reader
                .read_frame(ch.vault_offset, ch.frame_len)
                .map_err(|e| e.to_string())?,
        };

        let codec = self.registry.get(hdr.codec_id).map_err(|e| e.to_string())?;
        let mut pinned = Box::pin(VerifiedChapterStream::from_codec(
            codec.as_ref(),
            hdr,
            payload,
            Some((self.cache.clone(), key)),
        ));
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut pending = Vec::with_capacity(4);

        loop {
            match Pin::as_mut(&mut pinned).poll_next(&mut cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    let s = drain_valid_utf8(&mut pending, &chunk, false);
                    if !s.is_empty() && !on_chunk(&s) {
                        return Ok(());
                    }
                }
                Poll::Ready(Some(Err(e))) => return Err(e.to_string()),
                Poll::Ready(None) => {
                    let tail = drain_valid_utf8(&mut pending, &[], true);
                    if !tail.is_empty() {
                        let _ = on_chunk(&tail);
                    }
                    return Ok(());
                }
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    pub fn export_book_path(
        &self,
        book_id: u64,
        fmt: &str,
        out_dir: impl AsRef<Path>,
    ) -> Result<String, String> {
        self.export_book_path_with_progress(book_id, fmt, out_dir, |_| true)
    }

    /// Progress- and cancellation-aware single-book exporter (invokes `on_progress` solely on the
    /// calling thread so JNI callers can safely report status and cancel mid-book).
    pub fn export_book_path_with_progress<F>(
        &self,
        book_id: u64,
        fmt: &str,
        out_dir: impl AsRef<Path>,
        mut on_progress: F,
    ) -> Result<String, String>
    where
        F: FnMut(ExportProgress) -> bool,
    {
        let format = match fmt.to_ascii_lowercase().as_str() {
            "md" | "markdown" => ExportFormat::Markdown,
            "epub" => ExportFormat::Epub,
            other => return Err(format!("unsupported export format: {other}")),
        };
        let (batch, threads) = default_export_tuning();
        let res = match (&self.vault, &self.media) {
            (VaultSource::RootDir(root), MediaSource::Path(media_path)) => {
                let vault = SharedVaultReader::open_path(&root.join("vault.nlib"))
                    .map_err(|e| e.to_string())?;
                let mf = File::open(media_path).map_err(|e| e.to_string())?;
                let mut pack = MediaPack::open(mf).map_err(|e| e.to_string())?;
                export_book_parallel_shared_batched_with_progress(
                    &self.catalog,
                    &vault,
                    &self.registry,
                    Some(&mut pack),
                    book_id,
                    format,
                    out_dir.as_ref(),
                    threads,
                    batch,
                    &mut on_progress,
                )
            }
            (VaultSource::RootDir(root), _) => {
                let vault = SharedVaultReader::open_path(&root.join("vault.nlib"))
                    .map_err(|e| e.to_string())?;
                export_book_parallel_shared_batched_with_progress::<Cursor<&'static [u8]>>(
                    &self.catalog,
                    &vault,
                    &self.registry,
                    None,
                    book_id,
                    format,
                    out_dir.as_ref(),
                    threads,
                    batch,
                    &mut on_progress,
                )
            }
            (VaultSource::SharedFd(shared), MediaSource::Pack(pack_mutex)) => {
                let mut guard = pack_mutex.lock().unwrap();
                export_book_parallel_shared_batched_with_progress(
                    &self.catalog,
                    shared,
                    &self.registry,
                    Some(&mut *guard),
                    book_id,
                    format,
                    out_dir.as_ref(),
                    threads,
                    batch,
                    &mut on_progress,
                )
            }
            (VaultSource::SharedFd(shared), _) => {
                export_book_parallel_shared_batched_with_progress::<Cursor<&'static [u8]>>(
                    &self.catalog,
                    shared,
                    &self.registry,
                    None,
                    book_id,
                    format,
                    out_dir.as_ref(),
                    threads,
                    batch,
                    &mut on_progress,
                )
            }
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
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeOpenVaultFds(
        _env: JNIEnv<'_>,
        _class: JClass<'_>,
        catalog_fd: jint,
        vault_fd: jint,
        zstd_dict_fd: jint,
        media_fd: jint,
        model_fd: jint,
        vocab_fd: jint,
        manifest_fd: jint,
        fot_vocab_fd: jint,
        fot_table_fd: jint,
    ) -> jlong {
        #[cfg(unix)]
        {
            match unsafe {
                ShardstowHandle::open_fds(
                    catalog_fd,
                    vault_fd,
                    zstd_dict_fd,
                    media_fd,
                    model_fd,
                    vocab_fd,
                    manifest_fd,
                    fot_vocab_fd,
                    fot_table_fd,
                )
            } {
                Ok(h) => Box::into_raw(Box::new(h)) as jlong,
                Err(e) => {
                    set_last_error(e);
                    0
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (catalog_fd, vault_fd, zstd_dict_fd, media_fd, model_fd, vocab_fd, manifest_fd, fot_vocab_fd, fot_table_fd);
            set_last_error("fd opening is only supported on Unix/Android");
            0
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeOpenVaultFdsMulti(
        env: JNIEnv<'_>,
        _class: JClass<'_>,
        catalog_fd: jint,
        vault_fd: jint,
        zstd_dict_fd: jint,
        media_fd: jint,
        model_fd: jint,
        vocab_fd: jint,
        manifest_fd: jint,
        extra_plm_fds: jni::objects::JIntArray<'_>,
        fot_vocab_fd: jint,
        fot_table_fd: jint,
    ) -> jlong {
        #[cfg(unix)]
        {
            let mut flat: Vec<jint> = Vec::new();
            if !extra_plm_fds.is_null() {
                let len = env.get_array_length(&extra_plm_fds).unwrap_or(0).max(0) as usize;
                flat.resize(len, -1);
                if len > 0 {
                    if let Err(e) = env.get_int_array_region(&extra_plm_fds, 0, &mut flat) {
                        // Still wrap all scalar fds so none leak on early failure.
                        unsafe {
                            let _ = ShardstowHandle::open_fds_with_extras(
                                catalog_fd,
                                vault_fd,
                                zstd_dict_fd,
                                media_fd,
                                model_fd,
                                vocab_fd,
                                manifest_fd,
                                &[],
                                fot_vocab_fd,
                                fot_table_fd,
                            );
                        }
                        set_last_error(format!("read extra_plm_fds JNI array: {e}"));
                        return 0;
                    }
                }
            }
            let triples: Vec<(i32, i32, i32)> = flat
                .chunks(3)
                .map(|c| {
                    (
                        c.first().copied().unwrap_or(-1),
                        c.get(1).copied().unwrap_or(-1),
                        c.get(2).copied().unwrap_or(-1),
                    )
                })
                .collect();
            if flat.len() % 3 != 0 {
                // Transfer ownership of every fd immediately so none leak on malformed input.
                let _ = unsafe {
                    ShardstowHandle::open_fds_with_extras(
                        -1,
                        -1,
                        zstd_dict_fd,
                        media_fd,
                        model_fd,
                        vocab_fd,
                        manifest_fd,
                        &triples,
                        fot_vocab_fd,
                        fot_table_fd,
                    )
                };
                if catalog_fd >= 0 {
                    drop(unsafe { <File as std::os::unix::io::FromRawFd>::from_raw_fd(catalog_fd) });
                }
                if vault_fd >= 0 {
                    drop(unsafe { <File as std::os::unix::io::FromRawFd>::from_raw_fd(vault_fd) });
                }
                set_last_error("extra_plm_fds length must be a multiple of 3");
                return 0;
            }
            match unsafe {
                ShardstowHandle::open_fds_with_extras(
                    catalog_fd,
                    vault_fd,
                    zstd_dict_fd,
                    media_fd,
                    model_fd,
                    vocab_fd,
                    manifest_fd,
                    &triples,
                    fot_vocab_fd,
                    fot_table_fd,
                )
            } {
                Ok(h) => Box::into_raw(Box::new(h)) as jlong,
                Err(e) => {
                    set_last_error(e);
                    0
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (
                env,
                catalog_fd,
                vault_fd,
                zstd_dict_fd,
                media_fd,
                model_fd,
                vocab_fd,
                manifest_fd,
                extra_plm_fds,
                fot_vocab_fd,
                fot_table_fd,
            );
            set_last_error("fd opening is only supported on Unix/Android");
            0
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeReadChapterStream(
        mut env: JNIEnv<'_>,
        _class: JClass<'_>,
        handle: jlong,
        book_id: jlong,
        chapter_index: jint,
        callback: jni::objects::JObject<'_>,
    ) -> jni::sys::jboolean {
        if handle == 0 || callback.is_null() {
            set_last_error("invalid handle or null callback");
            return 0;
        }
        let h = unsafe { &*(handle as *const ShardstowHandle) };
        let res = h.read_chapter_stream(book_id as u64, chapter_index.max(0) as u32, |chunk| {
            let Ok(js) = env.new_string(chunk) else {
                return false;
            };
            match env.call_method(
                &callback,
                "onChunk",
                "(Ljava/lang/String;)Z",
                &[(&js).into()],
            ) {
                Ok(val) => val.z().unwrap_or(false),
                Err(_) => {
                    let _ = env.exception_clear();
                    false
                }
            }
        });
        match res {
            Ok(()) => 1,
            Err(e) => {
                set_last_error(&e);
                if let Ok(jerr) = env.new_string(&e) {
                    let _ = env.call_method(
                        &callback,
                        "onError",
                        "(Ljava/lang/String;)V",
                        &[(&jerr).into()],
                    );
                    let _ = env.exception_clear();
                }
                0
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
    pub extern "system" fn Java_com_shardstow_app_NativeBridge_nativeExportBookProgress(
        mut env: JNIEnv<'_>,
        _class: JClass<'_>,
        handle: jlong,
        book_id: jlong,
        fmt: JString<'_>,
        out_dir: JString<'_>,
        callback: jni::objects::JObject<'_>,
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
        let res = h.export_book_path_with_progress(book_id as u64, &f, o, |p| {
            if callback.is_null() {
                return true;
            }
            match env.call_method(
                &callback,
                "onProgress",
                "(IIJJ)Z",
                &[
                    (p.chapters_done as jint).into(),
                    (p.chapters_total as jint).into(),
                    (p.tokens_done as jlong).into(),
                    (p.tokens_total as jlong).into(),
                ],
            ) {
                Ok(val) => val.z().unwrap_or(true),
                Err(_) => {
                    let _ = env.exception_clear();
                    false
                }
            }
        });
        match res {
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::io::IntoRawFd;

    #[test]
    fn open_fds_with_extras_closes_all_fds_on_early_error() {
        let f1 = File::open("/dev/null").unwrap().into_raw_fd();
        let f2 = File::open("/dev/null").unwrap().into_raw_fd();
        let f3 = File::open("/dev/null").unwrap().into_raw_fd();
        let f4 = File::open("/dev/null").unwrap().into_raw_fd();
        let res = unsafe {
            ShardstowHandle::open_fds_with_extras(
                -1,
                f1,
                -1,
                -1,
                -1,
                -1,
                -1,
                &[(f2, f3, f4)],
                -1,
                -1,
            )
        };
        assert!(res.is_err());
        for fd in [f1, f2, f3, f4] {
            let proc_fd = format!("/proc/self/fd/{fd}");
            assert!(
                !Path::new(&proc_fd).exists(),
                "leaked fd {fd} ({proc_fd} still open)"
            );
        }
    }
}
