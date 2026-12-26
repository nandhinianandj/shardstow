use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use bytes::Bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChapterKey {
    pub book_id: u64,
    pub chapter_index: u32,
}

struct CacheInner {
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    entries: HashMap<ChapterKey, (Bytes, u64)>,
}

/// Byte-bounded hot LRU cache storing ONLY CRC32-verified chapter payloads.
#[derive(Clone)]
pub struct ChapterCache {
    inner: Arc<Mutex<CacheInner>>,
}

impl ChapterCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(CacheInner {
                max_bytes,
                used_bytes: 0,
                clock: 0,
                entries: HashMap::new(),
            })),
        }
    }

    pub fn get(&self, key: ChapterKey) -> Option<Bytes> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.clock += 1;
        let tick = inner.clock;
        if let Some((data, last_used)) = inner.entries.get_mut(&key) {
            *last_used = tick;
            Some(data.clone())
        } else {
            None
        }
    }

    pub fn insert_verified(&self, key: ChapterKey, data: Bytes) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if data.len() > inner.max_bytes {
            return;
        }
        if let Some((old, _)) = inner.entries.remove(&key) {
            inner.used_bytes = inner.used_bytes.saturating_sub(old.len());
        }
        while inner.used_bytes + data.len() > inner.max_bytes {
            let victim = inner
                .entries
                .iter()
                .min_by_key(|(_, (_, tick))| *tick)
                .map(|(k, _)| *k);
            let Some(k) = victim else {
                break;
            };
            if let Some((removed, _)) = inner.entries.remove(&k) {
                inner.used_bytes = inner.used_bytes.saturating_sub(removed.len());
            }
        }
        inner.clock += 1;
        let tick = inner.clock;
        inner.used_bytes += data.len();
        inner.entries.insert(key, (data, tick));
    }

    pub fn contains(&self, key: ChapterKey) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.entries.contains_key(&key)
    }

    pub fn len(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn used_bytes(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.used_bytes
    }
}
