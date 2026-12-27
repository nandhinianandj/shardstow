use thiserror::Error;

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("unsupported codec id: {0}")]
    UnsupportedCodec(u8),
    #[error("manifest mismatch: expected {expected:#018x}, got {actual:#018x}")]
    ManifestMismatch { expected: u64, actual: u64 },
    #[error("codec not implemented in this build profile: {0}")]
    NotImplemented(&'static str),
    #[error("codec compression error: {0}")]
    Compress(String),
    #[error("codec decompression error: {0}")]
    Decompress(String),
    #[error("invalid payload: {0}")]
    InvalidPayload(String),
    #[error("decode cancelled")]
    Cancelled,
}

#[derive(Debug, Error)]
pub enum CoreError {
    #[error(transparent)]
    Codec(#[from] CodecError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid NLB1 frame header: {0}")]
    InvalidFrame(String),
    #[error("CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("decoded length mismatch: expected {expected} bytes, got {actual} bytes")]
    LengthMismatch { expected: u64, actual: u64 },
    #[error("catalog database error: {0}")]
    Catalog(String),
    #[error("book not found: {0}")]
    BookNotFound(u64),
    #[error("chapter not found: book={book_id} chapter={chapter_index}")]
    ChapterNotFound { book_id: u64, chapter_index: u32 },
    #[error("media asset not found: {0}")]
    MediaNotFound(String),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("export error: {0}")]
    Export(String),
    #[error("export cancelled")]
    Cancelled,
}

impl From<redb::Error> for CoreError {
    fn from(e: redb::Error) -> Self {
        Self::Catalog(e.to_string())
    }
}

impl From<redb::DatabaseError> for CoreError {
    fn from(e: redb::DatabaseError) -> Self {
        Self::Catalog(e.to_string())
    }
}

impl From<redb::TransactionError> for CoreError {
    fn from(e: redb::TransactionError) -> Self {
        Self::Catalog(e.to_string())
    }
}

impl From<redb::TableError> for CoreError {
    fn from(e: redb::TableError) -> Self {
        Self::Catalog(e.to_string())
    }
}

impl From<redb::StorageError> for CoreError {
    fn from(e: redb::StorageError) -> Self {
        Self::Catalog(e.to_string())
    }
}

impl From<redb::CommitError> for CoreError {
    fn from(e: redb::CommitError) -> Self {
        Self::Catalog(e.to_string())
    }
}
