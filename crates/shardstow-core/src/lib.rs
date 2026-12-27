pub mod cache;
pub mod catalog;
pub mod codec;
pub mod error;
pub mod export;
pub mod frame;
pub mod media;
pub mod stream;
pub mod vault;

#[cfg(any(test, feature = "test-util"))]
pub mod mock;

pub use cache::{ChapterCache, ChapterKey};
pub use catalog::{BookRecord, Catalog, ChapterRecord};
pub use codec::{BoxStream, CodecRegistry, ColdCodec, DecodeProgress, RawCodec};
pub use error::{CodecError, CoreError};
pub use export::{
    default_export_tuning, export_book, export_book_parallel_path,
    export_book_parallel_path_batched, export_book_parallel_shared,
    export_book_parallel_shared_batched, export_book_parallel_shared_batched_with_progress,
    ExportFormat, ExportProgress, DEFAULT_DECODE_BATCH_SIZE,
};
pub use frame::{build_frame, manifest_id_from_bytes, split_frame, CodecId, FrameFlags, FrameHeader, FRAME_MAGIC, HEADER_LEN};
pub use media::{MediaEntry, MediaPack};
pub use stream::{collect_verified_bytes, VerifiedChapterStream};
pub use vault::{SharedVaultReader, VaultReader, VaultWriter};
