use std::sync::Arc;

use shardstow_core::{manifest_id_from_bytes, CodecRegistry};

#[cfg(feature = "zstd-dict")]
pub mod zstd_dict;

#[cfg(any(feature = "codec-ilogs", feature = "codec-nacrith"))]
pub mod int_coder;

#[cfg(feature = "codec-fot")]
pub mod fot_zstd;

#[cfg(feature = "codec-ilogs")]
pub mod ilogs_int;

#[cfg(feature = "codec-nacrith")]
pub mod nacrith_int;

/// Build a `CodecRegistry` populated with all codecs compiled into this build profile.
pub fn build_default_registry(zstd_dictionary: Option<Vec<u8>>) -> CodecRegistry {
    build_registry_with_root(zstd_dictionary, None)
}

/// Build a `CodecRegistry`, optionally loading codec assets from `root`:
/// - `codec-fot`: `cl100k_base.vocab` (+ optional `cl100k_base.table`) in `root` or `root/fot`
/// - `codec-ilogs`: `model.bin` + `vocab_bytes.bin` + `model_manifest.json` in `root`
pub fn build_registry_with_root(
    zstd_dictionary: Option<Vec<u8>>,
    root: Option<&std::path::Path>,
) -> CodecRegistry {
    let mut reg = CodecRegistry::with_raw();

    #[cfg(feature = "zstd-dict")]
    {
        let codec = match zstd_dictionary {
            Some(dict) => {
                let id = manifest_id_from_bytes(&dict);
                zstd_dict::ZstdDictCodec::with_dict(dict, id, 19)
            }
            None => zstd_dict::ZstdDictCodec::without_dict(19),
        };
        reg.register(Arc::new(codec));
    }
    #[cfg(not(feature = "zstd-dict"))]
    let _ = zstd_dictionary;

    #[cfg(feature = "codec-fot")]
    {
        let codec = match root {
            Some(dir) if dir.join("cl100k_base.vocab").exists() || dir.join("fot/cl100k_base.vocab").exists() => {
                fot_zstd::FotZstdCodec::lazy_from_dir(dir.to_path_buf(), 19)
            }
            _ => fot_zstd::FotZstdCodec::new_unloaded(),
        };
        reg.register(Arc::new(codec));
    }

    #[cfg(feature = "codec-ilogs")]
    {
        let codec = match root {
            Some(dir)
                if dir.join("model.bin").exists()
                    && dir.join("vocab_bytes.bin").exists()
                    && dir.join("model_manifest.json").exists() =>
            {
                ilogs_int::IlogsIntCodec::lazy_from_dir(dir.to_path_buf())
            }
            _ => ilogs_int::IlogsIntCodec::new_unloaded(),
        };
        reg.register(Arc::new(codec));
    }
    #[cfg(not(feature = "codec-ilogs"))]
    let _ = root;

    #[cfg(feature = "codec-nacrith")]
    reg.register(Arc::new(nacrith_int::NacrithIntCodec));

    reg
}
