use std::sync::Arc;

use pocketlib_core::{manifest_id_from_bytes, CodecRegistry};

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
        let mut loaded = None;
        if let Some(dir) = root {
            if let Ok((assets, mid)) = fot_zstd::FotAssets::from_dir(dir) {
                loaded = Some(fot_zstd::FotZstdCodec::with_assets(assets, mid, 19));
            }
        }
        reg.register(Arc::new(
            loaded.unwrap_or_else(fot_zstd::FotZstdCodec::new_unloaded),
        ));
    }

    #[cfg(feature = "codec-ilogs")]
    {
        let mut loaded = None;
        if let Some(dir) = root {
            let model_p = dir.join("model.bin");
            let vocab_p = dir.join("vocab_bytes.bin");
            let manifest_p = dir.join("model_manifest.json");
            if model_p.exists() && vocab_p.exists() && manifest_p.exists() {
                if let (Ok(model), Ok(manifest_raw)) = (
                    ilogs_int::PlmModel::from_dir(dir),
                    std::fs::read(&manifest_p),
                ) {
                    let mid = manifest_id_from_bytes(&manifest_raw);
                    loaded = Some(ilogs_int::IlogsIntCodec::with_model(Arc::new(model), mid));
                }
            }
        }
        reg.register(Arc::new(
            loaded.unwrap_or_else(ilogs_int::IlogsIntCodec::new_unloaded),
        ));
    }
    #[cfg(not(feature = "codec-ilogs"))]
    let _ = root;

    #[cfg(feature = "codec-nacrith")]
    reg.register(Arc::new(nacrith_int::NacrithIntCodec));

    reg
}
