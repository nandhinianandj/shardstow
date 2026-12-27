use std::sync::Arc;

#[cfg(feature = "zstd-dict")]
use shardstow_core::manifest_id_from_bytes;
use shardstow_core::CodecRegistry;

#[cfg(feature = "zstd-dict")]
pub mod zstd_dict;

#[cfg(feature = "codec-ilogs")]
#[cfg_attr(feature = "force-scalar", allow(dead_code))]
pub mod int_coder;

#[cfg(feature = "codec-fot")]
pub mod fot_zstd;

#[cfg(feature = "codec-ilogs")]
pub mod ilogs_int;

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
            Some(dir) => ilogs_int::IlogsIntCodec::lazy_from_dir_with_extras(dir.to_path_buf()),
            None => ilogs_int::IlogsIntCodec::new_unloaded(),
        };
        reg.register(Arc::new(codec));
    }
    #[cfg(not(feature = "codec-ilogs"))]
    let _ = root;

    reg
}

/// Build a `CodecRegistry` directly from open `File` / Android SAF detached fds (zero disk copies).
pub fn build_registry_from_files(
    zstd_dictionary: Option<Vec<u8>>,
    plm_files: Option<(std::fs::File, std::fs::File, std::fs::File)>,
    fot_files: Option<(std::fs::File, Option<std::fs::File>)>,
) -> CodecRegistry {
    build_registry_from_files_with_extras(zstd_dictionary, plm_files, Vec::new(), fot_files)
}

/// Build a `CodecRegistry` from open `File` / Android SAF detached fds, optionally attaching
/// extra PLM model triples discovered under `models/<name>/` (zero `mmap`, zero disk copies).
pub fn build_registry_from_files_with_extras(
    zstd_dictionary: Option<Vec<u8>>,
    plm_files: Option<(std::fs::File, std::fs::File, std::fs::File)>,
    extra_plm_files: Vec<(std::fs::File, std::fs::File, std::fs::File)>,
    fot_files: Option<(std::fs::File, Option<std::fs::File>)>,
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
        #[cfg(unix)]
        let codec = match fot_files {
            Some((vf, tf)) => fot_zstd::FotZstdCodec::lazy_from_files(vf, tf, 19),
            None => fot_zstd::FotZstdCodec::new_unloaded(),
        };
        #[cfg(not(unix))]
        let codec = {
            let _ = fot_files;
            fot_zstd::FotZstdCodec::new_unloaded()
        };
        reg.register(Arc::new(codec));
    }
    #[cfg(not(feature = "codec-fot"))]
    let _ = fot_files;

    #[cfg(feature = "codec-ilogs")]
    {
        let codec = ilogs_int::IlogsIntCodec::lazy_from_fds_with_extras(plm_files, extra_plm_files);
        reg.register(Arc::new(codec));
    }
    #[cfg(not(feature = "codec-ilogs"))]
    let _ = (plm_files, extra_plm_files);

    reg
}
