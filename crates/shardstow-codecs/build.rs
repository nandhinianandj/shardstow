use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_CODEC_FOT").is_none() {
        return;
    }

    let manifest_dir =
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let fot_dir = manifest_dir.join("../../bench/vendor/fot");
    let fot_c = fot_dir.join("fot.c");
    let fot_h = fot_dir.join("fot.h");
    let shim_c = manifest_dir.join("src/fot_shim.c");
    let compat_h = manifest_dir.join("src/fot_android_compat.h");

    if !fot_c.exists() || !fot_h.exists() {
        panic!(
            "codec-fot requires vendored avocardio/fot at {} (run bench/setup_codecs.sh)",
            fot_dir.display()
        );
    }

    println!("cargo:rerun-if-changed={}", fot_c.display());
    println!("cargo:rerun-if-changed={}", fot_h.display());
    println!("cargo:rerun-if-changed={}", shim_c.display());
    println!("cargo:rerun-if-changed={}", compat_h.display());

    let mut build = cc::Build::new();
    build
        .file(&fot_c)
        .file(&shim_c)
        .include(&fot_dir)
        .flag_if_supported("-std=c11")
        .flag_if_supported("-O3")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-sign-compare")
        .flag_if_supported("-Wno-unknown-pragmas")
        .flag_if_supported("-Wno-unused-variable");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("android") {
        build.flag("-include").flag(compat_h.to_str().unwrap());
    }

    build.compile("shardstow_fot");

    // fot.c uses log2() from libm.
    println!("cargo:rustc-link-lib=m");
}
