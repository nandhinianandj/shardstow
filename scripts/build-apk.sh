#!/usr/bin/env bash
set -euo pipefail

# Zero-Gradle direct Android APK build (aapt2 + javac --release 17 + d8 + zipalign + apksigner).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_DIR="${ANDROID_HOME:-${HOME}/Android/Sdk}"
NDK_DIR="${ANDROID_NDK_HOME:-${HOME}/Downloads/android-ndk-r30}"
BUILD_TOOLS="${SDK_DIR}/build-tools/35.0.0"
ANDROID_JAR="${SDK_DIR}/platforms/android-35/android.jar"
NDK_BIN="${NDK_DIR}/toolchains/llvm/prebuilt/linux-x86_64/bin"

WORK="${REPO_ROOT}/target/android-apk-build"
OUT_APK="${REPO_ROOT}/dist/shardstow-debug.apk"
KEYSTORE="${WORK}/debug.keystore"
APP_DIR="${REPO_ROOT}/android"

mkdir -p "${WORK}" "${REPO_ROOT}/dist"
rm -rf "${WORK}/compiled" "${WORK}/gen" "${WORK}/classes" "${WORK}/dex" "${WORK}/pkg"
mkdir -p "${WORK}/compiled" "${WORK}/gen" "${WORK}/classes" "${WORK}/dex" "${WORK}/pkg/lib/arm64-v8a"

echo "[apk] 1/6 Cross-compiling shardstow-ffi (arm64-v8a, JNI + zstd-dict + codec-ilogs + codec-fot)..."
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${NDK_BIN}/aarch64-linux-android24-clang"
export CC_aarch64_linux_android="${NDK_BIN}/aarch64-linux-android24-clang"
export AR_aarch64_linux_android="${NDK_BIN}/llvm-ar"
export RANLIB_aarch64_linux_android="${NDK_BIN}/llvm-ranlib"
cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" \
  --target aarch64-linux-android -p shardstow-ffi --release \
  --features "jni,zstd-dict,codec-ilogs,codec-fot"

cp "${REPO_ROOT}/target/aarch64-linux-android/release/libshardstow_ffi.so" "${WORK}/pkg/lib/arm64-v8a/libshardstow_ffi.so"
"${NDK_BIN}/llvm-strip" "${WORK}/pkg/lib/arm64-v8a/libshardstow_ffi.so"

# Optionally bundle the PLM1 demo vault if present
DEMO_VAULT=""
if [[ -d "${REPO_ROOT}/dist/shardstow-android-test" ]]; then
  DEMO_VAULT="${REPO_ROOT}/dist/shardstow-android-test"
elif [[ -d "${REPO_ROOT}/dist/pocketlib-android-test" ]]; then
  DEMO_VAULT="${REPO_ROOT}/dist/pocketlib-android-test"
fi
if [[ -n "${DEMO_VAULT}" ]]; then
  echo "[apk] Bundling demo_vault assets from ${DEMO_VAULT}..."
  mkdir -p "${WORK}/pkg/assets/demo_vault"
  for f in catalog.redb vault.nlib model.bin vocab_bytes.bin model_manifest.json zstd.dict cl100k_base.vocab cl100k_base.table media.pack; do
    if [[ -f "${DEMO_VAULT}/${f}" ]]; then
      cp "${DEMO_VAULT}/${f}" "${WORK}/pkg/assets/demo_vault/${f}"
    fi
  done
fi

echo "[apk] 2/6 Compiling Android resources (aapt2)..."
"${BUILD_TOOLS}/aapt2" compile --dir "${APP_DIR}/res" -o "${WORK}/compiled/res.zip"
"${BUILD_TOOLS}/aapt2" link \
  -I "${ANDROID_JAR}" \
  --manifest "${APP_DIR}/AndroidManifest.xml" \
  --java "${WORK}/gen" \
  -o "${WORK}/base.apk" \
  "${WORK}/compiled/res.zip"

echo "[apk] 3/6 Compiling Java sources (javac --release 17)..."
javac --release 17 -cp "${ANDROID_JAR}" -d "${WORK}/classes" \
  "${WORK}/gen/com/shardstow/app/R.java" \
  "${APP_DIR}"/src/com/shardstow/app/*.java

echo "[apk] 4/6 Converting bytecode to DEX (d8)..."
"${BUILD_TOOLS}/d8" --lib "${ANDROID_JAR}" --min-api 24 \
  --output "${WORK}/dex" \
  "${WORK}"/classes/com/shardstow/app/*.class

echo "[apk] 5/6 Packaging classes.dex, libshardstow_ffi.so, and assets..."
cp "${WORK}/base.apk" "${WORK}/unaligned.apk"
cp "${WORK}/dex/classes.dex" "${WORK}/pkg/classes.dex"
(cd "${WORK}/pkg" && zip -q -r -0 "${WORK}/unaligned.apk" classes.dex lib/ $( [[ -d assets ]] && echo assets/ ))

echo "[apk] 6/6 Aligning and signing debug APK..."
"${BUILD_TOOLS}/zipalign" -f -P 16 4 "${WORK}/unaligned.apk" "${WORK}/aligned.apk"
if [[ ! -f "${KEYSTORE}" ]]; then
  keytool -genkeypair -keystore "${KEYSTORE}" -storepass android -keypass android \
    -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=shardstow-debug,O=shardstow,C=US" >/dev/null 2>&1
fi
"${BUILD_TOOLS}/apksigner" sign \
  --ks "${KEYSTORE}" --ks-pass pass:android --key-pass pass:android \
  --out "${OUT_APK}" "${WORK}/aligned.apk"

"${BUILD_TOOLS}/apksigner" verify --verbose "${OUT_APK}"
ls -lh "${OUT_APK}"
