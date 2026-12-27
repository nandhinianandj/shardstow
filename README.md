# ShardStow

**Compact, seekable neural e-book vaults (`.nlib` / `NLB1`) for offline Linux and Android reading.**

ShardStow packs large EPUB/PDF/MOBI/TXT libraries onto commodity USB drives using deterministic integer-only neural compression (`PLM1`/`PLM2` + 24-bit integer CDF arithmetic coding + online 1–4-gram skipping), sub-5 ms metadata-only search (`catalog.redb` v2), progressive chapter streaming, and standalone `.md`/`.epub` single-book checkout.

> **Current tag:** `v0.0.17` · **Authoritative spec:** [`shardstow_technical_specification_v1_0.md`](shardstow_technical_specification_v1_0.md) · **Engineering constraints:** [`CONSTRAINTS.md`](CONSTRAINTS.md)

---

## Try It in One Command

No third-party books are bundled in this repository. [`scripts/fetch-demo.sh`](scripts/fetch-demo.sh) downloads 4 public-domain Project Gutenberg no-images EPUBs (*Frankenstein*, *The Time Machine*, *Flatland*, and Einstein's *Relativity*) directly to your local `demo_vault/` directory (gitignored), ingests them into canonical Markdown, packs an `.nlib` vault, searches, exports `.epub` and `.md`, and verifies every frame's CRC32:

```bash
git clone https://github.com/nandhinianandj/shardstow.git && cd shardstow && ./scripts/fetch-demo.sh
```

> **Prerequisites:** `git`, `cargo` (Rust), `curl`, `python3`, and Python `zstandard` (or `uv`). Cold clones run in CPU-only `zstd-dict` mode (zero GPU/PyTorch) and compile `shardstow-usb` + `shardstow-server` on the first run (~1–2 min).

Once cloned, you can also pick the mode explicitly:

```bash
# Force zero-GPU / zero-PyTorch CPU-only zstd-dict mode
./scripts/fetch-demo.sh --mode zstd

# Pack with local neural PLM weights (routes fiction -> v6, Relativity -> stem when both exist)
./scripts/fetch-demo.sh --mode plm
# or point at a custom exported model directory:
./scripts/fetch-demo.sh --mode plm --model-dir encoder/artifacts/plm-mixed-v6-41m-cal
```

---

## Highlights

- **Deterministic integer-only neural decode (D3):** Zero floating-point math, zero CUDA/GPU dependencies, and zero mandatory `mmap` inside reader crates. Bit-exact SHA-256 parity across Python/CUDA Triton packing, `x86_64` (AVX-512 VNNI/DQ, AVX2, scalar), and `aarch64` (NEON+SDOT, NEON, scalar).
- **Seekable 24-byte `NLB1` frames:** Independent chapter frames carrying `codec_id`, `manifest_id` (pinned SHA-256 prefix), `raw_len`, and `crc32`. Streaming tee-readers verify `raw_len` and `crc32` at EOF before hot-cache promotion.
- **Cross-chapter batched export (adaptive `B, T`):** `ColdCodec::unpack_batch_sync` advances multiple chapters per DRAM weight read using row-parallel scoped workers, fused `gate + up + silu` (−8 barriers/token), adaptive short-spin + `Condvar` park barriers, and hardware-aware defaults (`B=16, T=8` on `>= 8`-core desktop/server; `B=4, T<=4` on mobile/`< 8`-core), keeping single-chapter `unpack_stream` unchanged for live preview.
- **Instant metadata search (D5):** `catalog.redb` v2 stores title, author, TOC, tags, and chapter offsets in binary slabs with delta-varint postings (no body inverted index or vector DB on the USB target).
- **Zero-copy Android SAF/OTG:** Thin C-ABI/JNI seam (`shardstow-ffi`) accepts detached `ParcelFileDescriptor`s with a read-only overlay catalog backend, atomic `pread` vault reads, and progressive cancelable chapter streaming.
- **Canonical Markdown primary (D1):** Offline ingest normalizes EPUB (true OPF `<spine>` order), MOBI, PDF, and TXT into canonical Markdown with MinHash deduplication.

---

## Benchmarks & Verified Results

Headline numbers on `v0.0.14` (`plm-mixed-v6-41m-cal`, `40.9M` / `49.74 MB` `PLM2` `int16`-residual, `CDF-24`):

- **Full real library (`syncthing_full_v6_cal`):** **`5,676` books / `172,748` chapters / `3.41 GB` (`3,414.63 MB`) raw → `627 MB` (`626.99 MB`) vault** — **`1.4689 bpb`** frames / **`1.5860 bpb`** total (incl. `49.98 MB` overhead), **`45.7%` smaller than `zstd-dict`** (`1,155.31 MB` / `2.7067 bpb`). *(See train-overlap caveat below.)*
- **Zero-overlap held-out (20 unseen books, `471` ch, `8.85 MB`):** **`1.4129 bpb`** (`471/471` `PLM2`, `−0.0173 bpb` vs `2^16` baseline `1.4302 bpb`).
- **Desktop export (`Ryzen 9 8945HS`, `book 4544`, 24 ch, `435 KB` raw):** **`14.53 s`** warm / **`14.79 s`** cold load at default `B=16, T=8` (`65.02 s` at `B=4, T=1` → `14.03 s` at `B=24, T=8`).
- **Mobile Android SAF / OTG (`Exynos 2100`, `SM-G990E`):** **`181 ms`** warm (`158 ms` best / `574 ms` cold) zero-copy SAF open · **`1–5 ms`** warm (`13 ms` cold) `catalog.redb` v2 search · **`261 ms`** live chapter stream TTFB · **`82.40 s`** `book 2` (`13 ch`, `v0.0.14` `B=4, T=4`, `−28.4%` CPU vs `v0.0.12`).
- **Bit-exact determinism:** Identical SHA-256 parity across CUDA/Python packing, `x86_64` (AVX-512 VNNI/DQ, AVX2), and `aarch64` (NEON+SDOT).

Full tables, per-format breakdown, `(B, T)` sweep, and raw telemetry live in [`encoder/MODEL_RESULTS.md`](encoder/MODEL_RESULTS.md) and [`encoder/models_registry.json`](encoder/models_registry.json). Binary weights remain gitignored under `encoder/artifacts/`.

### Compression

| Model / Codec | Eval Set | Params / Size | Frames bpb | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `zstd-dict` (112 KB) | 1 MB held-out mixed (`5 × 10 × 20 KiB`) | 0.11 MB | `2.4061` | Gate 1 baseline |
| `fot-zstd` (`cl100k`) | 1 MB held-out mixed | 1.15 MB | `2.4752` | Classical token baseline |
| `plm-mixed-v4-plm2` | 1 MB held-out mixed | 15.7M / 19.1 MB | `1.7103` | `PLM2` (`int16` residual) |
| `plm-mixed-v5-41m` | 1 MB held-out mixed | 40.9M / 49.7 MB | `1.5132` | `1.5465 bpb` on 10 MB `syncthing` |
| **`plm-mixed-v6-41m-cal`** | **20 unseen books (`471` ch, `8.85 MB`)** | **40.9M / 49.7 MB** | **`1.4129`** | `cdf_max=2^24` + NLL `logit_shift` (`-0.0173 bpb` vs `2^16` `1.4302`) |
| **`plm-mixed-v6-41m-cal`** | **Full library (`5,676` books, `3,414.63 MB`)** | **40.9M / 49.7 MB** | **`1.4689`** | **`626.99 MB`** vault (`1.5860 bpb` total; **`-45.7%`** vs `zstd-dict` `1,155.31 MB`) |

> **Train-overlap caveat:** `plm-mixed-v6-41m-cal` was trained on 955 unzipped books (`551.8 MB`) from the same `syncthing/ebooks` root (~16% in-distribution); the 20 zero-overlap held-out books scored **`1.4129 bpb`**. Solid non-random-access reference: `fot+xz:9e` solid 100 MB `syncthing` = `1.8587 bpb`.

### Cross-Chapter Batched Export (`v0.0.9` → `v0.0.10`, `B=4`)

Measured on `dist/bench_v6_plm2_cal/` (`plm-mixed-v6-41m-cal`, Ryzen 9 8945HS, 4 cores, every chapter CRC32-verified):

| Book | Format / Size | `v0.0.9` (4T unbatched) | `v0.0.10` (`B=4`) | Speedup | SHA-256 Match |
| :--- | :--- | ---: | ---: | :---: | :---: |
| Book 1 (*Traitor's Knot*) | `pdf`, 28 ch, `497.7 KiB` | `59.258 s` | **`29.419 s`** | **`2.01×`** | Exact (`1490d622…f95148f`) |
| Book 5 (*Coyote Frontier*) | `epub`, 28 ch, `551.3 KiB` | `60.466 s` | **`26.861 s`** | **`2.25×`** | Exact (`fc74055d…4582ee`) |
| Book 10 (*Dance of the Gods*) | `mobi`, 28 ch, `545.7 KiB` | `61.969 s` | **`28.406 s`** | **`2.18×`** | Exact (`ecc4563b…21d5b0c`) |
| Book 18 (*A Mutiny in Time*) | `epub`, 13 ch, `255.3 KiB` | `31.988 s` | **`13.957 s`** | **`2.29×`** | Exact (`f64f90e3…da01dcd`) |

### `catalog.redb` v1 → v2 (`5,643` books / `176,285` chapters)

| Metric | Schema v1 | Schema v2 | Improvement |
| :--- | ---: | ---: | ---: |
| Build time | `15,609 ms` | **`164 ms`** | **`95×` faster** |
| File size | `73 MB` | **`17 MB`** | **`4.3×` smaller** |
| Cold search (`x86_64`) | `33 ms` | **`5 ms`** | **`6.6×` faster** |

---

## Repository Layout

```text
crates/
├── shardstow-core/      # Pure-Rust core: NLB1 frames, ColdCodec trait, VaultReader & pread
│                        #   SharedVaultReader, catalog.redb v2 (+ read-only overlay backend),
│                        #   CRC32 tee-streamer, MediaPack, sequential & batched .md/.epub export
├── shardstow-codecs/    # Feature-gated CPU decoders (zero float in neural decode):
│                        #   zstd-dict (default), codec-fot (avocardio/fot C shim + zstd),
│                        #   codec-ilogs (integer PLM1/PLM2 + CDF-24 + 1..4-gram skip)
├── shardstow-usb/       # CLI + local Axum HTTP previewer (usb-maxcomp profile, no librarian)
│                        #   UI strings centralized in locales/en.json
├── shardstow-server/    # Offline catalog_seed.json -> catalog.redb builder & server-dual skeleton
└── shardstow-ffi/       # Thin C-ABI & JNI seam (libshardstow_ffi.so) for Android SAF/OTG
android/                 # Zero-Gradle Java APK (aapt2 + javac --release 17 + d8 + zipalign + apksigner)
                         #   Strings centralized in res/values/strings.xml
encoder/                 # Offline Linux/CUDA tooling (isolated cu124 venv):
                         #   ingest_diet.py, metadata.py, train_codec.py, plm_codec.py,
                         #   triton_plm.py, fast_cdf.c, pack_vault.py, download_release_corpus.py,
                         #   model_registry.py, models_registry.json, MODEL_RESULTS.md
bench/                   # Gate 0 reproducible benchmark harness & historical results
scripts/                 # build-android.sh, build-apk.sh
docs/                    # FUTURE_SCOPE.md, agent conventions (docs/agents/)
```

---

## Quick Start

### Prerequisites

- **Rust** toolchain (`cargo`, `rustc`)
- **Optional `codec-fot`:** Vendored `avocardio/fot` at `bench/vendor/fot/` (required for `--features "shardstow-codecs/full-cpu"`):
  ```bash
  bash bench/setup_codecs.sh
  ```
- **Offline encoder (GPU):** Python 3.12 + `uv` + CUDA 12.4 venv (see [`encoder/README.md`](encoder/README.md)).
- **Android APK:** Android SDK (`build-tools/35.0.0`, `platforms/android-35`) and NDK (`ANDROID_HOME`, `ANDROID_NDK_HOME`).

### Build & Test (Rust)

```bash
# All CPU codecs (requires bench/vendor/fot/)
cargo test --workspace --features "shardstow-codecs/full-cpu"

# Without codec-fot
cargo test --workspace --features "shardstow-codecs/zstd-dict,shardstow-codecs/codec-ilogs"

# Release reader CLI
cargo build --release -p shardstow-usb --features "zstd-dict,codec-ilogs,codec-fot"

# Release catalog builder
cargo build --release -p shardstow-server
```

### Use a Packed Vault

```bash
VAULT=dist/bench_v6_plm2_cal

# Catalog info & sub-5ms metadata search (never loads model.bin)
target/release/shardstow-usb --root "$VAULT" info
target/release/shardstow-usb --root "$VAULT" search "frontier" --limit 5

# Verify CRC32 integrity of every frame
target/release/shardstow-usb --root "$VAULT" verify

# Single-book checkout using hardware-aware defaults (B=16, T=8 on >=8-core desktop; B=4, T<=4 on mobile)
target/release/shardstow-usb --root "$VAULT" export 5 --fmt epub -o ./out

# Override batch size and worker threads explicitly
target/release/shardstow-usb --root "$VAULT" export 5 --fmt epub --batch 8 --threads 4 -o ./out

# Minimal local HTTP chapter previewer (/, /search, /book/{id}/ch/{n}, /book/{id}/export, /media/{hash})
target/release/shardstow-usb --root "$VAULT" serve --bind 127.0.0.1:8080
```

### Android Builds

```bash
# Cross-compile static-friendly CLI for Termux / Android aarch64
scripts/build-android.sh release --features "zstd-dict,codec-ilogs"

# Build & sign Android debug APK (automatically bundles dist/shardstow-android-test/ if present)
scripts/build-apk.sh
```

### Offline Encoder Pipeline (Linux / CUDA)

See [`encoder/README.md`](encoder/README.md) for the isolated `cu124` venv setup. Basic flow:

```bash
# Ingest EPUB/PDF/MOBI/TXT -> canonical Markdown chapters.jsonl
encoder/.venv/bin/python encoder/ingest_diet.py --input /path/to/books --out-dir ./tmp_src

# Pack with zstd-dict (baseline) or hybrid PLM2 + zstd-dict
encoder/.venv/bin/python encoder/pack_vault.py \
  --chapters ./tmp_src/chapters.jsonl --out-dir ./tmp_vault \
  --codec hybrid --model-dir encoder/artifacts/plm-mixed-v6-41m-cal

# Build catalog.redb v2
target/release/shardstow-server --ingest-seed ./tmp_vault/catalog_seed.json --root ./tmp_vault
```

Open-license release corpus downloader (resumable, SHA-256 logged, `<= 10 GB` default cap):

```bash
python3 encoder/download_release_corpus.py --dry-run
python3 encoder/download_release_corpus.py --out-dir /mnt/data/datasets/shardstow_release
```

EPUB `<spine>` ordering tests:

```bash
python3 -m unittest encoder/tests/test_ingest_epub_spine.py -v
```

---

## Vault & Frame Format

A portable vault directory contains:

- `catalog.redb` — ACID metadata store (`books`, `chapters`, `tags`, metadata prefix postings).
- `vault.nlib` — Concatenated seekable `NLB1` frames (read via `Seek + Read` / `pread`).
- `model.bin` + `vocab_bytes.bin` + `model_manifest.json` — Pinned deterministic `PLM1`/`PLM2` weights and SHA-256 manifest (`codec_id = 3`).
- `zstd.dict` *(optional)* — Trained 112 KiB dictionary for `zstd-dict` (`codec_id = 1`).
- `cl100k_base.vocab` + `cl100k_base.table` *(optional)* — Assets for `fot-zstd` (`codec_id = 2`).
- `media.pack` *(optional)* — Content-addressed AVIF/JXL/image sidecar.

Every `NLB1` frame begins with a 24-byte header:

```text
[0..4]   magic       "NLB1"
[4]      codec_id    u8     (0=raw, 1=zstd-dict, 2=fot-zstd, 3=ilogs-qwen3/PLM1-PLM2, 4=reserved, 255=custom)
[5]      flags       u8     (bit 0: is_delta, bit 1: chunked_stream, bit 2: has_media_ref)
[6..14]  manifest_id u64 LE (first 8 bytes of SHA-256 of model_manifest.json / zstd.dict / fot assets)
[14..18] raw_len     u32 LE (expected uncompressed UTF-8 byte length)
[18..22] crc32       u32 LE (CRC32 of uncompressed UTF-8 bytes)
[22..24] reserved    u16 LE
[24..]   payload     [u8]
```

---

## Non-Goals (v1)

Per [`CONSTRAINTS.md`](CONSTRAINTS.md) and [`shardstow_technical_specification_v1_0.md`](shardstow_technical_specification_v1_0.md):

- No online/test-time training in readers (no weight mutation).
- No body inverted index, vector DB, or librarian/chat endpoint in `shardstow-usb`.
- No GPU/CUDA dependencies or mandatory `mmap` in reader crates.
- No custom annotation/highlighting e-reader UI (export to `.epub`/`.md` for KOReader, Obsidian, etc.).
- No external database daemons or Windows packaging in v1.

---

## Roadmap & Documentation

- [`shardstow_technical_specification_v1_0.md`](shardstow_technical_specification_v1_0.md) — Authoritative architecture & execution gates.
- [`CONSTRAINTS.md`](CONSTRAINTS.md) — Non-negotiable engineering boundaries.
- [`docs/FUTURE_SCOPE.md`](docs/FUTURE_SCOPE.md) — Prioritized roadmap (cross-ISA CI, higher n-gram skip rates, sliding-window KV, `media.pack` population, OCR backend, live Android OTG testing).
- [`encoder/MODEL_RESULTS.md`](encoder/MODEL_RESULTS.md) — Model version history & benchmark tables.
- [`bench/README.md`](bench/README.md) — Gate 0 benchmark harness.

## Inspirations & Prior Work

ShardStow draws directly on four recent text-compression projects and adapts their ideas for a deterministic, CPU-only, zero-`mmap` portable ebook vault:

- **[tufazip](https://tufalabs.ai/research/tufazip/)** (Tufa Labs) — Compact offline Transformer priors and total-size breakeven analysis (payload + weights + decoder) on `enwik9`.
- **[ilogs](https://github.com/voyage-ai/ilogs)** ([blog post](https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/), Voyage AI) — Pure integer-only Qwen3-style neural compression (`int8` weights/activations, `Q16` residual stream, fixed-point LUTs) for bit-exact cross-device decoding ([`ilogs_int.rs`](crates/shardstow-codecs/src/ilogs_int.rs)).
- **[Nacrith](https://github.com/st4ck/nacrith)** ([arXiv:2602.19626](https://arxiv.org/abs/2602.19626), Roberto Tacconelli) — Ensemble context modeling paired with high-precision CDF arithmetic coding ([`int_coder.rs`](crates/shardstow-codecs/src/int_coder.rs); `codec_id = 4` is reserved for a future Nacrith-style slot).
- **[FOT — Frequency-Ordered Tokenization](https://github.com/avocardio/fot)** ([arXiv:2602.22958](https://arxiv.org/abs/2602.22958), Maximilian Kalcher) — Frequency-ordered subword transform for classical compressors (`codec-fot` / [`fot_zstd.rs`](crates/shardstow-codecs/src/fot_zstd.rs), `fot-zstd`, and `fot+xz` baselines).

## License

Apache-2.0 (declared in [`Cargo.toml`](Cargo.toml)).
