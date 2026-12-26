# shardstow / `.nlib` — Technical Specification (v1.0)

**Goal:** Pack 40 GB–250 GB of clean prose (or 1 TB+ of messy real-world PDF/EPUB collections after ingest normalization) onto commodity 16 GB–32 GB USB pen drives with sub-5 ms catalog search, seekable chapter streaming, and single-book checkout (`.md` / `.epub`) on Linux and Android.

---

## 1. Locked Architectural Decisions

| ID | Decision | Locked Choice (v1.0) | Future Roadmap Hook |
| :--- | :--- | :--- | :--- |
| **D1** | **Fidelity Contract** | **Canonical Markdown** (lossless *after* ingest normalization) + optional AVIF/JXL `media.pack` sidecar | Byte-exact raw mode kept for plain-text benchmarks only |
| **D2** | **Neural Backbone** | **Swappable / configurable build targets** via Cargo features + `ColdCodec` trait + pinned `model_manifest_hash` | **Locked v1 default:** custom from-scratch integer-only **`PLM1`/`PLM2`** compact Qwen3-style LM (`15.7M` / `40.9M`, `codec_id = 3`) + `CDF-24` + online `1–4`-gram skip |
| **D3** | **Determinism** | **Strict integer-only math** (int weights, int KV cache, fixed-point softmax/CDF) across CUDA, x86-64 AVX2, and ARM64 NEON | Reference scalar fallback for cross-ISA verification CI |
| **D4** | **Language Scope** | **English prose first** (maximum bits-per-byte density) | Multilingual / Tamil profiles enabled via D2 swappable codec + tokenizer manifests |
| **D5** | **Search & Reading UX** | **Metadata + Author + TOC + Tag FTS** (`catalog.redb`) + **Single-Book Checkout** (export to `.md` / `.epub` for external readers/note-taking) | Full-text body index & semantic vector search reserved for non-USB desktop/server builds |
| **D6** | **Build Profiles** | **`usb-maxcomp`** (pen drive / Android: heavily pruned, short window, decompression-only) vs **`server-dual`** (desktop/server: optional dual-use librarian Q&A/summaries) | Separate Cargo feature sets sharing `shardstow-core` |
| **D7** | **Target Platforms** | **Linux `x86_64` + Android `aarch64`** (CLI/Termux first, JNI/UniFFI library seam for Android APK/OTG later); Encoder on Linux/CUDA | Windows `x86_64` in future release |

---

## 2. Strictly Out of Scope (Do Not Build in v1)

* **No online/test-time training in the reader** (`tufazip` / `tunazip` sequential training breaks random chapter access and mobile CPU budgets; benchmark reference only).
* **No custom annotation, highlighting, or rich e-reader UI.** Deliver a minimal local web browser/previewer + one-click `.md` / `.epub` export so users read and annotate in KOReader, Obsidian, or their preferred app.
* **No full-text inverted body index or vector DB on the USB target** (indexing 100 GB of prose consumes 10–30 GB and defeats pen-drive compression).
* **No external database daemons** (no Postgres, no SQLite server processes, no Docker required on the reader side).
* **No GPU/CUDA dependencies inside `shardstow-core` or the USB/Android reader binaries.**
* **No Windows packaging or GUI installer in v1.**

---

## 3. Workspace & Build Target Layout

~~~text
shardstow/
├── crates/
│   ├── shardstow-core/       # Pure-Rust library (no CUDA, no mandatory mmap):
│   │                         #   NLB1 frame format, ColdCodec trait, redb catalog,
│   │                         #   CRC32 tee-streamer, .md/.epub exporter
│   ├── shardstow-codecs/     # Feature-gated codec implementations:
│   │   ├── zstd_dict.rs      #   [default] Trained-dictionary zstd
│   │   ├── fot_zstd.rs       #   [feature: codec-fot] Frequency-Ordered Tokenization + zstd
│   │   └── ilogs_int.rs      #   [feature: codec-ilogs] Deterministic integer PLM1/PLM2 (15.7M/40.9M) + CDF-24 + N-gram skip
│   ├── shardstow-usb/        # Static binary (Linux x86_64 & Android aarch64):
│   │                         #   Max-compression reader, local HTTP streamer, book exporter
│   ├── shardstow-server/     # Desktop/Server binary (Linux):
│   │                         #   Optional dual-use librarian mode, expanded search indexes
│   └── shardstow-ffi/        # Thin UniFFI / C-ABI wrapper for future Android APK (SAF OTG)
├── encoder/                  # Python / PyTorch / Triton GPU batch builder (Linux/Cloud):
│   ├── ingest_diet.py        #   EPUB/PDF -> Canonical MD, VLM OCR, MinHash dedup, chapter split
│   ├── train_codec.py        #   Pruning, prose fine-tuning, token-pair / N-gram calibration
│   └── pack_vault.py         #   Batched GPU arithmetic coding -> vault.nlib + catalog.redb
└── bench/                    # Gate 0 reproducible benchmark harness & CSV telemetry scripts
~~~

---

## 4. Storage Format & Streaming Contract

### 4.1 USB Pen Drive Layout (`/USB_ROOT/`)
* `shardstow-linux-x86_64` / `shardstow-android-arm64` — Static zero-install binaries (~5–10 MB).
* `model.bin` + `model_manifest.json` — Pinned deterministic integer weights, tokenizer, and SHA-256 hash.
* `catalog.redb` — Pure-Rust ACID KV store holding `books`, `chapters` (byte offset + frame length), `tags`, and metadata FTS index (<5 ms query over 100k+ titles).
* `vault.nlib` — Packed seekable file of independent 4K–8K-token chapter frames (read via `Seek + Read` for Android SAF compatibility).
* `media.pack` *(optional)* — Content-addressed AVIF/JXL figures and cover thumbnails.

### 4.2 Self-Describing Frame Header (`NLB1`, 24 bytes)

~~~text
[0..4]   magic            [u8; 4] = "NLB1"
[4]      codec_id         u8      (0=raw, 1=zstd-dict, 2=fot-zstd, 3=ilogs-qwen3/PLM1-PLM2, 4=reserved, 255=custom)
[5]      flags            u8      (bit 0: is_delta, bit 1: chunked_stream, bit 2: has_media_ref)
[6..14]  manifest_id      u64 LE  (first 8 bytes of SHA-256 of model_manifest.json or zstd dict)
[14..18] raw_len          u32 LE  (expected uncompressed UTF-8 byte length)
[18..22] crc32            u32 LE  (CRC32 checksum of uncompressed UTF-8 bytes)
[22..24] reserved         u16 LE
[24..]   payload          [u8]    (compressed frame bytes)
~~~

### 4.3 `ColdCodec` Trait & Primary User Flows
Every codec implements `pack(&[u8], manifest_id) -> Bytes` and `unpack_stream(payload, manifest_id, expected_len) -> BoxStream<'static, Result<Bytes>>`.

1. **Search & Browse (<5 ms):** `shardstow search "thermodynamics"` or `GET /search?q=...` queries `catalog.redb` only (never loads `model.bin`).
2. **Stream Preview (<100 ms TTFB):** `GET /book/:id/ch/:n` checks hot LRU cache -> on cold miss, seeks `vault.nlib`, invokes `ColdCodec::unpack_stream()`, streams UTF-8 tokens live via Axum `Body::from_stream()`, verifies `CRC32` at EOF, and promotes to cache.
3. **Single-Book Checkout (Primary Reading Flow):** `shardstow export <book_id> --fmt epub|md -o ./out/` or `GET /book/:id/export?fmt=epub` decodes all chapters sequentially, verifies every frame's CRC32, attaches any referenced images from `media.pack`, and writes a clean standalone `.epub` or `.md` for use in external readers/note-taking apps.

---

## 5. Open-Source Reuse & Cannibalization Plan

* **v1 Neural Default — Custom `PLM1` / `PLM2` (`codec_id = 3`):** Compact Qwen3-style causal LMs trained from scratch on mixed English prose/ebooks (`15.7M` / `19.1 MB` `PLM2` and `40.9M` / `49.7 MB` `PLM2` with `int16` residual streams and `int8` weights/KV). Replaces the oversized Gate 0 `368M` (`412 MB`) and `135M` (`274 MB`) baselines while retaining the deterministic integer contract, `CDF-24` arithmetic coding, and online `1–4`-gram confidence skipping.
* **Voyage AI `ilogs` (Apache-2.0, reference):** Borrowed deterministic integer math contract and GPU batched arithmetic coding direction (v1 ships custom from-scratch `PLM1`/`PLM2` weights rather than pruned `imodels/ilogs-lm` `368M`).
* **`Nacrith` (Research reference only):** Borrowed **24-bit CDF arithmetic coding** (`CDF_TOTAL = 1 << 24`) and **online 1–4-gram confidence skipping** concepts. FP16 GPU→CPU diverged in Gate 0 (`SHA256 OK = False`); `codec_id = 4` remains reserved on the wire with no stub crate feature compiled.
* **`llm.asm` (Architecture patterns only):** Borrow contiguous head-major KV cache, zero-allocation decode loop, and INT8xINT8 SIMD principles — reimplemented portably across x86-64 AVX2 and ARM64 NEON (not x86-only assembly).
* **`avocardio/fot` (Open C):** Wrap as `codec-fot` for classical SOTA benchmarking and fallback on tiny chapters/non-prose blobs.
* **Local VLM OCR (`Qwen3-VL-4B` / `Granite Vision 4.1`):** Used strictly in offline `encoder/ingest_diet.py` for image-only scanned PDFs.

---

## 6. Execution Gates (Strict Sequential Order)

* **Gate 0 — Pre-Build Benchmark (Complete):** Benchmarked `zstd -19`, `xz -9e`, `fot + xz`, `ilogs-default` (`368M`), and `Nacrith-135M` (`f16`). Confirmed FP16 diverges and `368M`/`135M` exceed USB/mobile budgets, locking the custom integer-only `PLM1`/`PLM2` direction (`codec_id = 3`).
* **Gate 1 — Shippable `.nlib` Core + Checkout Exporter (Complete):** Built `shardstow-core` + `shardstow-usb` (`zstd-dict`, `fot`, `MockSlowCodec`), `catalog.redb`, streaming HTTP preview, `.md`/`.epub` checkout export, CRC32 corruption tests, and `aarch64-linux-android` cross-builds.
* **Gate 2 — Prose Neural Codec & Cross-ISA Determinism (In Progress):** Trained custom from-scratch `PLM1`/`PLM2` (`15.7M` / `40.9M`) on English book prose with deterministic integer Rust decoder (`AVX2` + `NEON`/`SDOT` + `scalar`); automated cross-ISA CI remains open.
* **Gate 3 — Ingest Diet Pipeline & USB Flagship Demo:** Run `ingest_diet.py` + `pack_vault.py` on a multi-GB reference library, flash a real pen drive, test live on Linux + Android (Termux/OTG), and publish the reproducible teardown + weights.