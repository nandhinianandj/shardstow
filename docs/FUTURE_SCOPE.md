# Future Scope of Work

Baseline: **`v0.0.7`** (`a01eeb6`).  
Authoritative spec: [`shardstow_technical_specification_v1_0.md`](../shardstow_technical_specification_v1_0.md) | Engineering boundaries: [`CONSTRAINTS.md`](../CONSTRAINTS.md) | Benchmarks: [`encoder/MODEL_RESULTS.md`](../encoder/MODEL_RESULTS.md).

---

## Baseline Snapshot (`v0.0.7`)

| Area | Current State |
| :--- | :--- |
| Full real library (`plm-mixed-v4-plm2`) | 5,643 books / 176,285 chapters / `3,483.72 MB` raw → `724.87 MB` vault (`1.6646 bpb` frames, `1.7090 bpb` total; `zstd-dict` = `1,203.18 MB`), `6.51%` skip, `4,864.9 s` wall time (`970.7 KB/s` PLM, `188.6 MiB` peak VRAM) |
| Per-format bpb (`v4-plm2`) | `epub` `1.6574`, `mobi` `1.6614`, `txt` `1.8406`, `pdf` `1.9238` (`5` `mobi_bad`, `5` `pdf_ocr_flagged`) |
| Latest model (`plm-mixed-v5-41m`) | 40.9M params / `49.74 MB` `model.bin`, `1.5132 bpb` (1 MB held-out), `1.5465 bpb` (10 MB `syncthing` at `584.2 KB/s`, `2.10 GB/hr`, `4.93%` skip, `357 MiB` peak VRAM on RTX 4050 `6,141 MiB`) |
| Catalog v2 (`catalog.redb`) | Build `15,609 ms → 164 ms`, size `73 MB → 17 MB`, cold `x86_64` search `33 ms → 5 ms` (phone timing pending) |
| Reader speed | `v5-41m`: `24.5–26.2 s` per 10 ch on `x86_64` 4-core; `v3` (15.7M): `40.7–59.5 s` per 10 ch on Exynos 2100 SDOT 4-core |
| Android artifact | `dist/shardstow-debug.apk` built at `v0.0.7` (copies vault from SAF into app storage; non-streaming chapter JNI call) |

---

## Prioritized Tracks

| Priority | Track | Primary Impact | Est. Scope |
| :---: | :--- | :--- | :--- |
| **P0** | CPU decode speed & progressive streaming | Interactive reader/export UX on laptop & mobile | Medium |
| **P0** | Zero-copy Android SAF/OTG + phone verification | True plug-and-play USB pen-drive experience | Medium |
| **P1** | `v5-41m` PTQ tightening, packing throughput & full pack | Better bpb + faster multi-GB vault builds | Medium–Large |
| **P1** | Ingest correctness (EPUB spine, PDF cleanup, `media.pack`, OCR) | Correct reading order, covers/figures, fewer bad inputs | Medium |
| **P2** | Cross-ISA determinism CI & pen-drive demo packaging | Release reliability (Gate 2 / Gate 3 closure) | Small–Medium |
| **P2** | Longer context & codec research (`nacrith`, rANS, multilingual) | Compression ceiling & D2/D4 roadmap | Large |
| **P3** | `server-dual` desktop librarian profile | Optional non-USB companion mode (D6) | Large |

---

## 1. Compression & Neural Codec (`encoder/`, `crates/shardstow-codecs`)

- **Full-library pack & phone benchmark with `plm-mixed-v5-41m`:** Re-pack the 3.48 GB `syncthing` library with `v5-41m`, record full-vault metrics in `encoder/models_registry.json`, and measure Exynos 2100 decode/export latency alongside `v4-plm2`.
- **Tighten the `v5` PTQ loss gap:** `plm-mixed-v5-41m` reached `best_val_loss: 3.847` (step 5,500 / 8,000) vs `calib_int8_nll: 4.0068` (`+0.16` nats). In [`encoder/train_codec.py`](../encoder/train_codec.py), `head_w` currently uses a single global per-tensor scale instead of per-channel quantization, and there is no QAT pass. Evaluate per-channel `head_w` / `embed_w`, finer logit/temperature calibration, and short QAT fine-tuning.
- **Replace hard 512-token context wrap:** [`crates/shardstow-codecs/src/ilogs_int.rs`](../crates/shardstow-codecs/src/ilogs_int.rs) resets `pos = self.idx % cfg.max_seq_len`, discarding context every ~1.9 KB inside 20 KB chapters. Move to sliding-window KV with relative RoPE (or train `max_seq_len = 1024/2048`).
- **Scale RTX 4050 packing throughput:** `v5-41m` packs at `584.2 KB/s` (`2.10 GB/hr`) while using only `357 MiB` of `6,141 MiB` VRAM. Increase batch occupancy, tune Triton kernels, and overlap CPU/GPU work before packing 10–100+ GB libraries.
- **Two-tier model profiles:** Keep a fast mobile-friendly profile (~15M, `v4-plm2` class) alongside max-compression profiles (41M+) under pinned manifests.
- **Backbone & language roadmap (D2, D4):** Decide whether to implement or retire the [`nacrith_int.rs`](../crates/shardstow-codecs/src/nacrith_int.rs) stub, and define tokenizer/manifest hooks for multilingual/Tamil profiles.

## 2. CPU Decode Speed & Runtime Polish (Biggest UX Bottleneck)

- **Eliminate O(V) CDF scan/normalization per token:** [`ilogs_int.rs`](../crates/shardstow-codecs/src/ilogs_int.rs) clears, normalizes, and linearly scans all `vocab_size` entries (up to 16,384) per token — even on skipped tokens. Add a sparse fast-path for n-gram skips plus a Fenwick/chunked prefix sum (or top-k fast-path) for neural steps.
- **Raise n-gram skip rate:** Real packs hit **`4.9–6.5%`** skipping vs the spec's 30–70% target (cold per-chapter tables + strict Q16 entropy threshold). Explore pre-warmed static prose n-gram tables, calibrated skip thresholds, and avoiding unnecessary neural work on skipped tokens where possible (note: skipping currently still runs `kv.step(..., false)` across layers to preserve KV state).
- **SIMD & matmul tiling:** In [`crates/shardstow-codecs/src/int_coder.rs`](../crates/shardstow-codecs/src/int_coder.rs), `dot_i8_avx2` widens `i8 → i16` 16 elements per iteration without multi-row tiling, dual accumulators, or AVX-VNNI (`vpdpbusd`). Evaluate tiled GEMV/GEMM and parallelizing `lm_head` across threads for single-chapter streaming.
- **Entropy coder benchmark:** Compare current bit-by-bit CDF-24 arithmetic coding against integer rANS or byte-aligned range coding for faster mobile decoding (preserving D3 bit-exact determinism).
- **HTTP & CLI concurrency:**
  - [`crates/shardstow-usb/src/http.rs`](../crates/shardstow-usb/src/http.rs) executes blocking neural decoding directly inside the async Axum stream (`Body::from_stream`); move decode steps onto `spawn_blocking` / a dedicated worker channel.
  - Switch `/book/:id/export` from sequential `export_book` to `export_book_parallel_path`.
  - Parallelize `shardstow verify` in [`crates/shardstow-usb/src/main.rs`](../crates/shardstow-usb/src/main.rs) and add `--sample N` for quick checks on 176k-chapter vaults.

## 3. Android OTG & USB Pen-Drive Flow (Gate 3)

- **Zero-copy SAF/OTG reads:** [`MainActivity.java`](../android/src/com/shardstow/app/MainActivity.java) currently copies the entire vault (`725 MB+`) from the SAF folder into `getFilesDir()/vault`. Pass detached `ParcelFileDescriptor` fds into Rust (`Seek + Read` / `pread`) to read straight off USB OTG storage as specified in `CONSTRAINTS.md`.
- **Progressive JNI streaming & cancellation:** [`crates/shardstow-ffi/src/lib.rs`](../crates/shardstow-ffi/src/lib.rs) (`nativeReadChapter`) buffers the entire chapter before returning a `jstring`. Replace with chunk callbacks for sub-100 ms TTFB, cancelable decodes, and multi-chapter export progress (keeping the UI minimal — no rich annotation reader per Spec §2).
- **Phone benchmark refresh:** Verify `catalog.redb` v2 search latency on Exynos 2100 (replacing the old v1 `174 ms` measurement) and log `v4-plm2` / `v5-41m` mobile timings in `models_registry.json`.
- **Real pen-drive flagship demo & FAT32 sharding:** Package static Linux `x86_64` + Android `aarch64` binaries, APK, pinned model, catalog, and vault onto a physical USB drive. Add optional sharded vault files (`vault_000.nlib`, ...) before vaults cross FAT32's 4 GB single-file limit.

## 4. Ingest Diet, Metadata & Media Sidecar (Gate 3)

- **Fix EPUB reading order:** [`encoder/ingest_diet.py`](../encoder/ingest_diet.py) iterates `sorted(zf.namelist())` instead of following the OPF `<spine>` order.
- **Scanned PDF OCR backend:** Wire local offline VLM OCR (`Qwen3-VL-4B` / `Granite Vision 4.1`) behind `--ocr-backend` for the image-only PDFs already flagged (`5` in `syncthing_full_plm2`).
- **PDF normalization:** PDFs compress `0.26 bpb` worse than EPUBs (`1.9238` vs `1.6574 bpb`) due to `pypdf` layout/hyphenation/header-footer noise. Add layout-aware extraction and repeated-header/footer stripping.
- **Populate `media.pack`:** `shardstow-core` and the `.epub` exporter already support `media.pack`, but `ingest_diet.py` and [`encoder/pack_vault.py`](../encoder/pack_vault.py) currently emit `"media_refs": []`. Add cover/figure extraction and AVIF/JXL transcoding.
- **Incremental vault append & MOBI audit:** Support appending new books and cross-run deduplication without re-packing 3.48 GB from scratch, and inspect the `5` `mobi_bad` files from the full run.

## 5. Verification, CI & `server-dual` (Gate 2 / D3 / D6)

- **Cross-ISA determinism CI:** Add automated workflows (e.g., `x86_64` AVX2 + scalar and QEMU `aarch64` NEON/SDOT + scalar) verifying bit-exact SHA-256 decode of golden `PLM1` and `PLM2` frames.
- **Optional `server-dual` profile:** [`crates/shardstow-server/src/main.rs`](../crates/shardstow-server/src/main.rs) is currently a catalog-seed builder and status stub. Desktop/server-only features (body FTS, semantic search, librarian Q&A/summaries) stay strictly out of `shardstow-usb`.

## Non-Goals (from `CONSTRAINTS.md` / Spec §2)

- No online/test-time training in readers (`tufazip`/`tunazip` remain benchmark references only).
- No body inverted index or vector DB on the USB target.
- No GPU/CUDA dependencies in reader crates and no mandatory `mmap`.
- No custom annotation, highlighting, or rich e-reader UI.
- No Windows packaging or external database daemons in v1.

---

## Naming

Renamed from `pocketlib` to **`ShardStow`** (`shardstow`) — captures seekable chapter shards stowed compactly for offline USB/mobile reading. Initial web search turned up no direct crates.io, GitHub, or software collisions (verify crates.io, GitHub handle, domain, and trademark databases directly before publishing).

- Potential format pairing: CLI `shardstow`, optional vault extension `.stow` (keep `NLB1` header / `.nlib` read support for compatibility with existing packed vaults such as `dist/syncthing_full_plm2`).
- Alternative shortlist explored:

| Vibe | Name Ideas | CLI / Format Feel |
| :--- | :--- | :--- |
| Physical archive / compression | **Tomepress**, **Foliozip**, **Quarto**, **CodexPack**, **Shelflet** | `tomepress`, `.tlib` / `.flib` / `.qlib` |
| Small-object / portable USB | **Thumbstack**, **Satchel**, **Cairn**, **PocketCodex**, **Kapsul** | `tstack` / `satchel`, `.stch` / `.cairn` |
| Distilled knowledge / manuscript | **Enchiridion**, **Palimpsest**, **Vellum**, **Brevier**, **Codicle** | `vellum` / `brevier`, `.vlm` / `.cdl` |
| Crisp CLI / Unix-y | **nlib**, **tome**, **bpress**, **foli**, **slib** | `tome search`, `bpress export` |
| Literary / archival homage | **Alexandrine**, **Scriptorium**, **Borges**, **Folio** | `folio`, `.nlib` / `.fol` |
| Indian / multilingual nod *(D4)* | **Pustak** *(book)*, **Granth** *(treatise)*, **Olai** *(palm-leaf manuscript)*, **Tala** | `olai`, `.olai` / `.grn` |
