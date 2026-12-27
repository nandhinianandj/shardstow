# Future Scope of Work

Baseline: **`v0.0.15`** (`98e25b9`, branch `hardcore` — `origin/HEAD`).  
Authoritative spec: [`shardstow_technical_specification_v1_0.md`](../shardstow_technical_specification_v1_0.md) | Engineering boundaries: [`CONSTRAINTS.md`](../CONSTRAINTS.md) | Benchmarks: [`encoder/MODEL_RESULTS.md`](../encoder/MODEL_RESULTS.md).

---

## Baseline Snapshot (`v0.0.15`)

| Area | Current State |
| :--- | :--- |
| Full real library (`plm-mixed-v6-41m-cal`) | 5,676 books / 172,748 chapters / `3,414.63 MB` raw → **`626.99 MB`** vault (`1.4689 bpb` frames, `1.5860 bpb` total incl. `49.98 MB` overhead vs `1,155.31 MB` / `2.7067 bpb` `zstd-dict`, **`−45.7%`**), `6.12%` skip, `549.7 KB/s` PLM, `357.2 MiB` peak VRAM on RTX 4050 |
| Zero-overlap held-out (20 unseen books) | `471` ch / `8.85 MB` raw → **`1.4129 bpb`** (`471/471` `PLM2`, `−0.0173 bpb` vs `2^16` baseline `1.4302 bpb`) |
| Per-format bpb (`v6-41m-cal`) | `epub` `1.3657`, `mobi` `1.4844`, `txt` `1.5428`, `pdf` `1.6130` (`5` `mobi_bad`, `5` `pdf_ocr_flagged`) |
| Desktop export (`Ryzen 9 8945HS`) | `book 4544` (`24 ch`, `435 KB` raw): **`14.53 s`** warm / **`14.79 s`** cold load at default `B=16, T=8` (`65.02 s` at `B=4, T=1` → `14.03 s` at `B=24, T=8`); `book 4023`: `9.02 s` |
| Mobile Android (`Exynos 2100`, `SM-G990E`) | Zero-copy SAF open `181 ms` warm (`158 ms` best / `574 ms` cold); `catalog.redb` v2 search `1–5 ms` warm (`13 ms` cold); live stream TTFB `261 ms`; `book 2` (`13 ch`) **`82.40 s`** (`−28.4%` CPU vs `v0.0.12`); `book 4023` (`14 ch`) `95.7 s` (`2.86 KB/s`); `book 3` (`20 ch`) `199.4 s` (`AP 34.0°C / SKIN 33.7°C`); bit-exact ARM64↔x86-64 SHA-256 parity |
| Release corpus ready locally | 14/14 shards (`9.65 GB` / `9.0 GiB`, SHA-256 verified) at `/mnt/data/datasets/shardstow_release/` (`doab`, `pressbooks`, `arxiv`, `pes2o`, `stackexchange`, `wikimedia`, `fineweb_edu`, `standardebooks`, `gutenberg`) |

---

## Completed Milestones (`v0.0.8` → `v0.0.15`)

- **Neural PTQ & full pack (`v0.0.11`–`v0.0.12`):** Diagnosed global INT8 `head_w` (`0.0000` nat loss), fixed `cdf_exp_lut` peak (`2^16 → 2^24`) + exact `CDF-24` NLL / `logit_shift` refinement in [`train_codec.py`](../encoder/train_codec.py), trained `plm-mixed-v6-41m-cal`, packed all `5,676` books (`syncthing_full_v6_cal`), and downloaded the `9.0 GiB` open-license release corpus.
- **CPU decode & batching (`v0.0.9`–`v0.0.10`, `v0.0.13`–`v0.0.14`):** Sparse O(k) n-gram skip CDF + 256-bin histogram neural CDF; hoisted AVX2, AVX-512 VNNI/DQ, NEON+SDOT `2×4`, and `attn_weighted_v_hd64_neon`; cross-chapter batched decode with adaptive `(B=16, T=8)` desktop / `(4, <=4)` mobile defaults and CLI `--batch`/`--threads` overrides; adaptive short-spin + `Condvar` park barrier and fused `gate + up + silu` (−8 barriers/token).
- **Android SAF/OTG & export UX (`v0.0.9`, `v0.0.13`):** Zero-copy detached `ParcelFileDescriptor`s + `ReadOnlyOverlayBackend` + atomic `pread` reads + progressive streaming JNI; determinate progress bar (`%`, chapters, tokens, elapsed, ETA), cooperative cancel, `FLAG_KEEP_SCREEN_ON`, rotation safety, and **Open / Save Copy… / Share** in [`BookActivity.java`](../android/src/com/shardstow/app/BookActivity.java).
- **Ingest, security & docs (`v0.0.9`, `v0.0.13`, `v0.0.15`):** EPUB OPF `<spine>` ordering fix, async `spawn_blocking` HTTP decode/export, `zip 2 → 9.10.1` security bump (`0` OSV crate advisories), refreshed [`README.md`](../README.md) and [`encoder/MODEL_RESULTS.md`](../encoder/MODEL_RESULTS.md).

---

## Remaining Work Plan

| Priority | Track | Primary Impact | Scope |
| :---: | :--- | :--- | :--- |
| **P0** | Cross-ISA determinism CI & release hygiene | Automated Gate 2 / D3 proof on `x86_64` + `aarch64` (SIMD, baseline NEON, scalar); keep default branch `hardcore` clean | Small |
| **P1** | `plm-stem-v1` model + multi-model vaults | Dedicated engineering/tech/science `model.bin` from downloaded `9.0 GiB` corpus + `manifest_id` routing per chapter | Medium–Large |
| **P1** | Fast mobile `~15M` `PLM2` tier | Cuts Exynos 2100 full-book exports ~2–3× (~30–60 s) alongside `41M` max-compression tier | Medium |
| **P1** | Compression & decode ceiling | Sliding-window KV + relative RoPE (replace `512`-tok wrap), higher n-gram skip (`6.12%` → target), integer rANS benchmark, RTX 4050 pack throughput (`549.7 KB/s` @ `357 MiB` VRAM) | Large |
| **P2** | Ingest & vault completeness | Populate `media.pack` (AVIF/JXL), PDF normalization (`1.6130` vs `1.3657 bpb`), offline VLM OCR (`5` flagged PDFs), audit `5` `mobi_bad` files, incremental append, FAT32 `4 GB` vault sharding, parallel `verify --sample N`, `nacrith_int.rs` decision, multilingual/Tamil (D4) | Medium–Large |
| **P3** | Packaging & companion mode | Physical USB pen-drive demo bundle (static `x86_64` + `aarch64` binaries, APK, vault); optional `server-dual` desktop librarian profile (strictly outside `shardstow-usb`) | Large |

---

## Track Notes

### P0 — Cross-ISA Determinism CI & Release Hygiene (`v0.0.16`)
- Golden `PLM1` and `PLM2` fixtures committed under `crates/shardstow-codecs/tests/golden/` verified via `crates/shardstow-codecs/tests/golden_determinism.rs` against pinned SHA-256 digests and skipped-token counts.
- [`.github/workflows/determinism.yml`](../.github/workflows/determinism.yml) runs `x86_64-unknown-linux-gnu` (default SIMD + `force-scalar`) and `aarch64-unknown-linux-gnu` under `qemu-aarch64` (`-cpu max` NEON+SDOT, `-cpu cortex-a53` baseline NEON, and `force-scalar`).
- Note: `hardcore` is already `origin/HEAD` (the repository default branch).

### P1 — Domain Models, Mobile Tier & Codec Ceiling
- **`plm-stem-v1`:** Build a balanced, deduplicated STEM/tech corpus (`doab` + `pressbooks` + `arxiv` + `pes2o` + `stackexchange` ± `wikimedia`/`fineweb_edu`) with a zero-overlap held-out split; train and calibrate under `CDF-24`.
- **Multi-model routing:** Extend `IlogsIntCodec` to map `manifest_id → PlmModel` so a single vault can mix fiction (`plm-mixed-v6-41m-cal`) and STEM (`plm-stem-v1`) per chapter without changing the `NLB1` header.
- **Fast mobile `~15M` `PLM2` tier:** Re-train or distill a ~15M `PLM2` model for ~2–3× faster phone exports while still beating `zstd-dict` decisively.
- **Context length & skip rate:** Replace `pos = idx % cfg.max_seq_len` in [`ilogs_int.rs`](../crates/shardstow-codecs/src/ilogs_int.rs) with sliding-window KV + relative RoPE (or train `1024/2048`), explore pre-warmed static prose n-gram tables, benchmark integer rANS / byte-aligned range coding vs bit-by-bit `CDF-24`, and raise GPU packing occupancy on RTX 4050 (`357 MiB` / `6,141 MiB` VRAM).

### P2 — Ingest, Vault Operations & Multilingual (D4)
- Populate `media.pack` (covers/figures → AVIF/JXL) from [`ingest_diet.py`](../encoder/ingest_diet.py) / [`pack_vault.py`](../encoder/pack_vault.py).
- Add layout-aware PDF extraction / header-footer stripping, optional `--ocr-backend` for scanned PDFs, and inspect the `5` `mobi_bad` files.
- Add incremental vault append + cross-run dedup, optional FAT32 `4 GB` vault sharding (`vault_000.nlib`, …), and parallel `shardstow-usb verify --sample N`.
- Decide whether to implement or retire the `nacrith_int.rs` stub, and define tokenizer/manifest hooks for Tamil/multilingual profiles (D4).

### P3 — Pen-Drive Bundle & `server-dual` (D6)
- Assemble a turnkey physical USB pen-drive demo (static Linux `x86_64` + Android `aarch64` binaries, APK, pinned model, catalog, vault).
- Keep optional desktop/server librarian features (body FTS, semantic search, Q&A) strictly in `shardstow-server`, never in `shardstow-usb`.

## Non-Goals (from `CONSTRAINTS.md` / Spec §2)

- No online/test-time training in readers (`tufazip`/`tunazip` remain benchmark references only).
- No body inverted index or vector DB on the USB target.
- No GPU/CUDA dependencies in reader crates and no mandatory `mmap`.
- No custom annotation, highlighting, or rich e-reader UI.
- No Windows packaging or external database daemons in v1.
