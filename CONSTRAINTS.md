# -*- coding: utf-8 -*-
# -.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.#

#* File Name : CONSTRAINTS.md
#
#* Purpose :
#
#* Creation Date : 25-12-2026
#
#* Last Modified :
#
#* Created By : Yaay Nands
#_._._._._._._._._._._._._._._._._._._._._.#

# CONSTRAINTS.md — `shardstow` / `.nlib` (v1.0)

`spec_v1.md` is authoritative. This file records non-negotiable engineering constraints derived from D1–D7 and the build/runtime boundaries.

## 1. Data & Fidelity Constraints
- **Canonical Markdown primary (D1):** Ingest normalizes EPUB/PDF/MOBI into canonical Markdown; optional AVIF/JXL media lives in a `media.pack` sidecar. Raw byte-exact mode is benchmark-only.
- **No body inverted index or vector DB on USB (D5):** `catalog.redb` may index metadata (title, author, TOC, tags, offsets) only.
- **Self-describing frames (`NLB1`):** Every frame carries its 24-byte header including `codec_id`, `manifest_id` (hash of pinned weights/tokenizer/dict), `raw_len`, and `crc32`.
- **CRC32 before cache promotion:** Streaming tee-readers must verify `crc32` and `raw_len` at EOF before promoting decoded bytes into the hot cache.

## 2. Codec, Determinism & Build Constraints
- **No online/test-time training in readers:** `tufazip`/`tunazip` are benchmark references only; readers must never backpropagate or mutate weights.
- **Swappable codec targets (D2):** Feature-gate codecs (`zstd-dict` default, `codec-fot`, `codec-ilogs`). `codec_id = 4` (`nacrith`) remains reserved on the wire. A vault is only decodable when the matching pinned manifest/weights are present.
- **Cross-ISA determinism (D3):** Neural decoders must use integer-only weights/activations/KV and fixed-point CDF/math across target ISAs (no float-drift-prone paths in production decode).
- **Profiles (D6):** `usb-maxcomp` is decompression + export only (no librarian/chat endpoint). `server-dual` may optionally expose dual-use librarian features on desktop/server builds.
- **Language scope (D4):** English prose is the v1 optimization target; keep tokenizer/manifest hooks extensible for future multilingual/Tamil profiles.

## 3. Platform, I/O & Memory Constraints
- **Targets (D7):** Linux `x86_64` and Android `aarch64` first (CLI/Termux + thin FFI seam). No Windows packaging or GUI installer in v1.
- **No mandatory `mmap`:** Use explicit `Seek + Read` (`pread`) abstractions so Android SAF/OTG file descriptors work without rewrites.
- **No GPU/CUDA in reader crates:** `shardstow-core`, `shardstow-codecs`, `shardstow-usb`, and `shardstow-ffi` must stay CPU-only/pure-Rust (or portable C/SIMD). GPU/Triton/Python lives strictly in `encoder/` and `bench/`.
- **Single-book checkout focus (D5):** Prioritize fast search, streaming chapter preview, and clean `.md`/`.epub` export over building a custom annotation/highlighting UI.

## 4. Process & Verification Constraints
- **Gate order:** Complete Gate 0 (`bench/` harness) and Gate 1 (`shardstow-core` + tests) before `encoder/` neural training/pruning.
- **Required tests before Checkpoint B:** 50-edit/chapter round-trip check, 1-byte CRC32 corruption rejection test, and `MockSlowCodec` streaming test.
