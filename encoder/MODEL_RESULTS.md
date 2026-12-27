# Model Versions & Benchmark Results

Generated from [models_registry.json](models_registry.json) via `encoder/model_registry.py --render-md`.  
Binary weights stay local and gitignored under `encoder/artifacts/`.

## 1. Held-Out 1 MB Mixed Benchmark (`5 books × 10 × 20 KiB`, `1,023,998 B` raw)

| Model / Vault | Ref | PLM | Params / Size | Overall bpb | B1 | B2 | B3 | B4 | B5 | Manifest ID |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zstd-dict` (112 KB) | `v0.0.1` | — | 0.11 MB | `2.4061` | `2.244` | `2.041` | `2.618` | `2.494` | `2.634` | — |
| `fot-zstd` (`cl100k`) | `v0.0.1` | — | 1.15 MB | `2.4752` | `2.566` | `2.314` | `2.543` | `2.482` | `2.471` | — |
| `plm-prose-v2` | `v0.0.1` | v1 | 12.6M / 12.9 MB | `1.9997` | `1.557` | `1.734` | `2.428` | `2.170` | `2.110` | `0x3891f139b28236f8` |
| `plm-mixed-v3` | `v0.0.1` | v1 | 15.7M / 16.0 MB | `1.8205` | `1.647` | `1.762` | `2.115` | `1.812` | `1.766` | `0xc663d3a98f3e9e5e` |
| `plm-mixed-v3-cal` | `v0.0.2` | v1 | 15.7M / 16.0 MB | `1.7723` | `1.595` | `1.698` | `2.067` | `1.772` | `1.728` | `0x5f963be31d4427cd` |
| `plm-mixed-v4` | `v0.0.1` | v1 | 15.7M / 16.0 MB | `1.9419` | `1.798` | `1.918` | `2.265` | `1.907` | `1.858` | `0xde5c83e09243e6f9` |
| `plm-mixed-v4-cal` | `v0.0.2` | v1 | 15.7M / 16.0 MB | `1.7341` | `1.572` | `1.646` | `2.018` | `1.742` | `1.696` | `0x1ce305ccb888b0ba` |
| `plm-mixed-v4-plm2` | `v0.0.5` | v2 | 15.7M / 19.1 MB | `1.7103` | `1.550` | `1.617` | `1.987` | `1.721` | `1.676` | `0x3401eb343e424ce7` |
| `plm-mixed-v5-41m` | `v0.0.6` | v2 | 40.9M / 49.7 MB | `1.5132` | `1.443` | `1.553` | `1.830` | `1.391` | `1.348` | `0x4b40fec4daeed9cb` |

- Solid non-random-access reference: `fot+xz:9e` solid `100 MB` `syncthing` = **`1.8587 bpb`**.

## 2. 10 MB `syncthing` Packing Throughput & Compression (`500 × 20 KiB`, RTX 4050)

| Model | `10 MB` bpb | Time | Throughput | GB/hr | Skip % | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `plm-mixed-v4-cal` | `1.6938` | `9.73 s` | `1052.3 KB/s` | `3.79` | — | `181 MiB` |
| `plm-mixed-v4-plm2` | `1.6688` | `10.20 s` | `1003.5 KB/s` | `3.61` | — | `187 MiB` |
| `plm-mixed-v5-41m` | `1.5465` | `17.53 s` | `584.2 KB/s` | `2.10` | 4.93% | `357 MiB` |

## 3. Full Real Library Packs

| Model | Books / Chapters | Raw MB | Vault MB | `bpb` (frames / total) | `zstd-dict` MB | vs `zstd-dict` | Skip % | Wall Time |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `plm-mixed-v4-plm2` | 5,643 / 176,285 | `3483.72` | `724.87` | `1.6646` / `1.7090` | `1203.18` | `-39.8%` | 6.51% | `4864.9 s` |
| `plm-mixed-v6-41m-cal` | 5,676 / 172,748 | `3414.63` | `626.99` | `1.4689` / `1.5860` | `1155.31` | `-45.7%` | 6.12% | `6763.0 s` |

### 3a. 20-Book Zero-Overlap Held-Out Benchmark (`plm-mixed-v6-41m-cal`)

| Books / Chapters | Raw Bytes | Vault Bytes | `CDF-24` bpb (`2^24`) | Baseline (`2^16`) | Delta | Split |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 20 / 471 | `8,849,616` | `1,562,898` | **`1.4129`** | `1.4302` | `-0.0173 bpb` | `471/471` PLM2 |

- PTQ calibration fix: cdf_exp_lut peak 2^16 -> 2^24 + exact CDF-24 NLL + logit_shift refinement.

### 3b. Per-Format Breakdown — Full Library Pack (`plm-mixed-v6-41m-cal`, `syncthing_full_v6_cal`)

- Vault: **`3414.63 MB` raw → `626.99 MB` frames** (`1.4689 bpb` frames / **`1.5860 bpb` total** incl. `49.98 MB` model+catalog overhead) vs `zstd-dict` **`1155.31 MB`** (`2.7067 bpb`).
- Split: `172,380` `ilogs-qwen3` / `368` `zstd-dict` · `549.7 KB/s` PLM (`493.1 KB/s` wall) · `357.2 MiB` peak VRAM.

| Format | Books | Raw MB | `PLM2` Hybrid bpb | `zstd-dict` bpb | Delta vs `zstd-dict` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `epub` | 723 | `497.02` | **`1.3657`** | `2.7002` | `-49.4%` |
| `mobi` | 4,702 | `2868.57` | **`1.4844`** | `2.7059` | `-45.1%` |
| `txt` | 13 | `1.78` | **`1.5428`** | `2.7801` | `-44.5%` |
| `pdf` | 238 | `47.26` | **`1.6130`** | `2.8259` | `-42.9%` |

> **Train-overlap caveat:** Trained on 955 unzipped books (551.8 MB) from the same syncthing/ebooks root (~16% in-distribution; 20 zero-overlap held-out books scored 1.4129 bpb).

## 4. Batched Export `(B, T)` Sweep — AMD Ryzen 9 8945HS (8C/16T, 16 MiB L3, AVX-512 VNNI) (`book 4544`, `24` ch, `434,897 B` raw)

Barrier / fusion: adaptive short-spin + Condvar park, fused gate+up+silu (8 fewer barriers/token). All points bit-exact SHA-256 identical (`true`).

| Batch `B` | Threads `T` | Wall Time | Throughput | Notes |
| ---: | ---: | ---: | ---: | --- |
| `4` | `1` | `65.02 s` | `6.53 KB/s` | Zero barriers |
| `4` | `2` | `33.24 s` | `12.78 KB/s` | 1.96× over `T=1` |
| `4` | `4` | `21.30 s` | `19.94 KB/s` | Mobile/low-core default batch |
| `4` | `8` | `20.24 s` | `20.98 KB/s` | DRAM-bound at `B=4` |
| `8` | `4` | `18.58 s` | `22.85 KB/s` | +14.6% vs `B=4, T=4` at same 4 threads |
| `8` | `8` | `15.86 s` | `26.79 KB/s` | +34.3% vs `B=4, T=4` |
| `12` | `8` | `15.60 s` | `27.23 KB/s` |  |
| `16` | `8` | `14.53 s` | `29.23 KB/s` | **Desktop/server default (`>= 8` cores)** |
| `24` | `8` | `14.03 s` | `30.27 KB/s` | +51.8% vs `B=4, T=4` |

## 5. Android SAF / OTG Telemetry — Samsung SM-G990E (Exynos 2100: 1xX1 + 3xA78 + 4xA55, asimddp, Android 16)

| Operation | Metric | Notes |
| --- | ---: | --- |
| Zero-copy SAF open (`5,676` books, `598 MiB`) | **`181 ms`** warm (`158 ms` best) / `574 ms` cold | `495 ms` relaunch, `382 ms` post-update; 0 bytes copied to app storage |
| Browse / list `50` books | **`2 ms`** | `16,305 B` JSON |
| `catalog.redb` v2 search | **`1–5 ms`** warm / `13 ms` cold | `""` `1 ms`, `"ursula"` `2 ms`, `"heinlein"` `5 ms`, `"asimov"` `5 ms`, `"bradbury"` `5 ms`, relaunch `"dune"` `8 ms` |
| Live chapter stream (`book 578 ch 17`, `20,033` chars) | **`261 ms`** TTFB | `46,674 ms` total (1-core `unpack_stream`) |
| In-app export `book 3` (`20 ch`, `410 KB` XHTML, `v0.0.14`) | **`199.4 s`** (`2.01 KB/s`) | Adaptive barrier + fused SiLU; `AP 34.0°C / SKIN 33.7°C / mStatus=0` |
| In-app export `book 4023` (`14 ch`, `280 KB` XHTML, `v0.0.14`) | **`95.7 s`** (`2.86 KB/s`) | Host Ryzen 9 `B=16, T=8`: `9.02 s` |
| In-app export `book 4544` (`24 ch`, `462 KB` XHTML, `v0.0.13`) | **`171.2 s`** (`2.70 KB/s`) | NEON 2x4 + `v_hd64`; `AP 35.5°C / SKIN 35.2°C` |
| CLI `book 2` A/B (`13 ch`, `262 KB` XHTML) | **`82.40 s`** (`v0.0.14` `B=4, T=4`) | `267.2 s` user vs `v0.0.12` `95.90 s` / `v0.0.13` `105.75 s` (`419.0 s` user); `T=2`: `167.51 s` |
| Cross-ISA bit-exact parity (`ARM64` ↔ `x86_64`) | **Match** | `book 2` 17 inner files `content_sha256 = 852c66a2bb89c011e6baaead0b91010391d4b800d2b867a8a616410ba157938a` |

## 6. `catalog.redb` v1 → v2 (`5,643` books / `176,285` chapters)

| Metric | Schema v1 (JSON rows) | Schema v2 (Binary slabs + delta-varint + lazy load) | Improvement |
| --- | ---: | ---: | ---: |
| Build time | `15,609 ms` | **`164 ms`** | **`95×` faster** |
| File size | `73 MB` | **`17 MB`** | **`4.3×` smaller** |
| Cold `search` (`x86_64`) | `33 ms` *(v1 eager)* | **`5 ms`** | **`6.6×` faster** |
