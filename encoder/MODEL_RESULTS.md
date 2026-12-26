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

| Model | Books / Chapters | Raw MB | Vault MB | `bpb` (frames / total) | `zstd-dict` MB | Skip % | Wall Time |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `plm-mixed-v4-plm2` | 5,643 / 176,285 | `3483.72` | `724.87` | `1.6646` / `1.7090` | `1203.18` | 6.51% | `4864.9 s` |

## 4. `catalog.redb` v1 → v2 (`5,643` books / `176,285` chapters)

| Metric | Schema v1 (JSON rows) | Schema v2 (Binary slabs + delta-varint + lazy load) | Improvement |
| --- | ---: | ---: | ---: |
| Build time | `15,609 ms` | **`164 ms`** | **`95×` faster** |
| File size | `73 MB` | **`17 MB`** | **`4.3×` smaller** |
| Cold `search` (`x86_64`) | `33 ms` *(v1 eager)* | **`5 ms`** | **`6.6×` faster** |
