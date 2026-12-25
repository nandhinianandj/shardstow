# Gate 0 Benchmark Results — pocketlib / `.nlib`

- **Timestamp (UTC):** 2026-12-25T08:40:30.914289+00:00
- **CPU:** AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (16 threads)
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, 550.163.01
- **Classical tools:** *** Zstandard CLI (64-bit) v1.5.7, by Yann Collet *** / xz (XZ Utils) 5.8.4
- **Pinned vendor commits:** `fot=9d38ff689b`, `ilogs=38da425831`, `Nacrith-GPU=ff29c42e5c`

| Corpus | Codec | Mode | Data MB | Model MB | Total USB MB | bpb (data) | bpb (eff @100MB) | 40 GB Proj. (GB) | GPU Enc (min/100MB) | Peak VRAM (MB) | CPU Enc (s/100MB) | 20 KB CPU Dec med/p95 (ms) | SHA256 OK | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| gutenberg_100mb | zstd-19 | solid_100mb | 27.243 | 0.000 | 27.243 | 2.1794 | 2.1794 | 10.897 | — | — | 52.39 | — | True | system zstd -19 -T1 solid frame |
| gutenberg_100mb | zstd-19 | chunked_20kb | 40.607 | 0.000 | 40.607 | 3.2485 | 3.2485 | 16.243 | — | — | 11.93 | 0.019 / 0.024 | True | 20KB independent frames; zstd (1, 5, 7) |
| gutenberg_100mb | zstd-19-dict | chunked_20kb | 33.761 | 0.115 | 33.876 | 2.7009 | 2.7101 | 13.505 | — | — | 11.90 | 0.018 / 0.026 | True | 20KB independent frames; zstd (1, 5, 7); dict=114688B trained in 0.89s |
| gutenberg_100mb | xz-9e | solid_100mb | 23.922 | 0.000 | 23.922 | 1.9138 | 1.9138 | 9.569 | — | — | 64.50 | — | True | system xz -9e -T1 solid frame |
| gutenberg_100mb | xz-9e | chunked_20kb | 40.933 | 0.000 | 40.933 | 3.2746 | 3.2746 | 16.373 | — | — | 33.21 | 0.169 / 0.206 | True | 20KB independent frames via liblzma preset=9|EXTREME |
| gutenberg_100mb | fot+zstd:19 | solid_100mb | 22.506 | 1.145 | 23.651 | 1.8004 | 1.8921 | 9.003 | — | — | 10.44 | — | True | fot enc -j 1 -c zstd:19 (includes cl100k vocab+table in model_bytes) |
| gutenberg_100mb | fot+zstd:19 | chunked_20kb_sample20 | 33.383 | 1.145 | 34.528 | 2.6706 | 2.7623 | 13.354 | — | — | 52.91 | 6.791 / 7.424 | True | sampled 20x20KB chapters (raw=409600B->comp=136737B, CLI cold vocab load per call) |
| gutenberg_100mb | fot+xz:9e | solid_100mb | 21.973 | 1.145 | 23.119 | 1.7579 | 1.8495 | 8.791 | — | — | 14.08 | — | True | fot enc -j 1 -c none + xz --lzma2=preset=9e,lc=4,pb=0 |
| gutenberg_100mb | fot+xz:9e | chunked_20kb_sample20 | 34.136 | 1.145 | 35.281 | 2.7309 | 2.8225 | 13.655 | — | — | 82.93 | 8.591 / 10.801 | True | sampled 20x20KB chapters (raw=409600B->comp=139820B, CLI cold vocab load per call) |
| gutenberg_100mb | ilogs-default (qwen3-368m) | cpu_ch20kb_x3_extrap | 19.217 | 412.340 | 431.557 | 1.5374 | 34.5246 | 8.099 | — | — | 8201.51 | 15449.040 / 15525.618 | True | EXTRAPOLATED from 3x20KB exact CPU engine (raw=61440B->comp=11807B, models=['default (imodels/ilogs-lm)', 'default (imodels/ilogs-lm)', 'default (imodels/ilogs-lm)']); CUDA skipped: RuntimeError: The NVIDIA driver on your system is too old (found version 12040). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/ |
| gutenberg_100mb | nacrith-135m (smollm2-135m-f16.gguf) | sample_40kb_extrap | 20.891 | 274.409 | 295.300 | 1.6713 | 23.6240 | 8.631 | 1634.08 | 582.0 | — | 43442.338 / 43442.338 | False | EXTRAPOLATED from 40960B->8557B slice; ch0=20480B->4461B (1.743 bpb), peak_vram=nvidia-smi total GPU used |
| messy_100mb | zstd-19 | solid_100mb | 26.931 | 0.000 | 26.931 | 2.1545 | 2.1545 | 10.772 | — | — | 48.22 | — | True | system zstd -19 -T1 solid frame |
| messy_100mb | zstd-19 | chunked_20kb | 40.303 | 0.000 | 40.303 | 3.2242 | 3.2242 | 16.121 | — | — | 11.83 | 0.019 / 0.022 | True | 20KB independent frames; zstd (1, 5, 7) |
| messy_100mb | zstd-19-dict | chunked_20kb | 34.212 | 0.115 | 34.326 | 2.7369 | 2.7461 | 13.685 | — | — | 11.52 | 0.018 / 0.023 | True | 20KB independent frames; zstd (1, 5, 7); dict=114688B trained in 0.88s |
| messy_100mb | xz-9e | solid_100mb | 26.003 | 0.000 | 26.003 | 2.0803 | 2.0803 | 10.401 | — | — | 59.86 | — | True | system xz -9e -T1 solid frame |
| messy_100mb | xz-9e | chunked_20kb | 40.429 | 0.000 | 40.429 | 3.2343 | 3.2343 | 16.172 | — | — | 32.74 | 0.166 / 0.203 | True | 20KB independent frames via liblzma preset=9|EXTREME |
| messy_100mb | fot+zstd:19 | solid_100mb | 24.825 | 1.145 | 25.971 | 1.9860 | 2.0776 | 9.931 | — | — | 10.64 | — | True | fot enc -j 1 -c zstd:19 (includes cl100k vocab+table in model_bytes) |
| messy_100mb | fot+zstd:19 | chunked_20kb_sample20 | 32.406 | 1.145 | 33.551 | 2.5925 | 2.6841 | 12.963 | — | — | 54.17 | 7.034 / 7.780 | True | sampled 20x20KB chapters (raw=409600B->comp=132734B, CLI cold vocab load per call) |
| messy_100mb | fot+xz:9e | solid_100mb | 24.343 | 1.145 | 25.488 | 1.9474 | 2.0390 | 9.738 | — | — | 13.71 | — | True | fot enc -j 1 -c none + xz --lzma2=preset=9e,lc=4,pb=0 |
| messy_100mb | fot+xz:9e | chunked_20kb_sample20 | 33.154 | 1.145 | 34.299 | 2.6523 | 2.7440 | 13.263 | — | — | 83.00 | 8.721 / 9.611 | True | sampled 20x20KB chapters (raw=409600B->comp=135800B, CLI cold vocab load per call) |
| messy_100mb | ilogs-default (qwen3-368m) | cpu_ch20kb_x3_extrap | 13.371 | 412.340 | 425.711 | 1.0697 | 34.0569 | 5.761 | — | — | 7450.52 | 15505.725 / 15531.919 | True | EXTRAPOLATED from 3x20KB exact CPU engine (raw=61440B->comp=8215B, models=['default (imodels/ilogs-lm)', 'default (imodels/ilogs-lm)', 'default (imodels/ilogs-lm)']); CUDA skipped: RuntimeError: The NVIDIA driver on your system is too old (found version 12040). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/ |
| messy_100mb | nacrith-135m (smollm2-135m-f16.gguf) | sample_40kb_extrap | 14.978 | 274.409 | 289.387 | 1.1982 | 23.1510 | 6.266 | 1824.81 | 582.0 | — | 202682.168 / 202682.168 | False | EXTRAPOLATED from 40960B->6135B slice; ch0=20480B->3050B (1.191 bpb), peak_vram=nvidia-smi total GPU used |

> Units: MB = 10⁶ bytes, GB = 10⁹ bytes. Neural entries marked `EXTRAPOLATED` reflect calibrated slices scaled to 100 MB.
