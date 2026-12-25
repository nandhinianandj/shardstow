# Personal Library Benchmark — `~/syncthing/ebooks` (100 MB Mixed MOBI / EPUB / PDF)

- **Source counts:** {'mobi_books': 102, 'mobi_skipped': 0, 'epub_books': 8, 'pdf_books': 35}
- **Bytes by kind:** {'mobi': 60.06, 'epub': 35.71, 'pdf': 20.05} MB
- **Corpus SHA-256:** `76be20f543e6d251…` (exact 100,000,000 UTF-8 bytes; zero originals modified)
- **Sampled chapters:** 19 × 20 KB across MOBI, EPUB, and PDF

| Codec | Mode | Data MB | Model MB | bpb | 40 GB Proj. (GB) | Enc Time (/100MB) | 20 KB Dec (ms) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| zstd-19 | solid_100mb | 26.701 | 0.000 | **2.1361** | 10.681 | 57.7 s CPU | — | system zstd -19 -T1 solid frame |
| zstd-19 | chunked_20kb | 39.676 | 0.000 | **3.1741** | 15.871 | 12.1 s CPU | 0.016 | 20KB independent frames; zstd (1, 6, 0) |
| zstd-19-dict | chunked_20kb | 33.017 | 0.115 | **2.6413** | 13.207 | 12.1 s CPU | 0.016 | 20KB independent frames; zstd (1, 6, 0); dict=114688B trained in 0.92s |
| xz-9e | solid_100mb | 25.675 | 0.000 | **2.0540** | 10.270 | 82.6 s CPU | — | system xz -9e -T1 solid frame |
| xz-9e | chunked_20kb | 40.019 | 0.000 | **3.2015** | 16.008 | 37.0 s CPU | 0.164 | 20KB independent frames via liblzma preset=9|EXTREME |
| fot+zstd:19 | solid_100mb | 23.690 | 1.145 | **1.8952** | 9.477 | 12.2 s CPU | — | fot enc -j 1 -c zstd:19 (includes cl100k vocab+table in model_bytes) |
| fot+zstd:19 | chunked_20kb_sample20 | 31.562 | 1.145 | **2.5250** | 12.626 | 60.9 s CPU | 7.230 | sampled 20x20KB chapters (raw=389120B->comp=122814B, CLI cold vocab load per call) |
| fot+xz:9e | solid_100mb | 23.234 | 1.145 | **1.8587** | 9.295 | 15.6 s CPU | — | fot enc -j 1 -c none + xz --lzma2=preset=9e,lc=4,pb=0 |
| fot+xz:9e | chunked_20kb_sample20 | 32.163 | 1.145 | **2.5730** | 12.866 | 89.8 s CPU | 9.041 | sampled 20x20KB chapters (raw=389120B->comp=125152B, CLI cold vocab load per call) |
| PLM1-v1 (4.37MB, zero-shot) | cuda_ch20kb_x19 | 33.774 | 4.377 | **2.7020** | 13.514 | 41.0 min GPU | — | 2.68B/tok overall, skip=11.7%; epub=2.597bpb (2.75B/tok, skip=13.0%), mobi=2.615bpb (2.87B/tok, skip=7.4%), pdf=3.216bpb (2.15B/tok, skip=17.9%) |
| PLM1-v2 (12.86MB, zero-shot) | cuda_ch20kb_x19 | 27.880 | 12.887 | **2.2304** | 11.165 | 49.7 min GPU | — | 2.94B/tok overall, skip=11.8%; epub=2.169bpb (3.01B/tok, skip=13.4%), mobi=2.067bpb (3.18B/tok, skip=7.5%), pdf=2.830bpb (2.34B/tok, skip=17.3%) |
