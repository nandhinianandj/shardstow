# pocketlib Gate 0 Benchmark Harness

Reproducible benchmark comparing classical and neural lossless compressors on:
- **100 MB clean English prose** (`corpora/gutenberg_100mb.txt`, Project Gutenberg stripped of boilerplate headers/footers)
- **100 MB messy EPUB/PDF-to-Markdown** (`corpora/messy_100mb.md`, arXiv/technical PDF extractions + open EPUB Markdown conversions)
- **20 KB chapter slices** (20 deterministic chapter-aligned slices per corpus for random-access CPU decode benchmarking)

## Codecs
1. `zstd -19` (solid 100 MB, 20 KB chunked, and trained-dict 20 KB reference)
2. `xz -9e` (solid 100 MB, 20 KB chunked)
3. `avocardio/fot` + `zstd:19` and `avocardio/fot` + `xz:9e`
4. `voyage-ai/ilogs` (pruned Qwen3-0.6B ~368M integer/GPU coder)
5. `robtacconelli/Nacrith-GPU` (135M + CDF-24 + N-gram skip; if upstream omits a pure-CPU decode path, the gap is explicitly recorded)

## Hardware Guardrails
- Tuned for local RTX 4050 Laptop GPU (6 GiB VRAM) and 14 GiB system RAM: codecs execute sequentially, corpus building streams in chunks, and peak VRAM/RAM is logged.
- `bench/.venv/`, `bench/.cache/`, `bench/vendor/`, and raw corpora are gitignored; `corpora/manifest.json` and `results/` summaries are committed.

## Usage
```bash
bash bench/setup_codecs.sh
bench/.venv/bin/python bench/prepare_corpus.py
bench/.venv/bin/python bench/run_bench.py
```

Pass `--source-dir <path>` to `prepare_corpus.py` to seed corpora from local `.txt`, `.md`, `.epub`, or `.pdf` files instead of downloading.

Note: codec adapter modules live in `bench/adapters/` (to avoid shadowing Python's stdlib `codecs`).
