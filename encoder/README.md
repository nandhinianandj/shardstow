# shardstow Encoder Pipeline (Gate 2/3 — Offline Linux/CUDA)

GPU/Python offline tooling strictly isolated from the Rust reader crates (`shardstow-core`,
`shardstow-codecs`, `shardstow-usb`, `shardstow-ffi`).

## Locked Gate 0 / Checkpoint B Architecture
- **Backbone:** `ilogs-qwen3` integer batched architecture (layer-pruned, fine-tuned on English prose)
- **Entropy & speed upgrades:** 24-bit integer CDF coding (`CDF_TOTAL = 1 << 24`) + online 1–4-gram integer confidence skipping (fixed-point Q16 entropy threshold; zero float in reader decode)
- **Determinism (D3):** Strict integer-only math (int weights, int KV cache, fixed-point softmax/CDF) verified CUDA -> x86-64 AVX2/scalar -> ARM64 NEON/scalar

## Matched CUDA 12.4 Virtual Environment (`encoder/.venv`)
Host driver is `550.163.01` (CUDA 12.4). System Python has `torch 2.15.0+cu132`, which cannot initialize CUDA on this driver.
Leave the host NVIDIA driver untouched and use the isolated `cu124` venv:

```bash
uv venv --python python3.12 encoder/.venv
uv pip install --python encoder/.venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu124 \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "torch==2.6.0+cu124"
uv pip install --python encoder/.venv/bin/python -r encoder/requirements.txt
uv pip install --python encoder/.venv/bin/python -e bench/vendor/ilogs --no-deps
```

## Scripts
1. `ingest_diet.py` — Normalize EPUB/PDF/TXT into canonical Markdown, run deterministic MinHash-style deduplication, split into 4K–8K-token chapter units, and emit `chapters.jsonl` (with an explicit OCR hook for image-only scanned PDFs via `Qwen3-VL-4B` / `Granite Vision 4.1`).
2. `train_codec.py` — Layer-pruning, English prose fine-tuning (6 GiB RTX 4050 micro-batch preset), 4,096 token-pair table calibration, and 1–4-gram skip calibration.
3. `pack_vault.py` — Pack chapters into `NLB1` 24-byte frames (`vault.nlib`), optional `zstd.dict`, and `catalog_seed.json` (plus `ilogs-qwen3` integer batch packer hook once trained weights are exported).

## End-to-End Dry Run (zstd-dict baseline)
```bash
encoder/.venv/bin/python encoder/ingest_diet.py --input bench/corpora/gutenberg_100mb.txt --max-bytes 2000000 --out-dir ./tmp_vault_src
encoder/.venv/bin/python encoder/pack_vault.py --chapters ./tmp_vault_src/chapters.jsonl --out-dir ./tmp_vault --codec zstd-dict
cargo run -p shardstow-server -- --ingest-seed ./tmp_vault/catalog_seed.json --root ./tmp_vault
cargo run -p shardstow-usb -- --root ./tmp_vault verify
cargo run -p shardstow-usb -- --root ./tmp_vault search "chapter"
```
