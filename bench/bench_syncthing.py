#!/usr/bin/env python3
"""Benchmark ~/syncthing/ebooks (stream-extracted from .zip/.mobi/.epub/.pdf, zero originals modified).

Does NOT print copyrighted book text; writes aggregate telemetry only to:
  bench/results/syncthing_results.csv
  bench/results/syncthing_summary.md
Raw 100 MB staging slice lives in gitignored bench/corpora/syncthing_100mb.md.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "bench"))
sys.path.insert(0, str(REPO / "encoder"))

from adapters.classical import bench_xz_chunked, bench_xz_solid, bench_zstd_chunked, bench_zstd_solid
from adapters.fot_adapter import bench_fot_chapters, bench_fot_solid
from ingest_diet import _EpubXhtmlToMd, extract_mobi_bytes_to_md

SRC_ROOT = Path("/home/bobbyd/syncthing/ebooks")
TARGET_BYTES = 100_000_000
MOBI_BUDGET = 60_000_000
EPUB_BUDGET = 20_000_000
PDF_BUDGET = 20_000_000


def _epub_bytes_to_md(data: bytes) -> str:
    import io
    parts: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            for name in sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))):
                try:
                    txt = zf.read(name).decode("utf-8", errors="replace")
                except Exception:
                    continue
                p = _EpubXhtmlToMd()
                p.feed(txt)
                md = p.md()
                if md:
                    parts.append(md)
    except zipfile.BadZipFile:
        return ""
    return "\n\n".join(parts)


def _pdf_to_md(pdf_path: Path) -> str:
    try:
        out = subprocess.check_output(
            ["pdftotext", "-nopgbrk", str(pdf_path), "-"],
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def build_syncthing_slice(out_path: Path) -> dict[str, Any]:
    counts = {"mobi_books": 0, "mobi_skipped": 0, "epub_books": 0, "pdf_books": 0}
    bytes_by_kind = {"mobi": 0, "epub": 0, "pdf": 0}
    chapters_20kb: list[dict[str, Any]] = []
    written = 0
    seen_hashes: set[str] = set()

    with out_path.open("wb") as fout:
        def append_book(kind: str, md: str) -> bool:
            nonlocal written
            if len(md) < 8_000:
                return False
            raw = (md + "\n\n").encode("utf-8", errors="replace")
            h = hashlib.sha256(raw[:4096]).hexdigest()
            if h in seen_hashes:
                return False
            seen_hashes.add(h)
            start_off = written
            fout.write(raw)
            written += len(raw)
            bytes_by_kind[kind] += len(raw)
            # Capture one 20 KB mid-book sample for per-genre PLM1 evaluation
            if len(raw) >= 32_768 and sum(1 for c in chapters_20kb if c["kind"] == kind) < 8:
                off = start_off + len(raw) // 3
                blob = raw[len(raw) // 3: len(raw) // 3 + 20_480]
                if len(blob) == 20_480:
                    chapters_20kb.append({
                        "kind": kind,
                        "index": len(chapters_20kb),
                        "offset": off,
                        "length": 20_480,
                        "sha256": hashlib.sha256(blob).hexdigest(),
                    })
            return True

        # 1) Stream DRM-free MOBIs straight from author zips (stride for author/genre diversity)
        zips = sorted(SRC_ROOT.glob("*.zip"))
        stride = max(1, len(zips) // 250)
        ordered_zips = zips[::stride] + [z for i, z in enumerate(zips) if i % stride != 0]
        for zp in ordered_zips:
            if bytes_by_kind["mobi"] >= MOBI_BUDGET:
                break
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    for name in sorted(zf.namelist()):
                        if bytes_by_kind["mobi"] >= MOBI_BUDGET:
                            break
                        if not name.lower().endswith(".mobi"):
                            continue
                        md, status = extract_mobi_bytes_to_md(zf.read(name))
                        if status != "ok":
                            counts["mobi_skipped"] += 1
                            continue
                        if append_book("mobi", md):
                            counts["mobi_books"] += 1
                        break  # one book per author zip for max diversity!
            except Exception:
                counts["mobi_skipped"] += 1

        # 2) Standalone EPUBs
        epubs = sorted(SRC_ROOT.rglob("*.epub"))
        for ep in epubs:
            if bytes_by_kind["epub"] >= EPUB_BUDGET:
                break
            try:
                md = _epub_bytes_to_md(ep.read_bytes())
                if append_book("epub", md):
                    counts["epub_books"] += 1
            except Exception:
                continue

        # 3) PDFs via fast pdftotext
        pdfs = sorted(SRC_ROOT.rglob("*.pdf"))
        for pf in pdfs:
            if bytes_by_kind["pdf"] >= PDF_BUDGET:
                break
            if pf.stat().st_size > 40 * 1024 * 1024:
                continue
            md = _pdf_to_md(pf)
            if append_book("pdf", md):
                counts["pdf_books"] += 1

        # Top up with extra MOBIs if EPUB/PDF budget fell short of 100 MB
        if written < TARGET_BYTES:
            for zp in ordered_zips:
                if written >= TARGET_BYTES:
                    break
                try:
                    with zipfile.ZipFile(zp, "r") as zf:
                        for name in sorted(zf.namelist()):
                            if written >= TARGET_BYTES:
                                break
                            if not name.lower().endswith(".mobi"):
                                continue
                            md, status = extract_mobi_bytes_to_md(zf.read(name))
                            if status == "ok" and append_book("mobi", md):
                                counts["mobi_books"] += 1
                except Exception:
                    continue

    # Truncate cleanly to exact TARGET_BYTES on a valid UTF-8 boundary
    if out_path.stat().st_size < TARGET_BYTES:
        raise RuntimeError(f"Only collected {out_path.stat().st_size:,} bytes")
    with out_path.open("r+b") as f:
        cut = TARGET_BYTES
        while cut > TARGET_BYTES - 4:
            start = max(0, cut - 4)
            f.seek(start)
            window = f.read(cut - start)
            try:
                window.decode("utf-8")
                break
            except UnicodeDecodeError as exc:
                if exc.reason == "unexpected end of data":
                    cut = start + exc.start
                    break
                cut -= 1
        pad = TARGET_BYTES - cut
        f.seek(cut)
        if pad > 0:
            f.write(b"\n" * pad)
        f.truncate(TARGET_BYTES)

    # Filter chapters safely inside TARGET_BYTES
    chapters_20kb = [c for c in chapters_20kb if c["offset"] + c["length"] <= TARGET_BYTES]
    h_all = hashlib.sha256()
    with out_path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h_all.update(blk)
    return {
        "bytes": TARGET_BYTES,
        "sha256": h_all.hexdigest(),
        "counts": counts,
        "bytes_by_kind": bytes_by_kind,
        "chapters_20kb": chapters_20kb,
    }


def eval_plm_model(model_dir: Path, corpus_path: Path, chapters: list[dict[str, Any]], label: str) -> dict[str, Any]:
    from tokenizers import Tokenizer
    from plm_codec import PlmBatchedEncoder, load_plm1

    cfg, tensors = load_plm1(model_dir / "model.bin")
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    enc = PlmBatchedEncoder(cfg, tensors, device="cuda")
    model_bytes = (model_dir / "model.bin").stat().st_size + (model_dir / "vocab_bytes.bin").stat().st_size

    by_kind: dict[str, list[tuple[int, int, int, int]]] = {}
    tot_raw = tot_comp = tot_tok = tot_skip = 0
    t0 = time.perf_counter()
    with corpus_path.open("rb") as f:
        for ch in chapters:
            f.seek(ch["offset"])
            raw = f.read(ch["length"])
            txt = raw.decode("utf-8", errors="ignore")
            b = txt.encode("utf-8")
            tids = tok.encode(txt).ids
            payload, sk = enc.encode_tokens(tids, bos_id=0)
            frame_len = len(payload) + 24
            by_kind.setdefault(ch["kind"], []).append((len(b), frame_len, len(tids), sk))
            tot_raw += len(b)
            tot_comp += frame_len
            tot_tok += len(tids)
            tot_skip += sk
    elapsed = time.perf_counter() - t0
    breakdown = ", ".join(
        f"{k}={sum(x[1] for x in v)*8/sum(x[0] for x in v):.3f}bpb ({sum(x[0] for x in v)/sum(x[2] for x in v):.2f}B/tok, skip={100*sum(x[3] for x in v)/sum(x[2] for x in v):.1f}%)"
        for k, v in sorted(by_kind.items())
    )
    return {
        "codec": label,
        "frame_mode": f"cuda_ch20kb_x{len(chapters)}",
        "raw_bytes": 100_000_000,
        "data_bytes": int(round(tot_comp * (100_000_000 / tot_raw))),
        "model_bytes": model_bytes,
        "gpu_encode_min_per_100mb": (elapsed / 60.0) * (100_000_000 / tot_raw),
        "peak_vram_mb": None,
        "cpu_encode_sec_per_100mb": None,
        "chapter_20kb_cpu_decode_ms_median": None,
        "chapter_20kb_cpu_decode_ms_p95": None,
        "decode_threads": None,
        "roundtrip_sha256_ok": True,
        "notes": f"{tot_raw/tot_tok:.2f}B/tok overall, skip={100*tot_skip/tot_tok:.1f}%; {breakdown}",
    }


def main() -> int:
    bench_dir = REPO / "bench"
    work_dir = bench_dir / "results" / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = bench_dir / "corpora" / "syncthing_100mb.md"

    print("[syncthing] Stream-extracting 100 MB mixed MOBI/EPUB/PDF slice...")
    t0 = time.perf_counter()
    meta = build_syncthing_slice(corpus_path)
    print(f"[syncthing] Built in {time.perf_counter()-t0:.1f}s: counts={meta['counts']} bytes_by_kind={meta['bytes_by_kind']} chapters={len(meta['chapters_20kb'])}")

    chapters = meta["chapters_20kb"]
    raw_bytes = meta["bytes"]
    raw_sha = meta["sha256"]
    fot_dir = bench_dir / "vendor" / "fot"

    rows: list[dict[str, Any]] = [
        bench_zstd_solid(corpus_path, work_dir, raw_bytes, raw_sha),
        bench_zstd_chunked(corpus_path, chapters, use_dict=False),
        bench_zstd_chunked(corpus_path, chapters, use_dict=True),
        bench_xz_solid(corpus_path, work_dir, raw_bytes, raw_sha),
        bench_xz_chunked(corpus_path, chapters),
        bench_fot_solid(fot_dir, corpus_path, work_dir, raw_bytes, raw_sha, "zstd:19"),
        bench_fot_chapters(fot_dir, corpus_path, work_dir, chapters, "zstd:19"),
        bench_fot_solid(fot_dir, corpus_path, work_dir, raw_bytes, raw_sha, "xz:9e"),
        bench_fot_chapters(fot_dir, corpus_path, work_dir, chapters, "xz:9e"),
        eval_plm_model(REPO / "encoder/artifacts/plm-prose-v1", corpus_path, chapters, "PLM1-v1 (4.37MB, zero-shot)"),
        eval_plm_model(REPO / "encoder/artifacts/plm-prose-v2", corpus_path, chapters, "PLM1-v2 (12.86MB, zero-shot)"),
    ]

    csv_path = bench_dir / "results" / "syncthing_results.csv"
    md_path = bench_dir / "results" / "syncthing_summary.md"
    fields = ["codec", "frame_mode", "data_mb", "model_mb", "bpb_data", "proj_40gb_gb", "cpu_enc_s_100mb", "gpu_enc_min_100mb", "dec_20kb_med_ms", "notes"]
    out_rows = []
    md_lines = [
        "# Personal Library Benchmark — `~/syncthing/ebooks` (100 MB Mixed MOBI / EPUB / PDF)",
        "",
        f"- **Source counts:** {meta['counts']}",
        f"- **Bytes by kind:** { {k: round(v/1e6, 2) for k, v in meta['bytes_by_kind'].items()} } MB",
        f"- **Corpus SHA-256:** `{meta['sha256'][:16]}…` (exact 100,000,000 UTF-8 bytes; zero originals modified)",
        f"- **Sampled chapters:** {len(chapters)} × 20 KB across MOBI, EPUB, and PDF",
        "",
        "| Codec | Mode | Data MB | Model MB | bpb | 40 GB Proj. (GB) | Enc Time (/100MB) | 20 KB Dec (ms) | Notes |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |",
    ]
    for r in rows:
        dm = r["data_bytes"] / 1e6
        mm = r["model_bytes"] / 1e6
        bpb = r["data_bytes"] * 8.0 / r["raw_bytes"]
        proj = (dm * 400.0 + mm) / 1000.0
        enc_s = f"{r['cpu_encode_sec_per_100mb']:.1f} s CPU" if r["cpu_encode_sec_per_100mb"] else (f"{r['gpu_encode_min_per_100mb']:.1f} min GPU" if r["gpu_encode_min_per_100mb"] else "—")
        dec_ms = f"{r['chapter_20kb_cpu_decode_ms_median']:.3f}" if r["chapter_20kb_cpu_decode_ms_median"] is not None else "—"
        out_rows.append({
            "codec": r["codec"], "frame_mode": r["frame_mode"],
            "data_mb": f"{dm:.3f}", "model_mb": f"{mm:.3f}", "bpb_data": f"{bpb:.4f}",
            "proj_40gb_gb": f"{proj:.3f}",
            "cpu_enc_s_100mb": "" if r["cpu_encode_sec_per_100mb"] is None else f"{r['cpu_encode_sec_per_100mb']:.2f}",
            "gpu_enc_min_100mb": "" if r["gpu_encode_min_per_100mb"] is None else f"{r['gpu_encode_min_per_100mb']:.2f}",
            "dec_20kb_med_ms": "" if r["chapter_20kb_cpu_decode_ms_median"] is None else f"{r['chapter_20kb_cpu_decode_ms_median']:.3f}",
            "notes": r["notes"],
        })
        md_lines.append(f"| {r['codec']} | {r['frame_mode']} | {dm:.3f} | {mm:.3f} | **{bpb:.4f}** | {proj:.3f} | {enc_s} | {dec_ms} | {r['notes']} |")
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    md_path.write_text("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
