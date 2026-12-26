#!/usr/bin/env python3
"""Gate 0 reproducible benchmark orchestrator for shardstow / .nlib.

Outputs:
  bench/results/env.json
  bench/results/results.csv
  bench/results/summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adapters.classical import (
    bench_xz_chunked,
    bench_xz_solid,
    bench_zstd_chunked,
    bench_zstd_solid,
)
from adapters.fot_adapter import bench_fot_chapters, bench_fot_solid
from adapters.ilogs_adapter import bench_ilogs
from adapters.nacrith_adapter import bench_nacrith

CSV_FIELDS = [
    "corpus",
    "codec",
    "frame_mode",
    "raw_bytes",
    "data_mb",
    "model_mb",
    "total_usb_mb",
    "bpb_data",
    "bpb_effective_100mb",
    "projected_40gb_usb_gb",
    "gpu_encode_min_per_100mb",
    "peak_vram_mb",
    "cpu_encode_sec_per_100mb",
    "chapter_20kb_cpu_decode_ms_median",
    "chapter_20kb_cpu_decode_ms_p95",
    "decode_threads",
    "roundtrip_sha256_ok",
    "notes",
]


def _run_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def collect_env(bench_dir: Path) -> dict[str, Any]:
    commits = {}
    for name in ("fot", "ilogs", "Nacrith-GPU"):
        d = bench_dir / "vendor" / name
        commits[name] = _run_cmd(["git", "-C", str(d), "rev-parse", "HEAD"]) if d.exists() else "missing"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _run_cmd(["bash", "-c", "lscpu | awk -F: '/Model name/{print $2}' | xargs"]),
        "cpu_threads": os.cpu_count(),
        "gpu": _run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "zstd_version": _run_cmd(["zstd", "--version"]),
        "xz_version": _run_cmd(["bash", "-c", "xz --version | head -n 1"]),
        "python": sys.version.split()[0],
        "vendor_commits": commits,
    }


def enrich_row(corpus: str, row: dict[str, Any]) -> dict[str, Any]:
    raw_bytes = row["raw_bytes"]
    data_bytes = row.get("data_bytes")
    model_bytes = row.get("model_bytes")

    data_mb = (data_bytes / 1e6) if data_bytes is not None else None
    model_mb = (model_bytes / 1e6) if model_bytes is not None else None
    total_usb_mb = (data_mb + model_mb) if (data_mb is not None and model_mb is not None) else None
    bpb_data = (data_bytes * 8.0 / raw_bytes) if (data_bytes is not None and raw_bytes) else None
    bpb_eff = ((data_bytes + model_bytes) * 8.0 / raw_bytes) if (data_bytes is not None and model_bytes is not None and raw_bytes) else None
    # Projected USB footprint on 40 GB (40,000 MB) prose corpus
    proj_40gb_gb = ((data_mb * 400.0 + model_mb) / 1000.0) if (data_mb is not None and model_mb is not None) else None

    def _fmt(v: float | None, digits: int = 3) -> str:
        return "" if v is None else f"{v:.{digits}f}"

    return {
        "corpus": corpus,
        "codec": row["codec"],
        "frame_mode": row["frame_mode"],
        "raw_bytes": raw_bytes,
        "data_mb": _fmt(data_mb, 3),
        "model_mb": _fmt(model_mb, 3),
        "total_usb_mb": _fmt(total_usb_mb, 3),
        "bpb_data": _fmt(bpb_data, 4),
        "bpb_effective_100mb": _fmt(bpb_eff, 4),
        "projected_40gb_usb_gb": _fmt(proj_40gb_gb, 3),
        "gpu_encode_min_per_100mb": _fmt(row.get("gpu_encode_min_per_100mb"), 2),
        "peak_vram_mb": _fmt(row.get("peak_vram_mb"), 1),
        "cpu_encode_sec_per_100mb": _fmt(row.get("cpu_encode_sec_per_100mb"), 2),
        "chapter_20kb_cpu_decode_ms_median": _fmt(row.get("chapter_20kb_cpu_decode_ms_median"), 3),
        "chapter_20kb_cpu_decode_ms_p95": _fmt(row.get("chapter_20kb_cpu_decode_ms_p95"), 3),
        "decode_threads": "" if row.get("decode_threads") is None else str(row["decode_threads"]),
        "roundtrip_sha256_ok": str(row["roundtrip_sha256_ok"]),
        "notes": row.get("notes", "").replace("\n", " "),
    }


def write_summary(results_dir: Path, env: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Gate 0 Benchmark Results — shardstow / `.nlib`",
        "",
        f"- **Timestamp (UTC):** {env['timestamp_utc']}",
        f"- **CPU:** {env['cpu_model']} ({env['cpu_threads']} threads)",
        f"- **GPU:** {env['gpu']}",
        f"- **Classical tools:** {env['zstd_version']} / {env['xz_version']}",
        f"- **Pinned vendor commits:** `fot={env['vendor_commits']['fot'][:10]}`, "
        f"`ilogs={env['vendor_commits']['ilogs'][:10]}`, "
        f"`Nacrith-GPU={env['vendor_commits']['Nacrith-GPU'][:10]}`",
        "",
        "| Corpus | Codec | Mode | Data MB | Model MB | Total USB MB | bpb (data) | bpb (eff @100MB) | 40 GB Proj. (GB) | GPU Enc (min/100MB) | Peak VRAM (MB) | CPU Enc (s/100MB) | 20 KB CPU Dec med/p95 (ms) | SHA256 OK | Notes |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]
    for r in rows:
        dec = (
            f"{r['chapter_20kb_cpu_decode_ms_median']} / {r['chapter_20kb_cpu_decode_ms_p95']}"
            if r["chapter_20kb_cpu_decode_ms_median"]
            else "—"
        )
        lines.append(
            f"| {r['corpus']} | {r['codec']} | {r['frame_mode']} | "
            f"{r['data_mb'] or '—'} | {r['model_mb'] or '—'} | {r['total_usb_mb'] or '—'} | "
            f"{r['bpb_data'] or '—'} | {r['bpb_effective_100mb'] or '—'} | {r['projected_40gb_usb_gb'] or '—'} | "
            f"{r['gpu_encode_min_per_100mb'] or '—'} | {r['peak_vram_mb'] or '—'} | {r['cpu_encode_sec_per_100mb'] or '—'} | "
            f"{dec} | {r['roundtrip_sha256_ok']} | {r['notes']} |"
        )
    lines.append("")
    lines.append("> Units: MB = 10⁶ bytes, GB = 10⁹ bytes. Neural entries marked `EXTRAPOLATED` reflect calibrated slices scaled to 100 MB.")
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--codecs",
        default="zstd,xz,fot,ilogs,nacrith",
        help="Comma-separated codecs to run",
    )
    ap.add_argument(
        "--corpora",
        default="gutenberg_100mb,messy_100mb",
        help="Comma-separated corpus keys from manifest.json",
    )
    ap.add_argument("--ilogs-sample-bytes", type=int, default=256_000)
    ap.add_argument("--nacrith-sample-bytes", type=int, default=51_200)
    args = ap.parse_args()

    selected_codecs = {c.strip() for c in args.codecs.split(",") if c.strip()}
    selected_corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]

    bench_dir = Path(__file__).resolve().parent
    manifest = json.loads((bench_dir / "corpora" / "manifest.json").read_text())
    results_dir = bench_dir / "results"
    work_dir = results_dir / "work"
    cache_dir = bench_dir / ".cache"
    fot_dir = bench_dir / "vendor" / "fot"
    nacrith_dir = bench_dir / "vendor" / "Nacrith-GPU"
    results_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    env = collect_env(bench_dir)
    (results_dir / "env.json").write_text(json.dumps(env, indent=2) + "\n")

    rows: list[dict[str, Any]] = []
    csv_path = results_dir / "results.csv"

    def record(corpus_key: str, raw_row: dict[str, Any]) -> None:
        enriched = enrich_row(corpus_key, raw_row)
        rows.append(enriched)
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
        write_summary(results_dir, env, rows)
        print(
            f"[done] {corpus_key} | {enriched['codec']} ({enriched['frame_mode']}) | "
            f"data={enriched['data_mb']}MB model={enriched['model_mb']}MB "
            f"bpb={enriched['bpb_data']} ok={enriched['roundtrip_sha256_ok']}"
        )

    for corpus_key in selected_corpora:
        meta = manifest[corpus_key]
        corpus_path = bench_dir / meta["path"]
        raw_bytes = meta["bytes"]
        raw_sha256 = meta["sha256"]
        chapters = meta["chapters_20kb"]
        print(f"\n=== Corpus: {corpus_key} ({raw_bytes:,} bytes) ===")

        if "zstd" in selected_codecs:
            record(corpus_key, bench_zstd_solid(corpus_path, work_dir, raw_bytes, raw_sha256))
            record(corpus_key, bench_zstd_chunked(corpus_path, chapters, use_dict=False))
            record(corpus_key, bench_zstd_chunked(corpus_path, chapters, use_dict=True))

        if "xz" in selected_codecs:
            record(corpus_key, bench_xz_solid(corpus_path, work_dir, raw_bytes, raw_sha256))
            record(corpus_key, bench_xz_chunked(corpus_path, chapters))

        if "fot" in selected_codecs:
            record(corpus_key, bench_fot_solid(fot_dir, corpus_path, work_dir, raw_bytes, raw_sha256, "zstd:19"))
            record(corpus_key, bench_fot_chapters(fot_dir, corpus_path, work_dir, chapters, "zstd:19"))
            record(corpus_key, bench_fot_solid(fot_dir, corpus_path, work_dir, raw_bytes, raw_sha256, "xz:9e"))
            record(corpus_key, bench_fot_chapters(fot_dir, corpus_path, work_dir, chapters, "xz:9e"))

        if "ilogs" in selected_codecs:
            record(corpus_key, bench_ilogs(corpus_path, chapters, sample_bytes=args.ilogs_sample_bytes, cache_dir=cache_dir))

        if "nacrith" in selected_codecs:
            record(corpus_key, bench_nacrith(nacrith_dir, corpus_path, chapters, sample_bytes=args.nacrith_sample_bytes, cache_dir=cache_dir))

    print(f"\n[bench] Complete. Results: {csv_path} and {results_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
