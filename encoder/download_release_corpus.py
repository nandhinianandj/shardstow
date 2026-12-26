#!/usr/bin/env python3
"""Download & prepare a <=10 GB open-license multi-source corpus for ShardStow release models.

Sources (all public domain / openly licensed, with provenance logged in manifest.json):
  - standardebooks : Nelathan/standardebooks (2/2 parquet, ~0.43 GB) — proofread PD Markdown books
  - gutenberg      : common-pile/project_gutenberg_filtered (4/15 json.gz, ~2.28 GB) — PD books
  - doab           : common-pile/doab_filtered (2/5 json.gz, ~1.55 GB) — OA academic monographs
  - pressbooks     : common-pile/pressbooks_filtered (1/1 json.gz, ~0.19 GB) — open textbooks
  - arxiv          : common-pile/arxiv_papers_filtered (1/8 json.gz, ~0.81 GB) — CC-BY/SA/CC0 papers
  - pes2o          : common-pile/peS2o_filtered (1/91 json.gz, ~0.65 GB) — OA scientific prose
  - wikimedia      : common-pile/wikimedia_filtered (1/35 json.gz, ~0.77 GB) — Wiki*/Wikisource/books
  - stackexchange  : common-pile/stackexchange_filtered (1/44 json.gz, ~0.95 GB) — CC-BY-SA tech Q&A
  - fineweb_edu    : HuggingFaceFW/fineweb-edu sample/10BT (1/14 parquet, ~2.15 GB) — ODC-By web prose

Total default budget: ~9.78 GB compressed (hard-capped by --max-gb, default 10.0 GB).
Resumable via HTTP Range (.part -> atomic rename), SHA-256 logged per shard, zero external deps
required for downloading and .json.gz extraction (pyarrow optional for .parquet extraction).

Usage:
  python3 encoder/download_release_corpus.py --dry-run
  python3 encoder/download_release_corpus.py --out-dir /mnt/data/datasets/shardstow_release
  python3 encoder/download_release_corpus.py --extract --train-gb 2.0 --heldout-mb 20
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

USER_AGENT = "shardstow-release-corpus/0.1 (open-license compression model builder)"
HF_API = "https://huggingface.co/api/datasets"
HF_RESOLVE = "https://huggingface.co/datasets"
DEFAULT_OUT_DIR = Path("/mnt/data/datasets/shardstow_release")
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB streaming reads


@dataclass(frozen=True)
class SourceSpec:
    name: str
    repo: str
    prefix: str
    ext: str
    max_shards: int
    license_note: str
    domain: str
    weight: float  # sampling share during --extract


SOURCES: list[SourceSpec] = [
    SourceSpec(
        name="standardebooks",
        repo="Nelathan/standardebooks",
        prefix="data/",
        ext=".parquet",
        max_shards=2,
        license_note="Public Domain (US); MIT builder",
        domain="proofread_books_md",
        weight=0.14,
    ),
    SourceSpec(
        name="gutenberg",
        repo="common-pile/project_gutenberg_filtered",
        prefix="",
        ext=".json.gz",
        max_shards=4,
        license_note="Public Domain (English, filtered)",
        domain="classic_books",
        weight=0.22,
    ),
    SourceSpec(
        name="doab",
        repo="common-pile/doab_filtered",
        prefix="",
        ext=".json.gz",
        max_shards=2,
        license_note="Open Access (per-doc metadata.license)",
        domain="academic_books",
        weight=0.12,
    ),
    SourceSpec(
        name="pressbooks",
        repo="common-pile/pressbooks_filtered",
        prefix="",
        ext=".json.gz",
        max_shards=1,
        license_note="CC open textbooks (per-doc metadata.license)",
        domain="textbooks",
        weight=0.06,
    ),
    SourceSpec(
        name="arxiv",
        repo="common-pile/arxiv_papers_filtered",
        prefix="",
        ext=".json.gz",
        max_shards=1,
        license_note="CC-BY / CC-BY-SA / CC0",
        domain="science_latex",
        weight=0.09,
    ),
    SourceSpec(
        name="pes2o",
        repo="common-pile/peS2o_filtered",
        prefix="",
        ext=".json.gz",
        max_shards=1,
        license_note="Open Access (per-doc metadata.license)",
        domain="science_prose",
        weight=0.08,
    ),
    SourceSpec(
        name="wikimedia",
        repo="common-pile/wikimedia_filtered",
        prefix="",
        ext=".json.gz",
        max_shards=1,
        license_note="CC-BY-SA (Wikipedia/Wikisource/Wikibooks)",
        domain="encyclopedia_wiki",
        weight=0.10,
    ),
    SourceSpec(
        name="stackexchange",
        repo="common-pile/stackexchange_filtered",
        prefix="",
        ext=".json.gz",
        max_shards=1,
        license_note="CC-BY-SA (Dec 2024 IA dump)",
        domain="technical_qa",
        weight=0.07,
    ),
    SourceSpec(
        name="fineweb_edu",
        repo="HuggingFaceFW/fineweb-edu",
        prefix="sample/10BT/",
        ext=".parquet",
        max_shards=1,
        license_note="ODC-By 1.0",
        domain="educational_web",
        weight=0.12,
    ),
]


def _fetch_repo_shards(spec: SourceSpec) -> list[dict[str, Any]]:
    url = f"{HF_API}/{spec.repo}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    sibs = [
        s
        for s in data.get("siblings", [])
        if s["rfilename"].startswith(spec.prefix) and s["rfilename"].endswith(spec.ext)
    ]
    sibs.sort(key=lambda s: s["rfilename"])
    return sibs[: spec.max_shards]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_resumable(url: str, dest: Path, expected_size: int, min_free_bytes: int) -> int:
    """Download `url` to `dest` with HTTP Range resume and atomic rename. Returns final size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size == 0 or dest.stat().st_size == expected_size):
        print(f"  [cached] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest.stat().st_size

    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    free_b = shutil.disk_usage(dest.parent).free
    need_b = max(0, expected_size - existing)
    if free_b < need_b + min_free_bytes:
        raise RuntimeError(
            f"insufficient disk space on {dest.parent}: free={free_b / 1e9:.2f} GB, "
            f"need={(need_b + min_free_bytes) / 1e9:.2f} GB"
        )

    headers = {"User-Agent": USER_AGENT}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            status = resp.status
            if existing > 0 and status == 200:
                # Server ignored Range header; restart cleanly.
                existing = 0
                mode = "wb"
            elif existing > 0 and status == 206:
                mode = "ab"
            elif status == 200:
                mode = "wb"
            else:
                raise RuntimeError(f"unexpected HTTP {status} for {url}")

            written = existing
            t0 = time.perf_counter()
            last_log = t0
            with part.open(mode) as fout:
                while True:
                    buf = resp.read(CHUNK_SIZE)
                    if not buf:
                        break
                    fout.write(buf)
                    written += len(buf)
                    now = time.perf_counter()
                    if now - last_log >= 5.0:
                        rate = (written - existing) / max(1e-3, now - t0) / 1e6
                        tot = expected_size / 1e6 if expected_size else 0.0
                        print(f"    {dest.name}: {written / 1e6:7.1f} / {tot:7.1f} MB ({rate:.1f} MB/s)", flush=True)
                        last_log = now
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and expected_size and existing == expected_size:
            pass
        else:
            raise

    final_size = part.stat().st_size
    if expected_size and final_size != expected_size:
        raise RuntimeError(f"size mismatch for {dest.name}: got {final_size}, expected {expected_size}")
    part.replace(dest)
    return final_size


def _license_is_commercial_safe(lic: str | None) -> bool:
    if not lic:
        return True
    low = lic.lower()
    return ("-nc" not in low) and ("noncommercial" not in low) and ("-nd" not in low) and ("noderiv" not in low)


def _iter_shard_docs(path: Path, commercial_only: bool) -> Iterator[dict[str, Any]]:
    if path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
                if commercial_only and not _license_is_commercial_safe(meta.get("license") or obj.get("license")):
                    continue
                txt = obj.get("text") or obj.get("content") or ""
                if isinstance(txt, str) and len(txt) >= 500:
                    yield {
                        "id": str(obj.get("id") or meta.get("id") or ""),
                        "title": str(meta.get("title") or obj.get("title") or ""),
                        "author": str(meta.get("author") or obj.get("author") or ""),
                        "license": str(meta.get("license") or obj.get("license") or ""),
                        "text": txt,
                    }
    elif path.name.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            print(f"  [warn] pyarrow not installed; skipping parquet extraction for {path.name}", file=sys.stderr)
            return
        pf = pq.ParquetFile(path)
        cols = [c for c in ("text", "title", "author", "language", "link", "id", "url") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            rows = batch.to_pylist()
            for obj in rows:
                txt = obj.get("text") or ""
                if isinstance(txt, str) and len(txt) >= 500:
                    yield {
                        "id": str(obj.get("id") or obj.get("link") or obj.get("url") or ""),
                        "title": str(obj.get("title") or ""),
                        "author": str(obj.get("author") or ""),
                        "license": "",
                        "text": txt,
                    }


def extract_mixed_corpus(
    manifest: dict[str, Any],
    out_dir: Path,
    train_bytes: int,
    heldout_bytes: int,
    commercial_only: bool,
    seed: int = 42,
) -> None:
    """Build a balanced, shuffled, zero-overlap train_mixed.md + heldout_eval.jsonl."""
    ext_dir = out_dir / "extracted"
    ext_dir.mkdir(parents=True, exist_ok=True)
    train_path = ext_dir / "train_mixed.md"
    held_path = ext_dir / "heldout_eval.jsonl"

    by_source: dict[str, list[Path]] = {}
    for item in manifest["shards"]:
        p = out_dir / item["local_path"]
        if p.exists():
            by_source.setdefault(item["source"], []).append(p)

    weight_map = {s.name: s.weight for s in SOURCES if s.name in by_source}
    w_sum = sum(weight_map.values())
    if w_sum <= 0:
        raise RuntimeError("no downloaded shards available for extraction")

    seen_hashes: set[str] = set()
    train_written = 0
    held_written = 0
    held_doc_id = 0
    stats: dict[str, dict[str, int]] = {}

    with train_path.open("w", encoding="utf-8") as ft, held_path.open("w", encoding="utf-8") as fh:
        for sname, paths in sorted(by_source.items()):
            share = weight_map[sname] / w_sum
            s_train_cap = int(train_bytes * share)
            s_held_cap = int(heldout_bytes * share)
            s_train = 0
            s_held = 0
            rng = random.Random(f"{seed}:{sname}")
            paths_shuf = paths[:]
            rng.shuffle(paths_shuf)
            for p in paths_shuf:
                if s_train >= s_train_cap and s_held >= s_held_cap:
                    break
                for doc in _iter_shard_docs(p, commercial_only=commercial_only):
                    if s_train >= s_train_cap and s_held >= s_held_cap:
                        break
                    txt = doc["text"].replace("\r\n", "\n").replace("\r", "\n").strip()
                    raw = txt.encode("utf-8", errors="ignore")
                    dig = hashlib.sha256(raw[:16384]).hexdigest()
                    if dig in seen_hashes:
                        continue
                    seen_hashes.add(dig)
                    is_hold = (int(dig[:8], 16) % 20) == 0
                    if is_hold and s_held < s_held_cap and len(raw) >= 4096:
                        held_doc_id += 1
                        slice_raw = raw[: min(len(raw), 20_480)]
                        slice_txt = slice_raw.decode("utf-8", errors="ignore")
                        fh.write(
                            json.dumps(
                                {
                                    "book_id": held_doc_id,
                                    "source": sname,
                                    "book_title": doc["title"] or f"{sname}_{held_doc_id}",
                                    "author": doc["author"] or sname,
                                    "language": "en",
                                    "tags": ["heldout", sname],
                                    "chapter_index": 0,
                                    "chapter_title": doc["title"] or f"Doc {held_doc_id}",
                                    "text": slice_txt + "\n",
                                    "raw_len": len(slice_txt.encode("utf-8")) + 1,
                                    "license": doc["license"],
                                    "sha256": hashlib.sha256(slice_txt.encode("utf-8")).hexdigest(),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        s_held += len(slice_raw)
                        held_written += len(slice_raw)
                    elif s_train < s_train_cap:
                        take = min(len(raw), s_train_cap - s_train, 512 * 1024)
                        piece = raw[:take].decode("utf-8", errors="ignore")
                        ft.write(piece)
                        ft.write("\n\n")
                        nb = len(piece.encode("utf-8")) + 2
                        s_train += nb
                        train_written += nb
            stats[sname] = {"train_bytes": s_train, "heldout_bytes": s_held}
            print(f"[extract] {sname:15s} train={s_train / 1e6:7.1f} MB  heldout={s_held / 1e6:5.2f} MB", flush=True)

    summary = {
        "train_path": str(train_path),
        "heldout_path": str(held_path),
        "train_bytes": train_written,
        "heldout_bytes": held_written,
        "heldout_docs": held_doc_id,
        "commercial_only_filter": commercial_only,
        "per_source": stats,
    }
    (ext_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[extract] DONE train={train_written / 1e6:.1f} MB -> {train_path}; heldout={held_doc_id} docs ({held_written / 1e6:.2f} MB) -> {held_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download <=10 GB open-license release corpus for ShardStow")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-gb", type=float, default=10.0, help="Hard compressed download budget in decimal GB")
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="Minimum free disk headroom to preserve")
    ap.add_argument("--sources", type=str, default="all", help="Comma-separated source names or 'all'")
    ap.add_argument("--dry-run", action="store_true", help="Resolve shard metadata & sizes without downloading")
    ap.add_argument("--extract", action="store_true", help="Also build balanced train_mixed.md + heldout_eval.jsonl")
    ap.add_argument("--train-gb", type=float, default=2.0, help="Target extracted training prose size (decimal GB)")
    ap.add_argument("--heldout-mb", type=float, default=20.0, help="Target extracted held-out eval size (MB)")
    ap.add_argument("--commercial-only", action="store_true", help="Skip docs whose metadata.license contains -NC/-ND")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    wanted = {s.name for s in SOURCES} if args.sources == "all" else {x.strip() for x in args.sources.split(",") if x.strip()}
    unknown = wanted - {s.name for s in SOURCES}
    if unknown:
        print(f"error: unknown sources: {sorted(unknown)}; valid: {[s.name for s in SOURCES]}", file=sys.stderr)
        return 2

    max_bytes = int(args.max_gb * 1_000_000_000)
    min_free_bytes = int(args.min_free_gb * 1_000_000_000)
    selected = [s for s in SOURCES if s.name in wanted]

    planned: list[dict[str, Any]] = []
    total_planned = 0
    for spec in selected:
        shards = _fetch_repo_shards(spec)
        kept = 0
        kept_b = 0
        for sh in shards:
            sz = int(sh.get("size") or 0)
            if total_planned + sz > max_bytes:
                print(f"[budget] skipping {spec.name}/{sh['rfilename']} ({sz / 1e6:.1f} MB) — would exceed {args.max_gb:.2f} GB cap")
                break
            rfile = sh["rfilename"]
            local_rel = Path("raw") / spec.name / Path(rfile).name
            planned.append({
                "source": spec.name,
                "repo": spec.repo,
                "rfilename": rfile,
                "url": f"{HF_RESOLVE}/{spec.repo}/resolve/main/{rfile}",
                "local_path": str(local_rel),
                "expected_bytes": sz,
                "license_note": spec.license_note,
                "domain": spec.domain,
            })
            total_planned += sz
            kept += 1
            kept_b += sz
        print(f"[plan] {spec.name:15s} shards={kept}/{len(shards)} size={kept_b / 1e6:8.1f} MB  ({spec.license_note})")

    print(f"[plan] TOTAL = {total_planned / 1e9:.3f} GB / {args.max_gb:.2f} GB cap across {len(planned)} shards -> {args.out_dir}")
    if args.dry_run:
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    prev_sha: dict[str, str] = {}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text("utf-8"))
        for item in old.get("shards", []):
            if item.get("sha256"):
                prev_sha[item["url"]] = item["sha256"]

    completed: list[dict[str, Any]] = []
    for idx, entry in enumerate(planned, 1):
        dest = args.out_dir / entry["local_path"]
        print(f"[dl {idx}/{len(planned)}] {entry['source']} -> {dest.name} ({entry['expected_bytes'] / 1e6:.1f} MB)", flush=True)
        got = _download_resumable(entry["url"], dest, entry["expected_bytes"], min_free_bytes)
        digest = prev_sha.get(entry["url"]) or _sha256_file(dest)
        entry_done = dict(entry)
        entry_done["actual_bytes"] = got
        entry_done["sha256"] = digest
        completed.append(entry_done)

    manifest = {
        "schema": "shardstow-release-corpus-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "max_gb": args.max_gb,
        "total_bytes": sum(x["actual_bytes"] for x in completed),
        "shards": completed,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[done] Wrote manifest ({manifest['total_bytes'] / 1e9:.3f} GB) -> {manifest_path}")

    if args.extract:
        extract_mixed_corpus(
            manifest,
            args.out_dir,
            train_bytes=int(args.train_gb * 1_000_000_000),
            heldout_bytes=int(args.heldout_mb * 1_000_000),
            commercial_only=args.commercial_only,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
