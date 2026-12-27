#!/usr/bin/env python3
"""Build a balanced, deduplicated STEM / engineering / tech corpus + zero-overlap held-out set
from `/mnt/data/datasets/shardstow_release/raw/*.json.gz`.

Writes inside `--out-dir`:
  train_stem.md          Shuffled interleaved multi-domain training corpus (plain UTF-8)
  heldout_stem.jsonl     Zero-overlap held-out chapters (`6 domains x 10 x ~20 KiB`)
  corpus_stats.json      Per-domain byte counts, dedup counts, and held-out summary
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path
from typing import Any

DEFAULT_RAW = Path("/mnt/data/datasets/shardstow_release/raw")
DEFAULT_OUT = Path("encoder/artifacts/corpus_stem_v1")

# (domain, rel_paths, train_target_mb, heldout_chunks_target)
DOMAIN_PLAN: list[tuple[str, list[str], float, int]] = [
    ("doab", ["doab/doab-0000.json.gz", "doab/doab-0001.json.gz"], 120.0, 10),
    ("pressbooks", ["pressbooks/pressbooks-0000.json.gz"], 80.0, 10),
    ("arxiv", ["arxiv/arxiv-papers-0000.json.gz"], 140.0, 10),
    ("pes2o", ["pes2o/peS2o-0000.json.gz"], 120.0, 10),
    ("stackexchange", ["stackexchange/stackexchange-dolma-0000.json.gz"], 100.0, 10),
    ("wikimedia", ["wikimedia/wikimedia-0000.json.gz"], 60.0, 10),
]

CHUNK_BYTES = 20_480
TRAIN_SLICE_BYTES = 16_384
MIN_DOC_CHARS = 1_000


def is_clean_text(text: str) -> bool:
    if len(text) < MIN_DOC_CHARS:
        return False
    sample = text[:2048]
    bad = sum(1 for c in sample if ord(c) < 32 and c not in "\n\r\t")
    return (bad / max(1, len(sample))) < 0.01


def doc_hash_hex(text: str) -> str:
    return hashlib.sha256(text[:512].encode("utf-8", errors="ignore")).hexdigest()[:16]


def is_heldout(h: str) -> bool:
    return (int(h[:8], 16) % 50) == 0


def utf8_trim_bytes(s: str, max_bytes: int) -> str:
    raw = s.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return raw.decode("utf-8", errors="ignore")
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def collect_domain(
    raw_root: Path,
    domain: str,
    rel_paths: list[str],
    train_target_bytes: int,
    heldout_target: int,
    seen_prefixes: set[str],
    rng: random.Random,
) -> tuple[list[bytes], list[dict[str, Any]], dict[str, Any]]:
    train_slices: list[bytes] = []
    train_bytes = 0
    heldout_rows: list[dict[str, Any]] = []
    docs_seen = 0
    docs_skipped_short = 0
    docs_skipped_dup = 0
    per_shard_cap = max(1, train_target_bytes // len(rel_paths))

    for shard_idx, rel in enumerate(rel_paths):
        path = raw_root / rel
        if not path.exists():
            raise FileNotFoundError(f"missing shard: {path}")
        shard_bytes = 0
        # Allow a little extra scanning until held-out target is filled, within bounds.
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if shard_bytes >= per_shard_cap and (
                    shard_idx < len(rel_paths) - 1 or len(heldout_rows) >= heldout_target
                ):
                    break
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = (rec.get("text") or "").strip()
                docs_seen += 1
                if not is_clean_text(text):
                    docs_skipped_short += 1
                    continue
                h = doc_hash_hex(text)
                if h in seen_prefixes:
                    docs_skipped_dup += 1
                    continue
                seen_prefixes.add(h)

                if is_heldout(h):
                    if len(heldout_rows) < heldout_target:
                        raw_doc = text.encode("utf-8", errors="ignore")
                        if len(raw_doc) >= 4096:
                            chunk_txt = utf8_trim_bytes(text, CHUNK_BYTES)
                            meta = rec.get("metadata") or {}
                            title = str(meta.get("title") or rec.get("id") or f"{domain}_{h}")[:120]
                            heldout_rows.append(
                                {
                                    "book_id": 0,  # filled later
                                    "book_title": f"STEM Held-Out ({domain})",
                                    "chapter_index": len(heldout_rows),
                                    "chapter_title": title,
                                    "domain": domain,
                                    "kind": domain,
                                    "title": title,
                                    "author": domain,
                                    "language": "en",
                                    "tags": ["stem", domain],
                                    "source": rel,
                                    "doc_hash": h,
                                    "text": chunk_txt,
                                }
                            )
                    continue

                if shard_bytes >= per_shard_cap:
                    continue
                raw_doc = (text + "\n\n").encode("utf-8", errors="ignore")
                # Slice long docs into ~16 KB segments so shuffling thoroughly mixes domains.
                for off in range(0, len(raw_doc), TRAIN_SLICE_BYTES):
                    seg = raw_doc[off : off + TRAIN_SLICE_BYTES]
                    if not seg:
                        continue
                    train_slices.append(seg)
                    shard_bytes += len(seg)
                    train_bytes += len(seg)
                    if shard_bytes >= per_shard_cap:
                        break

    rng.shuffle(train_slices)
    stats = {
        "domain": domain,
        "docs_seen": docs_seen,
        "docs_skipped_short": docs_skipped_short,
        "docs_skipped_dup": docs_skipped_dup,
        "train_slices": len(train_slices),
        "train_bytes": train_bytes,
        "train_mb": round(train_bytes / (1024 * 1024), 2),
        "heldout_chapters": len(heldout_rows),
        "heldout_bytes": sum(len(r["text"].encode("utf-8")) for r in heldout_rows),
    }
    return train_slices, heldout_rows, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build balanced deduplicated STEM corpus from release shards")
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seen_prefixes: set[str] = set()
    all_slices: list[bytes] = []
    all_heldout: list[dict[str, Any]] = []
    domain_stats: list[dict[str, Any]] = []

    for book_id, (domain, rels, mb, ho_n) in enumerate(DOMAIN_PLAN, start=1):
        target_b = int(mb * 1024 * 1024)
        print(f"[stem-corpus] scanning {domain} (target {mb:.0f} MB train, {ho_n} held-out)...", flush=True)
        slices, ho_rows, st = collect_domain(args.raw_root, domain, rels, target_b, ho_n, seen_prefixes, rng)
        for r in ho_rows:
            r["book_id"] = book_id
        all_slices.extend(slices)
        all_heldout.extend(ho_rows)
        domain_stats.append(st)
        print(
            f"[stem-corpus]   {domain}: train={st['train_mb']:.2f} MB ({st['train_slices']} slices) "
            f"heldout={st['heldout_chapters']} ch ({st['heldout_bytes']} B) "
            f"dups={st['docs_skipped_dup']} short={st['docs_skipped_short']}",
            flush=True,
        )

    rng.shuffle(all_slices)
    train_path = args.out_dir / "train_stem.md"
    total_train_bytes = 0
    with train_path.open("wb") as out:
        for seg in all_slices:
            out.write(seg)
            total_train_bytes += len(seg)

    ho_path = args.out_dir / "heldout_stem.jsonl"
    with ho_path.open("w", encoding="utf-8") as out:
        for r in all_heldout:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "seed": args.seed,
        "train_path": str(train_path),
        "train_bytes": total_train_bytes,
        "train_mb": round(total_train_bytes / (1024 * 1024), 2),
        "heldout_path": str(ho_path),
        "heldout_chapters": len(all_heldout),
        "heldout_bytes": sum(s["heldout_bytes"] for s in domain_stats),
        "domains": domain_stats,
    }
    stats_path = args.out_dir / "corpus_stats.json"
    stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stem-corpus] DONE train={summary['train_mb']:.2f} MB heldout={summary['heldout_chapters']} ch "
        f"({summary['heldout_bytes']} B) -> {args.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
