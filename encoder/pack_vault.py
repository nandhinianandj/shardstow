#!/usr/bin/env python3
"""Pack canonical chapters.jsonl into NLB1 24-byte framed vault.nlib + catalog_seed.json.

Supports:
  --codec zstd-dict   (Gate 1 baseline; trains 112 KiB dict when >= 8 chapters, sets manifest_id)
  --codec fot-zstd    (codec_id=2; avocardio/fot transform + zstd, bundles cl100k_base.{vocab,table})
  --codec raw         (codec_id=0, for smoke tests)
  --codec ilogs-qwen3 (Gate 2 hook; requires exported integer model weights in --model-dir)
  --codec hybrid      (per-frame min of PLM1, zstd-dict, and optional fot-zstd with --with-fot)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any

import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FOT_BIN = REPO_ROOT / "bench/vendor/fot/fot"
DEFAULT_FOT_VOCAB = REPO_ROOT / "bench/vendor/fot/vocab/cl100k_base.vocab"
DEFAULT_FOT_TABLE = REPO_ROOT / "bench/vendor/fot/vocab/cl100k_base.table"

FRAME_MAGIC = b"NLB1"
CODEC_IDS = {
    "raw": 0,
    "zstd-dict": 1,
    "fot-zstd": 2,
    "ilogs-qwen3": 3,
    "nacrith-135m": 4,
    "hybrid": 3,
}


def manifest_id_from_bytes(data: bytes) -> int:
    digest = hashlib.sha256(data).digest()
    return struct.unpack("<Q", digest[:8])[0]


def pack_nlb1_frame(codec_id: int, flags: int, manifest_id: int, raw: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    header = struct.pack("<4sBBQIIH", FRAME_MAGIC, codec_id, flags, manifest_id, len(raw), crc, 0)
    assert len(header) == 24
    return header + payload


def strip_fotc_header(blob: bytes) -> bytes:
    if len(blob) < 8 or blob[:4] != b"FOTC":
        raise RuntimeError("fot CLI did not emit a valid FOTC header")
    codec = blob[4]
    transformed = blob[6]
    if codec != 0 or transformed != 1:
        raise RuntimeError(f"unexpected FOTC flags: codec={codec} transformed={transformed}")
    pos = 7
    raw_len = 0
    shift = 0
    while True:
        if pos >= len(blob) or shift > 63:
            raise RuntimeError("corrupt FOTC varint")
        b = blob[pos]
        pos += 1
        raw_len |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    fot1 = blob[pos:]
    if len(fot1) != raw_len or fot1[:4] != b"FOT1":
        raise RuntimeError(f"invalid FOT1 payload inside FOTC (len={len(fot1)} expected={raw_len})")
    return fot1


def make_fot_zstd_encoder(
    fot_bin: Path, vocab_path: Path, table_path: Path | None, zstd_level: int
) -> tuple[int, Any, list[tuple[str, bytes]]]:
    if not fot_bin.exists():
        raise FileNotFoundError(f"fot binary not found: {fot_bin} (run bench/setup_codecs.sh)")
    if not vocab_path.exists():
        raise FileNotFoundError(f"fot vocab not found: {vocab_path}")
    vocab_bytes = vocab_path.read_bytes()
    assets: list[tuple[str, bytes]] = [(vocab_path.name, vocab_bytes)]
    combined = vocab_bytes
    cmd = [str(fot_bin), "enc", "-j", "1", "-c", "none", "-q", "-v", str(vocab_path)]
    if table_path is not None and table_path.exists():
        table_bytes = table_path.read_bytes()
        assets.append((table_path.name, table_bytes))
        combined = vocab_bytes + table_bytes
        cmd.extend(["-T", str(table_path)])
    cmd.extend(["-", "-"])
    fot_manifest_id = manifest_id_from_bytes(combined)
    cctx = zstd.ZstdCompressor(level=zstd_level, threads=1)

    def encode_fot(b: bytes) -> bytes:
        proc = subprocess.run(cmd, input=b, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"fot enc failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
        fot1 = strip_fotc_header(proc.stdout)
        return cctx.compress(fot1)

    return fot_manifest_id, encode_fot, assets


def write_assets(out_dir: Path, assets: list[tuple[str, bytes]]) -> None:
    for name, data in assets:
        (out_dir / name).write_bytes(data)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack chapters.jsonl -> vault.nlib + catalog_seed.json")
    ap.add_argument("--chapters", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--codec", choices=list(CODEC_IDS.keys()), default="zstd-dict")
    ap.add_argument("--zstd-level", type=int, default=19)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--with-fot", action="store_true", help="Enable fot-zstd fallback in --codec hybrid")
    ap.add_argument("--fot-bin", type=Path, default=DEFAULT_FOT_BIN)
    ap.add_argument("--fot-vocab", type=Path, default=DEFAULT_FOT_VOCAB)
    ap.add_argument("--fot-table", type=Path, default=DEFAULT_FOT_TABLE)
    ap.add_argument("--batch-chunks", type=int, default=8, help="GPU chunk batch size for batched PLM1/PLM2 packing")
    ap.add_argument("--cdf-workers", type=int, default=8, help="CPU threads for C11 fast_cdf arithmetic coding")
    ap.add_argument("--zstd-gate-bpb", type=float, default=0.0, help="Only test zstd-dict/fot fallback if PLM bpb > gate (0 = always test)")
    ap.add_argument("--record-eval", type=str, default=None, help="Record measured bpb into encoder/models_registry.json under this section key")
    ap.add_argument("--legacy-pack", action="store_true", help="Use single-chunk pure-Python reference packer")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = [
        json.loads(line) for line in args.chapters.read_text("utf-8").splitlines() if line.strip()
    ]
    if not rows:
        raise RuntimeError(f"no chapters in {args.chapters}")

    codec_id = CODEC_IDS[args.codec]
    manifest_id = 0
    zdict = None
    fallback_counts = {"ilogs-qwen3": 0, "fot-zstd": 0, "zstd-dict": 0, "raw": 0}
    fot_assets_to_write: list[tuple[str, bytes]] = []

    precomputed_frames: list[tuple[int, int, bytes]] | None = None
    if args.codec == "zstd-dict":
        samples = [r["text"].encode("utf-8") for r in rows[:2000]]
        if len(samples) >= 8 and sum(len(s) for s in samples) >= 32 * 1024:
            zdict = zstd.train_dictionary(112 * 1024, samples)
            dict_bytes = zdict.as_bytes()
            (args.out_dir / "zstd.dict").write_bytes(dict_bytes)
            manifest_id = manifest_id_from_bytes(dict_bytes)
        cctx = zstd.ZstdCompressor(level=args.zstd_level, dict_data=zdict, threads=1)
        encode_fn = lambda b: (codec_id, manifest_id, cctx.compress(b))
    elif args.codec == "fot-zstd":
        manifest_id, fot_encode, fot_assets = make_fot_zstd_encoder(
            args.fot_bin, args.fot_vocab, args.fot_table, args.zstd_level
        )
        write_assets(args.out_dir, fot_assets)
        encode_fn = lambda b: (codec_id, manifest_id, fot_encode(b))
    elif args.codec == "raw":
        encode_fn = lambda b: (codec_id, manifest_id, b)
    elif args.codec in ("ilogs-qwen3", "hybrid"):
        if not args.model_dir:
            raise ValueError(f"--model-dir is required for --codec {args.codec}")
        from tokenizers import Tokenizer
        from plm_codec import PlmBatchedEncoder, load_plm1

        manifest_bytes = (args.model_dir / "model_manifest.json").read_bytes()
        plm_manifest_id = manifest_id_from_bytes(manifest_bytes)
        manifest_id = plm_manifest_id
        cfg, tensors = load_plm1(args.model_dir / "model.bin")
        tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
        runner = PlmBatchedEncoder(cfg, tensors, device=args.device)
        stats = {"tokens": 0, "skipped": 0}

        zstd_cctx = None
        zstd_manifest_id = 0
        fot_encode = None
        fot_manifest_id = 0
        if args.codec == "hybrid":
            samples = [r["text"].encode("utf-8") for r in rows[:2000]]
            if len(samples) >= 8 and sum(len(s) for s in samples) >= 32 * 1024:
                zdict = zstd.train_dictionary(112 * 1024, samples)
                dict_bytes = zdict.as_bytes()
                (args.out_dir / "zstd.dict").write_bytes(dict_bytes)
                zstd_manifest_id = manifest_id_from_bytes(dict_bytes)
            zstd_cctx = zstd.ZstdCompressor(level=args.zstd_level, dict_data=zdict, threads=1)
            if args.with_fot:
                fot_manifest_id, fot_encode, fot_assets_to_write = make_fot_zstd_encoder(
                    args.fot_bin, args.fot_vocab, args.fot_table, args.zstd_level
                )

        def pick_best(b: bytes, plm_payload: bytes) -> tuple[int, int, bytes]:
            best_cid, best_mid, best_payload = 3, plm_manifest_id, plm_payload
            plm_bpb = (len(plm_payload) * 8.0) / max(1, len(b))
            check_fallback = (args.zstd_gate_bpb <= 0.0) or (plm_bpb > args.zstd_gate_bpb)
            if check_fallback and zstd_cctx is not None:
                z_payload = zstd_cctx.compress(b)
                if len(z_payload) <= len(best_payload):
                    best_cid, best_mid, best_payload = 1, zstd_manifest_id, z_payload
            if check_fallback and fot_encode is not None:
                f_payload = fot_encode(b)
                if len(f_payload) < len(best_payload):
                    best_cid, best_mid, best_payload = 2, fot_manifest_id, f_payload
            if best_cid == 3:
                fallback_counts["ilogs-qwen3"] += 1
            elif best_cid == 2:
                fallback_counts["fot-zstd"] += 1
            else:
                fallback_counts["zstd-dict"] += 1
            return best_cid, best_mid, best_payload

        for fname in ("model.bin", "vocab_bytes.bin", "model_manifest.json"):
            src = args.model_dir / fname
            dst = args.out_dir / fname
            if src.resolve() != dst.resolve():
                dst.write_bytes(src.read_bytes())

        if not args.legacy_pack:
            raw_list = [r["text"].encode("utf-8") for r in rows]
            tok_encs = tok.encode_batch([r["text"] for r in rows])
            chapters_tokens = [e.ids for e in tok_encs]
            stats["tokens"] = sum(len(t) for t in chapters_tokens)
            plm_results = runner.encode_chapters_batch(
                chapters_tokens,
                bos_id=0,
                batch_chunks=args.batch_chunks,
                workers=args.cdf_workers,
            )
            precomputed_frames = []
            for raw_b, (plm_payload, sk) in zip(raw_list, plm_results):
                stats["skipped"] += sk
                precomputed_frames.append(pick_best(raw_b, plm_payload))
            encode_fn = lambda _b: (0, 0, b"")  # unused when precomputed_frames is set
        else:
            def encode_plm(b: bytes) -> tuple[int, int, bytes]:
                text = b.decode("utf-8")
                tids = tok.encode(text).ids
                payload, sk = runner.encode_tokens(tids, bos_id=0)
                stats["tokens"] += len(tids)
                stats["skipped"] += sk
                return pick_best(b, payload)
            encode_fn = encode_plm
    else:
        raise NotImplementedError(
            f"GPU batched packing for '{args.codec}' requires trained integer weights in --model-dir (Gate 2 step)"
        )

    vault_path = args.out_dir / "vault.nlib"
    books_map: dict[int, dict[str, Any]] = {}
    chapters_out: list[dict[str, Any]] = []
    offset = 0
    raw_total = 0

    with vault_path.open("wb") as vf:
        for idx_r, r in enumerate(rows):
            raw = r["text"].encode("utf-8")
            if precomputed_frames is not None:
                frame_codec_id, frame_manifest_id, payload = precomputed_frames[idx_r]
            else:
                frame_codec_id, frame_manifest_id, payload = encode_fn(raw)
            frame = pack_nlb1_frame(frame_codec_id, 0, frame_manifest_id, raw, payload)
            vf.write(frame)

            bid = int(r["book_id"])
            if bid not in books_map:
                books_map[bid] = {
                    "id": bid,
                    "title": r["book_title"],
                    "author": r.get("author", "Unknown"),
                    "language": r.get("language", "en"),
                    "tags": r.get("tags", []),
                    "chapter_count": 0,
                    "media_refs": [],
                }
            books_map[bid]["chapter_count"] += 1
            chapters_out.append({
                "book_id": bid,
                "chapter_index": int(r["chapter_index"]),
                "title": r["chapter_title"],
                "vault_offset": offset,
                "frame_len": len(frame),
                "raw_len": len(raw),
                "media_refs": [],
            })
            offset += len(frame)
            raw_total += len(raw)

    if fot_assets_to_write and fallback_counts["fot-zstd"] > 0:
        write_assets(args.out_dir, fot_assets_to_write)

    seed = {
        "codec": args.codec,
        "codec_id": codec_id,
        "manifest_id": manifest_id,
        "books": list(books_map.values()),
        "chapters": chapters_out,
    }
    seed_path = args.out_dir / "catalog_seed.json"
    seed_path.write_text(json.dumps(seed, indent=2) + "\n", encoding="utf-8")
    bpb = (offset * 8.0) / max(1, raw_total)
    print(f"[pack_vault] codec={args.codec} frames={len(chapters_out)} raw={raw_total:,}B vault={offset:,}B ({bpb:.4f} bpb)")
    if args.codec in ("ilogs-qwen3", "hybrid"):
        skip_pct = (100.0 * stats["skipped"]) / max(1, stats["tokens"])
        print(f"[pack_vault] tokens={stats['tokens']:,} skipped={stats['skipped']:,} skip={skip_pct:.2f}%")
    if args.codec == "hybrid":
        print(f"[pack_vault] hybrid_split={fallback_counts}")
    if args.record_eval and args.model_dir is not None:
        from model_registry import record_eval
        by_book: dict[int, list[int]] = {}
        for ch_row in chapters_out:
            acc = by_book.setdefault(int(ch_row["book_id"]), [0, 0])
            acc[0] += int(ch_row["raw_len"])
            acc[1] += int(ch_row["frame_len"])
        payload_metrics: dict[str, Any] = {
            "hybrid_bpb" if args.codec == "hybrid" else "plm_only_bpb": round(bpb, 4),
            "by_book_bpb_hybrid" if args.codec == "hybrid" else "by_book_bpb_plm": {
                f"B{bid}": round((fl * 8.0) / max(1, rl), 3) for bid, (rl, fl) in sorted(by_book.items())
            },
        }
        if args.codec == "hybrid":
            payload_metrics["hybrid_split"] = {
                "plm": fallback_counts["ilogs-qwen3"],
                "zstd_dict": fallback_counts["zstd-dict"],
                "fot_zstd": fallback_counts["fot-zstd"],
            }
        record_eval(args.model_dir.name, args.record_eval, payload_metrics)
        print(f"[pack_vault] recorded {args.record_eval} for {args.model_dir.name} in models_registry.json")
    print(f"[pack_vault] Wrote {vault_path} and {seed_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
