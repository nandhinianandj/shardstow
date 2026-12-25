"""avocardio/fot (Frequency-Ordered Tokenization) adapter for Gate 0."""

from __future__ import annotations

import hashlib
import subprocess
import time
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return 0.0 if n == 0 else (s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0)


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(0.95 * len(s) + 0.9999) - 1))]


def fot_model_bytes(fot_dir: Path) -> int:
    vocab = fot_dir / "vocab" / "cl100k_base.vocab"
    table = fot_dir / "vocab" / "cl100k_base.table"
    total = 0
    for p in (vocab, table):
        if p.exists():
            total += p.stat().st_size
    return total


def bench_fot_solid(
    fot_dir: Path,
    corpus_path: Path,
    work_dir: Path,
    raw_bytes: int,
    raw_sha256: str,
    backend: str,
) -> dict[str, Any]:
    """backend in {'zstd:19', 'xz:9e'}."""
    fot_bin = fot_dir / "fot"
    tag = backend.replace(":", "")
    enc_out = work_dir / f"{corpus_path.stem}.fot.{tag}"
    dec_out = work_dir / f"{corpus_path.stem}.fot.{tag}.dec"
    fot_stream = work_dir / f"{corpus_path.stem}.fot.raw"

    t0 = time.perf_counter()
    if backend == "zstd:19":
        subprocess.run(
            [str(fot_bin), "enc", "-j", "1", "-c", "zstd:19", "-q", str(corpus_path), str(enc_out)],
            check=True,
        )
        enc_sec = time.perf_counter() - t0
        comp_bytes = enc_out.stat().st_size
        subprocess.run([str(fot_bin), "dec", "-j", "1", "-q", str(enc_out), str(dec_out)], check=True)
        ok = _sha256_file(dec_out) == raw_sha256
        note = "fot enc -j 1 -c zstd:19 (includes cl100k vocab+table in model_bytes)"
    elif backend == "xz:9e":
        # FOT transform -> xz --lzma2=preset=9e,lc=4,pb=0 (per avocardio/fot README recommendation)
        subprocess.run(
            [str(fot_bin), "enc", "-j", "1", "-c", "none", "-q", str(corpus_path), str(fot_stream)],
            check=True,
        )
        with fot_stream.open("rb") as fin, enc_out.open("wb") as fout:
            subprocess.run(
                ["xz", "-T1", "--lzma2=preset=9e,lc=4,pb=0", "-c"],
                stdin=fin,
                stdout=fout,
                check=True,
            )
        enc_sec = time.perf_counter() - t0
        comp_bytes = enc_out.stat().st_size
        tmp_fot_dec = work_dir / f"{corpus_path.stem}.fot.dec_raw"
        with enc_out.open("rb") as fin, tmp_fot_dec.open("wb") as fout:
            subprocess.run(["xz", "-d", "-T1", "-c"], stdin=fin, stdout=fout, check=True)
        subprocess.run([str(fot_bin), "dec", "-j", "1", "-q", str(tmp_fot_dec), str(dec_out)], check=True)
        ok = _sha256_file(dec_out) == raw_sha256
        tmp_fot_dec.unlink(missing_ok=True)
        fot_stream.unlink(missing_ok=True)
        note = "fot enc -j 1 -c none + xz --lzma2=preset=9e,lc=4,pb=0"
    else:
        raise ValueError(f"unsupported fot backend: {backend}")

    enc_out.unlink(missing_ok=True)
    dec_out.unlink(missing_ok=True)

    return {
        "codec": f"fot+{backend}",
        "frame_mode": "solid_100mb",
        "raw_bytes": raw_bytes,
        "data_bytes": comp_bytes,
        "model_bytes": fot_model_bytes(fot_dir),
        "gpu_encode_min_per_100mb": None,
        "peak_vram_mb": None,
        "cpu_encode_sec_per_100mb": enc_sec * (100_000_000 / raw_bytes),
        "chapter_20kb_cpu_decode_ms_median": None,
        "chapter_20kb_cpu_decode_ms_p95": None,
        "decode_threads": 1,
        "roundtrip_sha256_ok": ok,
        "notes": note,
    }


def bench_fot_chapters(
    fot_dir: Path,
    corpus_path: Path,
    work_dir: Path,
    chapters: list[dict[str, Any]],
    backend: str,
) -> dict[str, Any]:
    """Measure 20 KB chapter encode size + CPU decode latency (CLI wall-clock includes startup)."""
    fot_bin = fot_dir / "fot"
    decode_ms: list[float] = []
    comp_total = 0
    raw_total = 0
    enc_total = 0.0
    ok_all = True

    with corpus_path.open("rb") as f:
        for ch in chapters:
            plain_path = work_dir / "ch_plain.bin"
            enc_path = work_dir / "ch.fot"
            dec_path = work_dir / "ch_dec.bin"
            raw_fot = work_dir / "ch.fot.raw"
            dec_fot = work_dir / "ch_dec.fot.raw"

            f.seek(ch["offset"])
            plain = f.read(ch["length"])
            plain_path.write_bytes(plain)
            raw_total += len(plain)

            t0 = time.perf_counter()
            if backend == "zstd:19":
                subprocess.run(
                    [str(fot_bin), "enc", "-j", "1", "-c", "zstd:19", "-q", str(plain_path), str(enc_path)],
                    check=True,
                )
                enc_total += time.perf_counter() - t0
                comp_total += enc_path.stat().st_size
                for rep in range(3):
                    td = time.perf_counter()
                    subprocess.run([str(fot_bin), "dec", "-j", "1", "-q", str(enc_path), str(dec_path)], check=True)
                    decode_ms.append((time.perf_counter() - td) * 1000.0)
                    if rep == 0 and _sha256_bytes(dec_path.read_bytes()) != ch["sha256"]:
                        ok_all = False
            elif backend == "xz:9e":
                subprocess.run(
                    [str(fot_bin), "enc", "-j", "1", "-c", "none", "-q", str(plain_path), str(raw_fot)],
                    check=True,
                )
                with raw_fot.open("rb") as fin, enc_path.open("wb") as fout:
                    subprocess.run(["xz", "-T1", "--lzma2=preset=9e,lc=4,pb=0", "-c"], stdin=fin, stdout=fout, check=True)
                enc_total += time.perf_counter() - t0
                comp_total += enc_path.stat().st_size
                for rep in range(3):
                    td = time.perf_counter()
                    with enc_path.open("rb") as fin, dec_fot.open("wb") as fout:
                        subprocess.run(["xz", "-d", "-T1", "-c"], stdin=fin, stdout=fout, check=True)
                    subprocess.run([str(fot_bin), "dec", "-j", "1", "-q", str(dec_fot), str(dec_path)], check=True)
                    decode_ms.append((time.perf_counter() - td) * 1000.0)
                    if rep == 0 and _sha256_bytes(dec_path.read_bytes()) != ch["sha256"]:
                        ok_all = False
            else:
                raise ValueError(f"unsupported fot backend: {backend}")

            for p in (plain_path, enc_path, dec_path, raw_fot, dec_fot):
                p.unlink(missing_ok=True)

    # Scale total compressed size linearly from 20 chapters (~409.6 KB) to full 100 MB corpus
    scaled_data = int(round(comp_total * (100_000_000 / raw_total)))
    return {
        "codec": f"fot+{backend}",
        "frame_mode": "chunked_20kb_sample20",
        "raw_bytes": 100_000_000,
        "data_bytes": scaled_data,
        "model_bytes": fot_model_bytes(fot_dir),
        "gpu_encode_min_per_100mb": None,
        "peak_vram_mb": None,
        "cpu_encode_sec_per_100mb": enc_total * (100_000_000 / raw_total),
        "chapter_20kb_cpu_decode_ms_median": _median(decode_ms),
        "chapter_20kb_cpu_decode_ms_p95": _p95(decode_ms),
        "decode_threads": 1,
        "roundtrip_sha256_ok": ok_all,
        "notes": f"sampled 20x20KB chapters (raw={raw_total}B->comp={comp_total}B, CLI cold vocab load per call)",
    }
