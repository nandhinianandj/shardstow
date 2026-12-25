"""Classical baseline codecs: zstd -19 (solid, chunked, trained dict) and xz -9e."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import zstandard as zstd


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 == 1 else (s[m - 1] + s[m]) / 2.0


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(0.95 * len(s) + 0.9999) - 1))
    return s[idx]


def bench_zstd_solid(corpus_path: Path, work_dir: Path, raw_bytes: int, raw_sha256: str) -> dict[str, Any]:
    out = work_dir / f"{corpus_path.stem}.zst19"
    dec = work_dir / f"{corpus_path.stem}.zst19.dec"
    t0 = time.perf_counter()
    subprocess.run(["zstd", "-19", "-T1", "-f", "-q", "-o", str(out), str(corpus_path)], check=True)
    enc_sec = time.perf_counter() - t0
    comp_bytes = out.stat().st_size

    subprocess.run(["zstd", "-d", "-f", "-q", "-o", str(dec), str(out)], check=True)
    ok = sha256_file(dec) == raw_sha256
    dec.unlink(missing_ok=True)
    out.unlink(missing_ok=True)

    return {
        "codec": "zstd-19",
        "frame_mode": "solid_100mb",
        "raw_bytes": raw_bytes,
        "data_bytes": comp_bytes,
        "model_bytes": 0,
        "gpu_encode_min_per_100mb": None,
        "peak_vram_mb": None,
        "cpu_encode_sec_per_100mb": enc_sec * (100_000_000 / raw_bytes),
        "chapter_20kb_cpu_decode_ms_median": None,
        "chapter_20kb_cpu_decode_ms_p95": None,
        "decode_threads": 1,
        "roundtrip_sha256_ok": ok,
        "notes": "system zstd -19 -T1 solid frame",
    }


def bench_zstd_chunked(
    corpus_path: Path,
    chapters: list[dict[str, Any]],
    chunk_size: int = 20_480,
    use_dict: bool = False,
) -> dict[str, Any]:
    """Compress corpus as independent 20 KB frames via libzstd (optional trained dict)."""
    raw_bytes = corpus_path.stat().st_size
    dict_bytes = 0
    zdict = None
    dict_train_sec = 0.0

    # Sample up to 2,000 slices evenly across corpus for dictionary training
    if use_dict:
        samples: list[bytes] = []
        n_samples = min(1000, max(100, raw_bytes // chunk_size // 4))
        step = max(chunk_size, raw_bytes // n_samples)
        with corpus_path.open("rb") as f:
            pos = 0
            while pos + chunk_size <= raw_bytes and len(samples) < n_samples:
                f.seek(pos)
                samples.append(f.read(chunk_size))
                pos += step
        t_dict = time.perf_counter()
        zdict = zstd.train_dictionary(112 * 1024, samples)
        dict_train_sec = time.perf_counter() - t_dict
        dict_bytes = len(zdict.as_bytes())

    cctx = zstd.ZstdCompressor(level=19, dict_data=zdict, threads=1)
    dctx = zstd.ZstdDecompressor(dict_data=zdict)

    total_comp = 0
    enc_sec = 0.0
    ok_all = True
    with corpus_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            t0 = time.perf_counter()
            comp = cctx.compress(chunk)
            enc_sec += time.perf_counter() - t0
            total_comp += len(comp)

    # Benchmark random-access 20 KB chapter CPU decode (5 reps per chapter)
    decode_ms: list[float] = []
    with corpus_path.open("rb") as f:
        for ch in chapters:
            f.seek(ch["offset"])
            plain = f.read(ch["length"])
            comp = cctx.compress(plain)
            # warm once
            out = dctx.decompress(comp, max_output_size=len(plain))
            if sha256_bytes(out) != ch["sha256"]:
                ok_all = False
            for _ in range(5):
                t0 = time.perf_counter()
                out = dctx.decompress(comp, max_output_size=len(plain))
                decode_ms.append((time.perf_counter() - t0) * 1000.0)
                if len(out) != len(plain):
                    ok_all = False

    label = "zstd-19-dict" if use_dict else "zstd-19"
    note = f"20KB independent frames; zstd {zstd.ZSTD_VERSION}"
    if use_dict:
        note += f"; dict={dict_bytes}B trained in {dict_train_sec:.2f}s"
    return {
        "codec": label,
        "frame_mode": "chunked_20kb",
        "raw_bytes": raw_bytes,
        "data_bytes": total_comp,
        "model_bytes": dict_bytes,
        "gpu_encode_min_per_100mb": None,
        "peak_vram_mb": None,
        "cpu_encode_sec_per_100mb": enc_sec * (100_000_000 / raw_bytes),
        "chapter_20kb_cpu_decode_ms_median": _median(decode_ms),
        "chapter_20kb_cpu_decode_ms_p95": _p95(decode_ms),
        "decode_threads": 1,
        "roundtrip_sha256_ok": ok_all,
        "notes": note,
    }


def bench_xz_solid(corpus_path: Path, work_dir: Path, raw_bytes: int, raw_sha256: str) -> dict[str, Any]:
    out = work_dir / f"{corpus_path.stem}.xz9e"
    dec = work_dir / f"{corpus_path.stem}.xz9e.dec"
    t0 = time.perf_counter()
    with corpus_path.open("rb") as fin, out.open("wb") as fout:
        subprocess.run(["xz", "-9e", "-T1", "-c"], stdin=fin, stdout=fout, check=True)
    enc_sec = time.perf_counter() - t0
    comp_bytes = out.stat().st_size

    with out.open("rb") as fin, dec.open("wb") as fout:
        subprocess.run(["xz", "-d", "-T1", "-c"], stdin=fin, stdout=fout, check=True)
    ok = sha256_file(dec) == raw_sha256
    dec.unlink(missing_ok=True)
    out.unlink(missing_ok=True)

    return {
        "codec": "xz-9e",
        "frame_mode": "solid_100mb",
        "raw_bytes": raw_bytes,
        "data_bytes": comp_bytes,
        "model_bytes": 0,
        "gpu_encode_min_per_100mb": None,
        "peak_vram_mb": None,
        "cpu_encode_sec_per_100mb": enc_sec * (100_000_000 / raw_bytes),
        "chapter_20kb_cpu_decode_ms_median": None,
        "chapter_20kb_cpu_decode_ms_p95": None,
        "decode_threads": 1,
        "roundtrip_sha256_ok": ok,
        "notes": "system xz -9e -T1 solid frame",
    }


def bench_xz_chunked(
    corpus_path: Path,
    chapters: list[dict[str, Any]],
    chunk_size: int = 20_480,
) -> dict[str, Any]:
    """Use Python lzma (liblzma) for fast in-process 20 KB frame benchmarking without fork overhead."""
    import lzma

    raw_bytes = corpus_path.stat().st_size
    preset = 9 | lzma.PRESET_EXTREME
    total_comp = 0
    enc_sec = 0.0
    ok_all = True

    with corpus_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            t0 = time.perf_counter()
            comp = lzma.compress(chunk, format=lzma.FORMAT_XZ, preset=preset)
            enc_sec += time.perf_counter() - t0
            total_comp += len(comp)

    decode_ms: list[float] = []
    with corpus_path.open("rb") as f:
        for ch in chapters:
            f.seek(ch["offset"])
            plain = f.read(ch["length"])
            comp = lzma.compress(plain, format=lzma.FORMAT_XZ, preset=preset)
            out = lzma.decompress(comp, format=lzma.FORMAT_XZ)
            if sha256_bytes(out) != ch["sha256"]:
                ok_all = False
            for _ in range(5):
                t0 = time.perf_counter()
                out = lzma.decompress(comp, format=lzma.FORMAT_XZ)
                decode_ms.append((time.perf_counter() - t0) * 1000.0)
                if len(out) != len(plain):
                    ok_all = False

    return {
        "codec": "xz-9e",
        "frame_mode": "chunked_20kb",
        "raw_bytes": raw_bytes,
        "data_bytes": total_comp,
        "model_bytes": 0,
        "gpu_encode_min_per_100mb": None,
        "peak_vram_mb": None,
        "cpu_encode_sec_per_100mb": enc_sec * (100_000_000 / raw_bytes),
        "chapter_20kb_cpu_decode_ms_median": _median(decode_ms),
        "chapter_20kb_cpu_decode_ms_p95": _p95(decode_ms),
        "decode_threads": 1,
        "roundtrip_sha256_ok": ok_all,
        "notes": "20KB independent frames via liblzma preset=9|EXTREME",
    }
