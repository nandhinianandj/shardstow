"""robtacconelli/Nacrith-GPU (SmolLM2-135M + CDF-24 + N-gram skip) adapter for Gate 0.

Actual v1.1 Nacrith-GPU requires `llama-cpp-python` and a GGUF file (`smollm2-135m-f16.gguf` or
`smollm2-135m-f32.gguf`). Measures GPU encode on a calibrated slice (default 50 KB) and CPU 20 KB
chapter decode by loading the same GGUF with `n_gpu_layers=0`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any


def _find_gguf(nacrith_dir: Path, cache_dir: Path | None) -> Path | None:
    search_dirs = [nacrith_dir]
    if cache_dir:
        search_dirs.append(cache_dir / "nacrith")
    names = ["smollm2-135m-f32.gguf", "smollm2-135m-f16.gguf", "smollm2-135m.gguf"]
    for d in search_dirs:
        for n in names:
            p = d / n
            if p.is_file():
                return p
    return None


def bench_nacrith(
    nacrith_dir: Path,
    corpus_path: Path,
    chapters: list[dict[str, Any]],
    sample_bytes: int = 51_200,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    raw_bytes = corpus_path.stat().st_size
    gguf = _find_gguf(nacrith_dir, cache_dir)
    if gguf is None:
        return {
            "codec": "nacrith-135m",
            "frame_mode": f"sample_{sample_bytes // 1024}kb",
            "raw_bytes": raw_bytes,
            "data_bytes": None,
            "model_bytes": None,
            "gpu_encode_min_per_100mb": None,
            "peak_vram_mb": None,
            "cpu_encode_sec_per_100mb": None,
            "chapter_20kb_cpu_decode_ms_median": None,
            "chapter_20kb_cpu_decode_ms_p95": None,
            "decode_threads": None,
            "roundtrip_sha256_ok": False,
            "notes": "SKIPPED: smollm2-135m GGUF model not found in bench/vendor/Nacrith-GPU or bench/.cache/nacrith",
        }

    script = textwrap.dedent(
        f"""
        import hashlib, json, os, subprocess, sys, threading, time
        from pathlib import Path
        sys.path.insert(0, {str(nacrith_dir)!r})

        try:
            import llama_cpp  # noqa: F401
        except ImportError as exc:
            print("RESULT_JSON:" + json.dumps({{"error": f"llama_cpp missing: {{exc}}"}}))
            raise SystemExit(0)

        from compressor import NeuralCompressor
        from model_wrapper import ModelWrapper

        gguf = {str(gguf)!r}
        tok_bytes = sum(
            p.stat().st_size
            for p in (Path({str(nacrith_dir)!r}) / "tokenizer").glob("*")
            if p.is_file()
        )
        model_bytes = Path(gguf).stat().st_size + tok_bytes

        # Poll nvidia-smi peak VRAM in background while compressing on GPU
        peak_vram = [0.0]
        stop_ev = threading.Event()
        def _poll_vram():
            while not stop_ev.is_set():
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        text=True,
                    ).strip().splitlines()[0]
                    peak_vram[0] = max(peak_vram[0], float(out))
                except Exception:
                    pass
                time.sleep(0.25)

        t = threading.Thread(target=_poll_vram, daemon=True)
        t.start()

        # Sample UTF-8 text safely (back up at most 4 bytes for valid UTF-8)
        raw_full = Path({str(corpus_path)!r}).read_bytes()[:{sample_bytes}]
        while raw_full:
            try:
                text = raw_full.decode("utf-8")
                break
            except UnicodeDecodeError:
                raw_full = raw_full[:-1]

        def _new_nc(model_obj):
            return NeuralCompressor(model=model_obj, verbose=False)

        gpu_model = ModelWrapper(gguf_path=gguf, verbose=False)
        comp_gpu = _new_nc(gpu_model)
        t0 = time.perf_counter()
        n_tokens, n_bits, blob = comp_gpu._compress_text_to_stream(text)
        enc_sec = time.perf_counter() - t0

        # Independent GPU roundtrip check on slice
        gpu_model.reset_cache()
        comp_gpu_dec = _new_nc(gpu_model)
        dec_gpu = comp_gpu_dec._decompress_text_stream(blob, n_tokens)
        ok_gpu = (dec_gpu == text)

        # Build independent chapter0 blob for CPU decode test
        with open({str(corpus_path)!r}, "rb") as f:
            f.seek({chapters[0]['offset']})
            ch0_raw = f.read({chapters[0]['length']})
        ch0_text = ch0_raw.decode("utf-8", errors="ignore")
        gpu_model.reset_cache()
        comp_gpu_ch = _new_nc(gpu_model)
        ch0_tok, ch0_bits, ch0_blob = comp_gpu_ch._compress_text_to_stream(ch0_text)

        stop_ev.set()
        t.join(timeout=2)
        del comp_gpu, comp_gpu_dec, comp_gpu_ch, gpu_model

        # Measure CPU 20 KB chapter decode by forcing n_gpu_layers=0
        orig_llama = __import__("model_wrapper").Llama
        class CpuLlama(orig_llama):
            def __init__(self, *args, **kwargs):
                kwargs["n_gpu_layers"] = 0
                super().__init__(*args, **kwargs)
        __import__("model_wrapper").Llama = CpuLlama

        cpu_model = ModelWrapper(gguf_path=gguf, verbose=False)
        comp_cpu = _new_nc(cpu_model)
        td = time.perf_counter()
        ch0_dec = comp_cpu._decompress_text_stream(ch0_blob, ch0_tok)
        cpu_dec_ms = (time.perf_counter() - td) * 1000.0
        ok_cpu = (ch0_dec == ch0_text)

        print("RESULT_JSON:" + json.dumps({{
            "ok": ok_gpu and ok_cpu,
            "model_bytes": model_bytes,
            "sample_raw": len(text.encode("utf-8")),
            "sample_comp": len(blob),
            "enc_sec": enc_sec,
            "peak_vram_mb": peak_vram[0],
            "ch0_raw": len(ch0_text.encode("utf-8")),
            "ch0_comp": len(ch0_blob),
            "cpu_dec_ms": cpu_dec_ms,
        }}))
        """
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        return {
            "codec": f"nacrith-135m ({gguf.name})",
            "frame_mode": f"sample_{sample_bytes // 1024}kb",
            "raw_bytes": raw_bytes,
            "data_bytes": None,
            "model_bytes": gguf.stat().st_size,
            "gpu_encode_min_per_100mb": None,
            "peak_vram_mb": None,
            "cpu_encode_sec_per_100mb": None,
            "chapter_20kb_cpu_decode_ms_median": None,
            "chapter_20kb_cpu_decode_ms_p95": None,
            "decode_threads": None,
            "roundtrip_sha256_ok": False,
            "notes": "Timed out (>900s)",
        }

    res = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            res = json.loads(line[len("RESULT_JSON:"):])

    if res is None or "error" in res:
        msg = res["error"] if res and "error" in res else (proc.stderr or proc.stdout)[-400:].strip()
        return {
            "codec": f"nacrith-135m ({gguf.name})",
            "frame_mode": f"sample_{sample_bytes // 1024}kb",
            "raw_bytes": raw_bytes,
            "data_bytes": None,
            "model_bytes": gguf.stat().st_size,
            "gpu_encode_min_per_100mb": None,
            "peak_vram_mb": None,
            "cpu_encode_sec_per_100mb": None,
            "chapter_20kb_cpu_decode_ms_median": None,
            "chapter_20kb_cpu_decode_ms_p95": None,
            "decode_threads": None,
            "roundtrip_sha256_ok": False,
            "notes": f"Run failed (rc={proc.returncode}): {msg}",
        }

    scaled_data = int(round(res["sample_comp"] * (100_000_000 / res["sample_raw"])))
    gpu_min_100mb = (res["enc_sec"] / 60.0) * (100_000_000 / res["sample_raw"])
    ch0_bpb = (res["ch0_comp"] * 8.0) / max(1, res["ch0_raw"])
    return {
        "codec": f"nacrith-135m ({gguf.name})",
        "frame_mode": f"sample_{sample_bytes // 1024}kb_extrap",
        "raw_bytes": 100_000_000,
        "data_bytes": scaled_data,
        "model_bytes": res["model_bytes"],
        "gpu_encode_min_per_100mb": gpu_min_100mb,
        "peak_vram_mb": res["peak_vram_mb"],
        "cpu_encode_sec_per_100mb": None,
        "chapter_20kb_cpu_decode_ms_median": res["cpu_dec_ms"],
        "chapter_20kb_cpu_decode_ms_p95": res["cpu_dec_ms"],
        "decode_threads": os.cpu_count(),
        "roundtrip_sha256_ok": bool(res["ok"]),
        "notes": (
            f"EXTRAPOLATED from {res['sample_raw']}B->{res['sample_comp']}B slice; "
            f"ch0={res['ch0_raw']}B->{res['ch0_comp']}B ({ch0_bpb:.3f} bpb), "
            f"peak_vram=nvidia-smi total GPU used"
        ),
    }
