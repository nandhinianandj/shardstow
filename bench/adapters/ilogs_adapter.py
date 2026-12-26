"""voyage-ai/ilogs adapter for Gate 0.

Measures:
- model_bytes (integer weights + tokenizer + pairs directory on disk)
- GPU encode speed & peak VRAM when PyTorch CUDA initializes cleanly (overrides MIN_FREE_GB=12
  to 2.0 with ILOGS_GPU_GB=3.0 for 6 GiB RTX 4050; archive bytes are invariant to kv_gb)
- Exact integer CPU engine fallback (`ILOGS_DEVICE=cpu`) when CUDA driver/wheel mismatch occurs
- Real 20 KB chapter encode ratio & CPU decode latency on Ryzen 9 8945HS
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any


def _run_subprocess(code: str, env: dict[str, str], timeout: int = 1200) -> tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return 0.0 if n == 0 else (s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0)


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(0.95 * len(s) + 0.9999) - 1))]


def bench_ilogs(
    corpus_path: Path,
    chapters: list[dict[str, Any]],
    sample_bytes: int = 102_400,
    max_decode_chapters: int = 3,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    raw_bytes = corpus_path.stat().st_size
    env = os.environ.copy()
    if cache_dir:
        env["ILOGS_HOME"] = str(cache_dir / "ilogs")
        env["HF_HOME"] = str(cache_dir / "hf")

    # Probe whether PyTorch CUDA can initialize on this driver
    cuda_probe_rc, cuda_out, cuda_err = _run_subprocess(
        "import torch; print(torch.cuda.is_available(), torch.cuda.mem_get_info())",
        env,
        timeout=60,
    )
    use_cuda = cuda_probe_rc == 0 and cuda_out.strip().startswith("True")
    cuda_skip_reason = "" if use_cuda else (cuda_err or cuda_out).strip().splitlines()[-1][:200]

    gpu_res = None
    if use_cuda:
        gpu_script = textwrap.dedent(
            f"""
            import hashlib, json, os, time
            from pathlib import Path
            import torch
            import ilogs
            from ilogs import api

            api.MIN_FREE_GB = 2.0
            os.environ["ILOGS_GPU_GB"] = "3.0"
            os.environ["ILOGS_DEVICE"] = "cuda"

            m, imodel, pairs = api._paths(api.DEFAULT_CODER)
            model_bytes = imodel.stat().st_size + (m / "tokenizer.json").stat().st_size
            if pairs and pairs.exists():
                for p in pairs.rglob("*"):
                    if p.is_file():
                        model_bytes += p.stat().st_size

            raw = Path({str(corpus_path)!r}).read_bytes()[:{sample_bytes}]
            t_load = time.perf_counter()
            _ = ilogs.compress(b"Warmup prose for shardstow Gate 0 benchmark. " * 20)
            load_sec = time.perf_counter() - t_load

            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            blob = ilogs.compress(raw)
            enc_sec = time.perf_counter() - t0
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

            dec = ilogs.decompress(blob)
            ok = (hashlib.sha256(dec).hexdigest() == hashlib.sha256(raw).hexdigest())

            # Measure exact 20 KB chapters on GPU too for ratio comparison
            ch_raw_tot = 0
            ch_comp_tot = 0
            ch_ok = True
            with open({str(corpus_path)!r}, "rb") as f:
                for ch in {json.dumps(chapters[:max_decode_chapters])}:
                    f.seek(ch["offset"])
                    plain = f.read(ch["length"])
                    cb = ilogs.compress(plain)
                    ch_raw_tot += len(plain)
                    ch_comp_tot += len(cb)
                    if hashlib.sha256(ilogs.decompress(cb)).hexdigest() != ch["sha256"]:
                        ch_ok = False

            print("RESULT_JSON:" + json.dumps({{
                "ok": ok and ch_ok,
                "model_bytes": model_bytes,
                "load_sec": load_sec,
                "sample_raw": len(raw),
                "sample_comp": len(blob),
                "enc_sec": enc_sec,
                "peak_vram_mb": peak_vram_mb,
                "ch_raw_tot": ch_raw_tot,
                "ch_comp_tot": ch_comp_tot,
            }}))
            """
        )
        rc, stdout, stderr = _run_subprocess(gpu_script, env=env, timeout=1200)
        for line in stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                gpu_res = json.loads(line[len("RESULT_JSON:"):])
        if gpu_res is None:
            cuda_skip_reason = f"GPU run failed (rc={rc}): {(stderr or stdout)[-240:].strip()}"

    # Run exact integer CPU engine for 20 KB chapter encode/decode timing (always runs!)
    cpu_script = textwrap.dedent(
        f"""
        import hashlib, json, os, time
        import ilogs
        from ilogs import api

        api.MIN_FREE_GB = 2.0
        os.environ["ILOGS_DEVICE"] = "cpu"
        m, imodel, pairs = api._paths(api.DEFAULT_CODER)
        model_bytes = imodel.stat().st_size + (m / "tokenizer.json").stat().st_size
        if pairs and pairs.exists():
            for p in pairs.rglob("*"):
                if p.is_file():
                    model_bytes += p.stat().st_size

        # Warm load (compiles cpu_kern.c and runs cached selfcheck once)
        _ = ilogs.compress(b"Warmup prose for shardstow Gate 0 CPU benchmark. " * 20)

        chapters = {json.dumps(chapters[:max_decode_chapters])}
        ch_raw_tot = 0
        ch_comp_tot = 0
        enc_secs = []
        dec_ms = []
        ch_info = []
        ok_all = True
        with open({str(corpus_path)!r}, "rb") as f:
            for ch in chapters:
                f.seek(ch["offset"])
                plain = f.read(ch["length"])
                t0 = time.perf_counter()
                cb = ilogs.compress(plain)
                enc_secs.append(time.perf_counter() - t0)
                td = time.perf_counter()
                out = ilogs.decompress(cb)
                dec_ms.append((time.perf_counter() - td) * 1000.0)
                ch_raw_tot += len(plain)
                ch_comp_tot += len(cb)
                ch_info.append(api.info(cb).get("model"))
                if hashlib.sha256(out).hexdigest() != ch["sha256"]:
                    ok_all = False

        print("CPU_JSON:" + json.dumps({{
            "ok": ok_all,
            "model_bytes": model_bytes,
            "ch_raw_tot": ch_raw_tot,
            "ch_comp_tot": ch_comp_tot,
            "enc_sec_tot": sum(enc_secs),
            "dec_ms": dec_ms,
            "ch_models": ch_info,
        }}))
        """
    )
    crc, cstdout, cstderr = _run_subprocess(cpu_script, env=env, timeout=900)
    cpu_res = None
    for line in cstdout.splitlines():
        if line.startswith("CPU_JSON:"):
            cpu_res = json.loads(line[len("CPU_JSON:"):])

    if gpu_res is None and cpu_res is None:
        return {
            "codec": "ilogs-default (qwen3-368m)",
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
            "notes": f"CUDA unavailable ({cuda_skip_reason}); CPU failed (rc={crc}): {(cstderr or cstdout)[-240:].strip()}",
        }

    if gpu_res is not None:
        scaled_data = int(round(gpu_res["sample_comp"] * (100_000_000 / gpu_res["sample_raw"])))
        gpu_min_100mb = (gpu_res["enc_sec"] / 60.0) * (100_000_000 / gpu_res["sample_raw"])
        peak_vram = gpu_res["peak_vram_mb"]
        model_bytes = gpu_res["model_bytes"]
        mode = f"sample_{sample_bytes // 1024}kb_extrap"
        cpu_enc_s = None
        note = f"EXTRAPOLATED GPU slice {gpu_res['sample_raw']}B->{gpu_res['sample_comp']}B (ILOGS_GPU_GB=3.0)"
    else:
        assert cpu_res is not None
        scaled_data = int(round(cpu_res["ch_comp_tot"] * (100_000_000 / cpu_res["ch_raw_tot"])))
        gpu_min_100mb = None
        peak_vram = None
        model_bytes = cpu_res["model_bytes"]
        mode = f"cpu_ch20kb_x{max_decode_chapters}_extrap"
        cpu_enc_s = cpu_res["enc_sec_tot"] * (100_000_000 / cpu_res["ch_raw_tot"])
        note = (
            f"EXTRAPOLATED from {max_decode_chapters}x20KB exact CPU engine "
            f"(raw={cpu_res['ch_raw_tot']}B->comp={cpu_res['ch_comp_tot']}B, models={cpu_res['ch_models']}); "
            f"CUDA skipped: {cuda_skip_reason}"
        )

    ok_all = (gpu_res["ok"] if gpu_res else True) and (cpu_res["ok"] if cpu_res else True)
    dec_ms_list = cpu_res["dec_ms"] if cpu_res else []
    if cpu_res and gpu_res:
        note += f"; CPU 20KB ch dec median={_median(dec_ms_list):.0f}ms"

    return {
        "codec": "ilogs-default (qwen3-368m)",
        "frame_mode": mode,
        "raw_bytes": 100_000_000,
        "data_bytes": scaled_data,
        "model_bytes": model_bytes,
        "gpu_encode_min_per_100mb": gpu_min_100mb,
        "peak_vram_mb": peak_vram,
        "cpu_encode_sec_per_100mb": cpu_enc_s,
        "chapter_20kb_cpu_decode_ms_median": _median(dec_ms_list) if dec_ms_list else None,
        "chapter_20kb_cpu_decode_ms_p95": _p95(dec_ms_list) if dec_ms_list else None,
        "decode_threads": os.cpu_count(),
        "roundtrip_sha256_ok": bool(ok_all),
        "notes": note,
    }
