#!/usr/bin/env python3
"""Lightweight metadata-only model versioning & benchmark registry for shardstow.

Binary weights remain gitignored under `encoder/artifacts/`.
`encoder/models_registry.json` is the single source of truth; `encoder/MODEL_RESULTS.md`
tables can be re-rendered deterministically via `--render-md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY = REPO_ROOT / "encoder/models_registry.json"
DEFAULT_RESULTS_MD = REPO_ROOT / "encoder/MODEL_RESULTS.md"
DEFAULT_ARTIFACTS = REPO_ROOT / "encoder/artifacts"


def current_git_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "describe", "--tags", "--always", "--dirty"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8", "replace").strip()
    except Exception:
        return "unknown"


def load_registry(path: Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text("utf-8"))
    return {
        "schema": "shardstow-model-registry-v1",
        "notes": "Metadata-only model versioning and benchmark log. Binary weights stay gitignored under encoder/artifacts/.",
        "baselines_1mb_50ch": {},
        "models": [],
    }


def save_registry(reg: dict[str, Any], path: Path = DEFAULT_REGISTRY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")


def register_model(
    model_dir: Path,
    *,
    model_id: str | None = None,
    training: dict[str, Any] | None = None,
    reexported_from: str | None = None,
    registry_path: Path = DEFAULT_REGISTRY,
) -> dict[str, Any]:
    """Upsert `model_dir/model_manifest.json` into `models_registry.json`."""
    manifest_p = model_dir / "model_manifest.json"
    raw = manifest_p.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    mid = struct.unpack("<Q", hashlib.sha256(raw).digest()[:8])[0]
    cfg = manifest["config"]
    entry_id = model_id or model_dir.name

    entry: dict[str, Any] = {
        "id": entry_id,
        "plm_version": int(cfg.get("version", 1)),
        "git_rev": current_git_rev(),
        "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_id": f"{mid:#018x}",
        "model_bytes": int(manifest["model_bytes"]),
        "model_sha256_prefix": str(manifest["model_sha256"])[:16],
        "params": int(manifest["params"]),
        "architecture": {
            "vocab_size": cfg["vocab_size"],
            "d_model": cfg["d_model"],
            "n_layers": cfg["n_layers"],
            "n_heads": cfg.get("n_heads"),
            "n_kv_heads": cfg.get("n_kv_heads"),
            "d_ff": cfg["d_ff"],
            "max_seq_len": cfg["max_seq_len"],
            "residual": "int16" if int(cfg.get("version", 1)) == 2 else "int8",
        },
    }
    if reexported_from:
        entry["reexported_from"] = reexported_from
    if manifest.get("calibration"):
        entry["calibration"] = manifest["calibration"]
    if training:
        entry["training"] = training

    reg = load_registry(registry_path)
    models: list[dict[str, Any]] = reg.setdefault("models", [])
    for idx, existing in enumerate(models):
        if existing.get("id") == entry_id:
            # Preserve previously recorded eval metrics when re-registering metadata.
            merged = dict(existing)
            merged.update(entry)
            models[idx] = merged
            save_registry(reg, registry_path)
            return merged
    models.append(entry)
    save_registry(reg, registry_path)
    return entry


def record_eval(
    model_id: str,
    section: str,
    metrics: dict[str, Any],
    registry_path: Path = DEFAULT_REGISTRY,
) -> dict[str, Any]:
    reg = load_registry(registry_path)
    for m in reg.get("models", []):
        if m.get("id") == model_id or m.get("manifest_id") == model_id:
            cur = m.get(section)
            if isinstance(cur, dict):
                cur.update(metrics)
            else:
                m[section] = metrics
            save_registry(reg, registry_path)
            return m
    raise KeyError(f"model not found in registry: {model_id}")


def verify_local_artifacts(
    registry_path: Path = DEFAULT_REGISTRY,
    artifacts_dir: Path = DEFAULT_ARTIFACTS,
) -> tuple[int, list[str]]:
    reg = load_registry(registry_path)
    checked = 0
    errors: list[str] = []
    for m in reg.get("models", []):
        mdir = artifacts_dir / m["id"]
        mp = mdir / "model_manifest.json"
        if not mp.exists():
            continue
        raw = mp.read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
        mid = f"{struct.unpack('<Q', hashlib.sha256(raw).digest()[:8])[0]:#018x}"
        sha = str(manifest["model_sha256"])[:16]
        checked += 1
        if mid != m["manifest_id"]:
            errors.append(f"{m['id']}: manifest_id mismatch (registry={m['manifest_id']} local={mid})")
        if sha != m["model_sha256_prefix"]:
            errors.append(f"{m['id']}: model_sha256 mismatch (registry={m['model_sha256_prefix']} local={sha})")
    return checked, errors


def format_list(registry_path: Path = DEFAULT_REGISTRY) -> str:
    reg = load_registry(registry_path)
    lines = [
        f"{'ID':20s} {'PLM':>3s} {'TAG':>8s} {'PARAMS':>7s} {'MB':>6s} {'1MB bpb':>8s} {'10MB bpb':>8s} {'MANIFEST_ID':>18s}"
    ]
    for m in reg.get("models", []):
        e1 = m.get("eval_1mb_50ch", {})
        bpb1 = e1.get("hybrid_bpb", e1.get("plm_only_bpb", e1.get("overall_bpb")))
        bpb10 = m.get("eval_10mb_sync", {}).get("bpb")
        tag = m.get("git_tag") or m.get("git_rev") or "-"
        s1 = f"{bpb1:.4f}" if isinstance(bpb1, (int, float)) else "-"
        s10 = f"{bpb10:.4f}" if isinstance(bpb10, (int, float)) else "-"
        lines.append(
            f"{m['id']:20s} v{m.get('plm_version', 1):<2d} {tag:>8s} "
            f"{m['params']/1e6:6.2f}M {m['model_bytes']/1e6:6.2f} {s1:>8s} {s10:>8s} {m['manifest_id']:>18s}"
        )
    return "\n".join(lines)


def render_results_md(registry_path: Path = DEFAULT_REGISTRY, out_path: Path = DEFAULT_RESULTS_MD) -> None:
    reg = load_registry(registry_path)
    b = reg.get("baselines_1mb_50ch", {})
    lines = [
        "# Model Versions & Benchmark Results",
        "",
        "Generated from [models_registry.json](models_registry.json) via `encoder/model_registry.py --render-md`.  ",
        "Binary weights stay local and gitignored under `encoder/artifacts/`.",
        "",
        "## 1. Held-Out 1 MB Mixed Benchmark (`5 books × 10 × 20 KiB`, `1,023,998 B` raw)",
        "",
        "| Model / Vault | Ref | PLM | Params / Size | Overall bpb | B1 | B2 | B3 | B4 | B5 | Manifest ID |",
        "| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for label, key in [("`zstd-dict` (112 KB)", "zstd_dict_112kb"), ("`fot-zstd` (`cl100k`)", "fot_zstd_cl100k")]:
        if key in b:
            d = b[key]
            bb = d.get("by_book_bpb", {})
            lines.append(
                f"| {label} | `v0.0.1` | — | {d['overhead_bytes']/1e6:.2f} MB | `{d['overall_bpb']:.4f}` | "
                f"`{bb.get('B1', 0):.3f}` | `{bb.get('B2', 0):.3f}` | `{bb.get('B3', 0):.3f}` | "
                f"`{bb.get('B4', 0):.3f}` | `{bb.get('B5', 0):.3f}` | — |"
            )
    for m in reg.get("models", []):
        e1 = m.get("eval_1mb_50ch")
        if not e1:
            continue
        ov = e1.get("hybrid_bpb", e1.get("plm_only_bpb", e1.get("overall_bpb")))
        bb = e1.get("by_book_bpb_hybrid") or e1.get("by_book_bpb_plm") or e1.get("by_book_bpb") or {}
        ref = m.get("git_tag") or m.get("git_rev") or "-"
        lines.append(
            f"| `{m['id']}` | `{ref}` | v{m.get('plm_version', 1)} | {m['params']/1e6:.1f}M / {m['model_bytes']/1e6:.1f} MB | "
            f"`{ov:.4f}` | `{bb.get('B1', 0):.3f}` | `{bb.get('B2', 0):.3f}` | `{bb.get('B3', 0):.3f}` | "
            f"`{bb.get('B4', 0):.3f}` | `{bb.get('B5', 0):.3f}` | `{m['manifest_id']}` |"
        )
    solid = b.get("fot_xz_9e_solid_100mb_syncthing")
    if solid:
        lines.extend(["", f"- Solid non-random-access reference: `fot+xz:9e` solid `100 MB` `syncthing` = **`{solid['overall_bpb']:.4f} bpb`**."])

    lines.extend([
        "",
        "## 2. 10 MB `syncthing` Packing Throughput & Compression (`500 × 20 KiB`, RTX 4050)",
        "",
        "| Model | `10 MB` bpb | Time | Throughput | GB/hr | Skip % | Peak VRAM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in reg.get("models", []):
        e10 = m.get("eval_10mb_sync")
        if not e10:
            continue
        sk = f"{e10['skip_pct']:.2f}%" if "skip_pct" in e10 else "—"
        lines.append(
            f"| `{m['id']}` | `{e10['bpb']:.4f}` | `{e10['pack_sec_rtx4050']:.2f} s` | "
            f"`{e10['pack_kbps']:.1f} KB/s` | `{e10['gb_hr']:.2f}` | {sk} | `{e10['peak_vram_mb']} MiB` |"
        )

    lines.extend([
        "",
        "## 3. Full Real Library Packs",
        "",
        "| Model | Books / Chapters | Raw MB | Vault MB | `bpb` (frames / total) | `zstd-dict` MB | vs `zstd-dict` | Skip % | Wall Time |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for m in reg.get("models", []):
        ef = m.get("eval_full_syncthing")
        if not ef:
            continue
        savings_pct = (1.0 - ef["vault_mb"] / ef["zstd_only_mb"]) * 100.0
        lines.append(
            f"| `{m['id']}` | {ef['books']:,} / {ef['chapters']:,} | `{ef['raw_mb']:.2f}` | `{ef['vault_mb']:.2f}` | "
            f"`{ef['hybrid_bpb_frames']:.4f}` / `{ef['hybrid_bpb_total']:.4f}` | `{ef['zstd_only_mb']:.2f}` | "
            f"`-{savings_pct:.1f}%` | {ef['skip_pct']:.2f}% | `{ef['wall_sec']:.1f} s` |"
        )
    for m in reg.get("models", []):
        eh = m.get("eval_20books_heldout")
        if not eh or "baseline_cdf16_bpb_frames" not in eh:
            continue
        delta = eh["hybrid_bpb_frames"] - eh["baseline_cdf16_bpb_frames"]
        lines.extend([
            "",
            f"### 3a. 20-Book Zero-Overlap Held-Out Benchmark (`{m['id']}`)",
            "",
            "| Books / Chapters | Raw Bytes | Vault Bytes | `CDF-24` bpb (`2^24`) | Baseline (`2^16`) | Delta | Split |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            f"| {eh['books']} / {eh['chapters']} | `{eh['raw_bytes']:,}` | `{eh['vault_bytes']:,}` | "
            f"**`{eh['hybrid_bpb_frames']:.4f}`** | `{eh['baseline_cdf16_bpb_frames']:.4f}` | "
            f"`{delta:+.4f} bpb` | `{eh['hybrid_split']['plm']}/{eh['chapters']}` PLM2 |",
            "",
            f"- PTQ calibration fix: {eh['ptq_fix']}.",
        ])

    for m in reg.get("models", []):
        ef = m.get("eval_full_syncthing")
        if not ef or "per_kind_zstd_bpb" not in ef:
            continue
        overhead_mb = ef.get("overhead_bytes", 0) / 1e6
        hs = ef.get("hybrid_split", {})
        split_str = (
            f"Split: `{hs.get('ilogs-qwen3', 0):,}` `ilogs-qwen3` / `{hs.get('zstd-dict', 0):,}` `zstd-dict` · "
            if hs
            else ""
        )
        lines.extend([
            "",
            f"### 3b. Per-Format Breakdown — Full Library Pack (`{m['id']}`, `syncthing_full_v6_cal`)",
            "",
            f"- Vault: **`{ef['raw_mb']:.2f} MB` raw → `{ef['vault_mb']:.2f} MB` frames** "
            f"(`{ef['hybrid_bpb_frames']:.4f} bpb` frames / **`{ef['hybrid_bpb_total']:.4f} bpb` total** incl. `{overhead_mb:.2f} MB` model+catalog overhead) "
            f"vs `zstd-dict` **`{ef['zstd_only_mb']:.2f} MB`** (`{ef['zstd_bpb_frames']:.4f} bpb`).",
            f"- {split_str}`{ef['plm_kbps']:.1f} KB/s` PLM (`{ef['wall_kbps']:.1f} KB/s` wall) · `{ef['peak_vram_mb']:.1f} MiB` peak VRAM.",
            "",
            "| Format | Books | Raw MB | `PLM2` Hybrid bpb | `zstd-dict` bpb | Delta vs `zstd-dict` |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for kind in ("epub", "mobi", "txt", "pdf"):
            if kind not in ef["per_kind_bpb"]:
                continue
            kb = ef["per_kind_bpb"][kind]
            zb = ef["per_kind_zstd_bpb"][kind]
            pct = (1.0 - kb / zb) * 100.0
            lines.append(
                f"| `{kind}` | {ef['books_by_kind'][kind]:,} | `{ef['per_kind_raw_mb'][kind]:.2f}` | "
                f"**`{kb:.4f}`** | `{zb:.4f}` | `-{pct:.1f}%` |"
            )
        if ef.get("note"):
            lines.extend(["", f"> **Train-overlap caveat:** {ef['note']}"])

    for m in reg.get("models", []):
        sw = m.get("x86_64_book4544_batch_thread_sweep")
        if not sw:
            continue
        lines.extend([
            "",
            f"## 4. Batched Export `(B, T)` Sweep — {sw['cpu']} (`book {sw['book_id']}`, `{sw['chapters']}` ch, `{sw['raw_bytes']:,} B` raw)",
            "",
            f"Barrier / fusion: {sw['barrier']}. All points bit-exact SHA-256 identical (`{str(sw['all_bit_exact']).lower()}`).",
            "",
            "| Batch `B` | Threads `T` | Wall Time | Throughput | Notes |",
            "| ---: | ---: | ---: | ---: | --- |",
        ])
        for key, note in [
            ("B4_T1", "Zero barriers"),
            ("B4_T2", "1.96× over `T=1`"),
            ("B4_T4", "Mobile/low-core default batch"),
            ("B4_T8", "DRAM-bound at `B=4`"),
            ("B8_T4", "+14.6% vs `B=4, T=4` at same 4 threads"),
            ("B8_T8", "+34.3% vs `B=4, T=4`"),
            ("B12_T8", ""),
            ("B16_T8", "**Desktop/server default (`>= 8` cores)**"),
            ("B24_T8", "+51.8% vs `B=4, T=4`"),
        ]:
            pt = sw["results"].get(key)
            if not pt:
                continue
            b_s, t_s = key[1:].split("_T")
            lines.append(
                f"| `{b_s}` | `{t_s}` | `{pt['sec']:.2f} s` | `{pt['kbps']:.2f} KB/s` | {note} |"
            )

    for m in reg.get("models", []):
        ph = m.get("phone_exynos2100_sdot_4core_batched_b4")
        if not ph:
            continue
        so = ph["saf_open_zero_copy_ms"]
        sr = ph["catalog_v2_search_ms"]
        st = ph["stream_book578_ch17_20033c"]
        lines.extend([
            "",
            f"## 5. Android SAF / OTG Telemetry — {ph['device']}",
            "",
            "| Operation | Metric | Notes |",
            "| --- | ---: | --- |",
            f"| Zero-copy SAF open (`5,676` books, `598 MiB`) | **`{so['warm']} ms`** warm (`{so['warm_best_v014']} ms` best) / `{so['first']} ms` cold | `{so['relaunch']} ms` relaunch, `{so['after_update']} ms` post-update; 0 bytes copied to app storage |",
            f"| Browse / list `50` books | **`{ph['browse_50_ms']} ms`** | `16,305 B` JSON |",
            f"| `catalog.redb` v2 search | **`{sr['warm_empty']}–{sr['warm_bradbury']} ms`** warm / `{sr['cold_dune']} ms` cold | `\"\"` `{sr['warm_empty']} ms`, `\"ursula\"` `{sr['warm_ursula']} ms`, `\"heinlein\"` `{sr['warm_heinlein']} ms`, `\"asimov\"` `{sr['warm_asimov']} ms`, `\"bradbury\"` `{sr['warm_bradbury']} ms`, relaunch `\"dune\"` `{sr['relaunch_dune']} ms` |",
            f"| Live chapter stream (`book 578 ch 17`, `20,033` chars) | **`{st['ttfb_ms']} ms`** TTFB | `{st['total_ms']:,} ms` total (1-core `unpack_stream`) |",
            f"| In-app export `book 3` (`20 ch`, `410 KB` XHTML, `v0.0.14`) | **`{ph['export_book3_20ch_410kb_epub_apk_v014_ms']/1000:.1f} s`** (`{ph['export_book3_kbps']:.2f} KB/s`) | Adaptive barrier + fused SiLU; `AP 34.0°C / SKIN 33.7°C / mStatus=0` |",
            f"| In-app export `book 4023` (`14 ch`, `280 KB` XHTML, `v0.0.14`) | **`{ph['export_book4023_14ch_280kb_epub_apk_v014_ms']/1000:.1f} s`** (`{ph['export_book4023_kbps']:.2f} KB/s`) | Host Ryzen 9 `B=16, T=8`: `{ph['host_ryzen9_export_book4023_b16_t8_ms']/1000:.2f} s` |",
            f"| In-app export `book 4544` (`24 ch`, `462 KB` XHTML, `v0.0.13`) | **`{ph['export_book4544_24ch_462kb_epub_apk_ms']/1000:.1f} s`** (`{ph['export_book4544_kbps']:.2f} KB/s`) | NEON 2x4 + `v_hd64`; `AP 35.5°C / SKIN 35.2°C` |",
            f"| CLI `book 2` A/B (`13 ch`, `262 KB` XHTML) | **`{ph['export_book2_13ch_v014_adaptive_t4_ms']/1000:.2f} s`** (`v0.0.14` `B=4, T=4`) | `{ph['export_book2_13ch_v014_adaptive_t4_user_s']:.1f} s` user vs `v0.0.12` `{ph['export_book2_13ch_262kb_epub_cli_ms']/1000:.2f} s` / `v0.0.13` `{ph['export_book2_13ch_v013_spinbarrier_neon_ms']/1000:.2f} s` (`{ph['export_book2_13ch_v013_user_s']:.1f} s` user); `T=2`: `{ph['export_book2_13ch_v014_adaptive_t2_ms']/1000:.2f} s` |",
            f"| Cross-ISA bit-exact parity (`ARM64` ↔ `x86_64`) | **Match** | `book 2` 17 inner files `content_sha256 = {ph['export_book2_content_sha256']}` |",
        ])

    lines.extend([
        "",
        "## 6. `catalog.redb` v1 → v2 (`5,643` books / `176,285` chapters)",
        "",
        "| Metric | Schema v1 (JSON rows) | Schema v2 (Binary slabs + delta-varint + lazy load) | Improvement |",
        "| --- | ---: | ---: | ---: |",
        "| Build time | `15,609 ms` | **`164 ms`** | **`95×` faster** |",
        "| File size | `73 MB` | **`17 MB`** | **`4.3×` smaller** |",
        "| Cold `search` (`x86_64`) | `33 ms` *(v1 eager)* | **`5 ms`** | **`6.6×` faster** |",
    ])

    for m in reg.get("models", []):
        hs = m.get("eval_heldout_stem_60ch")
        if not hs:
            continue
        tr = m.get("training", {})
        cal = m.get("calibration", {})
        ptq = m.get("eval_ptq_gap_heldout_stem_16ch")
        rv = m.get("eval_reverse_fiction_30ch")
        mv = m.get("mixed_vault_smoke")
        ref = m.get("git_tag") or m.get("git_rev") or "-"
        ptq_str = (
            f"apples-to-apples PTQ gap (`{ptq['n_chunks']}` chunks): **`{ptq['gap_nats']:+.4f}` nats** "
            f"(`fp={ptq['fp_nll']:.4f}`, `int8={ptq['int8_nll']:.4f}`)"
            if ptq
            else ""
        )
        lines.extend([
            "",
            f"## 7. Domain-Specialized Model — `{m['id']}` (`{ref}`, `PLM{m.get('plm_version', 2)}`, `CDF-24`)",
            "",
            f"- Manifest ID: `{m['manifest_id']}` · Params: `{m['params']/1e6:.2f}M` · `model.bin`: `{m['model_bytes']:,} B` (`{m['model_bytes']/1e6:.2f} MB`) · "
            f"Fresh `vocab=16384` SHA-256 prefix: `{tr.get('vocab_bytes_sha256_prefix', '-')}` (`{tr.get('bytes_per_token', 0):.2f} B/tok`).",
            f"- Training / PTQ: `best_step={tr.get('best_step', '-')}`, `best_val_loss={tr.get('best_val_loss', 0):.4f}`, "
            f"`calib_int8_nll={cal.get('calib_int8_nll', 0):.4f}`, `logit_shift={cal.get('logit_shift', '-')}`, "
            f"`res_real_full_scale={cal.get('res_real_full_scale', 0):.3f}` (`res_scale={cal.get('res_scale', 0):.6f}`)"
            + (f"; {ptq_str}." if ptq_str else "."),
            "- Status: **No public redistributable STEM vault packed** (held pending per-document licensing review across arXiv/DOAB/peS2o/StackExchange).",
            "",
            f"### 7a. Per-Domain Held-Out STEM Benchmark (`{hs['chapters']}` ch, `{hs['raw_bytes']:,} B` raw)",
            "",
            "| Domain | Raw Bytes | `zstd-dict`* | `v6-41m-cal` | `" + m["id"] + "` | Oracle `min(s,v,z)` | Picks (`s/v/z`) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for dom in ("doab", "pressbooks", "arxiv", "pes2o", "stackexchange", "wikimedia"):
            dd = hs["per_domain"].get(dom)
            if not dd:
                continue
            pk = dd["oracle_pick"]
            lines.append(
                f"| `{dom}` | `{dd['raw_bytes']:,}` | `{dd['zstd_bpb']:.4f}` | `{dd['v6_bpb']:.4f}` | "
                f"**`{dd['stem_bpb']:.4f}`** | `{dd['oracle_bpb']:.4f}` | `{pk['stem']}/{pk['v6']}/{pk['zstd']}` |"
            )
        osp = hs["oracle_split"]
        lines.append(
            f"| **OVERALL** | **`{hs['raw_bytes']:,}`** | **`{hs['zstd_dict_bpb']:.4f}`** | **`{hs['v6_41m_cal_bpb']:.4f}`** | "
            f"**`{hs['stem_v1_bpb']:.4f}`** | **`{hs['oracle_hybrid_bpb']:.4f}`** | **`{osp['stem']}/{osp['v6']}/{osp['zstd']}`** |"
        )
        oh_mb = hs["stem_overhead_bytes"] / 1e6
        be_mib = hs["breakeven_raw_mb_vs_v6"] * 1e6 / (1024 * 1024)
        obe_mib = hs["oracle_breakeven_raw_mb_vs_v6"] * 1e6 / (1024 * 1024)
        lines.extend([
            "",
            f"- Compressed bytes: `zstd-dict` `{hs['zstd_dict_bytes']:,} B` · `v6-41m-cal` `{hs['v6_41m_cal_bytes']:,} B` (`skip={hs['v6_41m_cal_skip_pct']:.2f}%`, `{hs['v6_41m_cal_tokens']:,}` tok) · "
            f"`{m['id']}` **`{hs['stem_v1_bytes']:,} B`** (`skip={hs['stem_v1_skip_pct']:.2f}%`, `{hs['stem_v1_tokens']:,}` tok) · oracle `{hs['oracle_hybrid_bytes']:,} B`.",
            f"- Breakeven vs `v6-41m-cal` (extra model+vocab+manifest overhead = `{hs['stem_overhead_bytes']:,} B` / `{oh_mb:.2f} MB`): "
            f"pure `{m['id']}` (`+{hs['gain_vs_v6_bpb']:.4f} bpb`) → **`{hs['breakeven_raw_mb_vs_v6']:.2f} MB` (`{be_mib:.1f} MiB`)** raw STEM; "
            f"oracle hybrid (`+{hs['oracle_gain_vs_v6_bpb']:.4f} bpb`) → **`{hs['oracle_breakeven_raw_mb_vs_v6']:.2f} MB` (`{obe_mib:.1f} MiB`)** raw STEM.",
        ])
        if hs.get("note"):
            lines.extend(["", f"> *Caveat: {hs['note']}"])

        if rv:
            lines.extend([
                "",
                f"### 7b. Reverse Cross-Domain Fiction Check (`{rv['chapters']}` ch, `{rv['raw_bytes']:,} B` raw)",
                "",
                "| Codec / Model | Vault Bytes | `bpb` | Skip % | Delta vs `v6-41m-cal` |",
                "| --- | ---: | ---: | ---: | ---: |",
                f"| `zstd-dict` | `{rv['zstd_dict_bytes']:,}` | `{rv['zstd_dict_bpb']:.4f}` | — | `{rv['zstd_dict_bpb']-rv['v6_41m_cal_bpb']:+.4f} bpb` |",
                f"| `plm-mixed-v6-41m-cal` | `{rv['v6_41m_cal_bytes']:,}` | **`{rv['v6_41m_cal_bpb']:.4f}`** | `{rv['v6_41m_cal_skip_pct']:.2f}%` | baseline |",
                f"| `{m['id']}` | `{rv['stem_v1_bytes']:,}` | `{rv['stem_v1_bpb']:.4f}` | `{rv['stem_v1_skip_pct']:.2f}%` | `{rv['penalty_vs_v6_bpb']:+.4f} bpb` |",
            ])

        if mv:
            lines.extend([
                "",
                "### 7c. Mixed Multi-Model Vault Smoke Test (`shardstow-usb`, `v6` + `stem` + `zstd-dict`)",
                "",
                "| Operation | Mode | Wall Time | Peak RSS | Result |",
                "| --- | --- | ---: | ---: | --- |",
                f"| `export 1 --fmt epub` | SIMD `B=16, T=8` | `{mv['simd_b16_t8']['sec']:.3f} s` | `{mv['simd_b16_t8']['peak_rss_mib']:.1f} MiB` | `sha256={mv['content_sha256'][:16]}…` |",
                f"| `export 1 --fmt epub` | SIMD `B=4, T=4` | `{mv['simd_b4_t4']['sec']:.3f} s` | `{mv['simd_b4_t4']['peak_rss_mib']:.1f} MiB` | bit-exact match |",
                f"| `export 1 --fmt epub` | `force-scalar` `B=4, T=4` | `{mv['scalar_b4_t4']['sec']:.3f} s` | `{mv['scalar_b4_t4']['peak_rss_mib']:.1f} MiB` | bit-exact match |",
                f"| `verify` | SIMD (`unpack_stream` + CRC32) | `{mv['verify_ok']['sec']:.3f} s` | `{mv['verify_ok']['peak_rss_mib']:.1f} MiB` | `verified_frames: {mv['verify_ok']['frames']}` |",
                f"| `verify` (unknown `manifest_id`) | SIMD | — | `{mv['verify_unknown_manifest_peak_rss_mib']:.1f} MiB` | `rc={mv['verify_unknown_manifest_rc']}` (clean error, zero weights loaded) |",
                "",
                f"- Full inner-content SHA-256 across all 3 exports: `{mv['content_sha256']}`.",
            ])

    for m in reg.get("models", []):
        b5 = m.get("x86_64_book5_vs_41m")
        if not b5:
            continue
        eh = m["eval_20books_heldout"]
        tr = m.get("training", {})
        cal = m.get("calibration", {})
        ptq = m.get("eval_ptq_gap_heldout_books_16ch")
        sm3 = m.get("three_model_smoke")
        lines.extend([
            "",
            f"## 8. Fast Mobile Tier — `{m['id']}` (`PLM{m.get('plm_version', 2)}`, `CDF-24`, `head_dim={tr.get('head_dim', 64)}`)",
            "",
            f"- Manifest ID: `{m['manifest_id']}` · Params: `{m['params']/1e6:.2f}M` · `model.bin`: `{m['model_bytes']:,} B` (`{m['model_bytes']/1e6:.2f} MB`, **`2.60×` smaller** than `41M`) · `vocab=8192` (`{tr.get('bytes_per_token', 0):.2f} B/tok`).",
            f"- Training / PTQ: `best_step={tr.get('best_step', '-')}`, `best_val_loss={tr.get('best_val_loss', 0):.4f}`, "
            f"`calib_int8_nll={cal.get('calib_int8_nll', 0):.4f}`, `logit_shift={cal.get('logit_shift', '-')}`, "
            f"`res_real_full_scale={cal.get('res_real_full_scale', 0):.3f}` (`res_scale={cal.get('res_scale', 0):.6f}`)"
            + (f"; apples-to-apples PTQ gap (`{ptq['n_chunks']}` chunks): **`{ptq['gap_nats']:+.4f}` nats** (`fp={ptq['fp_nll']:.4f}`, `int8={ptq['int8_nll']:.4f}`)." if ptq else "."),
            "",
            "### 8a. 20-Book Zero-Overlap Held-Out vs `41M` & `v4-plm2`",
            "",
            "| Model | Params / Size | Eval Set | Frames bpb | Skip % | Notes |",
            "| --- | ---: | --- | ---: | ---: | --- |",
            f"| `plm-mixed-v6-41m-cal` | `40.90M / 49.74 MB` | 20 books (`471` ch, `8.85 MB`) | **`{eh['baseline_41m_bpb_frames']:.4f}`** | — | Full desktop tier |",
            f"| **`{m['id']}`** | **`{m['params']/1e6:.2f}M / {m['model_bytes']/1e6:.2f} MB`** | 20 books (`471` ch, `8.85 MB`) | **`{eh['hybrid_bpb_frames']:.4f}`** | `{eh['skip_pct']:.2f}%` | `{eh['delta_vs_41m_bpb']:+.4f} bpb` vs `41M` (`{eh['hybrid_split']['plm']}/{eh['chapters']}` PLM2) |",
            "| `plm-mixed-v4-plm2` | `15.73M / 19.15 MB` | 1 MB mixed (`50` ch, `v0.0.5`) | `1.7103` | — | Legacy `CDF-16` / smaller train corpus |",
            "",
            f"- {eh['note']}",
            "",
            f"### 8b. Ryzen 9 Export Timing — `41M` vs `15M` (`book {b5['book_id']}` *{b5['title']}*, `{b5['chapters']}` ch, `{b5['raw_bytes']:,} B` raw)",
            "",
            "| Setting | `v6-41m-cal` Time / RSS | `v6-15m-cal` Time / RSS | Speedup | SHA-256 |",
            "| --- | ---: | ---: | ---: | --- |",
            f"| `B=16, T=8` (desktop) | `{b5['results']['v6_41m_b16_t8']['sec']:.3f} s` / `{b5['results']['v6_41m_b16_t8']['peak_rss_mib']:.1f} MiB` | **`{b5['results']['v6_15m_b16_t8']['sec']:.3f} s`** / `{b5['results']['v6_15m_b16_t8']['peak_rss_mib']:.1f} MiB` | **`{b5['speedup_b16_t8']:.2f}×`** | exact |",
            f"| `B=4, T=4` (mobile-equiv) | `{b5['results']['v6_41m_b4_t4']['sec']:.3f} s` / `{b5['results']['v6_41m_b4_t4']['peak_rss_mib']:.1f} MiB` | **`{b5['results']['v6_15m_b4_t4']['sec']:.3f} s`** / `{b5['results']['v6_15m_b4_t4']['peak_rss_mib']:.1f} MiB` | **`{b5['speedup_b4_t4']:.2f}×`** | exact |",
            "",
            f"- All 4 exports bit-exact `content_sha256`: `{b5['content_sha256']}`.",
        ])
        if sm3:
            lines.extend([
                "",
                "### 8c. Three-Model Mixed Vault Smoke Test (`v6-41m` + `stem-v1-41m` + `v6-15m`)",
                "",
                "| Operation | Wall Time | Peak RSS | Result |",
                "| --- | ---: | ---: | --- |",
                f"| `export 1 --fmt epub` (`B=16, T=8`) | `{sm3['exports']['b16_t8']['sec']:.3f} s` | `{sm3['exports']['b16_t8']['peak_rss_mib']:.1f} MiB` | `sha256={sm3['content_sha256'][:16]}…` |",
                f"| `export 1 --fmt epub` (`B=4, T=4`) | `{sm3['exports']['b4_t4']['sec']:.3f} s` | `{sm3['exports']['b4_t4']['peak_rss_mib']:.1f} MiB` | bit-exact match |",
                f"| `verify` (`unpack_stream` + CRC32) | `{sm3['verify']['sec']:.3f} s` | `{sm3['verify']['peak_rss_mib']:.1f} MiB` | `verified_frames: {sm3['verify']['frames']}` |",
            ])
            ph3 = sm3.get("phone_exynos2100_saf")
            if ph3:
                lines.extend([
                    "",
                    f"- **Phone Exynos 2100 zero-copy SAF (`{ph3['device']}`):** "
                    f"single-model back-compat open **`{ph3['single_model_backcompat_open_ms']} ms`** (`extraModels=0`, `{ph3['single_model_search_ms']} ms` search) · "
                    f"3-model SAF open **`{ph3['multi_model_open_ms']} ms`** (`extraModels={ph3['multi_model_extra_models']}`, `{ph3['multi_model_search_ms']} ms` search) · "
                    f"export `book 1` (`9` ch, `{ph3['export_book1_epub_bytes']:,} B` `.epub`) **`{ph3['export_book1_epub_ms']/1000:.2f} s`** "
                    f"(`AP {ph3['thermal_ap_c']:.1f}°C / SKIN {ph3['thermal_skin_c']:.1f}°C / mStatus={ph3['thermal_status']}`) · "
                    f"mem (3 models resident): `Native Heap {ph3['native_heap_3models_mib']:.1f} MiB` / `PSS {ph3['pss_3models_mib']:.1f} MiB` / `RSS {ph3['rss_3models_mib']:.1f} MiB` "
                    f"(vs 1 model: `{ph3['native_heap_1model_mib']:.1f}` / `{ph3['pss_1model_mib']:.1f}` / `{ph3['rss_1model_mib']:.1f} MiB`) · "
                    f"**bit-exact ARM64 ↔ x86_64 SHA-256** (`{ph3['inner_files']}` inner files, `{ph3['content_sha256']}`).",
                ])

    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="shardstow metadata-only model registry")
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--list", action="store_true", help="Print compact model table")
    ap.add_argument("--check", action="store_true", help="Verify local artifacts match pinned manifest_id + sha256")
    ap.add_argument("--render-md", action="store_true", help="Regenerate encoder/MODEL_RESULTS.md from registry JSON")
    ap.add_argument("--register", type=Path, default=None, help="Register a model_dir containing model_manifest.json")
    ap.add_argument("--model-id", type=str, default=None)
    args = ap.parse_args()

    did_any = False
    if args.register is not None:
        entry = register_model(args.register, model_id=args.model_id, registry_path=args.registry)
        print(f"[registry] registered {entry['id']} manifest_id={entry['manifest_id']}")
        did_any = True
    if args.check:
        checked, errors = verify_local_artifacts(args.registry)
        if errors:
            for e in errors:
                print(f"[registry] FAIL: {e}")
            return 1
        print(f"[registry] OK: {checked} local model manifests match pinned hashes")
        did_any = True
    if args.render_md:
        render_results_md(args.registry)
        print(f"[registry] rendered {DEFAULT_RESULTS_MD}")
        did_any = True
    if args.list or not did_any:
        print(format_list(args.registry))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
