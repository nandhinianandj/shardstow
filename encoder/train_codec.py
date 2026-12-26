#!/usr/bin/env python3
"""Train a compact Qwen3-style English prose causal LM on RTX 4050 (cu124) & export PLM1 integer model.

Produces inside --out-dir:
  model.bin            (PLM1 self-describing INT8 weights + baked LUTs)
  vocab_bytes.bin      (compact raw byte table for zero-dep Rust decoding)
  tokenizer.json       (HF tokenizers BPE JSON for offline encoder)
  model_manifest.json  (pinned SHA-256 manifest; first 8 bytes -> NLB1 manifest_id)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from plm_codec import CDF_TOTAL, PlmBatchedEncoder, PlmConfig, save_plm1


def check_cuda_env() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        info["device"] = torch.cuda.get_device_name(0)
        info["sm"] = f"sm{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}"
        info["vram_free_mb"] = round(free_b / (1024 * 1024), 1)
        info["vram_total_mb"] = round(total_b / (1024 * 1024), 1)
    return info


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


class Qwen3Block(nn.Module):
    def __init__(self, cfg: PlmConfig) -> None:
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.n1 = RMSNorm(cfg.d_model)
        self.n2 = RMSNorm(cfg.d_model)
        self.gq = RMSNorm(hd)
        self.gk = RMSNorm(hd)
        qkv_out = (cfg.n_heads + 2 * cfg.n_kv_heads) * hd
        self.qkv = nn.Linear(cfg.d_model, qkv_out, bias=False)
        self.o = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        c = self.cfg
        hd = c.head_dim
        qkv = self.qkv(self.n1(x))
        q_end = c.n_heads * hd
        k_end = q_end + c.n_kv_heads * hd
        q = self.gq(qkv[..., :q_end].view(b, t, c.n_heads, hd)).transpose(1, 2)
        k = self.gk(qkv[..., q_end:k_end].view(b, t, c.n_kv_heads, hd)).transpose(1, 2)
        v = qkv[..., k_end:].view(b, t, c.n_kv_heads, hd).transpose(1, 2)

        q = apply_rope(q, cos[:, :, :t, :], sin[:, :, :t, :])
        k = apply_rope(k, cos[:, :, :t, :], sin[:, :, :t, :])
        rep = c.n_heads // c.n_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, c.n_heads * hd)
        x = x + self.o(attn)
        xn = self.n2(x)
        x = x + self.down(F.silu(self.gate(xn)) * self.up(xn))
        return x


class CompactQwen3(nn.Module):
    def __init__(self, cfg: PlmConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([Qwen3Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Precompute float RoPE buffers
        half = cfg.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half).float() / half))
        pos = torch.arange(cfg.max_seq_len).float()
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, self.cos.to(x.dtype), self.sin.to(x.dtype))
        return self.head(self.final_norm(x))


def train_byte_bpe(corpus_path: Path, vocab_size: int, max_bytes: int, out_dir: Path) -> Tokenizer:
    """Train a byte-level BPE tokenizer where EVERY byte 0..255 is lossless.

    Stride-samples across the entire corpus so mixed-domain corpora (Gutenberg + EPUB + PDF + MOBI)
    contribute equally instead of only reading the first `max_bytes`.
    """
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    file_size = corpus_path.stat().st_size
    n_slices = 64
    slice_len = max(4096, max_bytes // n_slices)
    lines: list[str] = []
    if file_size <= max_bytes:
        sample_text = corpus_path.read_bytes().decode("utf-8", errors="ignore")
        lines = [sample_text[i:i + 8192] for i in range(0, len(sample_text), 8192)]
    else:
        step = max(slice_len, (file_size - slice_len) // max(1, n_slices - 1))
        with corpus_path.open("rb") as f:
            for k in range(n_slices):
                f.seek(min(k * step, file_size - slice_len))
                chunk = f.read(slice_len).decode("utf-8", errors="ignore")
                if chunk:
                    lines.extend(chunk[i:i + 8192] for i in range(0, len(chunk), 8192))
    tok.train_from_iterator(lines, trainer=trainer)
    tok.save(str(out_dir / "tokenizer.json"))
    _write_exact_vocab_bytes(tok, out_dir / "vocab_bytes.bin")
    return tok


def _bytelevel_inverse_map() -> dict[str, int]:
    """Invert HF ByteLevel unicode->byte alphabet cleanly (256 entries)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _write_exact_vocab_bytes(tok: Tokenizer, out_path: Path) -> None:
    inv = _bytelevel_inverse_map()
    v_size = tok.get_vocab_size()
    buf = bytearray(struct.pack("<I", v_size))
    for tid in range(v_size):
        piece = tok.id_to_token(tid)
        raw = bytes(inv[ch] for ch in piece)
        buf.extend(struct.pack("<H", len(raw)))
        buf.extend(raw)
    out_path.write_bytes(bytes(buf))


def _quant_per_channel_linear(
    w_fp: np.ndarray,
    in_scale: float,
    out_target_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize linear weight (out, in) to INT8 + exact (mult_i64, shift_u8) requant arrays."""
    out_d = w_fp.shape[0]
    row_max = np.maximum(np.abs(w_fp).max(axis=1), 1e-8)
    w_scale = row_max / 127.0  # float = q * w_scale
    w_i8 = np.clip(np.rint(w_fp / w_scale[:, None]), -127, 127).astype(np.int8)

    # Effective float scale of acc = w_i8 @ x_i8 is (w_scale * in_scale).
    # We want x_out_i8 ≈ (w_scale * in_scale / out_target_scale) * acc = (mult >> shift) * acc
    eff = (w_scale * in_scale) / max(out_target_scale, 1e-8)
    shift = np.full(out_d, 20, dtype=np.uint8)
    mult = np.rint(eff * (1 << 20)).astype(np.int64)
    # Clamp rare extreme multipliers while keeping shift consistent
    for i in range(out_d):
        s = 20
        m = int(round(eff[i] * (1 << s)))
        while abs(m) > (1 << 30) and s > 0:
            s -= 1
            m = int(round(eff[i] * (1 << s)))
        while m == 0 and s < 30 and eff[i] != 0.0:
            s += 1
            m = int(round(eff[i] * (1 << s)))
        mult[i] = m
        shift[i] = s
    return w_i8, mult, shift


def _build_plm1_tensors(
    model: CompactQwen3,
    cfg: PlmConfig,
    res_scale: float,
    logit_span_real: float,
) -> tuple[PlmConfig, dict[str, np.ndarray]]:
    """Quantize `model` weights/LUTs into PLM1 tensors for a given `(res_scale, logit_span_real)`."""
    export_cfg = PlmConfig(**cfg.__dict__)
    is_v2 = (export_cfg.version == 2)
    res_clip = 32767 if is_v2 else 127
    res_dt = np.int16 if is_v2 else np.int8
    half = export_cfg.head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, half, dtype=np.float64) / half))
    pos = np.arange(export_cfg.max_seq_len, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    rope_cos = np.clip(np.rint(np.cos(freqs) * (1 << 14)), -16384, 16384).astype(np.int16)
    rope_sin = np.clip(np.rint(np.sin(freqs) * (1 << 14)), -16384, 16384).astype(np.int16)

    # Attention exp LUT: score is shifted INT8 dot product (typical range [-100, +100])
    attn_exp_lut = np.maximum(1, np.rint(np.exp(-np.arange(256) / 16.0) * 65536.0)).astype(np.uint32)
    # SiLU LUT: maps int8 gate in [-127..127] (scale ≈ 4/127 -> real [-4..4]) to int8 output
    xs = (np.arange(256) - 128) / 32.0
    silu_vals = xs / (1.0 + np.exp(-xs))
    silu_lut = np.clip(np.rint(silu_vals * 32.0), -127, 127).astype(np.int8)

    embed_w = np.clip(
        np.rint(model.embed.weight.detach().cpu().float().numpy() / res_scale), -res_clip, res_clip
    ).astype(res_dt)
    head_fp = model.head.weight.detach().cpu().float().numpy()
    head_max = max(float(np.abs(head_fp).max()), 1e-6)
    head_scale = head_max / 127.0
    head_w = np.clip(np.rint(head_fp / head_scale), -127, 127).astype(np.int8)

    norm_shift = 27
    norm_target_q = 32.0  # RMS(y_i8) ≈ 32 -> real = y_i8 * (1/32)
    norm_in_scale = 1.0 / norm_target_q

    export_cfg.norm_shift = norm_shift
    attn_denom_pow2 = round(math.log2(32.0 * 32.0 * math.sqrt(export_cfg.head_dim) / 16.0))
    export_cfg.attn_shift = max(4, min(14, attn_denom_pow2))

    # Calibrate logit_shift so the 256-entry cdf_exp_lut covers logit_span_real without tail clipping.
    # Use full CDF_TOTAL peak (2^24) so tail weights don't inflate 256x above the CDF-24 floor (1/2^24).
    logit_scale_real = head_scale * norm_in_scale
    step_real = max(logit_span_real / 240.0, 1.0 / 16.0)
    l_shift = max(0, min(12, int(math.ceil(math.log2(max(step_real / max(logit_scale_real, 1e-8), 1.0))))))
    export_cfg.logit_shift = l_shift
    real_per_step = logit_scale_real * (1 << l_shift)
    cdf_exp_lut = np.maximum(
        1,
        np.rint(np.exp(-np.arange(256, dtype=np.float64) * real_per_step) * float(CDF_TOTAL)),
    ).astype(np.uint32)

    def _q_gamma(param: torch.Tensor) -> np.ndarray:
        return np.rint(param.detach().cpu().float().numpy() * 4096.0).astype(np.int32)

    tensors: dict[str, np.ndarray] = {
        "rope_cos": rope_cos,
        "rope_sin": rope_sin,
        "attn_exp_lut": attn_exp_lut,
        "cdf_exp_lut": cdf_exp_lut,
        "silu_lut": silu_lut,
        "embed_w": embed_w,
        "final_gamma": _q_gamma(model.final_norm.weight),
        "head_w": head_w,
    }

    for l, blk in enumerate(model.layers):
        p = f"l{l}"
        tensors[f"{p}.g1"] = _q_gamma(blk.n1.weight)
        tensors[f"{p}.g2"] = _q_gamma(blk.n2.weight)
        tensors[f"{p}.gq"] = _q_gamma(blk.gq.weight)
        tensors[f"{p}.gk"] = _q_gamma(blk.gk.weight)

        # qkv output goes into RMSNorm (scale invariant!) — target scale 1/32
        w, m, sh = _quant_per_channel_linear(blk.qkv.weight.detach().cpu().float().numpy(), norm_in_scale, norm_in_scale)
        tensors[f"{p}.qkv_w"], tensors[f"{p}.qkv_m"], tensors[f"{p}.qkv_sh"] = w, m, sh

        # o output adds into residual stream (res_scale)
        w, m, sh = _quant_per_channel_linear(blk.o.weight.detach().cpu().float().numpy(), norm_in_scale, res_scale)
        tensors[f"{p}.o_w"], tensors[f"{p}.o_m"], tensors[f"{p}.o_sh"] = w, m, sh

        # gate/up feed SiLU LUT indexed with scale 1/32
        for nm, mod in (("gate", blk.gate), ("up", blk.up)):
            w, m, sh = _quant_per_channel_linear(mod.weight.detach().cpu().float().numpy(), norm_in_scale, 1.0 / 32.0)
            tensors[f"{p}.{nm}_w"], tensors[f"{p}.{nm}_m"], tensors[f"{p}.{nm}_sh"] = w, m, sh

        # down input is (silu_i8 * up_i8) >> 7, so effective scale is (1/32)*(1/32)*128 = 1/8
        w, m, sh = _quant_per_channel_linear(blk.down.weight.detach().cpu().float().numpy(), 1.0 / 8.0, res_scale)
        tensors[f"{p}.down_w"], tensors[f"{p}.down_m"], tensors[f"{p}.down_sh"] = w, m, sh

    return export_cfg, tensors


def _eval_int8_nll(
    export_cfg: PlmConfig,
    tensors: dict[str, np.ndarray],
    calib_batches: list[list[int]],
    device: str,
) -> float:
    """Measure exact integer CDF-24 cross-entropy (nats/token) on `calib_batches`."""
    enc = PlmBatchedEncoder(export_cfg, tensors, device=device)
    lut = tensors["cdf_exp_lut"].astype(np.int64)
    lsh = export_cfg.logit_shift
    rnd = (1 << (lsh - 1)) if lsh > 0 else 0
    rem = CDF_TOTAL - export_cfg.vocab_size
    total_nll = 0.0
    total_tok = 0
    for seq in calib_batches:
        if len(seq) < 2:
            continue
        in_ids = [0] + seq[:-1]
        il = enc.prefill_chunk_logits(in_ids)
        mx = il.max(axis=1, keepdims=True)
        dr = np.clip(((mx - il) + rnd) >> lsh, 0, 255)
        w = lut[dr]
        sum_w = w.sum(axis=1, keepdims=True)
        tok_w = w[np.arange(len(seq)), seq]
        width = 1 + (tok_w * rem) // sum_w[:, 0]
        tok_p = np.maximum(width.astype(np.float64) / float(CDF_TOTAL), 1e-12)
        total_nll += float(-np.log(tok_p).sum())
        total_tok += len(seq)
    return total_nll / max(1, total_tok)


def export_plm1_from_torch(
    model: CompactQwen3,
    cfg: PlmConfig,
    calib_ids: torch.Tensor,
    out_dir: Path,
) -> tuple[str, int, PlmConfig, dict[str, float]]:
    """Calibrate `(res_scale, logit_shift)` on `calib_ids` and bake exact PLM1 integer weights + LUTs."""
    model.eval()
    device = next(model.parameters()).device
    dev_str = device.type

    # Measure residual activation range across all layers + FP logit span (avoids ±127 residual clipping).
    with torch.no_grad():
        emb_max = float(model.embed.weight.abs().max().item())
        c_dev = calib_ids.to(device)
        x = model.embed(c_dev)
        res_p99 = [float(x.float().abs().quantile(0.99).item())]
        res_p995 = [float(x.float().abs().quantile(0.995).item())]
        res_p999 = [float(x.float().abs().quantile(0.999).item())]
        res_max = [float(x.float().abs().max().item())]
        t_len = x.shape[1]
        cos_s = model.cos[:, :, :t_len, :].to(x.dtype)
        sin_s = model.sin[:, :, :t_len, :].to(x.dtype)
        for layer in model.layers:
            x = layer(x, cos_s, sin_s)
            xf = x.float().abs()
            res_p99.append(float(xf.quantile(0.99).item()))
            res_p995.append(float(xf.quantile(0.995).item()))
            res_p999.append(float(xf.quantile(0.999).item()))
            res_max.append(float(xf.max().item()))
        logits_fp = model.head(model.final_norm(x)).float()
        span = (logits_fp.amax(dim=-1) - logits_fp.amin(dim=-1))
        logit_span_real = float(span.quantile(0.995).item())

    # Search candidate residual full-scale ranges (real value mapped to ±res_clip) via exact INT NLL.
    is_v2 = (cfg.version == 2)
    res_clip = 32767.0 if is_v2 else 127.0
    if is_v2:
        cand_reals = sorted({
            round(max(max(res_p999), 16.0) * 1.25, 3),
            round(max(max(res_max), 16.0) * 1.25, 3),
            round(max(max(res_max), 16.0) * 2.0, 3),
        })
    else:
        cand_reals = sorted({
            round(max(emb_max, 2.54), 3),
            round(max(res_p99), 3),
            round(max(res_p995), 3),
            round(max(res_p999), 3),
            round(max(res_max), 3),
            round(max(res_p99) * 1.5, 3),
            round(max(res_p995) * 1.5, 3),
            round(max(res_p995) * 2.0, 3),
        })
    calib_batches = [row.tolist() for row in calib_ids[:2].cpu()]
    best_nll = float("inf")
    best_res_real = cand_reals[0]
    best_cfg = cfg
    best_tensors: dict[str, np.ndarray] = {}
    for res_real in cand_reals:
        res_scale = max(res_real / res_clip, 1e-6)
        ecfg, tens = _build_plm1_tensors(model, cfg, res_scale, logit_span_real)
        nll = _eval_int8_nll(ecfg, tens, calib_batches, dev_str)
        if nll < best_nll:
            best_nll = nll
            best_res_real = res_real
            best_cfg = ecfg
            best_tensors = tens

    # Refine logit_shift around the analytic estimate via exact CDF-24 NLL (zero wire-format change).
    head_fp = model.head.weight.detach().cpu().float().numpy()
    logit_scale_real = (max(float(np.abs(head_fp).max()), 1e-6) / 127.0) * (1.0 / 32.0)
    base_lsh = best_cfg.logit_shift
    for cand_lsh in sorted({max(0, min(12, base_lsh + d)) for d in (-2, -1, 0, 1)}):
        if cand_lsh == best_cfg.logit_shift:
            continue
        ec = PlmConfig(**best_cfg.__dict__)
        ec.logit_shift = cand_lsh
        tt = dict(best_tensors)
        rps = logit_scale_real * (1 << cand_lsh)
        tt["cdf_exp_lut"] = np.maximum(
            1, np.rint(np.exp(-np.arange(256, dtype=np.float64) * rps) * float(CDF_TOTAL))
        ).astype(np.uint32)
        nll = _eval_int8_nll(ec, tt, calib_batches, dev_str)
        if nll < best_nll:
            best_nll = nll
            best_cfg = ec
            best_tensors = tt

    model_path = out_dir / "model.bin"
    sha = save_plm1(model_path, best_cfg, best_tensors)
    calib_info = {
        "plm_version": best_cfg.version,
        "res_real_full_scale": round(best_res_real, 4),
        "res_scale": round(best_res_real / res_clip, 6),
        "logit_span_p995": round(logit_span_real, 4),
        "logit_shift": best_cfg.logit_shift,
        "calib_int8_nll": round(best_nll, 4),
    }
    print(f"[export] calibrated {calib_info}")
    return sha, model_path.stat().st_size, best_cfg, calib_info


def _write_manifest(
    out_dir: Path,
    cfg: PlmConfig,
    n_params: int,
    model_sha: str,
    model_bytes: int,
    calib_info: dict[str, float],
    extra: dict[str, Any] | None = None,
) -> int:
    vocab_bytes = (out_dir / "vocab_bytes.bin").read_bytes()
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    manifest: dict[str, Any] = {
        "schema": "shardstow-model-manifest-v1",
        "codec_id": 3,
        "codec_name": "ilogs-qwen3-plm2-i16res-cdf24" if cfg.version == 2 else "ilogs-qwen3-plm1-cdf24",
        "params": n_params,
        "model_bin": "model.bin",
        "model_bytes": model_bytes,
        "model_sha256": model_sha,
        "vocab_bytes_bin": "vocab_bytes.bin",
        "vocab_bytes_sha256": vocab_sha,
        "config": cfg.__dict__,
        "calibration": calib_info,
        "cdf_total": CDF_TOTAL,
        "determinism_contract": "D3: integer-only CUDA / AVX2 / NEON / scalar",
    }
    if extra:
        manifest.update(extra)
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "model_manifest.json").write_bytes(manifest_bytes)
    return struct.unpack("<Q", hashlib.sha256(manifest_bytes).digest()[:8])[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Train compact Qwen3 prose model on cu124 GPU and export PLM1")
    ap.add_argument("--check-env", action="store_true")
    ap.add_argument("--corpus", type=Path, default=Path("bench/corpora/gutenberg_100mb.txt"))
    ap.add_argument("--out-dir", type=Path, default=Path("encoder/artifacts/plm-prose-v1"))
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-kv-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--train-bytes", type=int, default=20_000_000)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--tok-train-bytes", type=int, default=10_000_000)
    ap.add_argument("--val-interval", type=int, default=100)
    ap.add_argument("--skip-entropy-q16", type=int, default=65_536, help="1.0 bit in Q16")
    ap.add_argument("--reexport-from", type=Path, default=None, help="Re-export an existing model_fp.pt dir with calibrated INT8 PTQ")
    ap.add_argument("--plm-version", type=int, choices=[1, 2], default=1, help="PLM1 (i8 residual) or PLM2 (i16 residual)")
    ap.add_argument("--no-register", action="store_true", help="Skip auto-registering model in encoder/models_registry.json")
    args = ap.parse_args()

    if args.check_env:
        print(json.dumps(check_cuda_env(), indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.reexport_from is not None:
        import shutil
        src_dir = args.reexport_from
        ckpt = torch.load(src_dir / "model_fp.pt", map_location="cpu", weights_only=False)
        cfg = PlmConfig(**ckpt["cfg"])
        cfg.version = args.plm_version
        model = CompactQwen3(cfg).to(device).eval()
        model.load_state_dict(ckpt["state_dict"])
        n_params = sum(p.numel() for p in model.parameters())
        if src_dir.resolve() != args.out_dir.resolve():
            for fn in ("tokenizer.json", "vocab_bytes.bin"):
                shutil.copy2(src_dir / fn, args.out_dir / fn)
        tok = Tokenizer.from_file(str(args.out_dir / "tokenizer.json"))
        # Build 4 balanced calibration chunks from the training corpus (stride-sampled, first 40 MB).
        raw_bytes = args.corpus.read_bytes()
        n_tot = min(len(raw_bytes), args.train_bytes)
        seqs: list[list[int]] = []
        for frac in (0.15, 0.45, 0.72, 0.90):
            off = min(int(n_tot * frac), max(0, len(raw_bytes) - 16384))
            chunk = raw_bytes[off:off + 16384].decode("utf-8", errors="ignore")
            tids = tok.encode(chunk).ids[:cfg.max_seq_len]
            if len(tids) == cfg.max_seq_len:
                seqs.append(tids)
        calib_x = torch.tensor(seqs, dtype=torch.long)
        model_sha, model_bytes, export_cfg, calib_info = export_plm1_from_torch(model, cfg, calib_x, args.out_dir)
        manifest_id = _write_manifest(
            args.out_dir, export_cfg, n_params, model_sha, model_bytes, calib_info,
            extra={"reexported_from": str(src_dir)},
        )
        if not args.no_register:
            from model_registry import register_model
            register_model(args.out_dir, reexported_from=src_dir.name)
        print(f"[reexport] Exported calibrated PLM{export_cfg.version} model.bin ({model_bytes / 1e6:.2f} MB) sha256={model_sha[:16]}... manifest_id={manifest_id:#018x}")
        return 0

    print(f"[train] device={device} vocab={args.vocab_size} d={args.d_model} L={args.n_layers} steps={args.steps}")

    t0 = time.perf_counter()
    tok = train_byte_bpe(args.corpus, args.vocab_size, min(args.train_bytes, args.tok_train_bytes), args.out_dir)
    actual_vocab = tok.get_vocab_size()
    print(f"[train] Byte-BPE trained in {time.perf_counter() - t0:.1f}s (vocab={actual_vocab})")

    # Stream-tokenize in 8 MB reads -> 32 KB chunks (bounded RAM even on multi-GB corpora).
    t_tok = time.perf_counter()
    id_dt = np.uint16 if actual_vocab <= 65535 else np.int32
    id_chunks: list[np.ndarray] = []
    bytes_read = 0
    file_limit = min(args.train_bytes, args.corpus.stat().st_size)
    with args.corpus.open("rb") as f:
        while bytes_read < file_limit:
            blk = f.read(min(8 * 1024 * 1024, file_limit - bytes_read))
            if not blk:
                break
            bytes_read += len(blk)
            txt = blk.decode("utf-8", errors="ignore")
            pieces = [txt[i:i + 32768] for i in range(0, len(txt), 32768)]
            flat: list[int] = []
            for enc in tok.encode_batch(pieces):
                flat.extend(enc.ids)
            if flat:
                id_chunks.append(np.asarray(flat, dtype=id_dt))
    ids = np.concatenate(id_chunks) if id_chunks else np.empty(0, dtype=id_dt)
    del id_chunks
    print(f"[train] Tokenized {bytes_read / 1e6:.1f} MB in {time.perf_counter() - t_tok:.1f}s")
    split = int(len(ids) * 0.98)
    # Keep token arrays compact in CPU RAM; cast sampled slices to int64 on the fly.
    train_ids = ids[:split]
    val_ids = ids[split:]
    b_per_tok = bytes_read / max(1, len(ids))
    print(f"[train] tokens: train={len(train_ids):,} val={len(val_ids):,} ({b_per_tok:.2f} B/tok, dtype={id_dt.__name__})")

    cfg = PlmConfig(
        vocab_size=actual_vocab,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        head_dim=args.d_model // args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
        ngram_order=4,
        skip_entropy_q16=args.skip_entropy_q16,
        version=args.plm_version,
    )
    torch.manual_seed(42)
    model = CompactQwen3(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] params={n_params / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    seq = cfg.max_seq_len
    bs = args.batch_size
    grad_accum = max(1, args.grad_accum)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t_start = time.perf_counter()
    rng = np.random.default_rng(42)

    def sample_batch(src: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        starts = rng.integers(0, len(src) - seq - 1, size=bs)
        x_np = np.stack([src[s:s + seq] for s in starts]).astype(np.int64, copy=False)
        y_np = np.stack([src[s + 1:s + seq + 1] for s in starts]).astype(np.int64, copy=False)
        return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)

    model.train()
    best_val_loss = float("inf")
    best_step = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    for step in range(1, args.steps + 1):
        # Linear warmup (first 2%) + cosine LR decay
        warmup = max(1, args.steps // 50)
        if step <= warmup:
            cur_lr = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            cur_lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(grad_accum):
            x, y = sample_batch(train_ids)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, actual_vocab), y.view(-1)) / grad_accum
            loss.backward()
            loss_val += float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.val_interval == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vlosses = []
                for _ in range(4):
                    vx, vy = sample_batch(val_ids)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        vlogits = model(vx)
                        vlosses.append(F.cross_entropy(vlogits.view(-1, actual_vocab), vy.view(-1)).item())
                vloss = sum(vlosses) / len(vlosses)
            if vloss < best_val_loss:
                best_val_loss = vloss
                best_step = step
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()
            bpt = vloss / math.log(2.0)
            est_bpb = bpt / b_per_tok
            mark = " *" if step == best_step else ""
            print(
                f"  step {step:5d}/{args.steps} | train_loss={loss_val:.3f} | "
                f"val_loss={vloss:.3f} (~{est_bpb:.3f} bpb FP){mark} | elapsed={time.perf_counter() - t_start:.1f}s"
            )

    if best_state_dict is not None:
        print(f"[train] Restoring best checkpoint from step {best_step} (val_loss={best_val_loss:.3f})")
        model.load_state_dict(best_state_dict)

    # Save float checkpoint for reproducibility / future QAT / re-export calibration
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict(), "best_step": best_step, "best_val_loss": best_val_loss}, args.out_dir / "model_fp.pt")

    # Export calibrated exact deterministic PLM1/PLM2 integer binary
    calib_x, _ = sample_batch(val_ids)
    model_sha, model_bytes, export_cfg, calib_info = export_plm1_from_torch(model, cfg, calib_x[:4].cpu(), args.out_dir)
    manifest_id = _write_manifest(
        args.out_dir, export_cfg, n_params, model_sha, model_bytes, calib_info,
        extra={"best_step": best_step, "best_val_loss": round(best_val_loss, 4)},
    )
    if not args.no_register:
        from model_registry import register_model
        register_model(
            args.out_dir,
            training={
                "corpus": str(args.corpus),
                "train_bytes": bytes_read,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "grad_accum": grad_accum,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "best_step": best_step,
                "best_val_loss": round(best_val_loss, 4),
                "bytes_per_token": round(b_per_tok, 2),
            },
        )
    print(f"[train] Exported PLM{export_cfg.version} model.bin ({model_bytes / 1e6:.2f} MB) sha256={model_sha[:16]}... manifest_id={manifest_id:#018x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
