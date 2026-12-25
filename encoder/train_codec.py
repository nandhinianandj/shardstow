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

from plm_codec import CDF_TOTAL, PlmConfig, save_plm1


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


def export_plm1_from_torch(
    model: CompactQwen3,
    cfg: PlmConfig,
    calib_ids: torch.Tensor,
    out_dir: Path,
) -> tuple[str, int]:
    """Calibrate activation scales on `calib_ids` and bake exact PLM1 integer weights + LUTs."""
    model.eval()
    device = next(model.parameters()).device

    # Measure layer input activation RMS/max scales via forward pass on a small calibration batch
    act_scale = 0.02  # typical normalized INT8 scale: real = q * scale (q in [-127, 127])
    with torch.no_grad():
        emb_max = float(model.embed.weight.abs().max().item())
        emb_scale = max(emb_max / 127.0, 1e-6)
        # Estimate hidden RMS scale after final norm
        x = model.embed(calib_ids.to(device))
        for layer in model.layers:
            x = layer(x, model.cos[:, :, :x.shape[1], :].to(x.dtype), model.sin[:, :, :x.shape[1], :].to(x.dtype))
        logits_fp = model.head(model.final_norm(x))
        logit_std = float(logits_fp.float().std().item())
        _ = logit_std

    # Bake deterministic LUTs (never computed at runtime in Rust!)
    half = cfg.head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, half, dtype=np.float64) / half))
    pos = np.arange(cfg.max_seq_len, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    rope_cos = np.clip(np.rint(np.cos(freqs) * (1 << 14)), -16384, 16384).astype(np.int16)
    rope_sin = np.clip(np.rint(np.sin(freqs) * (1 << 14)), -16384, 16384).astype(np.int16)

    # Attention exp LUT: score is shifted INT8 dot product (typical range [-100, +100])
    attn_exp_lut = np.maximum(1, np.rint(np.exp(-np.arange(256) / 16.0) * 65536.0)).astype(np.uint32)
    # SiLU LUT: maps int8 gate in [-127..127] (scale ≈ 4/127 -> real [-4..4]) to int8 output
    xs = (np.arange(256) - 128) / 32.0
    silu_vals = xs / (1.0 + np.exp(-xs))
    silu_lut = np.clip(np.rint(silu_vals * 32.0), -127, 127).astype(np.int8)

    # Quantize embeddings & LM head (choose fixed common scale for residual stream)
    res_scale = max(emb_scale, act_scale)
    embed_w = np.clip(np.rint(model.embed.weight.detach().cpu().float().numpy() / res_scale), -127, 127).astype(np.int8)
    head_fp = model.head.weight.detach().cpu().float().numpy()
    head_max = max(float(np.abs(head_fp).max()), 1e-6)
    head_scale = head_max / 127.0
    head_w = np.clip(np.rint(head_fp / head_scale), -127, 127).astype(np.int8)

    # Choose norm_shift = 20 + 12 = 32 so gamma_q12=4096 (1.0) maps rms=1.0 -> q_out=1.0*norm_q_scale
    # Specifically, int_rms_norm outputs: y_i = clamp(x_i * (2^20 / rms(x_i8)) * gamma_q12 >> norm_shift)
    # Setting gamma_q12 = round(w * 4096) and norm_shift = 27 means normalized RMS(y_i) ≈ 32 (great dynamic range inside [-127,127]!)
    norm_shift = 27
    norm_target_q = 32.0  # RMS(y_i8) ≈ 32 -> real = y_i8 * (1/32)
    norm_in_scale = 1.0 / norm_target_q

    cfg.norm_shift = norm_shift
    # q_rot, k_rot have RMS ~32 -> scaled dot-product real = dot / (32 * 32 * sqrt(head_dim)).
    # With attn_exp_lut[d] = exp(-d / 16), pick attn_shift so 16 score units ≈ 1.0 real unit.
    attn_denom_pow2 = round(math.log2(32.0 * 32.0 * math.sqrt(cfg.head_dim) / 16.0))
    cfg.attn_shift = max(4, min(14, attn_denom_pow2))
    # Compute integer logit scale for CDF-24 exp LUT: real logit = int_logit * head_scale * norm_in_scale
    # delta_shifted = (max_l - l) >> logit_shift; want exp(-delta_shifted / cdf_exp_div) = exp(-real_delta)
    # => real_delta = delta_shifted * (2^logit_shift * head_scale * norm_in_scale)
    logit_scale_real = head_scale * norm_in_scale
    # Pick logit_shift so 1 step in delta_shifted ≈ 1/16 nat (16 steps = 1.0 nat, 255 steps ≈ 16 nats!)
    target_step = 1.0 / 16.0
    l_shift = max(0, min(12, int(round(math.log2(max(target_step / max(logit_scale_real, 1e-8), 1.0))))))
    cfg.logit_shift = l_shift
    real_per_step = logit_scale_real * (1 << l_shift)
    cdf_exp_lut = np.maximum(
        1,
        np.rint(np.exp(-np.arange(256, dtype=np.float64) * real_per_step) * 65536.0),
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

    model_path = out_dir / "model.bin"
    sha = save_plm1(model_path, cfg, tensors)
    return sha, model_path.stat().st_size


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
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--skip-entropy-q16", type=int, default=65_536, help="1.0 bit in Q16")
    args = ap.parse_args()

    if args.check_env:
        print(json.dumps(check_cuda_env(), indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device} vocab={args.vocab_size} d={args.d_model} L={args.n_layers} steps={args.steps}")

    t0 = time.perf_counter()
    tok = train_byte_bpe(args.corpus, args.vocab_size, min(args.train_bytes, 10_000_000), args.out_dir)
    actual_vocab = tok.get_vocab_size()
    print(f"[train] Byte-BPE trained in {time.perf_counter() - t0:.1f}s (vocab={actual_vocab})")

    # Tokenize in 32 KB chunks via multi-threaded encode_batch (avoids O(n^2) single-string stalls on messy PDFs)
    t_tok = time.perf_counter()
    raw_train = args.corpus.read_bytes()[:args.train_bytes].decode("utf-8", errors="ignore")
    chunks = [raw_train[i:i + 32768] for i in range(0, len(raw_train), 32768)]
    encoded_all: list[int] = []
    for batch_start in range(0, len(chunks), 256):
        for enc in tok.encode_batch(chunks[batch_start:batch_start + 256]):
            encoded_all.extend(enc.ids)
    ids = np.array(encoded_all, dtype=np.int32)
    del chunks, encoded_all
    print(f"[train] Tokenized in {time.perf_counter() - t_tok:.1f}s")
    split = int(len(ids) * 0.98)
    train_ids = torch.from_numpy(ids[:split].astype(np.int64))
    val_ids = torch.from_numpy(ids[split:].astype(np.int64))
    print(f"[train] tokens: train={len(train_ids):,} val={len(val_ids):,} ({len(raw_train)/max(1,len(ids)):.2f} B/tok)")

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
    )
    torch.manual_seed(42)
    model = CompactQwen3(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] params={n_params / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    seq = cfg.max_seq_len
    bs = args.batch_size
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t_start = time.perf_counter()

    def sample_batch(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(0, len(src) - seq - 1, (bs,))
        x = torch.stack([src[s:s + seq] for s in starts]).to(device)
        y = torch.stack([src[s + 1:s + seq + 1] for s in starts]).to(device)
        return x, y

    model.train()
    for step in range(1, args.steps + 1):
        # Cosine LR decay
        prog = step / args.steps
        cur_lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x, y = sample_batch(train_ids)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, actual_vocab), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 100 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = sample_batch(val_ids)
                vlogits = model(vx)
                vloss = F.cross_entropy(vlogits.view(-1, actual_vocab), vy.view(-1)).item()
            model.train()
            bpt = vloss / math.log(2.0)
            est_bpb = bpt / (len(raw_train) / len(ids))
            print(
                f"  step {step:4d}/{args.steps} | train_loss={loss.item():.3f} | "
                f"val_loss={vloss:.3f} (~{est_bpb:.3f} bpb FP) | elapsed={time.perf_counter() - t_start:.1f}s"
            )

    # Save float checkpoint for reproducibility / future QAT
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, args.out_dir / "model_fp.pt")

    # Export exact deterministic PLM1 integer binary
    calib_x, _ = sample_batch(val_ids)
    model_sha, model_bytes = export_plm1_from_torch(model, cfg, calib_x[:2, :128], args.out_dir)
    vocab_bytes = (args.out_dir / "vocab_bytes.bin").read_bytes()
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()

    manifest = {
        "schema": "pocketlib-model-manifest-v1",
        "codec_id": 3,
        "codec_name": "ilogs-qwen3-plm1-cdf24",
        "params": n_params,
        "model_bin": "model.bin",
        "model_bytes": model_bytes,
        "model_sha256": model_sha,
        "vocab_bytes_bin": "vocab_bytes.bin",
        "vocab_bytes_sha256": vocab_sha,
        "config": cfg.__dict__,
        "cdf_total": CDF_TOTAL,
        "determinism_contract": "D3: integer-only CUDA / AVX2 / NEON / scalar",
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (args.out_dir / "model_manifest.json").write_bytes(manifest_bytes)
    manifest_id = struct.unpack("<Q", hashlib.sha256(manifest_bytes).digest()[:8])[0]
    print(f"[train] Exported PLM1 model.bin ({model_bytes / 1e6:.2f} MB) sha256={model_sha[:16]}... manifest_id={manifest_id:#018x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
