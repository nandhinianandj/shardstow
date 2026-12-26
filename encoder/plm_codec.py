"""PLM1 — ShardStow Deterministic Integer Model v1 (Spec v1.0 Decision D3).

Shared exact integer equations executed identically by:
  - Python / PyTorch (`encoder/pack_vault.py`, supports CUDA-batched integer matmul prefill)
  - Rust CPU (`crates/shardstow-codecs/src/ilogs_int.rs`, AVX2 / NEON / scalar `dot_i8`)

Zero floating point anywhere in inference, RMSNorm, RoPE, attention, SiLU, softmax, CDF-24,
or online 1..4-gram confidence skipping.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PLM_MAGIC = b"PLM1"
PLM_VERSION = 1
PLM2_MAGIC = b"PLM2"
PLM2_VERSION = 2
CDF_BITS = 24
CDF_TOTAL = 1 << CDF_BITS  # 16,777,216
MAX_CONTINUATIONS = 64
HASH_BASE = 1_000_003
MASK64 = (1 << 64) - 1


def trunc_div_i64(a: int, b: int) -> int:
    """Integer division truncating toward zero (matches Rust `i64 / i64`)."""
    if a >= 0:
        return a // b
    return -((-a) // b)


def log2_q16(x: int) -> int:
    """Exact bit-for-bit match of Rust `int_coder::log2_q16`."""
    assert x > 0
    int_log = x.bit_length() - 1
    if int_log <= 32:
        m = x << (32 - int_log)
    else:
        m = x >> (int_log - 32)
    one = 1 << 32
    two = 2 << 32
    frac = 0
    for bit in range(15, -1, -1):
        m = (m * m) >> 32
        if m >= two:
            frac |= 1 << bit
            m >>= 1
        elif m < one:
            m = one
    return (int_log << 16) | frac


def clamp_i8(v: int) -> int:
    if v < -127:
        return -127
    if v > 127:
        return 127
    return v


def clamp_i8_np(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, -127, 127).astype(np.int8)


def clamp_i16(v: int) -> int:
    if v < -32767:
        return -32767
    if v > 32767:
        return 32767
    return v


def requant_i8_np(acc: np.ndarray, mult: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """(acc * mult + round) >> shift, clamped to [-127, 127], exact int64."""
    prod = acc.astype(np.int64) * mult.astype(np.int64)
    sh = shift.astype(np.int64)
    rnd = np.where(sh > 0, (1 << np.maximum(sh - 1, 0)).astype(np.int64), 0)
    # Match Rust arithmetic right shift for signed int64
    out = (prod + rnd) >> sh
    return np.clip(out, -127, 127).astype(np.int8)


def requant_i16_np(acc: np.ndarray, mult: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """(acc * mult + round) >> shift, clamped to [-32767, 32767], exact int64 (PLM2 residual)."""
    prod = acc.astype(np.int64) * mult.astype(np.int64)
    sh = shift.astype(np.int64)
    rnd = np.where(sh > 0, (1 << np.maximum(sh - 1, 0)).astype(np.int64), 0)
    out = (prod + rnd) >> sh
    return np.clip(out, -32767, 32767).astype(np.int16)


def int_rms_norm_np(x_i8: np.ndarray, gamma_q12: np.ndarray, eps_int: int, out_shift: int) -> np.ndarray:
    """Pure-integer RMSNorm matching Rust `int_rms_norm` bit-for-bit.

    x_i8: shape (D,) int8
    gamma_q12: shape (D,) int32
    """
    d = x_i8.shape[0]
    x64 = x_i8.astype(np.int64)
    sum_sq = int(np.sum(x64 * x64, dtype=np.int64))
    mean_sq = sum_sq // d
    denom = max(1, math.isqrt(mean_sq + eps_int))
    inv_rms_q20 = (1 << 20) // denom
    prod = x64 * inv_rms_q20 * gamma_q12.astype(np.int64)
    if out_shift > 0:
        prod = (prod + (1 << (out_shift - 1))) >> out_shift
    return np.clip(prod, -127, 127).astype(np.int8)


class IntArithEncoder:
    """Bit-exact counterpart of Rust `int_coder::IntArithEncoder` (CDF-24)."""

    def __init__(self) -> None:
        self.low = 0
        self.high = 0xFFFFFFFF
        self.pending = 0
        self.bits = bytearray()
        self.cur_byte = 0
        self.bit_pos = 0

    def _push_bit(self, bit: int) -> None:
        self.cur_byte = ((self.cur_byte << 1) | (bit & 1)) & 0xFF
        self.bit_pos += 1
        if self.bit_pos == 8:
            self.bits.append(self.cur_byte)
            self.cur_byte = 0
            self.bit_pos = 0

    def _emit_with_pending(self, bit: int) -> None:
        self._push_bit(bit)
        opp = bit ^ 1
        while self.pending > 0:
            self._push_bit(opp)
            self.pending -= 1

    def encode(self, cum_lo: int, cum_hi: int, total: int = CDF_TOTAL) -> None:
        assert 0 <= cum_lo < cum_hi <= total <= CDF_TOTAL
        rng = (self.high - self.low) + 1
        new_high = self.low + (rng * cum_hi) // total - 1
        new_low = self.low + (rng * cum_lo) // total
        self.low = new_low
        self.high = new_high

        half = 0x80000000
        quarter = 0x40000000
        three_quarter = 0xC0000000
        mask = 0xFFFFFFFF
        while True:
            if self.high < half:
                self._emit_with_pending(0)
            elif self.low >= half:
                self._emit_with_pending(1)
                self.low -= half
                self.high -= half
            elif self.low >= quarter and self.high < three_quarter:
                self.pending += 1
                self.low -= quarter
                self.high -= quarter
            else:
                break
            self.low = (self.low << 1) & mask
            self.high = ((self.high << 1) | 1) & mask

    def finish(self) -> bytes:
        self.pending += 1
        if self.low < 0x40000000:
            self._emit_with_pending(0)
        else:
            self._emit_with_pending(1)
        if self.bit_pos > 0:
            self.cur_byte = (self.cur_byte << (8 - self.bit_pos)) & 0xFF
            self.bits.append(self.cur_byte)
        return bytes(self.bits)


class IntNgramSkip:
    """Bit-exact match of Rust `int_coder::IntNgramSkip` (64-entry cap, Q16 entropy)."""

    def __init__(self, max_order: int = 4, skip_entropy_q16: int = 98_304) -> None:
        self.max_order = max(1, min(4, max_order))
        self.skip_entropy_q16 = skip_entropy_q16
        self.tables: list[dict[int, list[list[int]]]] = [{} for _ in range(self.max_order)]

    @staticmethod
    def _hash_ctx(ctx: list[int]) -> int:
        h = 0
        for tok in ctx:
            h = (h * HASH_BASE + (tok + 1)) & MASK64
        return h

    def query_table(self, history: list[int]) -> tuple[list[list[int]], int, int] | None:
        """Return (entries, total_count, best_tok) when entropy <= threshold."""
        n = len(history)
        for order in range(self.max_order, 0, -1):
            if n < order:
                continue
            key = self._hash_ctx(history[n - order:])
            entries = self.tables[order - 1].get(key)
            if not entries:
                continue
            total = sum(c for _, c in entries)
            if total < 4:
                continue
            log_tot = log2_q16(total)
            weighted = sum(c * log2_q16(c) for _, c in entries)
            h_q16 = max(0, log_tot - (weighted // total))
            if h_q16 <= self.skip_entropy_q16:
                # Match Rust max_by_key tie-breaking (last maximum wins in Rust Iterator::max_by_key)
                best_tok = entries[0][0]
                best_cnt = entries[0][1]
                for t, c in entries[1:]:
                    if c >= best_cnt:
                        best_cnt = c
                        best_tok = t
                return entries, total, best_tok
            return None
        return None

    def observe(self, history: list[int], next_tok: int) -> None:
        n = len(history)
        for order in range(1, self.max_order + 1):
            if n < order:
                continue
            key = self._hash_ctx(history[n - order:])
            bucket = self.tables[order - 1].get(key)
            if bucket is None:
                self.tables[order - 1][key] = [[next_tok, 1]]
                continue
            found = False
            for pair in bucket:
                if pair[0] == next_tok:
                    pair[1] = min(0xFFFFFFFF, pair[1] + 1)
                    found = True
                    break
            if not found and len(bucket) < MAX_CONTINUATIONS:
                bucket.append([next_tok, 1])


def cdf_interval_from_ngram(entries: list[list[int]], total_obs: int, best_tok: int, vocab_size: int, target_tok: int) -> tuple[int, int]:
    """Exact integer CDF-24 interval for a skipped position (zero neural call)."""
    rem = CDF_TOTAL - vocab_size
    extra = [0] * vocab_size
    used = 0
    for tok, cnt in entries:
        add = (cnt * rem) // total_obs
        extra[tok] += add
        used += add
    extra[best_tok] += rem - used
    # Prefix sum
    lo = target_tok + sum(extra[:target_tok])
    hi = lo + 1 + extra[target_tok]
    return lo, hi


def cdf_interval_from_logits(logits_i32: np.ndarray, exp_lut_u32: np.ndarray, logit_shift: int, target_tok: int) -> tuple[int, int]:
    """Exact integer CDF-24 interval from int32 logits using baked `exp_lut_u32[256]`."""
    vocab_size = int(logits_i32.shape[0])
    max_l = int(logits_i32.max())
    # Argmax matching Rust: first index with max_l
    best_idx = int(np.argmax(logits_i32))
    delta = max_l - logits_i32.astype(np.int64)
    if logit_shift > 0:
        delta = (delta + (1 << (logit_shift - 1))) >> logit_shift
    delta = np.clip(delta, 0, 255)
    weights = exp_lut_u32[delta].astype(np.int64)
    sum_w = int(weights.sum())
    rem = CDF_TOTAL - vocab_size
    extra = (weights * rem) // sum_w
    leftover = rem - int(extra.sum())
    extra[best_idx] += leftover
    lo = target_tok + int(extra[:target_tok].sum())
    hi = lo + 1 + int(extra[target_tok])
    return lo, hi


@dataclass
class PlmConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    max_seq_len: int
    ngram_order: int = 4
    skip_entropy_q16: int = 98_304
    eps_int: int = 1
    norm_shift: int = 32
    attn_shift: int = 5
    logit_shift: int = 5
    version: int = 1


def save_plm1(path: Path, cfg: PlmConfig, tensors: dict[str, np.ndarray]) -> str:
    """Serialize config + integer LUTs + per-layer tensors to `PLM1` (v1) or `PLM2` (v2, i16 residual)."""
    if cfg.version == PLM2_VERSION:
        magic, ver = PLM2_MAGIC, PLM2_VERSION
    else:
        magic, ver = PLM_MAGIC, PLM_VERSION
    header = struct.pack(
        "<4s15I",
        magic,
        ver,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.d_ff,
        cfg.max_seq_len,
        cfg.ngram_order,
        cfg.skip_entropy_q16,
        cfg.eps_int,
        cfg.norm_shift,
        cfg.attn_shift,
        cfg.logit_shift,
    )
    assert len(header) == 64

    order = [
        "rope_cos",    # (max_seq_len, head_dim // 2) i16
        "rope_sin",    # (max_seq_len, head_dim // 2) i16
        "attn_exp_lut",# (256,) u32
        "cdf_exp_lut", # (256,) u32
        "silu_lut",    # (256,) i8
        "embed_w",     # (vocab_size, d_model) i8 (PLM1) or i16 (PLM2)
        "final_gamma", # (d_model,) i32
        "head_w",      # (vocab_size, d_model) i8
    ]
    for l in range(cfg.n_layers):
        p = f"l{l}"
        order.extend([
            f"{p}.g1", f"{p}.g2", f"{p}.gq", f"{p}.gk",  # i32
            f"{p}.qkv_w", f"{p}.qkv_m", f"{p}.qkv_sh",   # i8, i64, u8
            f"{p}.o_w", f"{p}.o_m", f"{p}.o_sh",
            f"{p}.gate_w", f"{p}.gate_m", f"{p}.gate_sh",
            f"{p}.up_w", f"{p}.up_m", f"{p}.up_sh",
            f"{p}.down_w", f"{p}.down_m", f"{p}.down_sh",
        ])

    buf = bytearray(header)
    for name in order:
        arr = np.ascontiguousarray(tensors[name])
        buf.extend(arr.tobytes())
    raw = bytes(buf)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def load_plm1(path: Path) -> tuple[PlmConfig, dict[str, np.ndarray]]:
    data = path.read_bytes()
    if data[:4] not in (PLM_MAGIC, PLM2_MAGIC):
        raise ValueError(f"bad PLM magic in {path}")
    vals = struct.unpack("<4s15I", data[:64])
    ver = vals[1]
    assert (vals[0] == PLM_MAGIC and ver == PLM_VERSION) or (vals[0] == PLM2_MAGIC and ver == PLM2_VERSION), (
        f"mismatched PLM magic/version: {vals[0]!r} / {ver}"
    )
    cfg = PlmConfig(
        vocab_size=vals[2],
        d_model=vals[3],
        n_layers=vals[4],
        n_heads=vals[5],
        n_kv_heads=vals[6],
        head_dim=vals[7],
        d_ff=vals[8],
        max_seq_len=vals[9],
        ngram_order=vals[10],
        skip_entropy_q16=vals[11],
        eps_int=vals[12],
        norm_shift=vals[13],
        attn_shift=vals[14],
        logit_shift=vals[15],
        version=ver,
    )
    off = 64

    def take(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        nonlocal off
        n = math.prod(shape)
        dt = np.dtype(dtype)
        nbytes = n * dt.itemsize
        arr = np.frombuffer(data, dtype=dt, count=n, offset=off).reshape(shape).copy()
        off += nbytes
        return arr

    embed_dt = np.int16 if ver == PLM2_VERSION else np.int8
    tensors: dict[str, np.ndarray] = {
        "rope_cos": take((cfg.max_seq_len, cfg.head_dim // 2), np.int16),
        "rope_sin": take((cfg.max_seq_len, cfg.head_dim // 2), np.int16),
        "attn_exp_lut": take((256,), np.uint32),
        "cdf_exp_lut": take((256,), np.uint32),
        "silu_lut": take((256,), np.int8),
        "embed_w": take((cfg.vocab_size, cfg.d_model), embed_dt),
        "final_gamma": take((cfg.d_model,), np.int32),
        "head_w": take((cfg.vocab_size, cfg.d_model), np.int8),
    }
    qkv_out = (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim
    o_in = cfg.n_heads * cfg.head_dim
    for l in range(cfg.n_layers):
        p = f"l{l}"
        tensors[f"{p}.g1"] = take((cfg.d_model,), np.int32)
        tensors[f"{p}.g2"] = take((cfg.d_model,), np.int32)
        tensors[f"{p}.gq"] = take((cfg.head_dim,), np.int32)
        tensors[f"{p}.gk"] = take((cfg.head_dim,), np.int32)
        for nm, out_d, in_d in [
            ("qkv", qkv_out, cfg.d_model),
            ("o", cfg.d_model, o_in),
            ("gate", cfg.d_ff, cfg.d_model),
            ("up", cfg.d_ff, cfg.d_model),
            ("down", cfg.d_model, cfg.d_ff),
        ]:
            tensors[f"{p}.{nm}_w"] = take((out_d, in_d), np.int8)
            tensors[f"{p}.{nm}_m"] = take((out_d,), np.int64)
            tensors[f"{p}.{nm}_sh"] = take((out_d,), np.uint8)
    assert off == len(data), f"PLM1 trailing bytes: {len(data) - off}"
    return cfg, tensors


class PlmIntRunner:
    """Reference integer-only forward runner (bit-exact with Rust `ilogs_int.rs`).

    Uses integer `torch` matmul on CUDA for fast batched prefill encoding when `device="cuda"`
    and exact NumPy `int64` arithmetic everywhere else.
    """

    def __init__(self, cfg: PlmConfig, tensors: dict[str, np.ndarray], device: str = "cpu") -> None:
        self.cfg = cfg
        self.t = tensors
        self.device = device
        self.k_cache: list[list[np.ndarray]] = [[] for _ in range(cfg.n_layers)]
        self.v_cache: list[list[np.ndarray]] = [[] for _ in range(cfg.n_layers)]

    def reset_kv(self) -> None:
        for l in range(self.cfg.n_layers):
            self.k_cache[l].clear()
            self.v_cache[l].clear()

    def _linear(self, x_i8: np.ndarray, w_i8: np.ndarray, m_i64: np.ndarray, sh_u8: np.ndarray) -> np.ndarray:
        # Exact INT32 matmul (sum of i8*i8 fits safely in i32 for D <= 130,000)
        acc = (w_i8.astype(np.int32) @ x_i8.astype(np.int32)).astype(np.int64)
        return requant_i8_np(acc, m_i64, sh_u8)

    def _linear_res(self, x_i8: np.ndarray, w_i8: np.ndarray, m_i64: np.ndarray, sh_u8: np.ndarray) -> np.ndarray:
        acc = (w_i8.astype(np.int32) @ x_i8.astype(np.int32)).astype(np.int64)
        if self.cfg.version == PLM2_VERSION:
            return requant_i16_np(acc, m_i64, sh_u8)
        return requant_i8_np(acc, m_i64, sh_u8)

    def _rope(self, vec_i8: np.ndarray, pos: int) -> np.ndarray:
        hd = self.cfg.head_dim
        half = hd // 2
        c = self.t["rope_cos"][pos].astype(np.int64)
        s = self.t["rope_sin"][pos].astype(np.int64)
        v0 = vec_i8[:half].astype(np.int64)
        v1 = vec_i8[half:].astype(np.int64)
        o0 = (v0 * c - v1 * s + (1 << 13)) >> 14
        o1 = (v0 * s + v1 * c + (1 << 13)) >> 14
        out = np.empty(hd, dtype=np.int8)
        out[:half] = np.clip(o0, -127, 127)
        out[half:] = np.clip(o1, -127, 127)
        return out

    def step(self, token_id: int, pos: int, need_logits: bool = True) -> np.ndarray | None:
        """Advance KV cache by one token at `pos`. Set `need_logits=False` on N-gram skip."""
        cfg = self.cfg
        t = self.t
        x = t["embed_w"][token_id].copy()
        hd = cfg.head_dim
        g = cfg.n_heads // cfg.n_kv_heads
        exp_lut = t["attn_exp_lut"]
        silu_lut = t["silu_lut"]

        for l in range(cfg.n_layers):
            p = f"l{l}"
            xn = int_rms_norm_np(x, t[f"{p}.g1"], cfg.eps_int, cfg.norm_shift)
            qkv = self._linear(xn, t[f"{p}.qkv_w"], t[f"{p}.qkv_m"], t[f"{p}.qkv_sh"])
            q_end = cfg.n_heads * hd
            k_end = q_end + cfg.n_kv_heads * hd
            q_all = qkv[:q_end].reshape(cfg.n_heads, hd)
            k_all = qkv[q_end:k_end].reshape(cfg.n_kv_heads, hd)
            v_all = qkv[k_end:].reshape(cfg.n_kv_heads, hd).copy()

            q_rot = np.empty_like(q_all)
            for h in range(cfg.n_heads):
                qn = int_rms_norm_np(q_all[h], t[f"{p}.gq"], cfg.eps_int, cfg.norm_shift)
                q_rot[h] = self._rope(qn, pos)
            k_rot = np.empty_like(k_all)
            for kh in range(cfg.n_kv_heads):
                kn = int_rms_norm_np(k_all[kh], t[f"{p}.gk"], cfg.eps_int, cfg.norm_shift)
                k_rot[kh] = self._rope(kn, pos)

            self.k_cache[l].append(k_rot)
            self.v_cache[l].append(v_all)
            seq_len = len(self.k_cache[l])

            attn_out = np.empty((cfg.n_heads, hd), dtype=np.int8)
            for h in range(cfg.n_heads):
                kh = h // g
                qh = q_rot[h].astype(np.int32)
                scores = np.empty(seq_len, dtype=np.int64)
                for j in range(seq_len):
                    dot = int(np.dot(qh, self.k_cache[l][j][kh].astype(np.int32)))
                    scores[j] = dot >> cfg.attn_shift
                mx = int(scores.max())
                sum_w = 0
                acc_v = np.zeros(hd, dtype=np.int64)
                for j in range(seq_len):
                    d = mx - int(scores[j])
                    if d < 0:
                        d = 0
                    elif d > 255:
                        d = 255
                    w = int(exp_lut[d])
                    sum_w += w
                    acc_v += w * self.v_cache[l][j][kh].astype(np.int64)
                for d_idx in range(hd):
                    attn_out[h, d_idx] = clamp_i8(trunc_div_i64(int(acc_v[d_idx]), sum_w))

            ao = self._linear_res(attn_out.reshape(-1), t[f"{p}.o_w"], t[f"{p}.o_m"], t[f"{p}.o_sh"])
            if cfg.version == PLM2_VERSION:
                x = np.clip(x.astype(np.int32) + ao.astype(np.int32), -32767, 32767).astype(np.int16)
            else:
                x = np.clip(x.astype(np.int32) + ao.astype(np.int32), -127, 127).astype(np.int8)

            xn2 = int_rms_norm_np(x, t[f"{p}.g2"], cfg.eps_int, cfg.norm_shift)
            gate = self._linear(xn2, t[f"{p}.gate_w"], t[f"{p}.gate_m"], t[f"{p}.gate_sh"])
            up = self._linear(xn2, t[f"{p}.up_w"], t[f"{p}.up_m"], t[f"{p}.up_sh"])
            g_act = silu_lut[gate.astype(np.int32) + 128].astype(np.int32)
            mid = np.clip((g_act * up.astype(np.int32)) >> 7, -127, 127).astype(np.int8)
            dn = self._linear_res(mid, t[f"{p}.down_w"], t[f"{p}.down_m"], t[f"{p}.down_sh"])
            if cfg.version == PLM2_VERSION:
                x = np.clip(x.astype(np.int32) + dn.astype(np.int32), -32767, 32767).astype(np.int16)
            else:
                x = np.clip(x.astype(np.int32) + dn.astype(np.int32), -127, 127).astype(np.int8)

        if not need_logits:
            return None
        xf = int_rms_norm_np(x, t["final_gamma"], cfg.eps_int, cfg.norm_shift)
        logits = t["head_w"].astype(np.int32) @ xf.astype(np.int32)
        return logits


def encode_tokens_plm1(runner: PlmIntRunner, tokens: list[int], bos_id: int = 0) -> bytes:
    """Encode token sequence into exact deterministic PLM1 CDF-24 + N-gram-skip bitstream.

    Stream layout:
      [4] u32 LE token_count | arithmetic_coded_bytes...
    """
    cfg = runner.cfg
    runner.reset_kv()
    ngram = IntNgramSkip(max_order=cfg.ngram_order, skip_entropy_q16=cfg.skip_entropy_q16)
    enc = IntArithEncoder()
    history: list[int] = []
    skipped = 0

    prev_tok = bos_id
    for i, tok in enumerate(tokens):
        pos = i % cfg.max_seq_len
        if i > 0 and pos == 0:
            runner.reset_kv()
        ng_hit = ngram.query_table(history)
        if ng_hit is not None:
            entries, total_obs, best_tok = ng_hit
            lo, hi = cdf_interval_from_ngram(entries, total_obs, best_tok, cfg.vocab_size, tok)
            enc.encode(lo, hi, CDF_TOTAL)
            # Keep KV cache in sync with exact integer state (skip LM head matmul!)
            runner.step(prev_tok, pos, need_logits=False)
            skipped += 1
        else:
            logits = runner.step(prev_tok, pos, need_logits=True)
            assert logits is not None
            lo, hi = cdf_interval_from_logits(logits, runner.t["cdf_exp_lut"], cfg.logit_shift, tok)
            enc.encode(lo, hi, CDF_TOTAL)
        ngram.observe(history, tok)
        history.append(tok)
        prev_tok = tok

    body = enc.finish()
    return struct.pack("<I", len(tokens)) + body, skipped


def _isqrt_exact_int64(n: "Any") -> "Any":
    """Exact floor(sqrt(n)) for non-negative int64 torch tensor (matches Python math.isqrt)."""
    import torch
    s = torch.floor(torch.sqrt(n.to(torch.float64))).to(torch.int64)
    # Integer correction guarantees exact floor(sqrt(n)) for all u63 inputs
    s = torch.where((s + 1) * (s + 1) <= n, s + 1, s)
    s = torch.where(s * s > n, s - 1, s)
    return s


def _exact_mm_i32(x_i8: "Any", w_i8: "Any") -> "Any":
    """Exact integer matmul `x_i8 (T, K) @ w_i8 (N, K)^T -> int64 (T, N)` on CUDA or CPU.

    Uses IEEE FP32 (TF32 disabled) when K <= 1024 (max |sum| = 127^2*1024 = 16.5M < 2^24 = 16.77M,
    strictly exact integer!) and FP64 (53-bit exact mantissa) for K > 1024.
    """
    import torch
    k = x_i8.shape[-1]
    if k <= 1024:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            out = torch.matmul(x_i8.to(torch.float32), w_i8.to(torch.float32).t())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return out.to(torch.int64)
    return torch.matmul(x_i8.to(torch.float64), w_i8.to(torch.float64).t()).to(torch.int64)


class PlmBatchedEncoder:
    """CUDA/CPU batched exact integer prefill encoder for PLM1 (bit-identical to PlmIntRunner & Rust)."""

    def __init__(self, cfg: PlmConfig, tensors: dict[str, np.ndarray], device: str = "cuda") -> None:
        import torch
        self.cfg = cfg
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(self.device) for k, v in tensors.items()}
        # Precompute int64 helpers for fast exact requantization
        self.rnd_norm = (1 << (cfg.norm_shift - 1)) if cfg.norm_shift > 0 else 0
        self.rnd_logit = (1 << (cfg.logit_shift - 1)) if cfg.logit_shift > 0 else 0
        self.rem = CDF_TOTAL - cfg.vocab_size
        self.layer_meta: list[dict[str, Any]] = []
        for l in range(cfg.n_layers):
            p = f"l{l}"
            meta: dict[str, Any] = {}
            for nm in ("qkv", "o", "gate", "up", "down"):
                sh = self.t[f"{p}.{nm}_sh"].to(torch.int64)
                meta[f"{nm}_sh"] = sh
                meta[f"{nm}_rnd"] = torch.where(sh > 0, (torch.ones_like(sh) << torch.clamp(sh - 1, min=0)), torch.zeros_like(sh))
            self.layer_meta.append(meta)

        self._use_triton = False
        self._use_int_mm = False
        self._w_i8_t: dict[str, Any] = {}
        self._w_f32_t: dict[str, Any] = {}
        if self.device.type == "cuda":
            try:
                import triton_plm as _tp
                self._tp = _tp
                self._use_triton = True
                self._attn_lut_i32 = self.t["attn_exp_lut"].to(torch.int32).contiguous()
                self._cdf_lut_i64 = self.t["cdf_exp_lut"].to(torch.int64).contiguous()
                self._use_int_mm = hasattr(torch, "_int_mm") and (cfg.d_model % 8 == 0) and (cfg.d_ff % 8 == 0) and (cfg.vocab_size % 8 == 0)
                if self._use_int_mm:
                    # Zero extra VRAM: .t() is a column-major view over existing int8 weights!
                    for k, v in self.t.items():
                        if k.endswith("_w") and k != "embed_w":
                            self._w_i8_t[k] = v.t()
                else:
                    for k, v in self.t.items():
                        if (k.endswith("_w") and k != "embed_w") and v.shape[-1] <= 1024:
                            self._w_f32_t[k] = v.to(torch.float32).t().contiguous()
            except ImportError:
                pass

    def _rms_norm(self, x_i8: "Any", gamma_i32: "Any") -> "Any":
        import torch
        x64 = x_i8.to(torch.int64)
        d = x64.shape[-1]
        sum_sq = (x64 * x64).sum(dim=-1, keepdim=True)
        mean_sq = torch.div(sum_sq, d, rounding_mode="floor")
        denom = torch.clamp(_isqrt_exact_int64(mean_sq + self.cfg.eps_int), min=1)
        inv_q20 = torch.div(1 << 20, denom, rounding_mode="floor")
        prod = x64 * inv_q20 * gamma_i32.to(torch.int64)
        if self.cfg.norm_shift > 0:
            prod = (prod + self.rnd_norm) >> self.cfg.norm_shift
        return torch.clamp(prod, -127, 127).to(torch.int8)

    def _linear(self, x_i8: "Any", layer_idx: int, nm: str, to_i16: bool = False) -> "Any":
        import torch
        p = f"l{layer_idx}.{nm}"
        acc = _exact_mm_i32(x_i8, self.t[f"{p}_w"])
        m = self.t[f"{p}_m"]
        meta = self.layer_meta[layer_idx]
        prod = acc * m + meta[f"{nm}_rnd"]
        # PyTorch bitwise_right_shift matches arithmetic right shift for signed int64
        out = torch.bitwise_right_shift(prod, meta[f"{nm}_sh"])
        if to_i16:
            return torch.clamp(out, -32767, 32767).to(torch.int16)
        return torch.clamp(out, -127, 127).to(torch.int8)

    def _rope(self, x_i8: "Any") -> "Any":
        """x_i8: (T, H, hd)."""
        import torch
        t_len, _, hd = x_i8.shape
        half = hd // 2
        c = self.t["rope_cos"][:t_len].to(torch.int64)[:, None, :]
        s = self.t["rope_sin"][:t_len].to(torch.int64)[:, None, :]
        v0 = x_i8[..., :half].to(torch.int64)
        v1 = x_i8[..., half:].to(torch.int64)
        rnd = 1 << 13
        o0 = torch.clamp((v0 * c - v1 * s + rnd) >> 14, -127, 127).to(torch.int8)
        o1 = torch.clamp((v0 * s + v1 * c + rnd) >> 14, -127, 127).to(torch.int8)
        return torch.cat([o0, o1], dim=-1)

    def prefill_chunk_logits(self, input_ids: list[int]) -> np.ndarray:
        """Return exact int32 logits `(T, vocab_size)` for one independent chunk (T <= max_seq_len)."""
        import torch
        cfg = self.cfg
        t_len = len(input_ids)
        hd = cfg.head_dim
        g = cfg.n_heads // cfg.n_kv_heads
        q_end = cfg.n_heads * hd
        k_end = q_end + cfg.n_kv_heads * hd
        exp_lut = self.t["attn_exp_lut"].to(torch.int64)
        silu_lut = self.t["silu_lut"]

        idx = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        x = self.t["embed_w"][idx]  # (T, D) int8
        causal = torch.triu(torch.ones((t_len, t_len), dtype=torch.bool, device=self.device), diagonal=1)

        with torch.no_grad():
            for l in range(cfg.n_layers):
                p = f"l{l}"
                xn = self._rms_norm(x, self.t[f"{p}.g1"])
                qkv = self._linear(xn, l, "qkv")
                q = self._rope(self._rms_norm(qkv[:, :q_end].view(t_len, cfg.n_heads, hd), self.t[f"{p}.gq"]))
                k = self._rope(self._rms_norm(qkv[:, q_end:k_end].view(t_len, cfg.n_kv_heads, hd), self.t[f"{p}.gk"]))
                v = qkv[:, k_end:].view(t_len, cfg.n_kv_heads, hd)

                # Head-major exact causal integer attention
                attn_heads = []
                for h in range(cfg.n_heads):
                    kh = h // g
                    qh = q[:, h, :]     # (T, hd) int8
                    kk = k[:, kh, :]    # (T, hd) int8
                    vk = v[:, kh, :]    # (T, hd) int8
                    dots = _exact_mm_i32(qh, kk)  # (T, T) int64
                    scores = torch.bitwise_right_shift(dots, cfg.attn_shift)
                    # Mask future keys with very negative sentinel so max is over valid keys only
                    masked = scores.masked_fill(causal, -(1 << 60))
                    mx = masked.amax(dim=-1, keepdim=True)
                    diff = torch.clamp(mx - scores, min=0, max=255)
                    w = exp_lut[diff].masked_fill(causal, 0)  # (T, T) int64
                    sum_w = w.sum(dim=-1, keepdim=True)       # (T, 1) int64
                    # Exact integer matmul w @ v (sum w <= 512*65536 = 3.35e7, *127 = 4.26e9 << 2^53)
                    acc_v = torch.matmul(w.to(torch.float64), vk.to(torch.float64)).to(torch.int64)
                    out_h = torch.clamp(torch.div(acc_v, sum_w, rounding_mode="trunc"), -127, 127).to(torch.int8)
                    attn_heads.append(out_h)
                attn_out = torch.cat(attn_heads, dim=-1)  # (T, n_heads * hd)
                ao = self._linear(attn_out, l, "o", to_i16=(cfg.version == PLM2_VERSION))
                if cfg.version == PLM2_VERSION:
                    x = torch.clamp(x.to(torch.int32) + ao.to(torch.int32), -32767, 32767).to(torch.int16)
                else:
                    x = torch.clamp(x.to(torch.int32) + ao.to(torch.int32), -127, 127).to(torch.int8)

                xn2 = self._rms_norm(x, self.t[f"{p}.g2"])
                gate = self._linear(xn2, l, "gate")
                up = self._linear(xn2, l, "up")
                g_act = silu_lut[gate.to(torch.int64) + 128].to(torch.int32)
                mid = torch.clamp(torch.bitwise_right_shift(g_act * up.to(torch.int32), 7), -127, 127).to(torch.int8)
                dn = self._linear(mid, l, "down", to_i16=(cfg.version == PLM2_VERSION))
                if cfg.version == PLM2_VERSION:
                    x = torch.clamp(x.to(torch.int32) + dn.to(torch.int32), -32767, 32767).to(torch.int16)
                else:
                    x = torch.clamp(x.to(torch.int32) + dn.to(torch.int32), -127, 127).to(torch.int8)

            xf = self._rms_norm(x, self.t["final_gamma"])
            logits = _exact_mm_i32(xf, self.t["head_w"]).to(torch.int32)
        return logits.cpu().numpy()

    def encode_tokens(self, tokens: list[int], bos_id: int = 0) -> tuple[bytes, int]:
        """Encode tokens using batched exact CUDA/CPU prefill + exact CDF-24 + IntNgramSkip."""
        cfg = self.cfg
        ngram = IntNgramSkip(max_order=cfg.ngram_order, skip_entropy_q16=cfg.skip_entropy_q16)
        enc = IntArithEncoder()
        history: list[int] = []
        skipped = 0
        exp_lut_np = self.t["cdf_exp_lut"].cpu().numpy()
        ms = cfg.max_seq_len

        for base in range(0, len(tokens), ms):
            chunk = tokens[base:base + ms]
            # Input token at position j is prev_tok (bos at base, else tokens[base - 1])
            prev_lead = bos_id if base == 0 else tokens[base - 1]
            in_ids = [prev_lead] + chunk[:-1]
            chunk_logits = self.prefill_chunk_logits(in_ids)
            for j, tok in enumerate(chunk):
                ng_hit = ngram.query_table(history)
                if ng_hit is not None:
                    entries, total_obs, best_tok = ng_hit
                    lo, hi = cdf_interval_from_ngram(entries, total_obs, best_tok, cfg.vocab_size, tok)
                    enc.encode(lo, hi, CDF_TOTAL)
                    skipped += 1
                else:
                    lo, hi = cdf_interval_from_logits(chunk_logits[j], exp_lut_np, cfg.logit_shift, tok)
                    enc.encode(lo, hi, CDF_TOTAL)
                ngram.observe(history, tok)
                history.append(tok)

        body = enc.finish()
        return struct.pack("<I", len(tokens)) + body, skipped

    def _rms_norm_f(self, x_i8: "Any", gamma_i32: "Any") -> "Any":
        return self._rms_norm(x_i8, gamma_i32)

    def _exact_mm_batched(self, x_i8: "Any", w_i8: "Any") -> "Any":
        """Exact integer matmul `(..., K) @ (N, K)^T -> (..., N)` in int64."""
        import torch
        k = x_i8.shape[-1]
        if k <= 1024:
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                out = torch.matmul(x_i8.to(torch.float32), w_i8.to(torch.float32).t())
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            return out.to(torch.int64)
        return torch.matmul(x_i8.to(torch.float64), w_i8.to(torch.float64).t()).to(torch.int64)

    def _linear_batched(self, x_i8: "Any", layer_idx: int, nm: str, to_i16: bool = False) -> "Any":
        import torch
        p = f"l{layer_idx}.{nm}"
        acc = self._exact_mm_batched(x_i8, self.t[f"{p}_w"])
        m = self.t[f"{p}_m"]
        meta = self.layer_meta[layer_idx]
        prod = acc * m + meta[f"{nm}_rnd"]
        out = torch.bitwise_right_shift(prod, meta[f"{nm}_sh"])
        if to_i16:
            return torch.clamp(out, -32767, 32767).to(torch.int16)
        return torch.clamp(out, -127, 127).to(torch.int8)

    def _rope_batched(self, x_i8: "Any") -> "Any":
        """x_i8: (B, T, H, hd)."""
        import torch
        _, t_len, _, hd = x_i8.shape
        half = hd // 2
        c = self.t["rope_cos"][:t_len].to(torch.int64)[None, :, None, :]
        s = self.t["rope_sin"][:t_len].to(torch.int64)[None, :, None, :]
        v0 = x_i8[..., :half].to(torch.int64)
        v1 = x_i8[..., half:].to(torch.int64)
        rnd = 1 << 13
        o0 = torch.clamp((v0 * c - v1 * s + rnd) >> 14, -127, 127).to(torch.int8)
        o1 = torch.clamp((v0 * s + v1 * c + rnd) >> 14, -127, 127).to(torch.int8)
        return torch.cat([o0, o1], dim=-1)

    def prefill_batch_cdf_bounds(
        self,
        in_ids_bt: np.ndarray,
        target_ids_bt: np.ndarray,
        cdf_sub_batch: int = 4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact batched GPU/CPU forward returning ONLY `(lo_u32, hi_u32)` of shape `(B, T)`.

        Avoids copying `(B, T, V)` int32 logits to CPU (4,096x less PCIe traffic for V=8192),
        uses exact split-FP32 `w @ v` for `T <= 512` (32x faster than FP64 on consumer GPUs),
        and guarantees bit-exact equality with `prefill_chunk_logits` + `cdf_interval_from_logits`.
        """
        import torch
        cfg = self.cfg
        b_sz, t_len = in_ids_bt.shape
        hd = cfg.head_dim
        g = cfg.n_heads // cfg.n_kv_heads
        q_end = cfg.n_heads * hd
        k_end = q_end + cfg.n_kv_heads * hd
        exp_lut = self.t["attn_exp_lut"].to(torch.int64)
        cdf_lut_i64 = self.t["cdf_exp_lut"].to(torch.int64)
        silu_lut = self.t["silu_lut"]
        v_sz = cfg.vocab_size
        rem = self.rem

        idx = torch.from_numpy(np.ascontiguousarray(in_ids_bt, dtype=np.int64)).to(self.device)
        tgt_all = torch.from_numpy(np.ascontiguousarray(target_ids_bt, dtype=np.int64)).to(self.device)
        x = self.t["embed_w"][idx]  # (B, T, D) int8
        causal = torch.triu(torch.ones((t_len, t_len), dtype=torch.bool, device=self.device), diagonal=1)
        arange_v = torch.arange(v_sz, dtype=torch.int64, device=self.device).view(1, 1, v_sz)

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.no_grad():
                if self._use_triton:
                    tp = self._tp
                    use_tc_mm = self._use_int_mm and (b_sz * t_len > 16)
                    use_tc_attn = (t_len % 32 == 0) and (t_len % 64 == 0) and (hd >= 16) and ((hd & (hd - 1)) == 0)
                    m_rows = b_sz * t_len

                    is_v2 = (cfg.version == PLM2_VERSION)

                    def _lin_fast(inp_3d: Any, key: str, m_vec: Any, sh_vec: Any, to_i16: bool = False) -> Any:
                        if use_tc_mm:
                            acc_i32 = torch._int_mm(inp_3d.contiguous().view(m_rows, -1), self._w_i8_t[key])
                            if to_i16:
                                return tp.requant_i32_to_i16_triton(acc_i32, m_vec, sh_vec).view(b_sz, t_len, -1)
                            return tp.requant_i32_to_i8_triton(acc_i32, m_vec, sh_vec).view(b_sz, t_len, -1)
                        acc_f32 = torch.matmul(inp_3d.to(torch.float32), self._w_f32_t[key])
                        if to_i16:
                            return tp.requant_f32_to_i16_triton(acc_f32, m_vec, sh_vec)
                        return tp.requant_f32_to_i8_triton(acc_f32, m_vec, sh_vec)

                    for l in range(cfg.n_layers):
                        p = f"l{l}"
                        xn = tp.rms_norm_i8_triton(x, self.t[f"{p}.g1"], cfg.eps_int, cfg.norm_shift)
                        qkv = _lin_fast(xn, f"{p}.qkv_w", self.t[f"{p}.qkv_m"], self.t[f"{p}.qkv_sh"])
                        q = tp.rms_norm_rope_bhtd_triton(
                            qkv[..., :q_end].view(b_sz, t_len, cfg.n_heads, hd),
                            self.t[f"{p}.gq"],
                            self.t["rope_cos"],
                            self.t["rope_sin"],
                            cfg.eps_int,
                            cfg.norm_shift,
                        )
                        k = tp.rms_norm_rope_bhtd_triton(
                            qkv[..., q_end:k_end].view(b_sz, t_len, cfg.n_kv_heads, hd),
                            self.t[f"{p}.gk"],
                            self.t["rope_cos"],
                            self.t["rope_sin"],
                            cfg.eps_int,
                            cfg.norm_shift,
                        )
                        v = qkv[..., k_end:].view(b_sz, t_len, cfg.n_kv_heads, hd).transpose(1, 2)
                        if use_tc_attn:
                            attn_out = tp.attn_tc_2pass_triton(
                                q, k, v, self._attn_lut_i32, cfg.attn_shift, cfg.n_heads, cfg.n_kv_heads
                            )
                        else:
                            k_rep = k.repeat_interleave(g, dim=1) if g > 1 else k
                            dots_f32 = torch.matmul(q.to(torch.float32), k_rep.to(torch.float32).transpose(-1, -2))
                            attn_out = tp.softmax_wv_exact_triton(
                                dots_f32, v, self._attn_lut_i32, cfg.attn_shift, cfg.n_heads, cfg.n_kv_heads
                            )
                        ao = _lin_fast(attn_out, f"{p}.o_w", self.t[f"{p}.o_m"], self.t[f"{p}.o_sh"], to_i16=is_v2)
                        if is_v2:
                            x = torch.clamp(x.to(torch.int32) + ao.to(torch.int32), -32767, 32767).to(torch.int16)
                        else:
                            x = torch.clamp(x.to(torch.int16) + ao.to(torch.int16), -127, 127).to(torch.int8)

                        xn2 = tp.rms_norm_i8_triton(x, self.t[f"{p}.g2"], cfg.eps_int, cfg.norm_shift)
                        gate = _lin_fast(xn2, f"{p}.gate_w", self.t[f"{p}.gate_m"], self.t[f"{p}.gate_sh"])
                        up = _lin_fast(xn2, f"{p}.up_w", self.t[f"{p}.up_m"], self.t[f"{p}.up_sh"])
                        mid = tp.silu_mul_i8_triton(gate, up, silu_lut)
                        dn = _lin_fast(mid, f"{p}.down_w", self.t[f"{p}.down_m"], self.t[f"{p}.down_sh"], to_i16=is_v2)
                        if is_v2:
                            x = torch.clamp(x.to(torch.int32) + dn.to(torch.int32), -32767, 32767).to(torch.int16)
                        else:
                            x = torch.clamp(x.to(torch.int16) + dn.to(torch.int16), -127, 127).to(torch.int8)

                    xf = tp.rms_norm_i8_triton(x, self.t["final_gamma"], cfg.eps_int, cfg.norm_shift)
                    lo_out = torch.empty((b_sz, t_len), dtype=torch.int32, device=self.device)
                    hi_out = torch.empty((b_sz, t_len), dtype=torch.int32, device=self.device)
                    for bs0 in range(0, b_sz, cdf_sub_batch):
                        bs1 = min(b_sz, bs0 + cdf_sub_batch)
                        if use_tc_mm and (bs1 - bs0) * t_len > 16:
                            logits_i32 = torch._int_mm(
                                xf[bs0:bs1].contiguous().view((bs1 - bs0) * t_len, -1), self._w_i8_t["head_w"]
                            ).view(bs1 - bs0, t_len, v_sz)
                            lo_s, hi_s = tp.cdf_bounds_i32_triton(
                                logits_i32, tgt_all[bs0:bs1], self._cdf_lut_i64, v_sz, rem, cfg.logit_shift
                            )
                        else:
                            logits_f32 = torch.matmul(xf[bs0:bs1].to(torch.float32), self._w_f32_t["head_w"])
                            lo_s, hi_s = tp.cdf_bounds_triton(
                                logits_f32, tgt_all[bs0:bs1], self._cdf_lut_i64, v_sz, rem, cfg.logit_shift
                            )
                        lo_out[bs0:bs1] = lo_s
                        hi_out[bs0:bs1] = hi_s
                    return lo_out.cpu().numpy().view(np.uint32), hi_out.cpu().numpy().view(np.uint32)

                for l in range(cfg.n_layers):
                    p = f"l{l}"
                    xn = self._rms_norm(x, self.t[f"{p}.g1"])
                    qkv = self._linear_batched(xn, l, "qkv")
                    q = self._rope_batched(
                        self._rms_norm(qkv[..., :q_end].view(b_sz, t_len, cfg.n_heads, hd), self.t[f"{p}.gq"])
                    ).transpose(1, 2)  # (B, H, T, hd)
                    k = self._rope_batched(
                        self._rms_norm(qkv[..., q_end:k_end].view(b_sz, t_len, cfg.n_kv_heads, hd), self.t[f"{p}.gk"])
                    ).transpose(1, 2)  # (B, n_kv, T, hd)
                    v = qkv[..., k_end:].view(b_sz, t_len, cfg.n_kv_heads, hd).transpose(1, 2)
                    if g > 1:
                        k = k.repeat_interleave(g, dim=1)
                        v = v.repeat_interleave(g, dim=1)

                    # Exact dot products (hd <= 1024 -> exact in IEEE FP32 with TF32 off)
                    dots = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-1, -2)).to(torch.int64)
                    scores = torch.bitwise_right_shift(dots, cfg.attn_shift)
                    masked = scores.masked_fill(causal.view(1, 1, t_len, t_len), -(1 << 60))
                    mx = masked.amax(dim=-1, keepdim=True)
                    diff = torch.clamp(mx - scores, min=0, max=255)
                    w = exp_lut[diff].masked_fill(causal.view(1, 1, t_len, t_len), 0)
                    sum_w = w.sum(dim=-1, keepdim=True)

                    if t_len <= 512:
                        # Exact split-FP32: w <= 65536 => w_lo in [0,255], w_hi in [0,256];
                        # max |dot| = 512 * 256 * 127 = 16,646,144 < 2^24 (strictly exact!).
                        w_lo = (w & 0xFF).to(torch.float32)
                        w_hi = torch.bitwise_right_shift(w, 8).to(torch.float32)
                        v_f32 = v.to(torch.float32)
                        acc_v = torch.matmul(w_lo, v_f32).to(torch.int64) + (
                            torch.matmul(w_hi, v_f32).to(torch.int64) << 8
                        )
                    else:
                        acc_v = torch.matmul(w.to(torch.float64), v.to(torch.float64)).to(torch.int64)
                    out_h = torch.clamp(torch.div(acc_v, sum_w, rounding_mode="trunc"), -127, 127).to(torch.int8)
                    attn_out = out_h.transpose(1, 2).contiguous().view(b_sz, t_len, cfg.n_heads * hd)
                    ao = self._linear_batched(attn_out, l, "o", to_i16=(cfg.version == PLM2_VERSION))
                    if cfg.version == PLM2_VERSION:
                        x = torch.clamp(x.to(torch.int32) + ao.to(torch.int32), -32767, 32767).to(torch.int16)
                    else:
                        x = torch.clamp(x.to(torch.int32) + ao.to(torch.int32), -127, 127).to(torch.int8)

                    xn2 = self._rms_norm(x, self.t[f"{p}.g2"])
                    gate = self._linear_batched(xn2, l, "gate")
                    up = self._linear_batched(xn2, l, "up")
                    g_act = silu_lut[gate.to(torch.int64) + 128].to(torch.int32)
                    mid = torch.clamp(torch.bitwise_right_shift(g_act * up.to(torch.int32), 7), -127, 127).to(torch.int8)
                    dn = self._linear_batched(mid, l, "down", to_i16=(cfg.version == PLM2_VERSION))
                    if cfg.version == PLM2_VERSION:
                        x = torch.clamp(x.to(torch.int32) + dn.to(torch.int32), -32767, 32767).to(torch.int16)
                    else:
                        x = torch.clamp(x.to(torch.int32) + dn.to(torch.int32), -127, 127).to(torch.int8)

                xf = self._rms_norm(x, self.t["final_gamma"])
                lo_out = torch.empty((b_sz, t_len), dtype=torch.int64, device=self.device)
                hi_out = torch.empty((b_sz, t_len), dtype=torch.int64, device=self.device)
                lsh = cfg.logit_shift
                rnd_l = self.rnd_logit

                # Sub-batch LM head + CDF reduction to bound peak VRAM cleanly even at large batch_chunks.
                for bs0 in range(0, b_sz, cdf_sub_batch):
                    bs1 = min(b_sz, bs0 + cdf_sub_batch)
                    logits = self._exact_mm_batched(xf[bs0:bs1], self.t["head_w"]).to(torch.int32)
                    mx_l = logits.amax(dim=-1, keepdim=True)
                    best_idx = torch.where(logits == mx_l, arange_v, v_sz).amin(dim=-1)
                    delta = mx_l.to(torch.int64) - logits.to(torch.int64)
                    if lsh > 0:
                        delta = torch.bitwise_right_shift(delta + rnd_l, lsh)
                    delta = torch.clamp(delta, 0, 255)
                    weights = cdf_lut_i64[delta]
                    sum_w = weights.sum(dim=-1, keepdim=True)
                    extra = torch.div(weights * rem, sum_w, rounding_mode="floor")
                    leftover = rem - extra.sum(dim=-1)
                    tgt = tgt_all[bs0:bs1]
                    mask_lt = arange_v < tgt.unsqueeze(-1)
                    lo = tgt + (extra * mask_lt).sum(dim=-1) + torch.where(best_idx < tgt, leftover, 0)
                    tok_extra = extra.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) + torch.where(best_idx == tgt, leftover, 0)
                    lo_out[bs0:bs1] = lo
                    hi_out[bs0:bs1] = lo + 1 + tok_extra
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        return lo_out.cpu().numpy().astype(np.uint32), hi_out.cpu().numpy().astype(np.uint32)

    def encode_chapters_batch(
        self,
        chapters_tokens: list[list[int]],
        bos_id: int = 0,
        batch_chunks: int = 16,
        workers: int = 8,
    ) -> list[tuple[bytes, int]]:
        """Encode many chapters using batched exact GPU CDF bounds + multithreaded C11 `fast_cdf`."""
        from concurrent.futures import ThreadPoolExecutor
        from fast_cdf import pack_chapter_fast

        cfg = self.cfg
        ms = cfg.max_seq_len
        jobs: list[tuple[int, int, int]] = []  # (chapter_idx, base, real_len)
        in_rows: list[np.ndarray] = []
        tgt_rows: list[np.ndarray] = []

        for ci, toks in enumerate(chapters_tokens):
            for base in range(0, len(toks), ms):
                chunk = toks[base:base + ms]
                rlen = len(chunk)
                prev_lead = bos_id if base == 0 else toks[base - 1]
                in_arr = np.zeros(ms, dtype=np.int64)
                tgt_arr = np.zeros(ms, dtype=np.int64)
                in_arr[0] = prev_lead
                if rlen > 1:
                    in_arr[1:rlen] = chunk[:-1]
                tgt_arr[:rlen] = chunk
                jobs.append((ci, base, rlen))
                in_rows.append(in_arr)
                tgt_rows.append(tgt_arr)

        lo_per_ch = [np.empty(len(t), dtype=np.uint32) for t in chapters_tokens]
        hi_per_ch = [np.empty(len(t), dtype=np.uint32) for t in chapters_tokens]
        remaining_chunks = [0] * len(chapters_tokens)
        for ci, _, _ in jobs:
            remaining_chunks[ci] += 1

        def _finish(ci: int) -> tuple[bytes, int]:
            return pack_chapter_fast(
                np.asarray(chapters_tokens[ci], dtype=np.int32),
                lo_per_ch[ci],
                hi_per_ch[ci],
                cfg.vocab_size,
                cfg.ngram_order,
                cfg.skip_entropy_q16,
            )

        # Overlap CPU C11 fast_cdf packing with GPU batches as each chapter's last chunk completes.
        if workers > 1 and len(chapters_tokens) > 1:
            futures: list[Any] = [None] * len(chapters_tokens)
            with ThreadPoolExecutor(max_workers=min(workers, len(chapters_tokens))) as pool:
                for j0 in range(0, len(jobs), batch_chunks):
                    j1 = min(len(jobs), j0 + batch_chunks)
                    in_bt = np.stack(in_rows[j0:j1], axis=0)
                    tgt_bt = np.stack(tgt_rows[j0:j1], axis=0)
                    lo_bt, hi_bt = self.prefill_batch_cdf_bounds(in_bt, tgt_bt)
                    for k, (ci, base, rlen) in enumerate(jobs[j0:j1]):
                        lo_per_ch[ci][base:base + rlen] = lo_bt[k, :rlen]
                        hi_per_ch[ci][base:base + rlen] = hi_bt[k, :rlen]
                        remaining_chunks[ci] -= 1
                        if remaining_chunks[ci] == 0:
                            futures[ci] = pool.submit(_finish, ci)
                return [f.result() for f in futures]

        for j0 in range(0, len(jobs), batch_chunks):
            j1 = min(len(jobs), j0 + batch_chunks)
            in_bt = np.stack(in_rows[j0:j1], axis=0)
            tgt_bt = np.stack(tgt_rows[j0:j1], axis=0)
            lo_bt, hi_bt = self.prefill_batch_cdf_bounds(in_bt, tgt_bt)
            for k, (ci, base, rlen) in enumerate(jobs[j0:j1]):
                lo_per_ch[ci][base:base + rlen] = lo_bt[k, :rlen]
                hi_per_ch[ci][base:base + rlen] = hi_bt[k, :rlen]
        return [_finish(ci) for ci in range(len(chapters_tokens))]
