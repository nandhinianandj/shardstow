"""Exact integer Triton kernels for fast TB-scale PLM1 offline packing (Decision D3).

Every kernel performs bit-for-bit identical integer math to `encoder/plm_codec.py` and
`crates/shardstow-codecs/src/ilogs_int.rs` while eliminating `int64` global-memory traffic
and fusing multi-pass softmax/requant/CDF reductions into registers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _iclamp(x, lo, hi):
    return tl.minimum(tl.maximum(x, lo), hi)


@triton.jit
def _isqrt_u64_newton(n):
    # Exact floor(sqrt(n)) for non-negative int64 n (<= 2^40 in RMSNorm).
    # Initial guess via float64 sqrt + exact integer correction.
    s = tl.extra.cuda.libdevice.sqrt(n.to(tl.float64)).to(tl.int64)
    s = tl.where((s + 1) * (s + 1) <= n, s + 1, s)
    s = tl.where(s * s > n, s - 1, s)
    return tl.maximum(s, 1)


@triton.jit
def _rms_norm_i8_kernel(
    X_ptr,
    G_ptr,
    OUT_ptr,
    D: tl.constexpr,
    eps_int,
    norm_shift: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(X_ptr + row * D + offs, mask=mask, other=0).to(tl.int64)
    g = tl.load(G_ptr + offs, mask=mask, other=0).to(tl.int64)
    sum_sq = tl.sum(x * x, axis=0)
    mean_sq = sum_sq // D
    denom = _isqrt_u64_newton(mean_sq + eps_int)
    inv_q20 = (1 << 20) // denom
    prod = x * inv_q20 * g
    if norm_shift > 0:
        rnd = 1 << (norm_shift - 1)
        prod = (prod + rnd) >> norm_shift
    out = _iclamp(prod, -127, 127).to(tl.int8)
    tl.store(OUT_ptr + row * D + offs, out, mask=mask)


def rms_norm_i8_triton(x_i8: torch.Tensor, gamma_i32: torch.Tensor, eps_int: int, norm_shift: int) -> torch.Tensor:
    orig_shape = x_i8.shape
    d = orig_shape[-1]
    x_2d = x_i8.contiguous().view(-1, d)
    n_rows = x_2d.shape[0]
    # Allocate explicit int8 output so the same kernel accepts int8 (PLM1) or int16 (PLM2) residuals.
    out = torch.empty((n_rows, d), dtype=torch.int8, device=x_i8.device)
    block_d = triton.next_power_of_2(d)
    _rms_norm_i8_kernel[(n_rows,)](
        x_2d, gamma_i32, out, D=d, eps_int=int(eps_int), norm_shift=norm_shift, BLOCK_D=block_d
    )
    return out.view(orig_shape)


@triton.jit
def _requant_i32_to_i8_kernel(
    ACC_ptr,
    M_ptr,
    SH_ptr,
    OUT_ptr,
    N_ROWS,
    OUT_D,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < OUT_D
    acc = tl.load(ACC_ptr + row * OUT_D + offs, mask=mask, other=0).to(tl.int64)
    m = tl.load(M_ptr + offs, mask=mask, other=0).to(tl.int64)
    sh = tl.load(SH_ptr + offs, mask=mask, other=0).to(tl.int64)
    rnd = tl.where(sh > 0, (tl.full((BLOCK_C,), 1, tl.int64) << tl.maximum(sh - 1, 0)), 0)
    val = (acc * m + rnd) >> sh
    out = _iclamp(val, -127, 127).to(tl.int8)
    tl.store(OUT_ptr + row * OUT_D + offs, out, mask=mask)


def requant_i32_to_i8_triton(acc_i32: torch.Tensor, m_i64: torch.Tensor, sh_u8: torch.Tensor) -> torch.Tensor:
    orig_shape = acc_i32.shape
    out_d = orig_shape[-1]
    acc_2d = acc_i32.contiguous().view(-1, out_d)
    n_rows = acc_2d.shape[0]
    out = torch.empty((n_rows, out_d), dtype=torch.int8, device=acc_i32.device)
    grid = (n_rows, triton.cdiv(out_d, 256))
    _requant_i32_to_i8_kernel[grid](acc_2d, m_i64, sh_u8, out, n_rows, out_d, BLOCK_C=256)
    return out.view(orig_shape)


@triton.jit
def _requant_i32_to_i16_kernel(
    ACC_ptr,
    M_ptr,
    SH_ptr,
    OUT_ptr,
    N_ROWS,
    OUT_D,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < OUT_D
    acc = tl.load(ACC_ptr + row * OUT_D + offs, mask=mask, other=0).to(tl.int64)
    m = tl.load(M_ptr + offs, mask=mask, other=0).to(tl.int64)
    sh = tl.load(SH_ptr + offs, mask=mask, other=0).to(tl.int64)
    rnd = tl.where(sh > 0, (tl.full((BLOCK_C,), 1, tl.int64) << tl.maximum(sh - 1, 0)), 0)
    val = (acc * m + rnd) >> sh
    out = _iclamp(val, -32767, 32767).to(tl.int16)
    tl.store(OUT_ptr + row * OUT_D + offs, out, mask=mask)


def requant_i32_to_i16_triton(acc_i32: torch.Tensor, m_i64: torch.Tensor, sh_u8: torch.Tensor) -> torch.Tensor:
    orig_shape = acc_i32.shape
    out_d = orig_shape[-1]
    acc_2d = acc_i32.contiguous().view(-1, out_d)
    n_rows = acc_2d.shape[0]
    out = torch.empty((n_rows, out_d), dtype=torch.int16, device=acc_i32.device)
    grid = (n_rows, triton.cdiv(out_d, 256))
    _requant_i32_to_i16_kernel[grid](acc_2d, m_i64, sh_u8, out, n_rows, out_d, BLOCK_C=256)
    return out.view(orig_shape)


@triton.jit
def _requant_f32_to_i8_kernel(
    ACC_ptr,
    M_ptr,
    SH_ptr,
    OUT_ptr,
    N_ROWS,
    OUT_D,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < OUT_D
    acc = tl.load(ACC_ptr + row * OUT_D + offs, mask=mask, other=0.0).to(tl.int64)
    m = tl.load(M_ptr + offs, mask=mask, other=0).to(tl.int64)
    sh = tl.load(SH_ptr + offs, mask=mask, other=0).to(tl.int64)
    rnd = tl.where(sh > 0, (tl.full((BLOCK_C,), 1, tl.int64) << tl.maximum(sh - 1, 0)), 0)
    val = (acc * m + rnd) >> sh
    out = _iclamp(val, -127, 127).to(tl.int8)
    tl.store(OUT_ptr + row * OUT_D + offs, out, mask=mask)


def requant_f32_to_i8_triton(acc_f32: torch.Tensor, m_i64: torch.Tensor, sh_u8: torch.Tensor) -> torch.Tensor:
    orig_shape = acc_f32.shape
    out_d = orig_shape[-1]
    acc_2d = acc_f32.contiguous().view(-1, out_d)
    n_rows = acc_2d.shape[0]
    out = torch.empty((n_rows, out_d), dtype=torch.int8, device=acc_f32.device)
    grid = (n_rows, triton.cdiv(out_d, 256))
    _requant_f32_to_i8_kernel[grid](acc_2d, m_i64, sh_u8, out, n_rows, out_d, BLOCK_C=256)
    return out.view(orig_shape)


@triton.jit
def _requant_f32_to_i16_kernel(
    ACC_ptr,
    M_ptr,
    SH_ptr,
    OUT_ptr,
    N_ROWS,
    OUT_D,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < OUT_D
    acc = tl.load(ACC_ptr + row * OUT_D + offs, mask=mask, other=0.0).to(tl.int64)
    m = tl.load(M_ptr + offs, mask=mask, other=0).to(tl.int64)
    sh = tl.load(SH_ptr + offs, mask=mask, other=0).to(tl.int64)
    rnd = tl.where(sh > 0, (tl.full((BLOCK_C,), 1, tl.int64) << tl.maximum(sh - 1, 0)), 0)
    val = (acc * m + rnd) >> sh
    out = _iclamp(val, -32767, 32767).to(tl.int16)
    tl.store(OUT_ptr + row * OUT_D + offs, out, mask=mask)


def requant_f32_to_i16_triton(acc_f32: torch.Tensor, m_i64: torch.Tensor, sh_u8: torch.Tensor) -> torch.Tensor:
    orig_shape = acc_f32.shape
    out_d = orig_shape[-1]
    acc_2d = acc_f32.contiguous().view(-1, out_d)
    n_rows = acc_2d.shape[0]
    out = torch.empty((n_rows, out_d), dtype=torch.int16, device=acc_f32.device)
    grid = (n_rows, triton.cdiv(out_d, 256))
    _requant_f32_to_i16_kernel[grid](acc_2d, m_i64, sh_u8, out, n_rows, out_d, BLOCK_C=256)
    return out.view(orig_shape)


@triton.jit
def _silu_mul_i8_kernel(
    GATE_ptr,
    UP_ptr,
    LUT_ptr,
    OUT_ptr,
    N_ELEM,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEM
    g = tl.load(GATE_ptr + offs, mask=mask, other=0).to(tl.int32)
    u = tl.load(UP_ptr + offs, mask=mask, other=0).to(tl.int32)
    ga = tl.load(LUT_ptr + g + 128, mask=mask, other=0).to(tl.int32)
    mid = _iclamp((ga * u) >> 7, -127, 127).to(tl.int8)
    tl.store(OUT_ptr + offs, mid, mask=mask)


def silu_mul_i8_triton(gate_i8: torch.Tensor, up_i8: torch.Tensor, silu_lut: torch.Tensor) -> torch.Tensor:
    n = gate_i8.numel()
    out = torch.empty_like(gate_i8)
    _silu_mul_i8_kernel[(triton.cdiv(n, 1024),)](gate_i8, up_i8, silu_lut, out, n, BLOCK=1024)
    return out


@triton.jit
def _rms_norm_rope_i8_kernel(
    X_ptr,      # (N_TOK, H, HD) int8
    G_ptr,      # (HD,) int32
    COS_ptr,    # (T, HALF) int16
    SIN_ptr,    # (T, HALF) int16
    OUT_ptr,    # (N_TOK, H, HD) int8
    T: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    HALF: tl.constexpr,
    eps_int,
    norm_shift: tl.constexpr,
):
    tok_h = tl.program_id(0)
    tok = tok_h // H
    t_pos = tok % T
    offs = tl.arange(0, HD)
    x = tl.load(X_ptr + tok_h * HD + offs).to(tl.int64)
    sum_sq = tl.sum(x * x, axis=0)
    mean_sq = sum_sq // HD
    denom = _isqrt_u64_newton(mean_sq + eps_int)
    inv_q20 = (1 << 20) // denom
    # Split halves for fused RoPE in registers (zero extra global-memory pass!)
    h_offs = tl.arange(0, HALF)
    v0 = tl.load(X_ptr + tok_h * HD + h_offs).to(tl.int64)
    v1 = tl.load(X_ptr + tok_h * HD + HALF + h_offs).to(tl.int64)
    g0 = tl.load(G_ptr + h_offs).to(tl.int64)
    g1 = tl.load(G_ptr + HALF + h_offs).to(tl.int64)
    p0 = v0 * inv_q20 * g0
    p1 = v1 * inv_q20 * g1
    if norm_shift > 0:
        rnd_n = 1 << (norm_shift - 1)
        p0 = (p0 + rnd_n) >> norm_shift
        p1 = (p1 + rnd_n) >> norm_shift
    n0 = _iclamp(p0, -127, 127)
    n1 = _iclamp(p1, -127, 127)
    c = tl.load(COS_ptr + t_pos * HALF + h_offs).to(tl.int64)
    s = tl.load(SIN_ptr + t_pos * HALF + h_offs).to(tl.int64)
    rnd_r = 1 << 13
    o0 = _iclamp((n0 * c - n1 * s + rnd_r) >> 14, -127, 127).to(tl.int8)
    o1 = _iclamp((n0 * s + n1 * c + rnd_r) >> 14, -127, 127).to(tl.int8)
    # Write directly transposed to (B, H, T, HD)
    b = tok // T
    h = tok_h % H
    out_base = ((b * H + h) * T + t_pos) * HD
    tl.store(OUT_ptr + out_base + h_offs, o0)
    tl.store(OUT_ptr + out_base + HALF + h_offs, o1)


def rms_norm_rope_bhtd_triton(
    x_bthd: torch.Tensor,
    gamma_i32: torch.Tensor,
    cos_i16: torch.Tensor,
    sin_i16: torch.Tensor,
    eps_int: int,
    norm_shift: int,
) -> torch.Tensor:
    b_sz, t_len, h, hd = x_bthd.shape
    out = torch.empty((b_sz, h, t_len, hd), dtype=torch.int8, device=x_bthd.device)
    _rms_norm_rope_i8_kernel[(b_sz * t_len * h,)](
        x_bthd.contiguous(),
        gamma_i32,
        cos_i16,
        sin_i16,
        out,
        T=t_len,
        H=h,
        HD=hd,
        HALF=hd // 2,
        eps_int=int(eps_int),
        norm_shift=norm_shift,
    )
    return out


@triton.jit
def _softmax_wv_exact_kernel(
    DOTS_ptr,   # (B*H, T, T) float32 exact integer dot products
    V_ptr,      # (B*N_KV, T, HD) int8 (unrepeated KV cache!)
    LUT_ptr,    # (256,) int32 attn_exp_lut (all values in [1, 65536])
    OUT_ptr,    # (B, T, H*HD) int8 direct write (fuses transpose+contiguous!)
    B,
    H: tl.constexpr,
    N_KV: tl.constexpr,
    G: tl.constexpr,
    T: tl.constexpr,
    HD: tl.constexpr,
    ATTN_SHIFT: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Longest rows scheduled first to eliminate causal tail wave imbalance.
    t_q = (T - 1) - tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    kh = h // G
    bkv = b * N_KV + kh

    dot_row = DOTS_ptr + (bh * T + t_q) * T
    v_base = V_ptr + bkv * T * HD
    k_offs = tl.arange(0, BLOCK_K)
    d_offs = tl.arange(0, HD)

    # Pass 1: exact max shifted integer score over 0..=t_q
    mx = tl.full((), -(1 << 30), tl.int32)
    for k0 in range(0, t_q + 1, BLOCK_K):
        idx = k0 + k_offs
        mask = idx <= t_q
        raw = tl.load(dot_row + idx, mask=mask, other=0.0).to(tl.int32)
        sc = raw >> ATTN_SHIFT
        sc = tl.where(mask, sc, -(1 << 30))
        mx = tl.maximum(mx, tl.max(sc, axis=0))

    # Pass 2: tile-local int32 math (64 * 65536 * 127 = 532M << 2^31) -> exact int64 outer acc.
    sum_w = tl.zeros((), tl.int32)
    acc_v = tl.zeros((HD,), tl.int64)
    for k0 in range(0, t_q + 1, BLOCK_K):
        idx = k0 + k_offs
        mask = idx <= t_q
        raw = tl.load(dot_row + idx, mask=mask, other=0.0).to(tl.int32)
        sc = raw >> ATTN_SHIFT
        diff = _iclamp(mx - sc, 0, 255)
        w = tl.load(LUT_ptr + diff, mask=mask, other=0)
        w = tl.where(mask, w, 0)
        sum_w += tl.sum(w, axis=0)
        v_tile = tl.load(
            v_base + idx[:, None] * HD + d_offs[None, :],
            mask=mask[:, None],
            other=0,
        ).to(tl.int32)
        acc_v += tl.sum(w[:, None] * v_tile, axis=0).to(tl.int64)

    # Truncate toward zero matching Python/Rust trunc_div_i64
    denom = tl.maximum(sum_w, 1).to(tl.int64)
    q_pos = acc_v // denom
    q_neg = -((-acc_v) // denom)
    out_val = _iclamp(tl.where(acc_v >= 0, q_pos, q_neg), -127, 127).to(tl.int8)
    out_ptr = OUT_ptr + ((b * T + t_q) * H + h) * HD + d_offs
    tl.store(out_ptr, out_val)


def softmax_wv_exact_triton(
    dots_f32: torch.Tensor,
    v_i8: torch.Tensor,
    attn_exp_lut_i32: torch.Tensor,
    attn_shift: int,
    n_heads: int,
    n_kv_heads: int,
) -> torch.Tensor:
    b_sz, _, t_len, _ = dots_f32.shape
    hd = v_i8.shape[-1]
    out = torch.empty((b_sz, t_len, n_heads * hd), dtype=torch.int8, device=dots_f32.device)
    g = n_heads // n_kv_heads
    _softmax_wv_exact_kernel[(t_len, b_sz * n_heads)](
        dots_f32.contiguous().view(b_sz * n_heads, t_len, t_len),
        v_i8.contiguous().view(b_sz * n_kv_heads, t_len, hd),
        attn_exp_lut_i32,
        out,
        b_sz,
        H=n_heads,
        N_KV=n_kv_heads,
        G=g,
        T=t_len,
        HD=hd,
        ATTN_SHIFT=attn_shift,
        BLOCK_K=64,
        num_warps=4,
    )
    return out


@triton.jit
def _attn_tc_2pass_kernel(
    Q_ptr, K_ptr, V_ptr, LUT_ptr, OUT_ptr,
    H: tl.constexpr, N_KV: tl.constexpr, G: tl.constexpr,
    T: tl.constexpr, HD: tl.constexpr, ATTN_SHIFT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    nt = T // BLOCK_M
    qt = (nt - 1) - tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    kh = h // G
    bkv = b * N_KV + kh

    q_offs = qt * BLOCK_M + tl.arange(0, BLOCK_M)
    d_offs = tl.arange(0, HD)
    n_offs = tl.arange(0, BLOCK_N)
    q_base = Q_ptr + bh * T * HD
    k_base = K_ptr + bkv * T * HD
    v_base = V_ptr + bkv * T * HD

    q = tl.load(q_base + q_offs[:, None] * HD + d_offs[None, :])
    q_max = qt * BLOCK_M + BLOCK_M - 1

    # Pass 1: exact max score per query row via INT8 Tensor Core tl.dot
    mx = tl.full((BLOCK_M,), -(1 << 30), tl.int32)
    for n0 in range(0, q_max + 1, BLOCK_N):
        kn = n0 + n_offs
        k = tl.load(k_base + kn[:, None] * HD + d_offs[None, :])
        dots = tl.dot(q, tl.trans(k))
        sc = dots >> ATTN_SHIFT
        mask = kn[None, :] <= q_offs[:, None]
        sc = tl.where(mask, sc, -(1 << 30))
        mx = tl.maximum(mx, tl.max(sc, axis=1))

    # Pass 2: exact sum_w (int32) & acc_v (int64) via 3-way 7-bit INT8 Tensor Core tl.dot
    # (w in [0, 65536] => w0, w1, w2 all fit signed int8 [0, 127], strictly bit-exact!).
    sum_w = tl.zeros((BLOCK_M,), tl.int32)
    acc_v = tl.zeros((BLOCK_M, HD), tl.int64)
    for n0 in range(0, q_max + 1, BLOCK_N):
        kn = n0 + n_offs
        k = tl.load(k_base + kn[:, None] * HD + d_offs[None, :])
        dots = tl.dot(q, tl.trans(k))
        sc = dots >> ATTN_SHIFT
        diff = _iclamp(mx[:, None] - sc, 0, 255)
        mask = kn[None, :] <= q_offs[:, None]
        w = tl.load(LUT_ptr + diff, mask=mask, other=0)
        w = tl.where(mask, w, 0)
        sum_w += tl.sum(w, axis=1)
        v = tl.load(v_base + kn[:, None] * HD + d_offs[None, :])
        w0 = (w & 127).to(tl.int8)
        w1 = ((w >> 7) & 127).to(tl.int8)
        w2 = (w >> 14).to(tl.int8)
        p0 = tl.dot(w0, v).to(tl.int64)
        p1 = tl.dot(w1, v).to(tl.int64) << 7
        p2 = tl.dot(w2, v).to(tl.int64) << 14
        acc_v += p0 + p1 + p2

    denom = tl.maximum(sum_w, 1).to(tl.int64)[:, None]
    qp = acc_v // denom
    qn = -((-acc_v) // denom)
    out = _iclamp(tl.where(acc_v >= 0, qp, qn), -127, 127).to(tl.int8)
    out_ptrs = OUT_ptr + ((b * T + q_offs[:, None]) * H + h) * HD + d_offs[None, :]
    tl.store(out_ptrs, out)


def attn_tc_2pass_triton(
    q_bhtd: torch.Tensor,
    k_bktd: torch.Tensor,
    v_bktd: torch.Tensor,
    attn_exp_lut_i32: torch.Tensor,
    attn_shift: int,
    n_heads: int,
    n_kv_heads: int,
) -> torch.Tensor:
    b_sz, _, t_len, hd = q_bhtd.shape
    out = torch.empty((b_sz, t_len, n_heads * hd), dtype=torch.int8, device=q_bhtd.device)
    g = n_heads // n_kv_heads
    bm, bn = 32, 64
    _attn_tc_2pass_kernel[(t_len // bm, b_sz * n_heads)](
        q_bhtd.contiguous(),
        k_bktd.contiguous(),
        v_bktd.contiguous(),
        attn_exp_lut_i32,
        out,
        H=n_heads,
        N_KV=n_kv_heads,
        G=g,
        T=t_len,
        HD=hd,
        ATTN_SHIFT=attn_shift,
        BLOCK_M=bm,
        BLOCK_N=bn,
        num_warps=4,
        num_stages=1,
    )
    return out


@triton.jit
def _cdf_bounds_i32_kernel(
    LOGITS_ptr,  # (M, V) int32 exact integer logits
    TGT_ptr,     # (M,) int64 target token ids
    LUT_ptr,     # (256,) int64 cdf_exp_lut
    LO_ptr,      # (M,) int32
    HI_ptr,      # (M,) int32
    V: tl.constexpr,
    REM: tl.constexpr,
    LSH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    row_ptr = LOGITS_ptr + row * V
    tgt = tl.load(TGT_ptr + row).to(tl.int64)
    rnd = (1 << (LSH - 1)) if LSH > 0 else 0

    mx = tl.full((), -(1 << 30), tl.int32)
    best_idx = tl.full((), V, tl.int32)
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        lv = tl.load(row_ptr + offs, mask=mask, other=-(1 << 30))
        bmax = tl.max(lv, axis=0)
        if bmax > mx:
            mx = bmax
            best_idx = tl.min(tl.where((lv == mx) & mask, offs, V), axis=0)
        elif bmax == mx:
            best_idx = tl.minimum(best_idx, tl.min(tl.where((lv == mx) & mask, offs, V), axis=0))

    sum_w = tl.zeros((), tl.int64)
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        lv = tl.load(row_ptr + offs, mask=mask, other=0)
        d = (mx - lv).to(tl.int64)
        if LSH > 0:
            d = (d + rnd) >> LSH
        d = _iclamp(d, 0, 255)
        w = tl.load(LUT_ptr + d, mask=mask, other=0).to(tl.int64)
        sum_w += tl.sum(tl.where(mask, w, 0), axis=0)

    lo_extra = tl.zeros((), tl.int64)
    used = tl.zeros((), tl.int64)
    tgt_extra = tl.zeros((), tl.int64)
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        lv = tl.load(row_ptr + offs, mask=mask, other=0)
        d = (mx - lv).to(tl.int64)
        if LSH > 0:
            d = (d + rnd) >> LSH
        d = _iclamp(d, 0, 255)
        w = tl.load(LUT_ptr + d, mask=mask, other=0).to(tl.int64)
        ex = tl.where(mask, (w * REM) // sum_w, 0)
        used += tl.sum(ex, axis=0)
        lo_extra += tl.sum(tl.where(offs.to(tl.int64) < tgt, ex, 0), axis=0)
        tgt_extra += tl.sum(tl.where(offs.to(tl.int64) == tgt, ex, 0), axis=0)

    leftover = REM - used
    bidx = best_idx.to(tl.int64)
    lo = tgt + lo_extra + tl.where(bidx < tgt, leftover, 0)
    tok_ex = tgt_extra + tl.where(bidx == tgt, leftover, 0)
    hi = lo + 1 + tok_ex
    tl.store(LO_ptr + row, lo.to(tl.int32))
    tl.store(HI_ptr + row, hi.to(tl.int32))


def cdf_bounds_i32_triton(
    logits_i32: torch.Tensor,
    target_ids: torch.Tensor,
    cdf_exp_lut_i64: torch.Tensor,
    vocab_size: int,
    rem: int,
    logit_shift: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape_bt = logits_i32.shape[:-1]
    m = logits_i32.numel() // vocab_size
    lo = torch.empty((m,), dtype=torch.int32, device=logits_i32.device)
    hi = torch.empty((m,), dtype=torch.int32, device=logits_i32.device)
    _cdf_bounds_i32_kernel[(m,)](
        logits_i32.contiguous().view(m, vocab_size),
        target_ids.contiguous().view(m),
        cdf_exp_lut_i64,
        lo,
        hi,
        V=vocab_size,
        REM=rem,
        LSH=logit_shift,
        BLOCK_V=1024,
    )
    return lo.view(shape_bt), hi.view(shape_bt)


@triton.jit
def _cdf_bounds_kernel(
    LOGITS_ptr,  # (M, V) float32 exact integer logits
    TGT_ptr,     # (M,) int64 target token ids
    LUT_ptr,     # (256,) int64 cdf_exp_lut
    LO_ptr,      # (M,) uint32
    HI_ptr,      # (M,) uint32
    V: tl.constexpr,
    REM: tl.constexpr,
    LSH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    row_ptr = LOGITS_ptr + row * V
    tgt = tl.load(TGT_ptr + row).to(tl.int64)
    rnd = (1 << (LSH - 1)) if LSH > 0 else 0

    # Pass 1: exact max_l and lowest argmax index
    mx = tl.full((), -(1 << 30), tl.int32)
    best_idx = tl.full((), V, tl.int32)
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        lv = tl.load(row_ptr + offs, mask=mask, other=-(1 << 30)).to(tl.int32)
        bmax = tl.max(lv, axis=0)
        if bmax > mx:
            mx = bmax
            idx_m = tl.min(tl.where((lv == mx) & mask, offs, V), axis=0)
            best_idx = idx_m
        elif bmax == mx:
            idx_m = tl.min(tl.where((lv == mx) & mask, offs, V), axis=0)
            best_idx = tl.minimum(best_idx, idx_m)

    # Pass 2: exact sum_w in int64
    sum_w = tl.zeros((), tl.int64)
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        lv = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.int32)
        d = (mx - lv).to(tl.int64)
        if LSH > 0:
            d = (d + rnd) >> LSH
        d = _iclamp(d, 0, 255)
        w = tl.load(LUT_ptr + d, mask=mask, other=0).to(tl.int64)
        sum_w += tl.sum(tl.where(mask, w, 0), axis=0)

    # Pass 3: exact sum of extra (< tgt), total extra (for leftover), and tgt extra
    lo_extra = tl.zeros((), tl.int64)
    used = tl.zeros((), tl.int64)
    tgt_extra = tl.zeros((), tl.int64)
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        lv = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.int32)
        d = (mx - lv).to(tl.int64)
        if LSH > 0:
            d = (d + rnd) >> LSH
        d = _iclamp(d, 0, 255)
        w = tl.load(LUT_ptr + d, mask=mask, other=0).to(tl.int64)
        ex = tl.where(mask, (w * REM) // sum_w, 0)
        used += tl.sum(ex, axis=0)
        lo_extra += tl.sum(tl.where(offs.to(tl.int64) < tgt, ex, 0), axis=0)
        tgt_extra += tl.sum(tl.where(offs.to(tl.int64) == tgt, ex, 0), axis=0)

    leftover = REM - used
    bidx = best_idx.to(tl.int64)
    lo = tgt + lo_extra + tl.where(bidx < tgt, leftover, 0)
    tok_ex = tgt_extra + tl.where(bidx == tgt, leftover, 0)
    hi = lo + 1 + tok_ex
    tl.store(LO_ptr + row, lo.to(tl.int32))
    tl.store(HI_ptr + row, hi.to(tl.int32))


def cdf_bounds_triton(
    logits_f32: torch.Tensor,
    target_ids: torch.Tensor,
    cdf_exp_lut_i64: torch.Tensor,
    vocab_size: int,
    rem: int,
    logit_shift: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape_bt = logits_f32.shape[:-1]
    m = logits_f32.numel() // vocab_size
    lo = torch.empty((m,), dtype=torch.int32, device=logits_f32.device)
    hi = torch.empty((m,), dtype=torch.int32, device=logits_f32.device)
    _cdf_bounds_kernel[(m,)](
        logits_f32.contiguous().view(m, vocab_size),
        target_ids.contiguous().view(m),
        cdf_exp_lut_i64,
        lo,
        hi,
        V=vocab_size,
        REM=rem,
        LSH=logit_shift,
        BLOCK_V=1024,
    )
    return lo.view(shape_bt), hi.view(shape_bt)
