//! Deterministic integer-only `PLM1` (`ilogs-qwen3` + CDF-24 + 1..4-gram skip) CPU decoder.
//!
//! Zero floating point, zero CUDA/GPU dependencies, zero `tokenizers` crate bloat.
//! Uses `dot_i8` (AVX2 on `x86_64`, NEON on `aarch64`, scalar fallback) and contiguous
//! head-major INT8 KV caches (Decision D3, Spec v1.0 Section 5).

use std::cell::UnsafeCell;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use bytes::Bytes;
use futures_util::stream;
use shardstow_core::{
    manifest_id_from_bytes, BoxStream, CodecError, CodecId, ColdCodec, DecodeProgress,
};

use crate::int_coder::{
    attn_scores_gqa_i8, attn_weighted_v_i8, dot_i8, dot_i8_batch_i32, dot_i8_batch_multi_i32,
    linear_i16_requant, linear_i16_requant_multi, linear_i8_requant, linear_i8_requant_multi,
    IntNgramSkip, OwnedIntArithDecoder, CDF_TOTAL,
};

const STREAM_CHUNK_TOKENS: usize = 32;

pub const PLM_MAGIC: [u8; 4] = *b"PLM1";
pub const PLM_VERSION: u32 = 1;
pub const PLM2_MAGIC: [u8; 4] = *b"PLM2";
pub const PLM2_VERSION: u32 = 2;
const PLM_HEADER_LEN: usize = 64;

#[derive(Debug, Clone)]
pub struct PlmConfig {
    pub version: u32,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub ngram_order: usize,
    pub skip_entropy_q16: u64,
    pub eps_int: u64,
    pub norm_shift: u32,
    pub attn_shift: u32,
    pub logit_shift: u32,
}

struct QuantLinear {
    w: Vec<i8>,
    m: Vec<i64>,
    sh: Vec<u8>,
}

struct LayerWeights {
    g1: Vec<i32>,
    g2: Vec<i32>,
    gq: Vec<i32>,
    gk: Vec<i32>,
    qkv: QuantLinear,
    o: QuantLinear,
    gate: QuantLinear,
    up: QuantLinear,
    down: QuantLinear,
}

enum EmbedWeights {
    I8(Vec<i8>),
    I16(Vec<i16>),
}

/// Immutable pinned integer model loaded from `model.bin` + `vocab_bytes.bin`.
/// Supports both `PLM1` (`int8` residual) and `PLM2` (`int16` residual, zero clipping at depth).
pub struct PlmModel {
    pub cfg: PlmConfig,
    rope_cos: Vec<i16>,
    rope_sin: Vec<i16>,
    attn_exp_lut: [u32; 256],
    cdf_exp_lut: [u32; 256],
    silu_lut: [i8; 256],
    embed_w: EmbedWeights,
    final_gamma: Vec<i32>,
    head_w: Vec<i8>,
    layers: Vec<LayerWeights>,
    vocab_bytes: Vec<Vec<u8>>,
}

struct Cursor<'a> {
    data: &'a [u8],
    off: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, nbytes: usize) -> Result<&'a [u8], CodecError> {
        let end = self
            .off
            .checked_add(nbytes)
            .ok_or_else(|| CodecError::InvalidPayload("PLM1 offset overflow".into()))?;
        if end > self.data.len() {
            return Err(CodecError::InvalidPayload(format!(
                "PLM1 truncated: need {end} bytes, got {}",
                self.data.len()
            )));
        }
        let s = &self.data[self.off..end];
        self.off = end;
        Ok(s)
    }

    fn take_u32(&mut self) -> Result<u32, CodecError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn take_i8(&mut self, count: usize) -> Result<Vec<i8>, CodecError> {
        Ok(self.take(count)?.iter().map(|&b| b as i8).collect())
    }

    fn take_u8(&mut self, count: usize) -> Result<Vec<u8>, CodecError> {
        Ok(self.take(count)?.to_vec())
    }

    fn take_i16(&mut self, count: usize) -> Result<Vec<i16>, CodecError> {
        let s = self.take(count * 2)?;
        Ok(s.chunks_exact(2)
            .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    fn take_i32(&mut self, count: usize) -> Result<Vec<i32>, CodecError> {
        let s = self.take(count * 4)?;
        Ok(s.chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    fn take_u32_vec(&mut self, count: usize) -> Result<Vec<u32>, CodecError> {
        let s = self.take(count * 4)?;
        Ok(s.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    fn take_i64(&mut self, count: usize) -> Result<Vec<i64>, CodecError> {
        let s = self.take(count * 8)?;
        Ok(s.chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    fn take_linear(&mut self, out_d: usize, in_d: usize) -> Result<QuantLinear, CodecError> {
        let w = self.take_i8(out_d * in_d)?;
        let m = self.take_i64(out_d)?;
        let sh = self.take_u8(out_d)?;
        Ok(QuantLinear { w, m, sh })
    }
}

impl PlmModel {
    pub fn from_bytes(model_bytes: &[u8], vocab_raw: &[u8]) -> Result<Self, CodecError> {
        if model_bytes.len() < PLM_HEADER_LEN {
            return Err(CodecError::InvalidPayload("bad PLM magic or header".into()));
        }
        let magic = &model_bytes[0..4];
        if magic != PLM_MAGIC && magic != PLM2_MAGIC {
            return Err(CodecError::InvalidPayload("bad PLM magic or header".into()));
        }
        let mut cur = Cursor {
            data: model_bytes,
            off: 4,
        };
        let version = cur.take_u32()?;
        let valid = (magic == PLM_MAGIC && version == PLM_VERSION)
            || (magic == PLM2_MAGIC && version == PLM2_VERSION);
        if !valid {
            return Err(CodecError::InvalidPayload(format!(
                "unsupported PLM magic/version {version}"
            )));
        }
        let cfg = PlmConfig {
            version,
            vocab_size: cur.take_u32()? as usize,
            d_model: cur.take_u32()? as usize,
            n_layers: cur.take_u32()? as usize,
            n_heads: cur.take_u32()? as usize,
            n_kv_heads: cur.take_u32()? as usize,
            head_dim: cur.take_u32()? as usize,
            d_ff: cur.take_u32()? as usize,
            max_seq_len: cur.take_u32()? as usize,
            ngram_order: cur.take_u32()? as usize,
            skip_entropy_q16: cur.take_u32()? as u64,
            eps_int: cur.take_u32()? as u64,
            norm_shift: cur.take_u32()?,
            attn_shift: cur.take_u32()?,
            logit_shift: cur.take_u32()?,
        };
        let rope_cos = cur.take_i16(cfg.max_seq_len * (cfg.head_dim / 2))?;
        let rope_sin = cur.take_i16(cfg.max_seq_len * (cfg.head_dim / 2))?;
        let attn_vec = cur.take_u32_vec(256)?;
        let cdf_vec = cur.take_u32_vec(256)?;
        let silu_vec = cur.take_i8(256)?;
        let mut attn_exp_lut = [0u32; 256];
        let mut cdf_exp_lut = [0u32; 256];
        let mut silu_lut = [0i8; 256];
        attn_exp_lut.copy_from_slice(&attn_vec);
        cdf_exp_lut.copy_from_slice(&cdf_vec);
        silu_lut.copy_from_slice(&silu_vec);

        let embed_w = if version == PLM2_VERSION {
            EmbedWeights::I16(cur.take_i16(cfg.vocab_size * cfg.d_model)?)
        } else {
            EmbedWeights::I8(cur.take_i8(cfg.vocab_size * cfg.d_model)?)
        };
        let final_gamma = cur.take_i32(cfg.d_model)?;
        let head_w = cur.take_i8(cfg.vocab_size * cfg.d_model)?;

        let qkv_out = (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim;
        let o_in = cfg.n_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LayerWeights {
                g1: cur.take_i32(cfg.d_model)?,
                g2: cur.take_i32(cfg.d_model)?,
                gq: cur.take_i32(cfg.head_dim)?,
                gk: cur.take_i32(cfg.head_dim)?,
                qkv: cur.take_linear(qkv_out, cfg.d_model)?,
                o: cur.take_linear(cfg.d_model, o_in)?,
                gate: cur.take_linear(cfg.d_ff, cfg.d_model)?,
                up: cur.take_linear(cfg.d_ff, cfg.d_model)?,
                down: cur.take_linear(cfg.d_model, cfg.d_ff)?,
            });
        }
        if cur.off != model_bytes.len() {
            return Err(CodecError::InvalidPayload(format!(
                "PLM1 trailing bytes: {}",
                model_bytes.len() - cur.off
            )));
        }

        let vocab_bytes = parse_vocab_bytes(vocab_raw, cfg.vocab_size)?;
        Ok(Self {
            cfg,
            rope_cos,
            rope_sin,
            attn_exp_lut,
            cdf_exp_lut,
            silu_lut,
            embed_w,
            final_gamma,
            head_w,
            layers,
            vocab_bytes,
        })
    }

    pub fn from_dir(dir: &Path) -> Result<Self, CodecError> {
        let model_bytes = std::fs::read(dir.join("model.bin"))
            .map_err(|e| CodecError::Decompress(format!("failed to read model.bin: {e}")))?;
        let vocab_bytes = std::fs::read(dir.join("vocab_bytes.bin"))
            .map_err(|e| CodecError::Decompress(format!("failed to read vocab_bytes.bin: {e}")))?;
        Self::from_bytes(&model_bytes, &vocab_bytes)
    }
}

fn parse_vocab_bytes(raw: &[u8], expected_vocab: usize) -> Result<Vec<Vec<u8>>, CodecError> {
    if raw.len() < 4 {
        return Err(CodecError::InvalidPayload("vocab_bytes.bin too short".into()));
    }
    let count = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    if count != expected_vocab {
        return Err(CodecError::InvalidPayload(format!(
            "vocab_bytes count {count} != model vocab_size {expected_vocab}"
        )));
    }
    let mut off = 4usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if off + 2 > raw.len() {
            return Err(CodecError::InvalidPayload("vocab_bytes truncated len".into()));
        }
        let len = u16::from_le_bytes(raw[off..off + 2].try_into().unwrap()) as usize;
        off += 2;
        if off + len > raw.len() {
            return Err(CodecError::InvalidPayload("vocab_bytes truncated piece".into()));
        }
        out.push(raw[off..off + len].to_vec());
        off += len;
    }
    Ok(out)
}

#[inline]
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = n;
    let mut y = (x + 1) >> 1;
    while y < x {
        x = y;
        y = (x + n / x) >> 1;
    }
    x
}

#[inline]
fn clamp_i8_i64(v: i64) -> i8 {
    v.clamp(-127, 127) as i8
}

#[inline]
fn clamp_i16_i64(v: i64) -> i16 {
    v.clamp(-32767, 32767) as i16
}

#[inline]
fn int_rms_norm(x: &[i8], gamma: &[i32], eps_int: u64, out_shift: u32, out: &mut [i8]) {
    let d = x.len();
    let mut sum_sq = 0i64;
    for &v in x {
        let vi = v as i64;
        sum_sq += vi * vi;
    }
    let mean_sq = (sum_sq as u64) / (d as u64);
    let denom = isqrt_u64(mean_sq.saturating_add(eps_int)).max(1);
    let inv_rms_q20 = ((1u64 << 20) / denom) as i64;
    let rnd = if out_shift > 0 {
        1i64 << (out_shift - 1)
    } else {
        0
    };
    for i in 0..d {
        let mut prod = (x[i] as i64) * inv_rms_q20 * (gamma[i] as i64);
        if out_shift > 0 {
            prod = (prod + rnd) >> out_shift;
        }
        out[i] = clamp_i8_i64(prod);
    }
}

#[inline]
fn int_rms_norm_i16(x: &[i16], gamma: &[i32], eps_int: u64, out_shift: u32, out: &mut [i8]) {
    let d = x.len();
    let mut sum_sq = 0u64;
    for &v in x {
        let vi = v as i64;
        sum_sq += (vi * vi) as u64;
    }
    let mean_sq = sum_sq / (d as u64);
    let denom = isqrt_u64(mean_sq.saturating_add(eps_int)).max(1);
    let inv_rms_q20 = ((1u64 << 20) / denom) as i64;
    let rnd = if out_shift > 0 {
        1i64 << (out_shift - 1)
    } else {
        0
    };
    for i in 0..d {
        let mut prod = (x[i] as i64) * inv_rms_q20 * (gamma[i] as i64);
        if out_shift > 0 {
            prod = (prod + rnd) >> out_shift;
        }
        out[i] = clamp_i8_i64(prod);
    }
}

#[inline]
fn int_linear(x: &[i8], lin: &QuantLinear, out: &mut [i8]) {
    linear_i8_requant(x, &lin.w, &lin.m, &lin.sh, out);
}

#[inline]
fn int_linear_i16(x: &[i8], lin: &QuantLinear, out: &mut [i16]) {
    linear_i16_requant(x, &lin.w, &lin.m, &lin.sh, out);
}

#[inline]
fn apply_rope_i8(
    vec: &[i8],
    cos_row: &[i16],
    sin_row: &[i16],
    out: &mut [i8],
) {
    let half = vec.len() / 2;
    let rnd = 1i64 << 13;
    for i in 0..half {
        let v0 = vec[i] as i64;
        let v1 = vec[i + half] as i64;
        let c = cos_row[i] as i64;
        let s = sin_row[i] as i64;
        out[i] = clamp_i8_i64((v0 * c - v1 * s + rnd) >> 14);
        out[i + half] = clamp_i8_i64((v0 * s + v1 * c + rnd) >> 14);
    }
}

struct KvState {
    /// Head-major INT8 KV cache per layer: `[kh * max_seq_len * head_dim + pos * head_dim]`.
    k: Vec<Vec<i8>>,
    v: Vec<Vec<i8>>,
    // Pre-allocated scratch buffers (zero allocation in decode loop — llm.asm pattern)
    x: Vec<i8>,
    x_i16: Vec<i16>,
    xn: Vec<i8>,
    qkv: Vec<i8>,
    q_rot: Vec<i8>,
    k_rot: Vec<i8>,
    q_norm: Vec<i8>,
    k_norm: Vec<i8>,
    attn_out: Vec<i8>,
    o_buf: Vec<i8>,
    o_buf_i16: Vec<i16>,
    gate_buf: Vec<i8>,
    up_buf: Vec<i8>,
    mid_buf: Vec<i8>,
    down_buf: Vec<i8>,
    down_buf_i16: Vec<i16>,
    scores: Vec<i64>,
    acc_v: Vec<i64>,
    logits: Vec<i32>,
    di_buf: Vec<u8>,
    skip_buf: Vec<(u32, u32)>,
}

impl KvState {
    fn new(cfg: &PlmConfig) -> Self {
        let kv_len = cfg.n_kv_heads * cfg.max_seq_len * cfg.head_dim;
        let qkv_out = (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim;
        let o_in = cfg.n_heads * cfg.head_dim;
        let is_v2 = cfg.version == PLM2_VERSION;
        Self {
            k: (0..cfg.n_layers).map(|_| vec![0i8; kv_len]).collect(),
            v: (0..cfg.n_layers).map(|_| vec![0i8; kv_len]).collect(),
            x: if is_v2 { Vec::new() } else { vec![0; cfg.d_model] },
            x_i16: if is_v2 { vec![0; cfg.d_model] } else { Vec::new() },
            xn: vec![0; cfg.d_model],
            qkv: vec![0; qkv_out],
            q_rot: vec![0; o_in],
            k_rot: vec![0; cfg.head_dim],
            q_norm: vec![0; cfg.head_dim],
            k_norm: vec![0; cfg.head_dim],
            attn_out: vec![0; o_in],
            o_buf: if is_v2 { Vec::new() } else { vec![0; cfg.d_model] },
            o_buf_i16: if is_v2 { vec![0; cfg.d_model] } else { Vec::new() },
            gate_buf: vec![0; cfg.d_ff],
            up_buf: vec![0; cfg.d_ff],
            mid_buf: vec![0; cfg.d_ff],
            down_buf: if is_v2 { Vec::new() } else { vec![0; cfg.d_model] },
            down_buf_i16: if is_v2 { vec![0; cfg.d_model] } else { Vec::new() },
            scores: vec![0; cfg.max_seq_len],
            acc_v: vec![0; cfg.head_dim],
            logits: vec![0; cfg.vocab_size],
            di_buf: vec![0; cfg.vocab_size],
            skip_buf: Vec::with_capacity(64),
        }
    }

    fn step(&mut self, model: &PlmModel, token_id: usize, pos: usize, need_logits: bool) {
        let cfg = &model.cfg;
        let hd = cfg.head_dim;
        let half = hd / 2;
        let g = cfg.n_heads / cfg.n_kv_heads;
        let q_end = cfg.n_heads * hd;
        let k_end = q_end + cfg.n_kv_heads * hd;
        let cos_row = &model.rope_cos[pos * half..(pos + 1) * half];
        let sin_row = &model.rope_sin[pos * half..(pos + 1) * half];

        let is_v2 = cfg.version == PLM2_VERSION;
        match &model.embed_w {
            EmbedWeights::I8(ew) => {
                self.x.copy_from_slice(&ew[token_id * cfg.d_model..(token_id + 1) * cfg.d_model]);
            }
            EmbedWeights::I16(ew) => {
                self.x_i16
                    .copy_from_slice(&ew[token_id * cfg.d_model..(token_id + 1) * cfg.d_model]);
            }
        }

        for (l, lw) in model.layers.iter().enumerate() {
            if is_v2 {
                int_rms_norm_i16(&self.x_i16, &lw.g1, cfg.eps_int, cfg.norm_shift, &mut self.xn);
            } else {
                int_rms_norm(&self.x, &lw.g1, cfg.eps_int, cfg.norm_shift, &mut self.xn);
            }
            int_linear(&self.xn, &lw.qkv, &mut self.qkv);

            for h in 0..cfg.n_heads {
                int_rms_norm(
                    &self.qkv[h * hd..(h + 1) * hd],
                    &lw.gq,
                    cfg.eps_int,
                    cfg.norm_shift,
                    &mut self.q_norm,
                );
                apply_rope_i8(
                    &self.q_norm,
                    cos_row,
                    sin_row,
                    &mut self.q_rot[h * hd..(h + 1) * hd],
                );
            }

            let kv_stride = cfg.max_seq_len * hd;
            for kh in 0..cfg.n_kv_heads {
                int_rms_norm(
                    &self.qkv[q_end + kh * hd..q_end + (kh + 1) * hd],
                    &lw.gk,
                    cfg.eps_int,
                    cfg.norm_shift,
                    &mut self.k_norm,
                );
                apply_rope_i8(&self.k_norm, cos_row, sin_row, &mut self.k_rot);
                let dst = kh * kv_stride + pos * hd;
                self.k[l][dst..dst + hd].copy_from_slice(&self.k_rot);
                self.v[l][dst..dst + hd]
                    .copy_from_slice(&self.qkv[k_end + kh * hd..k_end + (kh + 1) * hd]);
            }

            let seq_len = pos + 1;
            for h in 0..cfg.n_heads {
                let kh = h / g;
                let base = kh * kv_stride;
                let qh = &self.q_rot[h * hd..(h + 1) * hd];
                let mut mx = i64::MIN;
                for j in 0..seq_len {
                    let kj = &self.k[l][base + j * hd..base + (j + 1) * hd];
                    let s = (dot_i8(qh, kj) as i64) >> cfg.attn_shift;
                    self.scores[j] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum_w = 0i64;
                self.acc_v.fill(0);
                for j in 0..seq_len {
                    let d = (mx - self.scores[j]).clamp(0, 255) as usize;
                    let w = model.attn_exp_lut[d] as i64;
                    sum_w += w;
                    let vj = &self.v[l][base + j * hd..base + (j + 1) * hd];
                    for di in 0..hd {
                        self.acc_v[di] += w * (vj[di] as i64);
                    }
                }
                let out_h = &mut self.attn_out[h * hd..(h + 1) * hd];
                for di in 0..hd {
                    out_h[di] = clamp_i8_i64(self.acc_v[di] / sum_w);
                }
            }

            if is_v2 {
                int_linear_i16(&self.attn_out, &lw.o, &mut self.o_buf_i16);
                for i in 0..cfg.d_model {
                    self.x_i16[i] = clamp_i16_i64(self.x_i16[i] as i64 + self.o_buf_i16[i] as i64);
                }
                int_rms_norm_i16(&self.x_i16, &lw.g2, cfg.eps_int, cfg.norm_shift, &mut self.xn);
            } else {
                int_linear(&self.attn_out, &lw.o, &mut self.o_buf);
                for i in 0..cfg.d_model {
                    self.x[i] = clamp_i8_i64(self.x[i] as i64 + self.o_buf[i] as i64);
                }
                int_rms_norm(&self.x, &lw.g2, cfg.eps_int, cfg.norm_shift, &mut self.xn);
            }
            int_linear(&self.xn, &lw.gate, &mut self.gate_buf);
            int_linear(&self.xn, &lw.up, &mut self.up_buf);
            for i in 0..cfg.d_ff {
                let g_act = model.silu_lut[(self.gate_buf[i] as i32 + 128) as usize] as i32;
                self.mid_buf[i] = clamp_i8_i64(((g_act * (self.up_buf[i] as i32)) >> 7) as i64);
            }
            if is_v2 {
                int_linear_i16(&self.mid_buf, &lw.down, &mut self.down_buf_i16);
                for i in 0..cfg.d_model {
                    self.x_i16[i] = clamp_i16_i64(self.x_i16[i] as i64 + self.down_buf_i16[i] as i64);
                }
            } else {
                int_linear(&self.mid_buf, &lw.down, &mut self.down_buf);
                for i in 0..cfg.d_model {
                    self.x[i] = clamp_i8_i64(self.x[i] as i64 + self.down_buf[i] as i64);
                }
            }
        }

        if need_logits {
            if is_v2 {
                int_rms_norm_i16(
                    &self.x_i16,
                    &model.final_gamma,
                    cfg.eps_int,
                    cfg.norm_shift,
                    &mut self.xn,
                );
            } else {
                int_rms_norm(&self.x, &model.final_gamma, cfg.eps_int, cfg.norm_shift, &mut self.xn);
            }
            dot_i8_batch_i32(&self.xn, &model.head_w, &mut self.logits);
        }
    }
}

/// Sparse O(k) (`k <= 64`) bit-exact CDF-24 decode for n-gram skipped tokens.
/// Avoids zeroing, normalizing, or scanning the full `vocab_size` array.
fn decode_ngram_skip_sparse(
    dec: &mut OwnedIntArithDecoder,
    entries: &[(u32, u32)],
    total_obs: u64,
    best_tok: u32,
    rem: u64,
    vocab_size: usize,
    skip_buf: &mut Vec<(u32, u32)>,
) -> usize {
    skip_buf.clear();
    let mut used = 0u64;
    for &(tok, cnt) in entries {
        let add = ((cnt as u64) * rem) / total_obs;
        used += add;
        skip_buf.push((tok, add as u32));
    }
    let bonus = (rem - used) as u32;
    if let Some(slot) = skip_buf.iter_mut().find(|(t, _)| *t == best_tok) {
        slot.1 = slot.1.wrapping_add(bonus);
    } else if bonus > 0 {
        skip_buf.push((best_tok, bonus));
    }
    skip_buf.sort_unstable_by_key(|&(t, _)| t);
    // Coalesce any duplicate token entries so gap arithmetic stays exact.
    let mut write = 0usize;
    for read in 0..skip_buf.len() {
        if write > 0 && skip_buf[write - 1].0 == skip_buf[read].0 {
            skip_buf[write - 1].1 = skip_buf[write - 1].1.wrapping_add(skip_buf[read].1);
        } else {
            skip_buf[write] = skip_buf[read];
            write += 1;
        }
    }
    skip_buf.truncate(write);

    let target = dec.target(CDF_TOTAL);
    let mut cum = 0u32;
    let mut prev = 0u32;
    for &(tok, add) in skip_buf.iter() {
        let gap = tok - prev;
        if target < cum + gap {
            dec.consume(target, target + 1, CDF_TOTAL);
            return (prev + (target - cum)) as usize;
        }
        cum += gap;
        let width = 1u32 + add;
        if target < cum + width {
            dec.consume(cum, cum + width, CDF_TOTAL);
            return tok as usize;
        }
        cum += width;
        prev = tok + 1;
    }
    let sym = (prev + (target - cum)).min((vocab_size - 1) as u32);
    let lo = cum + (sym - prev);
    dec.consume(lo, lo + 1, CDF_TOTAL);
    sym as usize
}

/// Bit-exact neural CDF-24 decode using a 256-bin distance histogram (`<= 256` integer divisions
/// instead of `V`), L1-resident `di_buf: Vec<u8>`, and bidirectional early-exit search (`<= V/2`).
fn decode_neural_cdf_fast(
    dec: &mut OwnedIntArithDecoder,
    logits: &[i32],
    cdf_exp_lut: &[u32; 256],
    logit_shift: u32,
    rem: u64,
    di_buf: &mut [u8],
) -> usize {
    let vocab_size = logits.len();
    let mut max_l = i32::MIN;
    let mut best_idx = 0usize;
    for (i, &l) in logits.iter().enumerate() {
        if l > max_l {
            max_l = l;
            best_idx = i;
        }
    }
    let rnd = if logit_shift > 0 {
        1i64 << (logit_shift - 1)
    } else {
        0
    };
    let mut hist = [0u32; 256];
    let max64 = max_l as i64;
    for v in 0..vocab_size {
        let mut d = max64 - (logits[v] as i64);
        if logit_shift > 0 {
            d = (d + rnd) >> logit_shift;
        }
        let di = d.clamp(0, 255) as usize;
        di_buf[v] = di as u8;
        hist[di] += 1;
    }
    let mut sum_w = 0u128;
    for di in 0..256 {
        let c = hist[di];
        if c != 0 {
            sum_w += (c as u128) * (cdf_exp_lut[di] as u128);
        }
    }
    let rem128 = rem as u128;
    let mut div_lut = [0u32; 256];
    let mut used = 0u128;
    for di in 0..256 {
        let c = hist[di];
        if c != 0 {
            let add = ((cdf_exp_lut[di] as u128) * rem128) / sum_w;
            div_lut[di] = add as u32;
            used += (c as u128) * add;
        }
    }
    let best_bonus = (rem - (used as u64)) as u32;

    let target = dec.target(CDF_TOTAL);
    if target < CDF_TOTAL / 2 {
        let mut cum = 0u32;
        for v in 0..vocab_size {
            let mut width = 1u32 + div_lut[di_buf[v] as usize];
            if v == best_idx {
                width += best_bonus;
            }
            if target < cum + width {
                dec.consume(cum, cum + width, CDF_TOTAL);
                return v;
            }
            cum += width;
        }
    } else {
        let mut hi = CDF_TOTAL;
        for v in (0..vocab_size).rev() {
            let mut width = 1u32 + div_lut[di_buf[v] as usize];
            if v == best_idx {
                width += best_bonus;
            }
            let lo = hi - width;
            if target >= lo {
                dec.consume(lo, hi, CDF_TOTAL);
                return v;
            }
            hi = lo;
        }
    }
    let last = vocab_size - 1;
    let mut width = 1u32 + div_lut[di_buf[last] as usize];
    if last == best_idx {
        width += best_bonus;
    }
    dec.consume(CDF_TOTAL - width, CDF_TOTAL, CDF_TOTAL);
    last
}

struct PlmDecoderState {
    model: Arc<PlmModel>,
    dec: OwnedIntArithDecoder,
    kv: KvState,
    ngram: IntNgramSkip,
    history: Vec<u32>,
    n_tokens: usize,
    idx: usize,
    prev_tok: usize,
    skipped: usize,
}

impl PlmDecoderState {
    fn new(model: Arc<PlmModel>, payload: Bytes) -> Self {
        let n_tokens = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
        let cfg = &model.cfg;
        let dec = OwnedIntArithDecoder::new(payload.slice(4..));
        let kv = KvState::new(cfg);
        let ngram = IntNgramSkip::new(cfg.ngram_order, cfg.skip_entropy_q16);
        Self {
            model,
            dec,
            kv,
            ngram,
            history: Vec::with_capacity(n_tokens),
            n_tokens,
            idx: 0,
            prev_tok: 0,
            skipped: 0,
        }
    }

    /// Decode up to `max_tokens` tokens, returning UTF-8 bytes (or `None` at EOF).
    fn next_chunk(&mut self, max_tokens: usize) -> Option<Vec<u8>> {
        if self.idx >= self.n_tokens {
            return None;
        }
        let cfg = &self.model.cfg;
        let rem = (CDF_TOTAL as u64) - (cfg.vocab_size as u64);
        let end = (self.idx + max_tokens).min(self.n_tokens);
        let mut out = Vec::with_capacity((end - self.idx) * 4);

        while self.idx < end {
            let pos = self.idx % cfg.max_seq_len;
            let sym = if let Some((entries, total_obs, best_tok)) = self.ngram.query_table(&self.history) {
                let s = decode_ngram_skip_sparse(
                    &mut self.dec,
                    entries,
                    total_obs,
                    best_tok,
                    rem,
                    cfg.vocab_size,
                    &mut self.kv.skip_buf,
                );
                self.kv.step(&self.model, self.prev_tok, pos, false);
                self.skipped += 1;
                s
            } else {
                self.kv.step(&self.model, self.prev_tok, pos, true);
                decode_neural_cdf_fast(
                    &mut self.dec,
                    &self.kv.logits,
                    &self.model.cdf_exp_lut,
                    cfg.logit_shift,
                    rem,
                    &mut self.kv.di_buf,
                )
            };

            out.extend_from_slice(&self.model.vocab_bytes[sym]);
            self.ngram.observe(&self.history, sym as u32);
            self.history.push(sym as u32);
            self.prev_tok = sym;
            self.idx += 1;
        }
        Some(out)
    }
}

#[derive(Clone)]
enum ModelSource {
    Unloaded,
    Loaded(Arc<PlmModel>, u64),
    Lazy {
        dir: PathBuf,
        cell: Arc<OnceLock<Result<(Arc<PlmModel>, u64), String>>>,
    },
    LazyFiles {
        files: Arc<Mutex<Option<(File, File, File)>>>,
        cell: Arc<OnceLock<Result<(Arc<PlmModel>, u64), String>>>,
    },
    /// Fd-backed lazy model whose ~1 KB `model_manifest.json` was already indexed to obtain
    /// `manifest_id` (and closed immediately); `model.bin` + `vocab_bytes.bin` stay lazy.
    LazyFd {
        files: Arc<Mutex<Option<(File, File)>>>,
        manifest_id: u64,
        cell: Arc<OnceLock<Result<(Arc<PlmModel>, u64), String>>>,
    },
    Multi(Arc<HashMap<u64, ModelSource>>),
}

fn dir_has_plm_assets(dir: &Path) -> bool {
    dir.join("model.bin").is_file()
        && dir.join("vocab_bytes.bin").is_file()
        && dir.join("model_manifest.json").is_file()
}

/// Adaptive generation-based barrier: spins briefly for lock-free zero-syscall handoff on
/// synchronized cores, then parks via `Condvar` instead of slamming `yield_now()` (`sched_yield`
/// thrashing) when a worker is preempted or thermal-throttled on big.LITTLE mobile SoCs.
/// Pads atomic counters onto separate 64-byte cache lines to eliminate false sharing.
#[repr(align(64))]
struct AlignedUsize(AtomicUsize);

#[cfg(target_arch = "aarch64")]
const BARRIER_SPIN_LIMIT: u32 = 1_024;
#[cfg(not(target_arch = "aarch64"))]
const BARRIER_SPIN_LIMIT: u32 = 8_192;

struct SpinBarrier {
    n: usize,
    arrived: AlignedUsize,
    phase: AlignedUsize,
    parked: AlignedUsize,
    wait_mu: Mutex<()>,
    wait_cv: Condvar,
}

impl SpinBarrier {
    fn new(n: usize) -> Self {
        Self {
            n,
            arrived: AlignedUsize(AtomicUsize::new(0)),
            phase: AlignedUsize(AtomicUsize::new(0)),
            parked: AlignedUsize(AtomicUsize::new(0)),
            wait_mu: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    #[inline]
    fn wait(&self) {
        if self.n <= 1 {
            return;
        }
        let my_phase = self.phase.0.load(Ordering::Relaxed);
        if self.arrived.0.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.arrived.0.store(0, Ordering::Relaxed);
            self.phase.0.store(my_phase.wrapping_add(1), Ordering::SeqCst);
            std::sync::atomic::fence(Ordering::SeqCst);
            if self.parked.0.load(Ordering::SeqCst) > 0 {
                let _guard = self.wait_mu.lock().unwrap();
                self.wait_cv.notify_all();
            }
        } else {
            let mut spins = 0u32;
            while self.phase.0.load(Ordering::Acquire) == my_phase {
                if spins < BARRIER_SPIN_LIMIT {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    self.parked.0.fetch_add(1, Ordering::SeqCst);
                    let mut guard = self.wait_mu.lock().unwrap();
                    while self.phase.0.load(Ordering::Acquire) == my_phase {
                        guard = self.wait_cv.wait(guard).unwrap();
                    }
                    drop(guard);
                    self.parked.0.fetch_sub(1, Ordering::Release);
                    break;
                }
            }
        }
    }
}

#[inline]
fn row_range(total: usize, tid: usize, workers: usize) -> (usize, usize) {
    let base = total / workers;
    let rem = total % workers;
    let start = tid * base + tid.min(rem);
    let len = base + usize::from(tid < rem);
    (start, start + len)
}

#[derive(Clone, Copy)]
struct SlotPtrs {
    xn: *mut i8,
    qkv: *mut i8,
    q_rot: *mut i8,
    attn_out: *mut i8,
    o_buf: *mut i8,
    o_buf_i16: *mut i16,
    gate_buf: *mut i8,
    up_buf: *mut i8,
    mid_buf: *mut i8,
    down_buf: *mut i8,
    down_buf_i16: *mut i16,
    logits: *mut i32,
    k_layers: *const *mut i8,
    v_layers: *const *mut i8,
    pos: usize,
}

unsafe impl Send for SlotPtrs {}
unsafe impl Sync for SlotPtrs {}

struct SyncUnsafe<T>(UnsafeCell<T>);
unsafe impl<T: Send> Sync for SyncUnsafe<T> {}
unsafe impl<T: Send> Send for SyncUnsafe<T> {}

impl<T> SyncUnsafe<T> {
    fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[inline]
    fn get(&self) -> *mut T {
        self.0.get()
    }
}

struct BatchSlot {
    item_idx: usize,
    dec: OwnedIntArithDecoder,
    kv: KvState,
    k_ptrs: Vec<*mut i8>,
    v_ptrs: Vec<*mut i8>,
    ngram: IntNgramSkip,
    history: Vec<u32>,
    out: Vec<u8>,
    n_tokens: usize,
    idx: usize,
    prev_tok: usize,
    skipped: usize,
    pos: usize,
    need_logits: bool,
    skip_sym: Option<usize>,
}

unsafe impl Send for BatchSlot {}

impl BatchSlot {
    fn from_item(cfg: &PlmConfig, mut kv: KvState, item_idx: usize, payload: Bytes, expected_len: u32) -> Self {
        let n_tokens = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
        let k_ptrs: Vec<*mut i8> = kv.k.iter_mut().map(|v| v.as_mut_ptr()).collect();
        let v_ptrs: Vec<*mut i8> = kv.v.iter_mut().map(|v| v.as_mut_ptr()).collect();
        Self {
            item_idx,
            dec: OwnedIntArithDecoder::new(payload.slice(4..)),
            kv,
            k_ptrs,
            v_ptrs,
            ngram: IntNgramSkip::new(cfg.ngram_order, cfg.skip_entropy_q16),
            history: Vec::with_capacity(n_tokens),
            out: Vec::with_capacity(usize::min(expected_len as usize, 1 << 20)),
            n_tokens,
            idx: 0,
            prev_tok: 0,
            skipped: 0,
            pos: 0,
            need_logits: false,
            skip_sym: None,
        }
    }

    #[inline]
    fn ptrs(&mut self) -> SlotPtrs {
        SlotPtrs {
            xn: self.kv.xn.as_mut_ptr(),
            qkv: self.kv.qkv.as_mut_ptr(),
            q_rot: self.kv.q_rot.as_mut_ptr(),
            attn_out: self.kv.attn_out.as_mut_ptr(),
            o_buf: self.kv.o_buf.as_mut_ptr(),
            o_buf_i16: self.kv.o_buf_i16.as_mut_ptr(),
            gate_buf: self.kv.gate_buf.as_mut_ptr(),
            up_buf: self.kv.up_buf.as_mut_ptr(),
            mid_buf: self.kv.mid_buf.as_mut_ptr(),
            down_buf: self.kv.down_buf.as_mut_ptr(),
            down_buf_i16: self.kv.down_buf_i16.as_mut_ptr(),
            logits: self.kv.logits.as_mut_ptr(),
            k_layers: self.k_ptrs.as_ptr(),
            v_layers: self.v_ptrs.as_ptr(),
            pos: self.pos,
        }
    }
}

/// Cross-chapter batched decode advancing up to `batch_size` chapters per DRAM weight read.
/// Reuses `KvState` allocations as slots finish and refill immediately from `items`, and cooperates
/// across up to `max_threads` persistent scoped workers on disjoint output rows and per-slot norms.
/// Bit-identical to sequential `PlmDecoderState::next_chunk` (zero float, identical integer ops).
fn decode_batch_with_model(
    model: &PlmModel,
    items: &[(Bytes, u32)],
    batch_size: usize,
    max_threads: usize,
    on_progress: Option<&mut dyn FnMut(DecodeProgress) -> bool>,
) -> Vec<Result<(Vec<u8>, usize), CodecError>> {
    const PROGRESS_EVERY_STEPS: u64 = 64;
    let items_total = items.len();
    let mut results: Vec<Option<Result<(Vec<u8>, usize), CodecError>>> =
        (0..items_total).map(|_| None).collect();
    let mut pending = VecDeque::with_capacity(items_total);
    let mut items_done = 0usize;
    let mut tokens_total = 0u64;
    for (i, (payload, _)) in items.iter().enumerate() {
        if payload.len() < 4 {
            results[i] = Some(Err(CodecError::InvalidPayload(
                "PLM frame payload < 4 bytes".into(),
            )));
            items_done += 1;
            continue;
        }
        let n_tokens = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
        if n_tokens == 0 {
            results[i] = Some(Ok((Vec::new(), 0)));
            items_done += 1;
            continue;
        }
        tokens_total += n_tokens as u64;
        pending.push_back(i);
    }

    let mut cancelled = false;
    if !pending.is_empty() {
        let cfg = &model.cfg;
        let is_v2 = cfg.version == PLM2_VERSION;
        let hd = cfg.head_dim;
        let half = hd / 2;
        let g = cfg.n_heads / cfg.n_kv_heads;
        let q_end = cfg.n_heads * hd;
        let k_end = q_end + cfg.n_kv_heads * hd;
        let qkv_out = (cfg.n_heads + 2 * cfg.n_kv_heads) * hd;
        let o_in = cfg.n_heads * hd;
        let kv_stride = cfg.max_seq_len * hd;
        let rem = (CDF_TOTAL as u64) - (cfg.vocab_size as u64);

        let eff_batch = batch_size.max(1).min(pending.len());
        let workers = max_threads
            .max(1)
            .min(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));

        let mut init_slots = Vec::with_capacity(eff_batch);
        for _ in 0..eff_batch {
            let item_idx = pending.pop_front().unwrap();
            let (ref payload, expected_len) = items[item_idx];
            let kv = KvState::new(cfg);
            init_slots.push(SyncUnsafe::new(BatchSlot::from_item(
                cfg,
                kv,
                item_idx,
                payload.clone(),
                expected_len,
            )));
        }

        let slots_shared = SyncUnsafe::new(init_slots);
        let ptrs_shared = SyncUnsafe::new(Vec::<SlotPtrs>::with_capacity(eff_batch));
        let logit_idx_shared = SyncUnsafe::new(Vec::<usize>::with_capacity(eff_batch));
        let active_len = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let barrier = SpinBarrier::new(workers);
        let results_shared = SyncUnsafe::new(results);
        let pending_shared = SyncUnsafe::new(pending);

        let worker_loop = |tid: usize, mut cb_opt: Option<&mut dyn FnMut(DecodeProgress) -> bool>| -> bool {
            let mut done_items = items_done;
            let mut done_tokens = 0u64;
            let mut batch_steps = 0u64;
            let mut was_cancelled = false;
            let mut xs: Vec<&[i8]> = Vec::with_capacity(eff_batch);
            let mut out_i8: Vec<&mut [i8]> = Vec::with_capacity(eff_batch);
            let mut out_i8_b: Vec<&mut [i8]> = Vec::with_capacity(eff_batch);
            let mut out_i16: Vec<&mut [i16]> = Vec::with_capacity(eff_batch);
            let mut out_i32: Vec<&mut [i32]> = Vec::with_capacity(eff_batch);
            let mut q_norm = vec![0i8; hd];
            let mut k_norm = vec![0i8; hd];
            let mut k_rot = vec![0i8; hd];
            let mut gqa_scores: Vec<Vec<i64>> = (0..g).map(|_| vec![0i64; cfg.max_seq_len]).collect();
            let mut gqa_max = vec![0i64; g];
            let mut gqa_qs: Vec<&[i8]> = Vec::with_capacity(g);
            let mut acc_v = vec![0i64; hd];
            let mut first_step = true;

            loop {
                if tid == 0 {
                    // SAFETY: thread 0 has exclusive access to slots/pending/results/ptrs/logit_idx
                    // outside the barrier-bracketed parallel region.
                    let slots = unsafe { &mut *slots_shared.get() };
                    let pending = unsafe { &mut *pending_shared.get() };
                    let res_out = unsafe { &mut *results_shared.get() };
                    let ptrs = unsafe { &mut *ptrs_shared.get() };
                    let logit_indices = unsafe { &mut *logit_idx_shared.get() };

                    let mut finished_any = false;
                    if !first_step {
                        let mut b = 0usize;
                        let prev_active = slots.len() as u64;
                        done_tokens += prev_active;
                        batch_steps += 1;
                        while b < slots.len() {
                            let finished = {
                                let s = unsafe { &mut *slots[b].get() };
                                let sym = match s.skip_sym {
                                    Some(tok) => tok,
                                    None => decode_neural_cdf_fast(
                                        &mut s.dec,
                                        &s.kv.logits,
                                        &model.cdf_exp_lut,
                                        cfg.logit_shift,
                                        rem,
                                        &mut s.kv.di_buf,
                                    ),
                                };
                                s.out.extend_from_slice(&model.vocab_bytes[sym]);
                                s.ngram.observe(&s.history, sym as u32);
                                s.history.push(sym as u32);
                                s.prev_tok = sym;
                                s.idx += 1;
                                s.idx >= s.n_tokens
                            };
                            if finished {
                                finished_any = true;
                                done_items += 1;
                                let old = unsafe { &mut *slots[b].get() };
                                let done_idx = old.item_idx;
                                let done_bytes = std::mem::take(&mut old.out);
                                let done_skipped = old.skipped;
                                res_out[done_idx] = Some(Ok((done_bytes, done_skipped)));
                                if let Some(next_idx) = pending.pop_front() {
                                    let (ref payload, expected_len) = items[next_idx];
                                    let dummy_kv = KvState {
                                        k: Vec::new(),
                                        v: Vec::new(),
                                        x: Vec::new(),
                                        x_i16: Vec::new(),
                                        xn: Vec::new(),
                                        qkv: Vec::new(),
                                        q_rot: Vec::new(),
                                        k_rot: Vec::new(),
                                        q_norm: Vec::new(),
                                        k_norm: Vec::new(),
                                        attn_out: Vec::new(),
                                        o_buf: Vec::new(),
                                        o_buf_i16: Vec::new(),
                                        gate_buf: Vec::new(),
                                        up_buf: Vec::new(),
                                        mid_buf: Vec::new(),
                                        down_buf: Vec::new(),
                                        down_buf_i16: Vec::new(),
                                        scores: Vec::new(),
                                        acc_v: Vec::new(),
                                        logits: Vec::new(),
                                        di_buf: Vec::new(),
                                        skip_buf: Vec::new(),
                                    };
                                    let reused_kv = std::mem::replace(&mut old.kv, dummy_kv);
                                    *old = BatchSlot::from_item(
                                        cfg,
                                        reused_kv,
                                        next_idx,
                                        payload.clone(),
                                        expected_len,
                                    );
                                    b += 1;
                                } else {
                                    slots.swap_remove(b);
                                }
                            } else {
                                b += 1;
                            }
                        }
                    }
                    let report_initial = first_step;
                    first_step = false;

                    if report_initial
                        || finished_any
                        || slots.is_empty()
                        || (batch_steps > 0 && batch_steps % PROGRESS_EVERY_STEPS == 0)
                    {
                        if let Some(cb) = cb_opt.as_deref_mut() {
                            let keep = cb(DecodeProgress {
                                items_done: done_items,
                                items_total,
                                tokens_done: done_tokens,
                                tokens_total,
                            });
                            if !keep {
                                was_cancelled = true;
                                stop.store(true, Ordering::Relaxed);
                                barrier.wait();
                                break;
                            }
                        }
                    }

                    if slots.is_empty() {
                        stop.store(true, Ordering::Relaxed);
                        barrier.wait();
                        break;
                    }

                    ptrs.clear();
                    logit_indices.clear();
                    for (b, slot_cell) in slots.iter().enumerate() {
                        let s = unsafe { &mut *slot_cell.get() };
                        s.pos = s.idx % cfg.max_seq_len;
                        if let Some((entries, total_obs, best_tok)) =
                            s.ngram.query_table(&s.history)
                        {
                            let tok = decode_ngram_skip_sparse(
                                &mut s.dec,
                                entries,
                                total_obs,
                                best_tok,
                                rem,
                                cfg.vocab_size,
                                &mut s.kv.skip_buf,
                            );
                            s.skip_sym = Some(tok);
                            s.need_logits = false;
                            s.skipped += 1;
                        } else {
                            s.skip_sym = None;
                            s.need_logits = true;
                            logit_indices.push(b);
                        }
                        match &model.embed_w {
                            EmbedWeights::I8(ew) => {
                                s.kv.x.copy_from_slice(
                                    &ew[s.prev_tok * cfg.d_model..(s.prev_tok + 1) * cfg.d_model],
                                );
                            }
                            EmbedWeights::I16(ew) => {
                                s.kv.x_i16.copy_from_slice(
                                    &ew[s.prev_tok * cfg.d_model..(s.prev_tok + 1) * cfg.d_model],
                                );
                            }
                        }
                        ptrs.push(s.ptrs());
                    }
                    active_len.store(slots.len(), Ordering::Relaxed);
                }

                barrier.wait();
                if stop.load(Ordering::Relaxed) {
                    break;
                }

                let n_act = active_len.load(Ordering::Relaxed);
                // SAFETY: thread 0 does not mutate slots/ptrs/logit_indices between barrier_start and barrier_end.
                let slots = unsafe { &*slots_shared.get() };
                let ptrs = unsafe { &*ptrs_shared.get() };
                let logit_indices = unsafe { &*logit_idx_shared.get() };

                let (qkv_r0, qkv_r1) = row_range(qkv_out, tid, workers);
                let (d_r0, d_r1) = row_range(cfg.d_model, tid, workers);
                let (ff_r0, ff_r1) = row_range(cfg.d_ff, tid, workers);
                let (v_r0, v_r1) = row_range(cfg.vocab_size, tid, workers);

                for (l, lw) in model.layers.iter().enumerate() {
                    // 1. Pre-attention RMSNorm (slot-parallel).
                    for b in (tid..n_act).step_by(workers) {
                        let s = unsafe { &mut *slots[b].get() };
                        if is_v2 {
                            int_rms_norm_i16(
                                &s.kv.x_i16,
                                &lw.g1,
                                cfg.eps_int,
                                cfg.norm_shift,
                                &mut s.kv.xn,
                            );
                        } else {
                            int_rms_norm(
                                &s.kv.x,
                                &lw.g1,
                                cfg.eps_int,
                                cfg.norm_shift,
                                &mut s.kv.xn,
                            );
                        }
                    }
                    barrier.wait();

                    // 2. QKV linear projection (row-parallel, single weight stream per batch).
                    if qkv_r0 < qkv_r1 {
                        xs.clear();
                        out_i8.clear();
                        for p in &ptrs[..n_act] {
                            unsafe {
                                xs.push(std::slice::from_raw_parts(p.xn, cfg.d_model));
                                out_i8.push(std::slice::from_raw_parts_mut(
                                    p.qkv.add(qkv_r0),
                                    qkv_r1 - qkv_r0,
                                ));
                            }
                        }
                        linear_i8_requant_multi(
                            &xs,
                            &lw.qkv.w[qkv_r0 * cfg.d_model..qkv_r1 * cfg.d_model],
                            &lw.qkv.m[qkv_r0..qkv_r1],
                            &lw.qkv.sh[qkv_r0..qkv_r1],
                            &mut out_i8,
                        );
                    }
                    barrier.wait();

                    // 3. Q/K RMSNorm + RoPE + KV cache write + GQA causal attention ((slot, kv_head)-parallel).
                    let total_kv_groups = n_act * cfg.n_kv_heads;
                    for job in (tid..total_kv_groups).step_by(workers) {
                        let b = job / cfg.n_kv_heads;
                        let kh = job % cfg.n_kv_heads;
                        let p = &ptrs[b];
                        let pos = p.pos;
                        let seq_len = pos + 1;
                        let cos_row = &model.rope_cos[pos * half..(pos + 1) * half];
                        let sin_row = &model.rope_sin[pos * half..(pos + 1) * half];
                        let kv_base = kh * kv_stride;
                        unsafe {
                            let k_layer = *p.k_layers.add(l);
                            let v_layer = *p.v_layers.add(l);
                            let k_src = std::slice::from_raw_parts(
                                p.qkv.add(q_end + kh * hd),
                                hd,
                            );
                            let v_src = std::slice::from_raw_parts(
                                p.qkv.add(k_end + kh * hd),
                                hd,
                            );
                            int_rms_norm(k_src, &lw.gk, cfg.eps_int, cfg.norm_shift, &mut k_norm);
                            apply_rope_i8(&k_norm, cos_row, sin_row, &mut k_rot);
                            let dst = kv_base + pos * hd;
                            std::slice::from_raw_parts_mut(k_layer.add(dst), hd)
                                .copy_from_slice(&k_rot);
                            std::slice::from_raw_parts_mut(v_layer.add(dst), hd)
                                .copy_from_slice(v_src);

                            gqa_qs.clear();
                            for oh in 0..g {
                                let h = kh * g + oh;
                                let q_src = std::slice::from_raw_parts(p.qkv.add(h * hd), hd);
                                let q_dst = std::slice::from_raw_parts_mut(p.q_rot.add(h * hd), hd);
                                int_rms_norm(q_src, &lw.gq, cfg.eps_int, cfg.norm_shift, &mut q_norm);
                                apply_rope_i8(&q_norm, cos_row, sin_row, q_dst);
                                gqa_qs.push(std::slice::from_raw_parts(p.q_rot.add(h * hd), hd));
                            }

                            let k_mat = std::slice::from_raw_parts(k_layer.add(kv_base), seq_len * hd);
                            let v_mat = std::slice::from_raw_parts(v_layer.add(kv_base), seq_len * hd);
                            {
                                let mut sc_refs: Vec<&mut [i64]> = gqa_scores
                                    .iter_mut()
                                    .map(|sc| &mut sc[..seq_len])
                                    .collect();
                                attn_scores_gqa_i8(
                                    &gqa_qs,
                                    k_mat,
                                    hd,
                                    seq_len,
                                    cfg.attn_shift,
                                    &mut sc_refs,
                                    &mut gqa_max,
                                );
                            }
                            for oh in 0..g {
                                let h = kh * g + oh;
                                let sum_w = attn_weighted_v_i8(
                                    &gqa_scores[oh][..seq_len],
                                    gqa_max[oh],
                                    &model.attn_exp_lut,
                                    v_mat,
                                    hd,
                                    &mut acc_v,
                                );
                                let out_h = std::slice::from_raw_parts_mut(p.attn_out.add(h * hd), hd);
                                for di in 0..hd {
                                    out_h[di] = clamp_i8_i64(acc_v[di] / sum_w);
                                }
                            }
                        }
                    }
                    barrier.wait();

                    // 4. O projection (row-parallel, single weight stream per batch).
                    if d_r0 < d_r1 {
                        xs.clear();
                        for p in &ptrs[..n_act] {
                            unsafe { xs.push(std::slice::from_raw_parts(p.attn_out, o_in)) };
                        }
                        if is_v2 {
                            out_i16.clear();
                            for p in &ptrs[..n_act] {
                                unsafe {
                                    out_i16.push(std::slice::from_raw_parts_mut(
                                        p.o_buf_i16.add(d_r0),
                                        d_r1 - d_r0,
                                    ));
                                }
                            }
                            linear_i16_requant_multi(
                                &xs,
                                &lw.o.w[d_r0 * o_in..d_r1 * o_in],
                                &lw.o.m[d_r0..d_r1],
                                &lw.o.sh[d_r0..d_r1],
                                &mut out_i16,
                            );
                        } else {
                            out_i8.clear();
                            for p in &ptrs[..n_act] {
                                unsafe {
                                    out_i8.push(std::slice::from_raw_parts_mut(
                                        p.o_buf.add(d_r0),
                                        d_r1 - d_r0,
                                    ));
                                }
                            }
                            linear_i8_requant_multi(
                                &xs,
                                &lw.o.w[d_r0 * o_in..d_r1 * o_in],
                                &lw.o.m[d_r0..d_r1],
                                &lw.o.sh[d_r0..d_r1],
                                &mut out_i8,
                            );
                        }
                    }
                    barrier.wait();

                    // 5. Residual add + pre-FFN RMSNorm (slot-parallel).
                    for b in (tid..n_act).step_by(workers) {
                        let s = unsafe { &mut *slots[b].get() };
                        if is_v2 {
                            for i in 0..cfg.d_model {
                                s.kv.x_i16[i] =
                                    clamp_i16_i64(s.kv.x_i16[i] as i64 + s.kv.o_buf_i16[i] as i64);
                            }
                            int_rms_norm_i16(
                                &s.kv.x_i16,
                                &lw.g2,
                                cfg.eps_int,
                                cfg.norm_shift,
                                &mut s.kv.xn,
                            );
                        } else {
                            for i in 0..cfg.d_model {
                                s.kv.x[i] =
                                    clamp_i8_i64(s.kv.x[i] as i64 + s.kv.o_buf[i] as i64);
                            }
                            int_rms_norm(
                                &s.kv.x,
                                &lw.g2,
                                cfg.eps_int,
                                cfg.norm_shift,
                                &mut s.kv.xn,
                            );
                        }
                    }
                    barrier.wait();

                    // 6+7. Gate + Up projections fused with SiLU LUT * Up on owned [ff_r0..ff_r1] rows
                    // while buffers stay L1-hot (saves 1 barrier per layer = 8 fewer barriers/token).
                    if ff_r0 < ff_r1 {
                        xs.clear();
                        out_i8.clear();
                        out_i8_b.clear();
                        for p in &ptrs[..n_act] {
                            unsafe {
                                xs.push(std::slice::from_raw_parts(p.xn, cfg.d_model));
                                out_i8.push(std::slice::from_raw_parts_mut(
                                    p.gate_buf.add(ff_r0),
                                    ff_r1 - ff_r0,
                                ));
                                out_i8_b.push(std::slice::from_raw_parts_mut(
                                    p.up_buf.add(ff_r0),
                                    ff_r1 - ff_r0,
                                ));
                            }
                        }
                        linear_i8_requant_multi(
                            &xs,
                            &lw.gate.w[ff_r0 * cfg.d_model..ff_r1 * cfg.d_model],
                            &lw.gate.m[ff_r0..ff_r1],
                            &lw.gate.sh[ff_r0..ff_r1],
                            &mut out_i8,
                        );
                        linear_i8_requant_multi(
                            &xs,
                            &lw.up.w[ff_r0 * cfg.d_model..ff_r1 * cfg.d_model],
                            &lw.up.m[ff_r0..ff_r1],
                            &lw.up.sh[ff_r0..ff_r1],
                            &mut out_i8_b,
                        );
                        let row_len = ff_r1 - ff_r0;
                        for (b, p) in ptrs[..n_act].iter().enumerate() {
                            let gb = &out_i8[b];
                            let ub = &out_i8_b[b];
                            let mb = unsafe { std::slice::from_raw_parts_mut(p.mid_buf.add(ff_r0), row_len) };
                            for i in 0..row_len {
                                let g_act = model.silu_lut[(gb[i] as i32 + 128) as usize] as i32;
                                mb[i] = clamp_i8_i64(((g_act * (ub[i] as i32)) >> 7) as i64);
                            }
                        }
                    }
                    barrier.wait();

                    // 8. Down projection (row-parallel, single weight stream per batch).
                    if d_r0 < d_r1 {
                        xs.clear();
                        for p in &ptrs[..n_act] {
                            unsafe { xs.push(std::slice::from_raw_parts(p.mid_buf, cfg.d_ff)) };
                        }
                        if is_v2 {
                            out_i16.clear();
                            for p in &ptrs[..n_act] {
                                unsafe {
                                    out_i16.push(std::slice::from_raw_parts_mut(
                                        p.down_buf_i16.add(d_r0),
                                        d_r1 - d_r0,
                                    ));
                                }
                            }
                            linear_i16_requant_multi(
                                &xs,
                                &lw.down.w[d_r0 * cfg.d_ff..d_r1 * cfg.d_ff],
                                &lw.down.m[d_r0..d_r1],
                                &lw.down.sh[d_r0..d_r1],
                                &mut out_i16,
                            );
                        } else {
                            out_i8.clear();
                            for p in &ptrs[..n_act] {
                                unsafe {
                                    out_i8.push(std::slice::from_raw_parts_mut(
                                        p.down_buf.add(d_r0),
                                        d_r1 - d_r0,
                                    ));
                                }
                            }
                            linear_i8_requant_multi(
                                &xs,
                                &lw.down.w[d_r0 * cfg.d_ff..d_r1 * cfg.d_ff],
                                &lw.down.m[d_r0..d_r1],
                                &lw.down.sh[d_r0..d_r1],
                                &mut out_i8,
                            );
                        }
                    }
                    barrier.wait();

                    // 9. Post-FFN residual add (slot-parallel; same thread owns slot for next layer norm1).
                    for b in (tid..n_act).step_by(workers) {
                        let s = unsafe { &mut *slots[b].get() };
                        if is_v2 {
                            for i in 0..cfg.d_model {
                                s.kv.x_i16[i] = clamp_i16_i64(
                                    s.kv.x_i16[i] as i64 + s.kv.down_buf_i16[i] as i64,
                                );
                            }
                        } else {
                            for i in 0..cfg.d_model {
                                s.kv.x[i] =
                                    clamp_i8_i64(s.kv.x[i] as i64 + s.kv.down_buf[i] as i64);
                            }
                        }
                    }
                }

                // 10. Final RMSNorm + LM head (only for non-skipped slots; skipped slots skip head_w).
                if !logit_indices.is_empty() {
                    for &b in logit_indices.iter() {
                        if b % workers == tid {
                            let s = unsafe { &mut *slots[b].get() };
                            if is_v2 {
                                int_rms_norm_i16(
                                    &s.kv.x_i16,
                                    &model.final_gamma,
                                    cfg.eps_int,
                                    cfg.norm_shift,
                                    &mut s.kv.xn,
                                );
                            } else {
                                int_rms_norm(
                                    &s.kv.x,
                                    &model.final_gamma,
                                    cfg.eps_int,
                                    cfg.norm_shift,
                                    &mut s.kv.xn,
                                );
                            }
                        }
                    }
                    barrier.wait();

                    if v_r0 < v_r1 {
                        xs.clear();
                        out_i32.clear();
                        for &b in logit_indices.iter() {
                            let p = &ptrs[b];
                            unsafe {
                                xs.push(std::slice::from_raw_parts(p.xn, cfg.d_model));
                                out_i32.push(std::slice::from_raw_parts_mut(
                                    p.logits.add(v_r0),
                                    v_r1 - v_r0,
                                ));
                            }
                        }
                        dot_i8_batch_multi_i32(
                            &xs,
                            &model.head_w[v_r0 * cfg.d_model..v_r1 * cfg.d_model],
                            &mut out_i32,
                        );
                    }
                }
                barrier.wait();
            }
            was_cancelled
        };

        if workers == 1 {
            cancelled = worker_loop(0, on_progress);
        } else {
            cancelled = std::thread::scope(|scope| {
                for tid in 1..workers {
                    scope.spawn(move || {
                        let _ = worker_loop(tid, None);
                    });
                }
                worker_loop(0, on_progress)
            });
        }

        results = results_shared.0.into_inner();
    }

    results
        .into_iter()
        .enumerate()
        .map(|(i, slot)| {
            slot.unwrap_or_else(|| {
                if cancelled {
                    Err(CodecError::Cancelled)
                } else {
                    Err(CodecError::Decompress(format!("missing batched decode output {i}")))
                }
            })
        })
        .collect()
}

/// Gate 2 deterministic integer `ilogs-qwen3` decoder (`codec_id = 3`).
/// Supports both `PLM1` (`int8` residual) and `PLM2` (`int16` residual).
/// Lazy-loads `model.bin` on first decode so metadata commands (`search`/`info`) stay instant.
#[derive(Clone)]
pub struct IlogsIntCodec {
    source: ModelSource,
}

impl Default for IlogsIntCodec {
    fn default() -> Self {
        Self::new_unloaded()
    }
}

impl IlogsIntCodec {
    pub fn new_unloaded() -> Self {
        Self {
            source: ModelSource::Unloaded,
        }
    }

    pub fn with_model(model: Arc<PlmModel>, manifest_id: u64) -> Self {
        Self {
            source: ModelSource::Loaded(model, manifest_id),
        }
    }

    /// Construct a multi-model codec routing frames by `manifest_id` (zero wire-format changes).
    pub fn with_models(models: impl IntoIterator<Item = (u64, Arc<PlmModel>)>) -> Self {
        let mut map = HashMap::new();
        for (id, model) in models {
            map.insert(id, ModelSource::Loaded(model, id));
        }
        match map.len() {
            0 => Self::new_unloaded(),
            1 => {
                let (_, single) = map.into_iter().next().unwrap();
                Self { source: single }
            }
            _ => Self {
                source: ModelSource::Multi(Arc::new(map)),
            },
        }
    }

    pub fn lazy_from_dir(dir: PathBuf) -> Self {
        Self {
            source: ModelSource::Lazy {
                dir,
                cell: Arc::new(OnceLock::new()),
            },
        }
    }

    /// Discover the primary model at `root/` plus any additional pinned models under
    /// `root/models/<name>/` (each containing `model.bin`, `vocab_bytes.bin`, `model_manifest.json`).
    /// Only reads the ~1 KB `model_manifest.json` files at startup when multiple models exist;
    /// `model.bin` weights remain strictly lazy-loaded per `manifest_id` on first decode.
    pub fn lazy_from_dir_with_extras(root: PathBuf) -> Self {
        let mut dirs: Vec<PathBuf> = Vec::new();
        if dir_has_plm_assets(&root) {
            dirs.push(root.clone());
        }
        let models_dir = root.join("models");
        if let Ok(entries) = std::fs::read_dir(&models_dir) {
            let mut subdirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|ent| ent.path()))
                .filter(|p| p.is_dir() && dir_has_plm_assets(p))
                .collect();
            subdirs.sort();
            dirs.extend(subdirs);
        }
        match dirs.len() {
            0 => Self::new_unloaded(),
            1 => Self::lazy_from_dir(dirs.into_iter().next().unwrap()),
            _ => {
                let mut map: HashMap<u64, ModelSource> = HashMap::with_capacity(dirs.len());
                for dir in dirs {
                    let Ok(manifest_raw) = std::fs::read(dir.join("model_manifest.json")) else {
                        continue;
                    };
                    let mid = manifest_id_from_bytes(&manifest_raw);
                    map.entry(mid).or_insert_with(|| ModelSource::Lazy {
                        dir,
                        cell: Arc::new(OnceLock::new()),
                    });
                }
                match map.len() {
                    0 => Self::new_unloaded(),
                    1 => {
                        let (_, single) = map.into_iter().next().unwrap();
                        Self { source: single }
                    }
                    _ => Self {
                        source: ModelSource::Multi(Arc::new(map)),
                    },
                }
            }
        }
    }

    /// Return sorted `manifest_id`s already indexed (without loading lazy `model.bin` weights).
    pub fn registered_manifest_ids(&self) -> Vec<u64> {
        match &self.source {
            ModelSource::Unloaded => Vec::new(),
            ModelSource::Loaded(_, id) => vec![*id],
            ModelSource::Lazy { cell, .. } | ModelSource::LazyFiles { cell, .. } => cell
                .get()
                .and_then(|r| r.as_ref().ok().map(|(_, id)| vec![*id]))
                .unwrap_or_default(),
            ModelSource::LazyFd { manifest_id, .. } => vec![*manifest_id],
            ModelSource::Multi(map) => {
                let mut ids: Vec<u64> = map.keys().copied().collect();
                ids.sort_unstable();
                ids
            }
        }
    }

    /// Lazy-load `model.bin`, `vocab_bytes.bin`, and `model_manifest.json` directly from open
    /// `File` / Android SAF detached fds (zero copy into app storage).
    pub fn lazy_from_files(model_file: File, vocab_file: File, manifest_file: File) -> Self {
        Self {
            source: ModelSource::LazyFiles {
                files: Arc::new(Mutex::new(Some((model_file, vocab_file, manifest_file)))),
                cell: Arc::new(OnceLock::new()),
            },
        }
    }

    /// Lazy-load one or more pinned models directly from open `File` / Android SAF detached fds
    /// (zero `mmap`, zero copy to disk). Takes optional root `(model, vocab, manifest)` triple
    /// plus extra triples discovered under `models/<name>/`.
    ///
    /// When only 1 triple is supplied, behaves identically to `lazy_from_files` (reads nothing
    /// until first decode). When 2+ triples are supplied, reads ONLY the ~1 KB `manifest_file`
    /// per entry to register its `manifest_id` and immediately drops the manifest fd; `model_file`
    /// and `vocab_file` stay strictly lazy until first frame needing that `manifest_id`.
    /// Every `File` closes automatically on drop (including skipped/duplicate entries).
    pub fn lazy_from_fds_with_extras(
        root_model: Option<(File, File, File)>,
        extras: Vec<(File, File, File)>,
    ) -> Self {
        let mut triples: Vec<(File, File, File)> =
            Vec::with_capacity(usize::from(root_model.is_some()) + extras.len());
        if let Some(root) = root_model {
            triples.push(root);
        }
        triples.extend(extras);

        match triples.len() {
            0 => Self::new_unloaded(),
            1 => {
                let (mf, vf, manf) = triples.into_iter().next().unwrap();
                Self::lazy_from_files(mf, vf, manf)
            }
            _ => {
                let mut map: HashMap<u64, ModelSource> = HashMap::with_capacity(triples.len());
                for (mf, vf, mut manf) in triples {
                    let mut manifest_bytes = Vec::new();
                    if manf
                        .seek(SeekFrom::Start(0))
                        .and_then(|_| manf.read_to_end(&mut manifest_bytes))
                        .is_err()
                    {
                        // `mf`, `vf`, `manf` drop cleanly here with zero fd leak.
                        continue;
                    }
                    drop(manf);
                    let mid = manifest_id_from_bytes(&manifest_bytes);
                    map.entry(mid).or_insert_with(|| ModelSource::LazyFd {
                        files: Arc::new(Mutex::new(Some((mf, vf)))),
                        manifest_id: mid,
                        cell: Arc::new(OnceLock::new()),
                    });
                }
                match map.len() {
                    0 => Self::new_unloaded(),
                    1 => {
                        let (_, single) = map.into_iter().next().unwrap();
                        Self { source: single }
                    }
                    _ => Self {
                        source: ModelSource::Multi(Arc::new(map)),
                    },
                }
            }
        }
    }

    fn resolve_entry(source: &ModelSource, manifest_id: u64) -> Result<Arc<PlmModel>, CodecError> {
        let (model, expected_id) = match source {
            ModelSource::Unloaded => {
                return Err(CodecError::NotImplemented(
                    "codec-ilogs requires loaded PLM1/PLM2 model.bin + vocab_bytes.bin",
                ));
            }
            ModelSource::Loaded(m, id) => (Arc::clone(m), *id),
            ModelSource::Lazy { dir, cell } => {
                let res = cell.get_or_init(|| {
                    let model = PlmModel::from_dir(dir).map_err(|e| e.to_string())?;
                    let manifest_raw = std::fs::read(dir.join("model_manifest.json"))
                        .map_err(|e| format!("failed to read model_manifest.json: {e}"))?;
                    let mid = manifest_id_from_bytes(&manifest_raw);
                    Ok((Arc::new(model), mid))
                });
                match res {
                    Ok((m, id)) => (Arc::clone(m), *id),
                    Err(e) => return Err(CodecError::Decompress(e.clone())),
                }
            }
            ModelSource::LazyFiles { files, cell } => {
                let res = cell.get_or_init(|| {
                    let (mut mf, mut vf, mut manf) = files
                        .lock()
                        .unwrap()
                        .take()
                        .ok_or_else(|| "PLM asset fds already consumed".to_string())?;
                    let mut model_bytes = Vec::new();
                    mf.seek(SeekFrom::Start(0))
                        .and_then(|_| mf.read_to_end(&mut model_bytes))
                        .map_err(|e| format!("failed to read model.bin fd: {e}"))?;
                    let mut vocab_bytes = Vec::new();
                    vf.seek(SeekFrom::Start(0))
                        .and_then(|_| vf.read_to_end(&mut vocab_bytes))
                        .map_err(|e| format!("failed to read vocab_bytes.bin fd: {e}"))?;
                    let mut manifest_bytes = Vec::new();
                    manf.seek(SeekFrom::Start(0))
                        .and_then(|_| manf.read_to_end(&mut manifest_bytes))
                        .map_err(|e| format!("failed to read model_manifest.json fd: {e}"))?;
                    let model = PlmModel::from_bytes(&model_bytes, &vocab_bytes)
                        .map_err(|e| e.to_string())?;
                    let mid = manifest_id_from_bytes(&manifest_bytes);
                    Ok((Arc::new(model), mid))
                });
                match res {
                    Ok((m, id)) => (Arc::clone(m), *id),
                    Err(e) => return Err(CodecError::Decompress(e.clone())),
                }
            }
            ModelSource::LazyFd {
                files,
                manifest_id: expected_mid,
                cell,
            } => {
                let res = cell.get_or_init(|| {
                    let (mut mf, mut vf) = files
                        .lock()
                        .unwrap()
                        .take()
                        .ok_or_else(|| "PLM asset fds already consumed".to_string())?;
                    let mut model_bytes = Vec::new();
                    mf.seek(SeekFrom::Start(0))
                        .and_then(|_| mf.read_to_end(&mut model_bytes))
                        .map_err(|e| format!("failed to read model.bin fd: {e}"))?;
                    let mut vocab_bytes = Vec::new();
                    vf.seek(SeekFrom::Start(0))
                        .and_then(|_| vf.read_to_end(&mut vocab_bytes))
                        .map_err(|e| format!("failed to read vocab_bytes.bin fd: {e}"))?;
                    let model = PlmModel::from_bytes(&model_bytes, &vocab_bytes)
                        .map_err(|e| e.to_string())?;
                    Ok((Arc::new(model), *expected_mid))
                });
                match res {
                    Ok((m, id)) => (Arc::clone(m), *id),
                    Err(e) => return Err(CodecError::Decompress(e.clone())),
                }
            }
            ModelSource::Multi(map) => {
                let Some(entry) = map.get(&manifest_id) else {
                    let mut avail: Vec<String> =
                        map.keys().map(|k| format!("{k:#018x}")).collect();
                    avail.sort();
                    return Err(CodecError::Decompress(format!(
                        "no PLM model registered for manifest_id {manifest_id:#018x} (available: [{}])",
                        avail.join(", ")
                    )));
                };
                return Self::resolve_entry(entry, manifest_id);
            }
        };
        if expected_id != manifest_id {
            return Err(CodecError::ManifestMismatch {
                expected: expected_id,
                actual: manifest_id,
            });
        }
        Ok(model)
    }

    fn resolve_model_for(&self, manifest_id: u64) -> Result<Arc<PlmModel>, CodecError> {
        Self::resolve_entry(&self.source, manifest_id)
    }

    /// Decode a `PLM1`/`PLM2` frame payload synchronously, returning `(decoded_bytes, skipped_tokens)`.
    pub fn decode_payload_sync(&self, payload: &[u8], manifest_id: u64) -> Result<(Vec<u8>, usize), CodecError> {
        let model = self.resolve_model_for(manifest_id)?;
        if payload.len() < 4 {
            return Err(CodecError::InvalidPayload("PLM frame payload < 4 bytes".into()));
        }
        let mut st = PlmDecoderState::new(model, Bytes::copy_from_slice(payload));
        let n = st.n_tokens;
        let out = st.next_chunk(n).unwrap_or_default();
        Ok((out, st.skipped))
    }

    /// Decode multiple `PLM1`/`PLM2` frame payloads in cross-chapter lockstep (`batch_size` frames
    /// per weight read, row-parallel across up to `max_threads` scoped workers).
    /// Returns `(decoded_bytes, skipped_tokens)` per item in matching order.
    pub fn decode_batch_sync(
        &self,
        items: &[(Bytes, u32)],
        manifest_id: u64,
        batch_size: usize,
        max_threads: usize,
    ) -> Vec<Result<(Vec<u8>, usize), CodecError>> {
        self.decode_batch_sync_with_progress(items, manifest_id, batch_size, max_threads, None)
    }

    /// Progress- and cancellation-aware counterpart to `decode_batch_sync`.
    pub fn decode_batch_sync_with_progress(
        &self,
        items: &[(Bytes, u32)],
        manifest_id: u64,
        batch_size: usize,
        max_threads: usize,
        on_progress: Option<&mut dyn FnMut(DecodeProgress) -> bool>,
    ) -> Vec<Result<(Vec<u8>, usize), CodecError>> {
        let model = match self.resolve_model_for(manifest_id) {
            Ok(m) => m,
            Err(CodecError::ManifestMismatch { expected, actual }) => {
                return (0..items.len())
                    .map(|_| Err(CodecError::ManifestMismatch { expected, actual }))
                    .collect();
            }
            Err(err) => {
                let msg = err.to_string();
                return (0..items.len())
                    .map(|_| Err(CodecError::Decompress(msg.clone())))
                    .collect();
            }
        };
        decode_batch_with_model(&model, items, batch_size, max_threads, on_progress)
    }
}

impl ColdCodec for IlogsIntCodec {
    fn codec_id(&self) -> CodecId {
        CodecId::IlogsQwen3
    }

    fn pack(&self, _input: &[u8], _manifest_id: u64) -> Result<Bytes, CodecError> {
        Err(CodecError::NotImplemented(
            "codec-ilogs integer encoder is offline (encoder/pack_vault.py)",
        ))
    }

    fn unpack_batch_sync(
        &self,
        items: &[(Bytes, u32)],
        manifest_id: u64,
        batch_size: usize,
        max_threads: usize,
    ) -> Option<Vec<Result<Bytes, CodecError>>> {
        let out = self
            .decode_batch_sync(items, manifest_id, batch_size, max_threads)
            .into_iter()
            .map(|r| r.map(|(bytes, _skipped)| Bytes::from(bytes)))
            .collect();
        Some(out)
    }

    fn unpack_batch_sync_with_progress(
        &self,
        items: &[(Bytes, u32)],
        manifest_id: u64,
        batch_size: usize,
        max_threads: usize,
        on_progress: &mut dyn FnMut(DecodeProgress) -> bool,
    ) -> Option<Vec<Result<Bytes, CodecError>>> {
        let out = self
            .decode_batch_sync_with_progress(
                items,
                manifest_id,
                batch_size,
                max_threads,
                Some(on_progress),
            )
            .into_iter()
            .map(|r| r.map(|(bytes, _skipped)| Bytes::from(bytes)))
            .collect();
        Some(out)
    }

    fn unpack_stream(
        &self,
        payload: Bytes,
        manifest_id: u64,
        _expected_len: u32,
    ) -> BoxStream<'static, Result<Bytes, CodecError>> {
        let model = match self.resolve_model_for(manifest_id) {
            Ok(m) => m,
            Err(err) => return Box::pin(stream::once(async move { Err(err) })),
        };
        if payload.len() < 4 {
            return Box::pin(stream::once(async {
                Err(CodecError::InvalidPayload("PLM frame payload < 4 bytes".into()))
            }));
        }

        // Progressive live streaming: yield every STREAM_CHUNK_TOKENS (32) tokens
        // so Axum Body::from_stream() achieves sub-100ms TTFB even on slow mobile CPUs.
        let st = PlmDecoderState::new(model, payload);
        Box::pin(stream::unfold(st, |mut s| async move {
            s.next_chunk(STREAM_CHUNK_TOKENS)
                .map(|bytes| (Ok(Bytes::from(bytes)), s))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::int_coder::IntArithEncoder;

    fn make_synthetic_model(version: u32, vocab_size: usize, d_model: usize, n_layers: usize) -> Arc<PlmModel> {
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = d_model / n_heads;
        let d_ff = d_model * 2;
        let max_seq_len = 8usize;
        let cfg = PlmConfig {
            version,
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            d_ff,
            max_seq_len,
            ngram_order: 2,
            skip_entropy_q16: 65_536, // 1.0 bit threshold to trigger online skipping
            eps_int: 1,
            norm_shift: 18,
            attn_shift: 6,
            logit_shift: 4,
        };
        let rope_len = max_seq_len * (head_dim / 2);
        let rope_cos: Vec<i16> = (0..rope_len).map(|i| (((i * 73) % 16000) as i16) + 100).collect();
        let rope_sin: Vec<i16> = (0..rope_len).map(|i| ((i * 37) % 8000) as i16 - 4000).collect();
        let mut attn_exp_lut = [0u32; 256];
        let mut cdf_exp_lut = [0u32; 256];
        let mut silu_lut = [0i8; 256];
        for i in 0..256 {
            attn_exp_lut[i] = (1u32 << 14).checked_shr((i / 12) as u32).unwrap_or(0).max(1);
            cdf_exp_lut[i] = (1u32 << 16).checked_shr((i / 10) as u32).unwrap_or(0).max(1);
            let v = (i as i32) - 128;
            silu_lut[i] = (if v >= 0 { v } else { v / 4 }).clamp(-127, 127) as i8;
        }
        let mk_i8 = |len: usize, seed: usize| -> Vec<i8> {
            (0..len)
                .map(|i| ((i.wrapping_mul(seed).wrapping_add(17)) % 251) as i8)
                .collect()
        };
        let mk_lin = |out_d: usize, in_d: usize, seed: usize| -> QuantLinear {
            QuantLinear {
                w: mk_i8(out_d * in_d, seed),
                m: (0..out_d).map(|r| 1024 + (r as i64) * 31).collect(),
                sh: (0..out_d).map(|r| 12 + (r as u8 % 4)).collect(),
            }
        };
        let qkv_out = (n_heads + 2 * n_kv_heads) * head_dim;
        let o_in = n_heads * head_dim;
        let layers = (0..n_layers)
            .map(|l| LayerWeights {
                g1: vec![1024; d_model],
                g2: vec![1024; d_model],
                gq: vec![1024; head_dim],
                gk: vec![1024; head_dim],
                qkv: mk_lin(qkv_out, d_model, 31 + l * 7),
                o: mk_lin(d_model, o_in, 43 + l * 5),
                gate: mk_lin(d_ff, d_model, 59 + l * 11),
                up: mk_lin(d_ff, d_model, 67 + l * 13),
                down: mk_lin(d_model, d_ff, 71 + l * 3),
            })
            .collect();
        let embed_w = if version == PLM2_VERSION {
            EmbedWeights::I16(
                (0..vocab_size * d_model)
                    .map(|i| ((i.wrapping_mul(29) % 4001) as i16) - 2000)
                    .collect(),
            )
        } else {
            EmbedWeights::I8(mk_i8(vocab_size * d_model, 29))
        };
        let vocab_bytes = (0..vocab_size)
            .map(|i| format!("t{i} ").into_bytes())
            .collect();
        Arc::new(PlmModel {
            cfg,
            rope_cos,
            rope_sin,
            attn_exp_lut,
            cdf_exp_lut,
            silu_lut,
            embed_w,
            final_gamma: vec![1024; d_model],
            head_w: mk_i8(vocab_size * d_model, 97),
            layers,
            vocab_bytes,
        })
    }

    fn encode_synthetic_tokens(model: &PlmModel, tokens: &[usize]) -> Bytes {
        let cfg = &model.cfg;
        let rem = (CDF_TOTAL as u64) - (cfg.vocab_size as u64);
        let mut enc = IntArithEncoder::new();
        let mut kv = KvState::new(cfg);
        let mut ngram = IntNgramSkip::new(cfg.ngram_order, cfg.skip_entropy_q16);
        let mut history = Vec::with_capacity(tokens.len());
        let mut prev_tok = 0usize;
        for (idx, &sym) in tokens.iter().enumerate() {
            let pos = idx % cfg.max_seq_len;
            if let Some((entries, total_obs, best_tok)) = ngram.query_table(&history) {
                let mut map = std::collections::HashMap::new();
                let mut used = 0u64;
                for &(t, c) in entries {
                    let add = ((c as u64) * rem) / total_obs;
                    used += add;
                    *map.entry(t).or_insert(0u32) += add as u32;
                }
                let bonus = (rem - used) as u32;
                *map.entry(best_tok).or_insert(0u32) += bonus;
                let mut cum = 0u32;
                for v in 0..cfg.vocab_size {
                    let w = 1u32 + map.get(&(v as u32)).copied().unwrap_or(0);
                    if v == sym {
                        enc.encode(cum, cum + w, CDF_TOTAL);
                        break;
                    }
                    cum += w;
                }
                kv.step(model, prev_tok, pos, false);
            } else {
                kv.step(model, prev_tok, pos, true);
                let mut max_l = i32::MIN;
                let mut best_idx = 0usize;
                for (i, &l) in kv.logits.iter().enumerate() {
                    if l > max_l {
                        max_l = l;
                        best_idx = i;
                    }
                }
                let rnd = if cfg.logit_shift > 0 {
                    1i64 << (cfg.logit_shift - 1)
                } else {
                    0
                };
                let mut ws = Vec::with_capacity(cfg.vocab_size);
                let mut sum_w = 0u128;
                for &l in &kv.logits {
                    let mut d = (max_l as i64) - (l as i64);
                    if cfg.logit_shift > 0 {
                        d = (d + rnd) >> cfg.logit_shift;
                    }
                    let w = model.cdf_exp_lut[d.clamp(0, 255) as usize] as u128;
                    ws.push(w);
                    sum_w += w;
                }
                let rem128 = rem as u128;
                let mut used = 0u128;
                let mut adds = Vec::with_capacity(cfg.vocab_size);
                for &w in &ws {
                    let a = (w * rem128) / sum_w;
                    adds.push(a as u32);
                    used += a;
                }
                adds[best_idx] = adds[best_idx].wrapping_add((rem - (used as u64)) as u32);
                let mut cum = 0u32;
                for (v, &a) in adds.iter().enumerate() {
                    let width = 1u32 + a;
                    if v == sym {
                        enc.encode(cum, cum + width, CDF_TOTAL);
                        break;
                    }
                    cum += width;
                }
            }
            ngram.observe(&history, sym as u32);
            history.push(sym as u32);
            prev_tok = sym;
        }
        let bits = enc.finish();
        let mut payload = Vec::with_capacity(4 + bits.len());
        payload.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        payload.extend_from_slice(&bits);
        Bytes::from(payload)
    }

    #[test]
    fn batched_decode_matches_single_chapter_bit_exact_plm1_and_plm2() {
        for version in [PLM_VERSION, PLM2_VERSION] {
            let model = make_synthetic_model(version, 32, 64, 2);
            let codec = IlogsIntCodec::with_model(Arc::clone(&model), 0x1234);

            // Variable-length chapters: empty, 1-tok, context wrap (>8), and repeating tokens (ngram skip!)
            let token_seqs: Vec<Vec<usize>> = vec![
                vec![],
                vec![5],
                vec![1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
                vec![3, 7, 11, 15, 19, 23, 27, 31, 4, 8, 12],
                vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                vec![2, 4, 6, 8, 10],
                vec![9, 10, 9, 10, 9, 10, 9, 10, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            ];
            let expected_bytes: Vec<Vec<u8>> = token_seqs
                .iter()
                .map(|seq| seq.iter().flat_map(|&t| model.vocab_bytes[t].clone()).collect())
                .collect();
            let items: Vec<(Bytes, u32)> = token_seqs
                .iter()
                .zip(expected_bytes.iter())
                .map(|(seq, raw)| (encode_synthetic_tokens(&model, seq), raw.len() as u32))
                .collect();

            // Verify single-chapter reference & skipped count
            let mut single_results = Vec::new();
            let mut any_skipped = false;
            for (i, (payload, _)) in items.iter().enumerate() {
                let (bytes, skipped) = codec.decode_payload_sync(payload, 0x1234).unwrap();
                assert_eq!(bytes, expected_bytes[i], "single decode mismatch v{version} ch{i}");
                if skipped > 0 {
                    any_skipped = true;
                }
                single_results.push((bytes, skipped));
            }
            assert!(any_skipped, "test must exercise n-gram skip path alongside neural steps");

            for (batch_size, threads) in [(1, 1), (2, 1), (2, 3), (4, 1), (4, 4), (6, 2)] {
                let got = codec.decode_batch_sync(&items, 0x1234, batch_size, threads);
                assert_eq!(got.len(), items.len());
                for (i, res) in got.into_iter().enumerate() {
                    let pair = res.unwrap();
                    assert_eq!(
                        pair, single_results[i],
                        "batch mismatch v{version} B={batch_size} T={threads} ch{i}"
                    );
                }
            }

            // Truncated payload must fail only that item without poisoning siblings.
            let mut mixed = items.clone();
            mixed[3] = (Bytes::from_static(&[1, 2]), 10);
            let got = codec.decode_batch_sync(&mixed, 0x1234, 4, 4);
            assert!(matches!(got[3], Err(CodecError::InvalidPayload(_))));
            for i in [0, 1, 2, 4, 5, 6] {
                assert_eq!(got[i].as_ref().unwrap(), &single_results[i]);
            }
        }

        // Also verify hd=64 (AVX-512 hd64 attention path) end-to-end against single-chapter decode.
        let model_hd64 = make_synthetic_model(PLM2_VERSION, 32, 256, 1);
        let codec_hd64 = IlogsIntCodec::with_model(Arc::clone(&model_hd64), 0x5678);
        let seqs: Vec<Vec<usize>> = vec![
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            vec![2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2, 4],
            vec![11, 12, 13, 14, 15],
            vec![0, 31, 0, 31, 0, 31, 0, 31, 0],
        ];
        let items: Vec<(Bytes, u32)> = seqs
            .iter()
            .map(|s| {
                let raw_len = s.iter().map(|&t| model_hd64.vocab_bytes[t].len()).sum::<usize>() as u32;
                (encode_synthetic_tokens(&model_hd64, s), raw_len)
            })
            .collect();
        let ref_out: Vec<(Vec<u8>, usize)> = items
            .iter()
            .map(|(p, _)| codec_hd64.decode_payload_sync(p, 0x5678).unwrap())
            .collect();
        let bat_out = codec_hd64.decode_batch_sync(&items, 0x5678, 4, 4);
        for (i, r) in bat_out.into_iter().enumerate() {
            assert_eq!(r.unwrap(), ref_out[i], "hd=64 end-to-end batch mismatch ch{i}");
        }

        // Verify progress callback reports exact totals and cooperative cancellation stops cleanly.
        let mut seen = Vec::new();
        let mut cb = |p: DecodeProgress| {
            seen.push(p);
            true
        };
        let done = codec_hd64.decode_batch_sync_with_progress(&items, 0x5678, 4, 4, Some(&mut cb));
        assert!(done.iter().all(|r| r.is_ok()));
        assert!(!seen.is_empty());
        let last = *seen.last().unwrap();
        assert_eq!(last.items_done, items.len());
        assert_eq!(last.items_total, items.len());
        assert_eq!(last.tokens_done, last.tokens_total);
        assert!(seen.windows(2).all(|w| w[0].tokens_done <= w[1].tokens_done));

        let mut calls = 0usize;
        let mut cancel_cb = |_p: DecodeProgress| {
            calls += 1;
            calls < 2
        };
        let cancelled =
            codec_hd64.decode_batch_sync_with_progress(&items, 0x5678, 2, 4, Some(&mut cancel_cb));
        assert!(cancelled.iter().any(|r| matches!(r, Err(CodecError::Cancelled))));
    }
}
