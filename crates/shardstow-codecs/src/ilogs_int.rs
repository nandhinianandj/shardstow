//! Deterministic integer-only `PLM1` (`ilogs-qwen3` + CDF-24 + 1..4-gram skip) CPU decoder.
//!
//! Zero floating point, zero CUDA/GPU dependencies, zero `tokenizers` crate bloat.
//! Uses `dot_i8` (AVX2 on `x86_64`, NEON on `aarch64`, scalar fallback) and contiguous
//! head-major INT8 KV caches (Decision D3, Spec v1.0 Section 5).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use bytes::Bytes;
use futures_util::stream;
use shardstow_core::{manifest_id_from_bytes, BoxStream, CodecError, CodecId, ColdCodec};

use crate::int_coder::{
    dot_i8, dot_i8_batch_i32, linear_i16_requant, linear_i8_requant, IntNgramSkip,
    OwnedIntArithDecoder, CDF_TOTAL,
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

    pub fn lazy_from_dir(dir: PathBuf) -> Self {
        Self {
            source: ModelSource::Lazy {
                dir,
                cell: Arc::new(OnceLock::new()),
            },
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

    fn resolve_model(&self) -> Result<(Arc<PlmModel>, u64), CodecError> {
        match &self.source {
            ModelSource::Unloaded => Err(CodecError::NotImplemented(
                "codec-ilogs requires loaded PLM1/PLM2 model.bin + vocab_bytes.bin",
            )),
            ModelSource::Loaded(m, id) => Ok((Arc::clone(m), *id)),
            ModelSource::Lazy { dir, cell } => {
                let res = cell.get_or_init(|| {
                    let model = PlmModel::from_dir(dir).map_err(|e| e.to_string())?;
                    let manifest_raw = std::fs::read(dir.join("model_manifest.json"))
                        .map_err(|e| format!("failed to read model_manifest.json: {e}"))?;
                    let mid = manifest_id_from_bytes(&manifest_raw);
                    Ok((Arc::new(model), mid))
                });
                match res {
                    Ok((m, id)) => Ok((Arc::clone(m), *id)),
                    Err(e) => Err(CodecError::Decompress(e.clone())),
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
                    Ok((m, id)) => Ok((Arc::clone(m), *id)),
                    Err(e) => Err(CodecError::Decompress(e.clone())),
                }
            }
        }
    }

    /// Decode a `PLM1`/`PLM2` frame payload synchronously, returning `(decoded_bytes, skipped_tokens)`.
    pub fn decode_payload_sync(&self, payload: &[u8], manifest_id: u64) -> Result<(Vec<u8>, usize), CodecError> {
        let (model, expected_id) = self.resolve_model()?;
        if expected_id != manifest_id {
            return Err(CodecError::ManifestMismatch {
                expected: expected_id,
                actual: manifest_id,
            });
        }
        if payload.len() < 4 {
            return Err(CodecError::InvalidPayload("PLM frame payload < 4 bytes".into()));
        }
        let mut st = PlmDecoderState::new(model, Bytes::copy_from_slice(payload));
        let n = st.n_tokens;
        let out = st.next_chunk(n).unwrap_or_default();
        Ok((out, st.skipped))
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

    fn unpack_stream(
        &self,
        payload: Bytes,
        manifest_id: u64,
        _expected_len: u32,
    ) -> BoxStream<'static, Result<Bytes, CodecError>> {
        let (model, expected_id) = match self.resolve_model() {
            Ok(pair) => pair,
            Err(err) => return Box::pin(stream::once(async move { Err(err) })),
        };
        if expected_id != manifest_id {
            let err = CodecError::ManifestMismatch {
                expected: expected_id,
                actual: manifest_id,
            };
            return Box::pin(stream::once(async move { Err(err) }));
        }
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
