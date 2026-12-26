//! Deterministic integer-only Gate 2 primitives (Spec v1.0 Decision D3):
//!
//! - 24-bit integer CDF arithmetic coder (`CDF_TOTAL = 1 << 24`, zero floating point)
//! - Online 1..4-gram rolling-hash predictor with 64-entry continuation cap and Q16 entropy
//! - Portable integer dot-product kernel dispatch (`avx2` / `neon` / `scalar` reference)
//!
//! Guarantees bit-identical outputs across CUDA, x86-64, and ARM64 targets.

use std::collections::HashMap;

pub const CDF_BITS: u32 = 24;
pub const CDF_TOTAL: u32 = 1 << CDF_BITS; // 16,777,216
const RANGE_BITS: u32 = 32;
const FULL_RANGE: u64 = 1u64 << RANGE_BITS;
const HALF: u64 = 1u64 << (RANGE_BITS - 1);
const QUARTER: u64 = 1u64 << (RANGE_BITS - 2);
const THREE_QUARTER: u64 = QUARTER * 3;
const MASK: u64 = FULL_RANGE - 1;

const MAX_CONTINUATIONS: usize = 64;
const HASH_BASE: u64 = 1_000_003;

/// Integer-only 32-bit range / arithmetic encoder operating on 24-bit CDF intervals `[lo, hi)`
/// over `total == CDF_TOTAL` (or any `0 < total <= CDF_TOTAL`).
pub struct IntArithEncoder {
    low: u64,
    high: u64,
    pending: u64,
    bits: Vec<u8>,
    cur_byte: u8,
    bit_pos: u8,
}

impl Default for IntArithEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl IntArithEncoder {
    pub fn new() -> Self {
        Self {
            low: 0,
            high: MASK,
            pending: 0,
            bits: Vec::new(),
            cur_byte: 0,
            bit_pos: 0,
        }
    }

    #[inline]
    fn push_bit(&mut self, bit: u8) {
        self.cur_byte = (self.cur_byte << 1) | (bit & 1);
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bits.push(self.cur_byte);
            self.cur_byte = 0;
            self.bit_pos = 0;
        }
    }

    #[inline]
    fn emit_with_pending(&mut self, bit: u8) {
        self.push_bit(bit);
        let opp = bit ^ 1;
        while self.pending > 0 {
            self.push_bit(opp);
            self.pending -= 1;
        }
    }

    /// Encode symbol with cumulative frequency interval `[cum_lo, cum_hi)` out of `total`.
    /// Uses pure integer `u128` multiplication/division so no precision loss or float drift occurs.
    pub fn encode(&mut self, cum_lo: u32, cum_hi: u32, total: u32) {
        debug_assert!(cum_lo < cum_hi && cum_hi <= total && total <= CDF_TOTAL);
        let range = (self.high - self.low) + 1;
        let t = total as u128;
        let new_high = self.low + (((range as u128) * (cum_hi as u128)) / t) as u64 - 1;
        let new_low = self.low + (((range as u128) * (cum_lo as u128)) / t) as u64;
        self.low = new_low;
        self.high = new_high;

        loop {
            if self.high < HALF {
                self.emit_with_pending(0);
            } else if self.low >= HALF {
                self.emit_with_pending(1);
                self.low -= HALF;
                self.high -= HALF;
            } else if self.low >= QUARTER && self.high < THREE_QUARTER {
                self.pending += 1;
                self.low -= QUARTER;
                self.high -= QUARTER;
            } else {
                break;
            }
            self.low = (self.low << 1) & MASK;
            self.high = ((self.high << 1) | 1) & MASK;
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < QUARTER {
            self.emit_with_pending(0);
        } else {
            self.emit_with_pending(1);
        }
        if self.bit_pos > 0 {
            self.cur_byte <<= 8 - self.bit_pos;
            self.bits.push(self.cur_byte);
        }
        self.bits
    }
}

/// Bit-exact counterpart to `IntArithEncoder`.
/// Owns a cheap refcounted `Bytes` buffer (or slice via `new`) so async decoders can stream
/// progressively across `.await` points with zero threads and zero lifetime gymnastics.
pub struct IntArithDecoder<'a> {
    data: &'a [u8],
    byte_idx: usize,
    bit_pos: u8,
    low: u64,
    high: u64,
    value: u64,
}

/// Owned streaming counterpart to `IntArithDecoder` backed by refcounted `bytes::Bytes`.
pub struct OwnedIntArithDecoder {
    data: bytes::Bytes,
    byte_idx: usize,
    bit_pos: u8,
    low: u64,
    high: u64,
    value: u64,
}

impl OwnedIntArithDecoder {
    pub fn new(data: bytes::Bytes) -> Self {
        let mut dec = Self {
            data,
            byte_idx: 0,
            bit_pos: 0,
            low: 0,
            high: MASK,
            value: 0,
        };
        for _ in 0..RANGE_BITS {
            dec.value = (dec.value << 1) | (dec.read_bit() as u64);
        }
        dec
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        if self.byte_idx >= self.data.len() {
            return 0;
        }
        let b = (self.data[self.byte_idx] >> (7 - self.bit_pos)) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_idx += 1;
        }
        b
    }

    pub fn target(&self, total: u32) -> u32 {
        let range = (self.high - self.low) + 1;
        let num = ((self.value - self.low + 1) as u128) * (total as u128) - 1;
        (num / (range as u128)) as u32
    }

    pub fn consume(&mut self, cum_lo: u32, cum_hi: u32, total: u32) {
        debug_assert!(cum_lo < cum_hi && cum_hi <= total && total <= CDF_TOTAL);
        let range = (self.high - self.low) + 1;
        let t = total as u128;
        let new_high = self.low + (((range as u128) * (cum_hi as u128)) / t) as u64 - 1;
        let new_low = self.low + (((range as u128) * (cum_lo as u128)) / t) as u64;
        self.low = new_low;
        self.high = new_high;

        loop {
            if self.high < HALF {
                // fall through
            } else if self.low >= HALF {
                self.value -= HALF;
                self.low -= HALF;
                self.high -= HALF;
            } else if self.low >= QUARTER && self.high < THREE_QUARTER {
                self.value -= QUARTER;
                self.low -= QUARTER;
                self.high -= QUARTER;
            } else {
                break;
            }
            self.low = (self.low << 1) & MASK;
            self.high = ((self.high << 1) | 1) & MASK;
            self.value = ((self.value << 1) | (self.read_bit() as u64)) & MASK;
        }
    }
}

impl<'a> IntArithDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut dec = Self {
            data,
            byte_idx: 0,
            bit_pos: 0,
            low: 0,
            high: MASK,
            value: 0,
        };
        for _ in 0..RANGE_BITS {
            dec.value = (dec.value << 1) | (dec.read_bit() as u64);
        }
        dec
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        if self.byte_idx >= self.data.len() {
            return 0;
        }
        let b = (self.data[self.byte_idx] >> (7 - self.bit_pos)) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_idx += 1;
        }
        b
    }

    /// Map the current code `value` into `[0, total)` for CDF binary search.
    pub fn target(&self, total: u32) -> u32 {
        let range = (self.high - self.low) + 1;
        let num = ((self.value - self.low + 1) as u128) * (total as u128) - 1;
        (num / (range as u128)) as u32
    }

    /// Advance coder state after selecting symbol interval `[cum_lo, cum_hi)` out of `total`.
    pub fn consume(&mut self, cum_lo: u32, cum_hi: u32, total: u32) {
        debug_assert!(cum_lo < cum_hi && cum_hi <= total && total <= CDF_TOTAL);
        let range = (self.high - self.low) + 1;
        let t = total as u128;
        let new_high = self.low + (((range as u128) * (cum_hi as u128)) / t) as u64 - 1;
        let new_low = self.low + (((range as u128) * (cum_lo as u128)) / t) as u64;
        self.low = new_low;
        self.high = new_high;

        loop {
            if self.high < HALF {
                // fall through to shift
            } else if self.low >= HALF {
                self.value -= HALF;
                self.low -= HALF;
                self.high -= HALF;
            } else if self.low >= QUARTER && self.high < THREE_QUARTER {
                self.value -= QUARTER;
                self.low -= QUARTER;
                self.high -= QUARTER;
            } else {
                break;
            }
            self.low = (self.low << 1) & MASK;
            self.high = ((self.high << 1) | 1) & MASK;
            self.value = ((self.value << 1) | (self.read_bit() as u64)) & MASK;
        }
    }
}

/// Deterministic integer `floor(log2(x) * 65536)` (Q16 fixed point) for `x > 0`.
/// Zero floating point; identical across x86-64, ARM64, and CUDA.
pub fn log2_q16(x: u64) -> u64 {
    debug_assert!(x > 0);
    let int_log = (63 - x.leading_zeros()) as u64;
    let mut frac = 0u64;
    // Normalize mantissa into Q32 in [1.0, 2.0)
    let mut m: u128 = if int_log <= 32 {
        (x as u128) << (32 - int_log)
    } else {
        (x as u128) >> (int_log - 32)
    };
    let one: u128 = 1u128 << 32;
    let two: u128 = 2u128 << 32;
    for bit in (0..16).rev() {
        m = (m * m) >> 32;
        if m >= two {
            frac |= 1u64 << bit;
            m >>= 1;
        } else if m < one {
            m = one;
        }
    }
    (int_log << 16) | frac
}

/// Online 1..4-gram integer context predictor with 64-entry continuation cap (Nacrith pattern)
/// using strict integer Q16 entropy confidence skipping.
pub struct IntNgramSkip {
    pub max_order: usize,
    pub skip_entropy_q16: u64,
    tables: Vec<HashMap<u64, Vec<(u32, u32)>>>,
}

impl IntNgramSkip {
    pub fn new(max_order: usize, skip_entropy_q16: u64) -> Self {
        let ord = max_order.clamp(1, 4);
        Self {
            max_order: ord,
            skip_entropy_q16,
            tables: (0..ord).map(|_| HashMap::new()).collect(),
        }
    }

    #[inline]
    fn hash_ctx(ctx: &[u32]) -> u64 {
        let mut h = 0u64;
        for &tok in ctx {
            h = h.wrapping_mul(HASH_BASE).wrapping_add(tok as u64 + 1);
        }
        h
    }

    /// Return `(top_symbol, entropy_q16, total_count)` from the highest matching order (4 -> 1).
    pub fn query_confidence(&self, history: &[u32]) -> Option<(u32, u64, u32)> {
        for order in (1..=self.max_order).rev() {
            if history.len() < order {
                continue;
            }
            let key = Self::hash_ctx(&history[history.len() - order..]);
            let Some(entries) = self.tables[order - 1].get(&key) else {
                continue;
            };
            let total: u64 = entries.iter().map(|(_, c)| *c as u64).sum();
            if total < 4 {
                continue;
            }
            let log_total = log2_q16(total);
            // H_q16 = log2(total) - (sum c_i * log2(c_i)) / total
            let weighted: u128 = entries
                .iter()
                .map(|(_, c)| (*c as u128) * (log2_q16(*c as u64) as u128))
                .sum();
            let h_q16 = log_total.saturating_sub((weighted / (total as u128)) as u64);
            let &(best_tok, _) = entries.iter().max_by_key(|(_, c)| *c)?;
            return Some((best_tok, h_q16, total as u32));
        }
        None
    }

    /// Return `(entries, total_count, best_tok)` from the highest matching order with `total >= 4`
    /// if its integer Q16 entropy is `<= skip_entropy_q16` (returns `None` otherwise — matches Python
    /// `plm_codec.IntNgramSkip.query_table` bit-for-bit).
    pub fn query_table(&self, history: &[u32]) -> Option<(&[(u32, u32)], u64, u32)> {
        for order in (1..=self.max_order).rev() {
            if history.len() < order {
                continue;
            }
            let key = Self::hash_ctx(&history[history.len() - order..]);
            let Some(entries) = self.tables[order - 1].get(&key) else {
                continue;
            };
            let total: u64 = entries.iter().map(|(_, c)| *c as u64).sum();
            if total < 4 {
                continue;
            }
            let log_total = log2_q16(total);
            let weighted: u128 = entries
                .iter()
                .map(|(_, c)| (*c as u128) * (log2_q16(*c as u64) as u128))
                .sum();
            let h_q16 = log_total.saturating_sub((weighted / (total as u128)) as u64);
            if h_q16 <= self.skip_entropy_q16 {
                let &(best_tok, _) = entries.iter().max_by_key(|(_, c)| *c)?;
                return Some((entries.as_slice(), total, best_tok));
            }
            return None;
        }
        None
    }

    pub fn should_skip_neural(&self, history: &[u32]) -> bool {
        self.query_confidence(history)
            .is_some_and(|(_, h_q16, _)| h_q16 <= self.skip_entropy_q16)
    }

    pub fn observe(&mut self, history: &[u32], next_tok: u32) {
        for order in 1..=self.max_order {
            if history.len() < order {
                continue;
            }
            let key = Self::hash_ctx(&history[history.len() - order..]);
            let bucket = self.tables[order - 1].entry(key).or_default();
            if let Some((_, c)) = bucket.iter_mut().find(|(t, _)| *t == next_tok) {
                *c = c.saturating_add(1);
            } else if bucket.len() < MAX_CONTINUATIONS {
                bucket.push((next_tok, 1));
            }
        }
    }
}

/// Deterministic scalar reference INT8xINT8 -> INT32 dot product.
#[inline]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = acc.wrapping_add((x as i32) * (y as i32));
    }
    acc
}

/// Cross-ISA deterministic INT8xINT8 -> INT32 dot product dispatch.
/// Exact integer addition is associative modulo `2^32`, so AVX2, NEON, and scalar produce
/// bit-identical `i32` results across all platforms (Decision D3).
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime feature check guarantees AVX2 availability.
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: runtime feature check guarantees ARMv8.2-A FEAT_DotProd (SDOT) support.
            return unsafe { dot_i8_neon_sdot(a, b) };
        }
        // SAFETY: NEON is mandatory on aarch64.
        return unsafe { dot_i8_neon(a, b) };
    }
    #[allow(unreachable_code)]
    dot_i8_scalar(a, b)
}

/// Deterministic scalar INT8xINT8 -> INT32 GEMV (`out[r] = dot_i8_scalar(x, w[r])`).
/// Reference companion to `dot_i8_batch_i32`.
#[inline]
pub fn dot_i8_batch_scalar(x: &[i8], w: &[i8], out: &mut [i32]) {
    let d = x.len();
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = dot_i8_scalar(x, &w[r * d..(r + 1) * d]);
    }
}

/// Hoisted cross-ISA INT8 GEMV: computes `out[r] = dot_i8(x, w[r*d..(r+1)*d])` for every row.
///
/// Hoists runtime SIMD dispatch outside the row loop so inner `dot_i8_avx2` (dual-accumulator,
/// 32 B/iter sequential streaming) inlines cleanly with zero strided-prefetch penalty on DRAM-bound
/// 4-core workloads (where 4-row strided AVX2/VNNI regressed 25–40% in Ryzen 9 benchmarks).
#[inline]
pub fn dot_i8_batch_i32(x: &[i8], w: &[i8], out: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check guarantees AVX2 support.
            unsafe { dot_i8_batch_avx2(x, w, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: runtime check guarantees ARMv8.2-A FEAT_DotProd (SDOT).
            unsafe { dot_i8_batch_neon_sdot(x, w, out) };
            return;
        }
        unsafe { dot_i8_batch_neon(x, w, out) };
        return;
    }
    #[allow(unreachable_code)]
    dot_i8_batch_scalar(x, w, out);
}

/// Hoisted cross-ISA INT8 linear layer with per-channel `(m, sh)` requantization into `i8`.
#[inline]
pub fn linear_i8_requant(x: &[i8], w: &[i8], m: &[i64], sh: &[u8], out: &mut [i8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { linear_i8_requant_avx2(x, w, m, sh, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { linear_i8_requant_neon_sdot(x, w, m, sh, out) };
            return;
        }
    }
    let d = x.len();
    for r in 0..out.len() {
        let acc = dot_i8(x, &w[r * d..(r + 1) * d]) as i64;
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        out[r] = (acc.wrapping_mul(m[r]).wrapping_add(rnd) >> s).clamp(-127, 127) as i8;
    }
}

/// Hoisted cross-ISA INT8 linear layer with per-channel `(m, sh)` requantization into `i16` (`PLM2`).
#[inline]
pub fn linear_i16_requant(x: &[i8], w: &[i8], m: &[i64], sh: &[u8], out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { linear_i16_requant_avx2(x, w, m, sh, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { linear_i16_requant_neon_sdot(x, w, m, sh, out) };
            return;
        }
    }
    let d = x.len();
    for r in 0..out.len() {
        let acc = dot_i8(x, &w[r * d..(r + 1) * d]) as i64;
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        out[r] = (acc.wrapping_mul(m[r]).wrapping_add(rnd) >> s).clamp(-32767, 32767) as i16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_batch_avx2(x: &[i8], w: &[i8], out: &mut [i32]) {
    let d = x.len();
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = dot_i8_avx2(x, &w[r * d..(r + 1) * d]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn linear_i8_requant_avx2(x: &[i8], w: &[i8], m: &[i64], sh: &[u8], out: &mut [i8]) {
    let d = x.len();
    for r in 0..out.len() {
        let acc = dot_i8_avx2(x, &w[r * d..(r + 1) * d]) as i64;
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        out[r] = (acc.wrapping_mul(m[r]).wrapping_add(rnd) >> s).clamp(-127, 127) as i8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn linear_i16_requant_avx2(x: &[i8], w: &[i8], m: &[i64], sh: &[u8], out: &mut [i16]) {
    let d = x.len();
    for r in 0..out.len() {
        let acc = dot_i8_avx2(x, &w[r * d..(r + 1) * d]) as i64;
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        out[r] = (acc.wrapping_mul(m[r]).wrapping_add(rnd) >> s).clamp(-32767, 32767) as i16;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_batch_neon_sdot(x: &[i8], w: &[i8], out: &mut [i32]) {
    let d = x.len();
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = dot_i8_neon_sdot(x, &w[r * d..(r + 1) * d]);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_batch_neon(x: &[i8], w: &[i8], out: &mut [i32]) {
    let d = x.len();
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = dot_i8_neon(x, &w[r * d..(r + 1) * d]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn linear_i8_requant_neon_sdot(x: &[i8], w: &[i8], m: &[i64], sh: &[u8], out: &mut [i8]) {
    let d = x.len();
    for r in 0..out.len() {
        let acc = dot_i8_neon_sdot(x, &w[r * d..(r + 1) * d]) as i64;
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        out[r] = (acc.wrapping_mul(m[r]).wrapping_add(rnd) >> s).clamp(-127, 127) as i8;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn linear_i16_requant_neon_sdot(x: &[i8], w: &[i8], m: &[i64], sh: &[u8], out: &mut [i16]) {
    let d = x.len();
    for r in 0..out.len() {
        let acc = dot_i8_neon_sdot(x, &w[r * d..(r + 1) * d]) as i64;
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        out[r] = (acc.wrapping_mul(m[r]).wrapping_add(rnd) >> s).clamp(-32767, 32767) as i16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_avx2_i32(acc: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let s128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(s128, 0x4E);
    let s64 = _mm_add_epi32(s128, shuf);
    let shuf2 = _mm_shuffle_epi32(s64, 0xB1);
    let s32 = _mm_add_epi32(s64, shuf2);
    _mm_cvtsi128_si32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    // Dual accumulators processing 32 bytes/iter (safe for all i8 including -128).
    while i + 32 <= a.len() {
        let va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(i) as *const __m128i));
        let vb0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(i) as *const __m128i));
        let va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(i + 16) as *const __m128i));
        let vb1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(i + 16) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1, vb1));
        i += 32;
    }
    while i + 16 <= a.len() {
        let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(i) as *const __m128i));
        let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(i) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va, vb));
        i += 16;
    }
    let mut sum = hsum_avx2_i32(_mm256_add_epi32(acc0, acc1));
    while i < a.len() {
        sum = sum.wrapping_add((a[i] as i32) * (b[i] as i32));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_neon_sdot(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    use std::arch::asm;
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 32 <= a.len() {
        let va0 = vld1q_s8(a.as_ptr().add(i));
        let vb0 = vld1q_s8(b.as_ptr().add(i));
        let va1 = vld1q_s8(a.as_ptr().add(i + 16));
        let vb1 = vld1q_s8(b.as_ptr().add(i + 16));
        // ARMv8.2-A SDOT via stable inline asm (vdotq_s32 intrinsic is still unstable in rustc 1.97)
        asm!(
            "sdot {acc0:v}.4s, {va0:v}.16b, {vb0:v}.16b",
            "sdot {acc1:v}.4s, {va1:v}.16b, {vb1:v}.16b",
            acc0 = inout(vreg) acc0,
            acc1 = inout(vreg) acc1,
            va0 = in(vreg) va0,
            vb0 = in(vreg) vb0,
            va1 = in(vreg) va1,
            vb1 = in(vreg) vb1,
            options(pure, nomem, nostack),
        );
        i += 32;
    }
    let mut acc = vaddq_s32(acc0, acc1);
    while i + 16 <= a.len() {
        let va = vld1q_s8(a.as_ptr().add(i));
        let vb = vld1q_s8(b.as_ptr().add(i));
        asm!(
            "sdot {acc:v}.4s, {va:v}.16b, {vb:v}.16b",
            acc = inout(vreg) acc,
            va = in(vreg) va,
            vb = in(vreg) vb,
            options(pure, nomem, nostack),
        );
        i += 16;
    }
    let mut sum = vaddvq_s32(acc);
    while i < a.len() {
        sum = sum.wrapping_add((a[i] as i32) * (b[i] as i32));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(a.len(), b.len());
    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 8 <= a.len() {
        let va = vld1_s8(a.as_ptr().add(i));
        let vb = vld1_s8(b.as_ptr().add(i));
        let prod = vmull_s8(va, vb);
        acc = vpadalq_s16(acc, prod);
        i += 8;
    }
    let mut sum = vaddvq_s32(acc);
    while i < a.len() {
        sum = sum.wrapping_add((a[i] as i32) * (b[i] as i32));
        i += 1;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdf24_integer_arithmetic_coder_roundtrips_bit_exact() {
        // Non-uniform 4-symbol CDF summing to exactly CDF_TOTAL (2^24)
        let freqs = [10_000_000u32, 4_000_000, 2_000_000, 777_216];
        let mut cum = [0u32; 5];
        for i in 0..4 {
            cum[i + 1] = cum[i] + freqs[i];
        }
        assert_eq!(cum[4], CDF_TOTAL);

        let seq: Vec<usize> = (0..512).map(|i| (i * 7 + (i >> 3)) % 4).collect();
        let mut enc = IntArithEncoder::new();
        for &sym in &seq {
            enc.encode(cum[sym], cum[sym + 1], CDF_TOTAL);
        }
        let bitstream = enc.finish();
        assert!(bitstream.len() < seq.len() / 2, "expected high compression on skewed CDF-24");

        let mut dec = IntArithDecoder::new(&bitstream);
        let mut out = Vec::with_capacity(seq.len());
        for _ in 0..seq.len() {
            let t = dec.target(CDF_TOTAL);
            let sym = (0..4).find(|&s| t >= cum[s] && t < cum[s + 1]).unwrap();
            dec.consume(cum[sym], cum[sym + 1], CDF_TOTAL);
            out.push(sym);
        }
        assert_eq!(out, seq);
    }

    #[test]
    fn ngram_skip_triggers_on_predictable_prose_and_caps_at_64() {
        let mut ng = IntNgramSkip::new(4, 98_304); // 1.5 bits in Q16
        let ctx = [10u32, 20, 30, 40];
        assert!(!ng.should_skip_neural(&ctx));
        for _ in 0..8 {
            ng.observe(&ctx, 50);
        }
        assert!(ng.should_skip_neural(&ctx));
        assert_eq!(ng.query_confidence(&ctx).unwrap().0, 50);

        // High-entropy continuation cap test
        let noisy_ctx = [1u32, 2, 3, 4];
        for tok in 0..100u32 {
            ng.observe(&noisy_ctx, tok);
        }
        let key = IntNgramSkip::hash_ctx(&noisy_ctx);
        assert_eq!(ng.tables[3][&key].len(), MAX_CONTINUATIONS);
        assert!(!ng.should_skip_neural(&noisy_ctx));
    }

    #[test]
    fn dot_i8_simd_matches_scalar_bit_exact() {
        let a: Vec<i8> = (0..259).map(|i| ((i * 37) % 255) as i8).collect();
        let b: Vec<i8> = (0..259).map(|i| ((i * 73 + 11) % 255) as i8).collect();
        assert_eq!(dot_i8(&a, &b), dot_i8_scalar(&a, &b));

        // Explicitly exercise -128 * -128 edge case across dual-accum 32-byte boundaries
        let neg = vec![-128i8; 131];
        assert_eq!(dot_i8(&neg, &neg), dot_i8_scalar(&neg, &neg));

        let mut w = Vec::with_capacity(5 * 259);
        for r in 0..5 {
            w.extend((0..259).map(|i| ((i * (37 + r * 17) + r * 13) % 255) as i8));
        }
        let mut out_simd = [0i32; 5];
        let mut out_scalar = [0i32; 5];
        dot_i8_batch_i32(&a, &w, &mut out_simd);
        dot_i8_batch_scalar(&a, &w, &mut out_scalar);
        assert_eq!(out_simd, out_scalar);
    }
}
