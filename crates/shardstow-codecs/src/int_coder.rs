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
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime feature check guarantees AVX2 availability.
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "force-scalar")))]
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
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check guarantees AVX2 support.
            unsafe { dot_i8_batch_avx2(x, w, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "force-scalar")))]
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
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { linear_i8_requant_avx2(x, w, m, sh, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "force-scalar")))]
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
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { linear_i16_requant_avx2(x, w, m, sh, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "force-scalar")))]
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

#[inline]
fn requant_i8(acc: i32, mr: i64, s: u8, rnd: i64) -> i8 {
    ((acc as i64).wrapping_mul(mr).wrapping_add(rnd) >> s).clamp(-127, 127) as i8
}

#[inline]
fn requant_i16(acc: i32, mr: i64, s: u8, rnd: i64) -> i16 {
    ((acc as i64).wrapping_mul(mr).wrapping_add(rnd) >> s).clamp(-32767, 32767) as i16
}

/// Deterministic scalar 4-lane INT8xINT8 -> INT32 dot product sharing a single weight row `w`.
#[inline]
pub fn dot_i8_x4_scalar(x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8], w: &[i8]) -> [i32; 4] {
    let n = w.len();
    debug_assert_eq!(x0.len(), n);
    debug_assert_eq!(x1.len(), n);
    debug_assert_eq!(x2.len(), n);
    debug_assert_eq!(x3.len(), n);
    let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
    for i in 0..n {
        let wi = w[i] as i32;
        a0 = a0.wrapping_add((x0[i] as i32) * wi);
        a1 = a1.wrapping_add((x1[i] as i32) * wi);
        a2 = a2.wrapping_add((x2[i] as i32) * wi);
        a3 = a3.wrapping_add((x3[i] as i32) * wi);
    }
    [a0, a1, a2, a3]
}

/// Deterministic scalar reference multi-input INT8 GEMV (`outs[b][r] = dot_i8_scalar(xs[b], w[r])`).
pub fn dot_i8_batch_multi_scalar(xs: &[&[i8]], w: &[i8], outs: &mut [&mut [i32]]) {
    let k = xs.len();
    debug_assert_eq!(k, outs.len());
    if k == 0 {
        return;
    }
    let d = xs[0].len();
    let out_len = outs[0].len();
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_scalar(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            for j in 0..4 {
                outs[base + j][r] = acc[j];
            }
            base += 4;
        }
        for b in base..k {
            outs[b][r] = dot_i8_scalar(xs[b], w_row);
        }
    }
}

/// Hoisted cross-ISA multi-input INT8 GEMV: streams each weight row `w[r]` from DRAM once across
/// all `xs` lanes (chunks of 4 stay L1-resident on `w[r]` when `xs.len() > 4`).
#[inline]
pub fn dot_i8_batch_multi_i32(xs: &[&[i8]], w: &[i8], outs: &mut [&mut [i32]]) {
    let k = xs.len();
    debug_assert_eq!(k, outs.len());
    if k == 0 || outs[0].is_empty() {
        return;
    }
    if k == 1 {
        dot_i8_batch_i32(xs[0], w, outs[0]);
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            unsafe { dot_i8_batch_multi_avx512vnni(xs, w, outs) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { dot_i8_batch_multi_avx2(xs, w, outs) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "force-scalar")))]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { dot_i8_batch_multi_neon_sdot(xs, w, outs) };
            return;
        }
        unsafe { dot_i8_batch_multi_neon(xs, w, outs) };
        return;
    }
    #[allow(unreachable_code)]
    dot_i8_batch_multi_scalar(xs, w, outs);
}

/// Hoisted cross-ISA multi-input INT8 linear layer with per-channel `(m, sh)` requantization to `i8`.
#[inline]
pub fn linear_i8_requant_multi(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i8]],
) {
    let k = xs.len();
    debug_assert_eq!(k, outs.len());
    if k == 0 || outs[0].is_empty() {
        return;
    }
    if k == 1 {
        linear_i8_requant(xs[0], w, m, sh, outs[0]);
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            unsafe { linear_i8_requant_multi_avx512vnni(xs, w, m, sh, outs) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { linear_i8_requant_multi_avx2(xs, w, m, sh, outs) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "force-scalar")))]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { linear_i8_requant_multi_neon_sdot(xs, w, m, sh, outs) };
            return;
        }
        unsafe { linear_i8_requant_multi_neon(xs, w, m, sh, outs) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let d = xs[0].len();
        let out_len = outs[0].len();
        for r in 0..out_len {
            let w_row = &w[r * d..(r + 1) * d];
            let mr = m[r];
            let s = sh[r];
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            let mut base = 0usize;
            while base + 4 <= k {
                let acc = dot_i8_x4_scalar(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
                for j in 0..4 {
                    outs[base + j][r] = requant_i8(acc[j], mr, s, rnd);
                }
                base += 4;
            }
            for b in base..k {
                outs[b][r] = requant_i8(dot_i8_scalar(xs[b], w_row), mr, s, rnd);
            }
        }
    }
}

/// Hoisted cross-ISA multi-input INT8 linear layer with per-channel `(m, sh)` requantization to `i16` (`PLM2`).
#[inline]
pub fn linear_i16_requant_multi(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i16]],
) {
    let k = xs.len();
    debug_assert_eq!(k, outs.len());
    if k == 0 || outs[0].is_empty() {
        return;
    }
    if k == 1 {
        linear_i16_requant(xs[0], w, m, sh, outs[0]);
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            unsafe { linear_i16_requant_multi_avx512vnni(xs, w, m, sh, outs) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { linear_i16_requant_multi_avx2(xs, w, m, sh, outs) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "force-scalar")))]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { linear_i16_requant_multi_neon_sdot(xs, w, m, sh, outs) };
            return;
        }
        unsafe { linear_i16_requant_multi_neon(xs, w, m, sh, outs) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let d = xs[0].len();
        let out_len = outs[0].len();
        for r in 0..out_len {
            let w_row = &w[r * d..(r + 1) * d];
            let mr = m[r];
            let s = sh[r];
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            let mut base = 0usize;
            while base + 4 <= k {
                let acc = dot_i8_x4_scalar(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
                for j in 0..4 {
                    outs[base + j][r] = requant_i16(acc[j], mr, s, rnd);
                }
                base += 4;
            }
            for b in base..k {
                outs[b][r] = requant_i16(dot_i8_scalar(xs[b], w_row), mr, s, rnd);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn hsum_avx512_i32(acc: std::arch::x86_64::__m512i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm512_castsi512_si256(acc);
    let hi = _mm512_extracti64x4_epi64(acc, 1);
    hsum_avx2_i32(_mm256_add_epi32(lo, hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn fill_x_bias_u8(xs: &[&[i8]], d: usize, dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let sign = _mm512_set1_epi8(-128i8);
    for (b, x) in xs.iter().enumerate() {
        let src = x.as_ptr();
        let out = dst.as_mut_ptr().add(b * d);
        let mut i = 0usize;
        while i + 64 <= d {
            let v = _mm512_loadu_si512(src.add(i) as *const _);
            _mm512_storeu_si512(out.add(i) as *mut _, _mm512_xor_si512(v, sign));
            i += 64;
        }
        while i < d {
            *out.add(i) = (*src.add(i) as u8) ^ 0x80;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
const STACK_U8_CAP: usize = 8 * 2048;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn with_x_bias_u8<R>(xs: &[&[i8]], d: usize, f: impl FnOnce(*const u8) -> R) -> R {
    let total = xs.len() * d;
    if total <= STACK_U8_CAP {
        let mut stack = [0u8; STACK_U8_CAP];
        fill_x_bias_u8(xs, d, &mut stack[..total]);
        f(stack.as_ptr())
    } else {
        let mut heap = vec![0u8; total];
        fill_x_bias_u8(xs, d, &mut heap);
        f(heap.as_ptr())
    }
}

/// Bit-exact scalar reference for GQA attention score dot products:
/// `scores_out[h][j] = (dot_i8_scalar(qs[h], k_mat[j*hd..]) as i64) >> attn_shift`.
pub fn attn_scores_gqa_scalar(
    qs: &[&[i8]],
    k_mat: &[i8],
    hd: usize,
    seq_len: usize,
    attn_shift: u32,
    scores_out: &mut [&mut [i64]],
    max_out: &mut [i64],
) {
    let g = qs.len();
    for m in max_out.iter_mut() {
        *m = i64::MIN;
    }
    for j in 0..seq_len {
        let kj = &k_mat[j * hd..(j + 1) * hd];
        for h in 0..g {
            let s = (dot_i8_scalar(qs[h], kj) as i64) >> attn_shift;
            scores_out[h][j] = s;
            if s > max_out[h] {
                max_out[h] = s;
            }
        }
    }
}

/// Cross-ISA hoisted GQA attention score computation sharing each `K` row across all `qs` heads.
pub fn attn_scores_gqa_i8(
    qs: &[&[i8]],
    k_mat: &[i8],
    hd: usize,
    seq_len: usize,
    attn_shift: u32,
    scores_out: &mut [&mut [i64]],
    max_out: &mut [i64],
) {
    let g = qs.len();
    if g == 0 || seq_len == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            unsafe { attn_scores_gqa_avx512vnni(qs, k_mat, hd, seq_len, attn_shift, scores_out, max_out) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { attn_scores_gqa_avx2(qs, k_mat, hd, seq_len, attn_shift, scores_out, max_out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "force-scalar")))]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { attn_scores_gqa_neon_sdot(qs, k_mat, hd, seq_len, attn_shift, scores_out, max_out) };
            return;
        }
    }
    attn_scores_gqa_scalar(qs, k_mat, hd, seq_len, attn_shift, scores_out, max_out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn attn_scores_gqa_avx512vnni(
    qs: &[&[i8]],
    k_mat: &[i8],
    hd: usize,
    seq_len: usize,
    attn_shift: u32,
    scores_out: &mut [&mut [i64]],
    max_out: &mut [i64],
) {
    let g = qs.len();
    for m in max_out.iter_mut() {
        *m = i64::MIN;
    }
    with_x_bias_u8(qs, hd, |up| {
        if g == 4 {
            for j in 0..seq_len {
                let kj = &k_mat[j * hd..(j + 1) * hd];
                let acc = dot_i8_x4_vnni_u8(
                    up, up.add(hd), up.add(2 * hd), up.add(3 * hd),
                    qs[0], qs[1], qs[2], qs[3], kj,
                );
                for h in 0..4 {
                    let s = (acc[h] as i64) >> attn_shift;
                    scores_out[h][j] = s;
                    if s > max_out[h] {
                        max_out[h] = s;
                    }
                }
            }
            return;
        }
        for j in 0..seq_len {
            let kj = &k_mat[j * hd..(j + 1) * hd];
            let mut base = 0usize;
            while base + 4 <= g {
                let acc = dot_i8_x4_vnni_u8(
                    up.add(base * hd), up.add((base + 1) * hd),
                    up.add((base + 2) * hd), up.add((base + 3) * hd),
                    qs[base], qs[base + 1], qs[base + 2], qs[base + 3], kj,
                );
                for o in 0..4 {
                    let s = (acc[o] as i64) >> attn_shift;
                    scores_out[base + o][j] = s;
                    if s > max_out[base + o] {
                        max_out[base + o] = s;
                    }
                }
                base += 4;
            }
            for h in base..g {
                let s = (dot_i8_x1_vnni_u8(up.add(h * hd), qs[h], kj) as i64) >> attn_shift;
                scores_out[h][j] = s;
                if s > max_out[h] {
                    max_out[h] = s;
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn attn_scores_gqa_avx2(
    qs: &[&[i8]],
    k_mat: &[i8],
    hd: usize,
    seq_len: usize,
    attn_shift: u32,
    scores_out: &mut [&mut [i64]],
    max_out: &mut [i64],
) {
    let g = qs.len();
    for m in max_out.iter_mut() {
        *m = i64::MIN;
    }
    for j in 0..seq_len {
        let kj = &k_mat[j * hd..(j + 1) * hd];
        let mut base = 0usize;
        while base + 4 <= g {
            let acc = dot_i8_x4_avx2(qs[base], qs[base + 1], qs[base + 2], qs[base + 3], kj);
            for o in 0..4 {
                let s = (acc[o] as i64) >> attn_shift;
                scores_out[base + o][j] = s;
                if s > max_out[base + o] {
                    max_out[base + o] = s;
                }
            }
            base += 4;
        }
        for h in base..g {
            let s = (dot_i8_avx2(qs[h], kj) as i64) >> attn_shift;
            scores_out[h][j] = s;
            if s > max_out[h] {
                max_out[h] = s;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn attn_scores_gqa_neon_sdot(
    qs: &[&[i8]],
    k_mat: &[i8],
    hd: usize,
    seq_len: usize,
    attn_shift: u32,
    scores_out: &mut [&mut [i64]],
    max_out: &mut [i64],
) {
    let g = qs.len();
    for m in max_out.iter_mut() {
        *m = i64::MIN;
    }
    for j in 0..seq_len {
        let kj = &k_mat[j * hd..(j + 1) * hd];
        let mut base = 0usize;
        while base + 4 <= g {
            let acc = dot_i8_x4_neon_sdot(qs[base], qs[base + 1], qs[base + 2], qs[base + 3], kj);
            for o in 0..4 {
                let s = (acc[o] as i64) >> attn_shift;
                scores_out[base + o][j] = s;
                if s > max_out[base + o] {
                    max_out[base + o] = s;
                }
            }
            base += 4;
        }
        for h in base..g {
            let s = (dot_i8_neon_sdot(qs[h], kj) as i64) >> attn_shift;
            scores_out[h][j] = s;
            if s > max_out[h] {
                max_out[h] = s;
            }
        }
    }
}

/// Bit-exact scalar reference for attention value accumulation.
pub fn attn_weighted_v_scalar(
    scores: &[i64],
    mx: i64,
    exp_lut: &[u32; 256],
    v_mat: &[i8],
    hd: usize,
    acc_v: &mut [i64],
) -> i64 {
    acc_v.fill(0);
    let mut sum_w = 0i64;
    for (j, &sc) in scores.iter().enumerate() {
        let d = (mx - sc).clamp(0, 255) as usize;
        let w = exp_lut[d] as i64;
        sum_w += w;
        let vj = &v_mat[j * hd..(j + 1) * hd];
        for di in 0..hd {
            acc_v[di] += w * (vj[di] as i64);
        }
    }
    sum_w
}

/// Cross-ISA bit-exact `i64` attention value accumulation: `acc_v[di] = sum_j exp_lut[mx-s_j] * v[j, di]`.
pub fn attn_weighted_v_i8(
    scores: &[i64],
    mx: i64,
    exp_lut: &[u32; 256],
    v_mat: &[i8],
    hd: usize,
    acc_v: &mut [i64],
) -> i64 {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if hd == 64
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
        {
            return unsafe { attn_weighted_v_hd64_avx512(scores, mx, exp_lut, v_mat, acc_v) };
        }
        if hd % 4 == 0 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { attn_weighted_v_avx2(scores, mx, exp_lut, v_mat, hd, acc_v) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "force-scalar")))]
    {
        if hd == 64 {
            return unsafe { attn_weighted_v_hd64_neon(scores, mx, exp_lut, v_mat, acc_v) };
        }
        if hd % 8 == 0 {
            return unsafe { attn_weighted_v_neon(scores, mx, exp_lut, v_mat, hd, acc_v) };
        }
    }
    attn_weighted_v_scalar(scores, mx, exp_lut, v_mat, hd, acc_v)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn attn_weighted_v_tile32_neon(
    scores: &[i64],
    mx: i64,
    exp_lut: &[u32; 256],
    v_mat: &[i8],
    hd: usize,
    col_off: usize,
    acc_v: &mut [i64],
    count_sum: bool,
) -> i64 {
    use std::arch::aarch64::*;
    let mut a0 = vdupq_n_s64(0);
    let mut a1 = vdupq_n_s64(0);
    let mut a2 = vdupq_n_s64(0);
    let mut a3 = vdupq_n_s64(0);
    let mut a4 = vdupq_n_s64(0);
    let mut a5 = vdupq_n_s64(0);
    let mut a6 = vdupq_n_s64(0);
    let mut a7 = vdupq_n_s64(0);
    let mut a8 = vdupq_n_s64(0);
    let mut a9 = vdupq_n_s64(0);
    let mut a10 = vdupq_n_s64(0);
    let mut a11 = vdupq_n_s64(0);
    let mut a12 = vdupq_n_s64(0);
    let mut a13 = vdupq_n_s64(0);
    let mut a14 = vdupq_n_s64(0);
    let mut a15 = vdupq_n_s64(0);

    let mut sum_w = 0i64;
    let vp = v_mat.as_ptr();
    let ap = acc_v.as_mut_ptr().add(col_off);
    for (j, &sc) in scores.iter().enumerate() {
        let d = (mx - sc).clamp(0, 255) as usize;
        let wu = exp_lut[d];
        let w = wu as i64;
        if count_sum {
            sum_w += w;
        }
        if wu == 0 {
            continue;
        }
        let row = vp.add(j * hd + col_off);
        if wu > i32::MAX as u32 {
            // Exact i64 fallback for extreme LUT entries exceeding signed i32 range.
            vst1q_s64(ap, a0);
            vst1q_s64(ap.add(2), a1);
            vst1q_s64(ap.add(4), a2);
            vst1q_s64(ap.add(6), a3);
            vst1q_s64(ap.add(8), a4);
            vst1q_s64(ap.add(10), a5);
            vst1q_s64(ap.add(12), a6);
            vst1q_s64(ap.add(14), a7);
            vst1q_s64(ap.add(16), a8);
            vst1q_s64(ap.add(18), a9);
            vst1q_s64(ap.add(20), a10);
            vst1q_s64(ap.add(22), a11);
            vst1q_s64(ap.add(24), a12);
            vst1q_s64(ap.add(26), a13);
            vst1q_s64(ap.add(28), a14);
            vst1q_s64(ap.add(30), a15);
            for di in 0..32 {
                *ap.add(di) += w * (*row.add(di) as i64);
            }
            a0 = vld1q_s64(ap);
            a1 = vld1q_s64(ap.add(2));
            a2 = vld1q_s64(ap.add(4));
            a3 = vld1q_s64(ap.add(6));
            a4 = vld1q_s64(ap.add(8));
            a5 = vld1q_s64(ap.add(10));
            a6 = vld1q_s64(ap.add(12));
            a7 = vld1q_s64(ap.add(14));
            a8 = vld1q_s64(ap.add(16));
            a9 = vld1q_s64(ap.add(18));
            a10 = vld1q_s64(ap.add(20));
            a11 = vld1q_s64(ap.add(22));
            a12 = vld1q_s64(ap.add(24));
            a13 = vld1q_s64(ap.add(26));
            a14 = vld1q_s64(ap.add(28));
            a15 = vld1q_s64(ap.add(30));
            continue;
        }
        let wv = vdup_n_s32(wu as i32);
        let q0 = vmovl_s8(vld1_s8(row));
        let q0l = vmovl_s16(vget_low_s16(q0));
        let q0h = vmovl_s16(vget_high_s16(q0));
        a0 = vmlal_s32(a0, wv, vget_low_s32(q0l));
        a1 = vmlal_s32(a1, wv, vget_high_s32(q0l));
        a2 = vmlal_s32(a2, wv, vget_low_s32(q0h));
        a3 = vmlal_s32(a3, wv, vget_high_s32(q0h));

        let q1 = vmovl_s8(vld1_s8(row.add(8)));
        let q1l = vmovl_s16(vget_low_s16(q1));
        let q1h = vmovl_s16(vget_high_s16(q1));
        a4 = vmlal_s32(a4, wv, vget_low_s32(q1l));
        a5 = vmlal_s32(a5, wv, vget_high_s32(q1l));
        a6 = vmlal_s32(a6, wv, vget_low_s32(q1h));
        a7 = vmlal_s32(a7, wv, vget_high_s32(q1h));

        let q2 = vmovl_s8(vld1_s8(row.add(16)));
        let q2l = vmovl_s16(vget_low_s16(q2));
        let q2h = vmovl_s16(vget_high_s16(q2));
        a8 = vmlal_s32(a8, wv, vget_low_s32(q2l));
        a9 = vmlal_s32(a9, wv, vget_high_s32(q2l));
        a10 = vmlal_s32(a10, wv, vget_low_s32(q2h));
        a11 = vmlal_s32(a11, wv, vget_high_s32(q2h));

        let q3 = vmovl_s8(vld1_s8(row.add(24)));
        let q3l = vmovl_s16(vget_low_s16(q3));
        let q3h = vmovl_s16(vget_high_s16(q3));
        a12 = vmlal_s32(a12, wv, vget_low_s32(q3l));
        a13 = vmlal_s32(a13, wv, vget_high_s32(q3l));
        a14 = vmlal_s32(a14, wv, vget_low_s32(q3h));
        a15 = vmlal_s32(a15, wv, vget_high_s32(q3h));
    }
    vst1q_s64(ap, a0);
    vst1q_s64(ap.add(2), a1);
    vst1q_s64(ap.add(4), a2);
    vst1q_s64(ap.add(6), a3);
    vst1q_s64(ap.add(8), a4);
    vst1q_s64(ap.add(10), a5);
    vst1q_s64(ap.add(12), a6);
    vst1q_s64(ap.add(14), a7);
    vst1q_s64(ap.add(16), a8);
    vst1q_s64(ap.add(18), a9);
    vst1q_s64(ap.add(20), a10);
    vst1q_s64(ap.add(22), a11);
    vst1q_s64(ap.add(24), a12);
    vst1q_s64(ap.add(26), a13);
    vst1q_s64(ap.add(28), a14);
    vst1q_s64(ap.add(30), a15);
    sum_w
}

#[cfg(target_arch = "aarch64")]
unsafe fn attn_weighted_v_hd64_neon(
    scores: &[i64],
    mx: i64,
    exp_lut: &[u32; 256],
    v_mat: &[i8],
    acc_v: &mut [i64],
) -> i64 {
    let sum_w = attn_weighted_v_tile32_neon(scores, mx, exp_lut, v_mat, 64, 0, acc_v, true);
    let _ = attn_weighted_v_tile32_neon(scores, mx, exp_lut, v_mat, 64, 32, acc_v, false);
    sum_w
}

#[cfg(target_arch = "aarch64")]
unsafe fn attn_weighted_v_neon(
    scores: &[i64],
    mx: i64,
    exp_lut: &[u32; 256],
    v_mat: &[i8],
    hd: usize,
    acc_v: &mut [i64],
) -> i64 {
    use std::arch::aarch64::*;
    acc_v.fill(0);
    let mut sum_w = 0i64;
    let vp = v_mat.as_ptr();
    let ap = acc_v.as_mut_ptr();
    for (j, &sc) in scores.iter().enumerate() {
        let d = (mx - sc).clamp(0, 255) as usize;
        let wu = exp_lut[d];
        let w = wu as i64;
        sum_w += w;
        if wu == 0 {
            continue;
        }
        let row = vp.add(j * hd);
        if wu > i32::MAX as u32 {
            for di in 0..hd {
                *ap.add(di) += w * (*row.add(di) as i64);
            }
            continue;
        }
        let wv = vdup_n_s32(wu as i32);
        let mut di = 0usize;
        while di + 8 <= hd {
            let q = vmovl_s8(vld1_s8(row.add(di)));
            let ql = vmovl_s16(vget_low_s16(q));
            let qh = vmovl_s16(vget_high_s16(q));
            let o0 = vmlal_s32(vld1q_s64(ap.add(di)), wv, vget_low_s32(ql));
            let o1 = vmlal_s32(vld1q_s64(ap.add(di + 2)), wv, vget_high_s32(ql));
            let o2 = vmlal_s32(vld1q_s64(ap.add(di + 4)), wv, vget_low_s32(qh));
            let o3 = vmlal_s32(vld1q_s64(ap.add(di + 6)), wv, vget_high_s32(qh));
            vst1q_s64(ap.add(di), o0);
            vst1q_s64(ap.add(di + 2), o1);
            vst1q_s64(ap.add(di + 4), o2);
            vst1q_s64(ap.add(di + 6), o3);
            di += 8;
        }
    }
    sum_w
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn attn_weighted_v_hd64_avx512(
    scores: &[i64],
    mx: i64,
    exp_lut: &[u32; 256],
    v_mat: &[i8],
    acc_v: &mut [i64],
) -> i64 {
    use std::arch::x86_64::*;
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a2 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();
    let mut a4 = _mm512_setzero_si512();
    let mut a5 = _mm512_setzero_si512();
    let mut a6 = _mm512_setzero_si512();
    let mut a7 = _mm512_setzero_si512();
    let mut sum_w = 0i64;
    let vp = v_mat.as_ptr();
    for (j, &sc) in scores.iter().enumerate() {
        let d = (mx - sc).clamp(0, 255) as usize;
        let wu = exp_lut[d];
        let w = wu as i64;
        sum_w += w;
        if wu == 0 {
            continue;
        }
        if wu > i32::MAX as u32 {
            // Exact fallback if an extreme LUT entry exceeds signed i32 range.
            let wv = _mm512_set1_epi64(w);
            let row = vp.add(j * 64);
            let v0 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row as *const __m128i));
            let v1 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(8) as *const __m128i));
            let v2 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(16) as *const __m128i));
            let v3 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(24) as *const __m128i));
            let v4 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(32) as *const __m128i));
            let v5 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(40) as *const __m128i));
            let v6 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(48) as *const __m128i));
            let v7 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(56) as *const __m128i));
            a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(wv, v0));
            a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(wv, v1));
            a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(wv, v2));
            a3 = _mm512_add_epi64(a3, _mm512_mullo_epi64(wv, v3));
            a4 = _mm512_add_epi64(a4, _mm512_mullo_epi64(wv, v4));
            a5 = _mm512_add_epi64(a5, _mm512_mullo_epi64(wv, v5));
            a6 = _mm512_add_epi64(a6, _mm512_mullo_epi64(wv, v6));
            a7 = _mm512_add_epi64(a7, _mm512_mullo_epi64(wv, v7));
        } else {
            let wv = _mm512_set1_epi64(w);
            let row = vp.add(j * 64);
            let v0 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row as *const __m128i));
            let v1 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(8) as *const __m128i));
            let v2 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(16) as *const __m128i));
            let v3 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(24) as *const __m128i));
            let v4 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(32) as *const __m128i));
            let v5 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(40) as *const __m128i));
            let v6 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(48) as *const __m128i));
            let v7 = _mm512_cvtepi8_epi64(_mm_loadl_epi64(row.add(56) as *const __m128i));
            a0 = _mm512_add_epi64(a0, _mm512_mul_epi32(wv, v0));
            a1 = _mm512_add_epi64(a1, _mm512_mul_epi32(wv, v1));
            a2 = _mm512_add_epi64(a2, _mm512_mul_epi32(wv, v2));
            a3 = _mm512_add_epi64(a3, _mm512_mul_epi32(wv, v3));
            a4 = _mm512_add_epi64(a4, _mm512_mul_epi32(wv, v4));
            a5 = _mm512_add_epi64(a5, _mm512_mul_epi32(wv, v5));
            a6 = _mm512_add_epi64(a6, _mm512_mul_epi32(wv, v6));
            a7 = _mm512_add_epi64(a7, _mm512_mul_epi32(wv, v7));
        }
    }
    let out = acc_v.as_mut_ptr();
    _mm512_storeu_si512(out as *mut _, a0);
    _mm512_storeu_si512(out.add(8) as *mut _, a1);
    _mm512_storeu_si512(out.add(16) as *mut _, a2);
    _mm512_storeu_si512(out.add(24) as *mut _, a3);
    _mm512_storeu_si512(out.add(32) as *mut _, a4);
    _mm512_storeu_si512(out.add(40) as *mut _, a5);
    _mm512_storeu_si512(out.add(48) as *mut _, a6);
    _mm512_storeu_si512(out.add(56) as *mut _, a7);
    sum_w
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn attn_weighted_v_avx2(
    scores: &[i64],
    mx: i64,
    exp_lut: &[u32; 256],
    v_mat: &[i8],
    hd: usize,
    acc_v: &mut [i64],
) -> i64 {
    use std::arch::x86_64::*;
    acc_v.fill(0);
    let mut sum_w = 0i64;
    let vp = v_mat.as_ptr();
    let ap = acc_v.as_mut_ptr();
    for (j, &sc) in scores.iter().enumerate() {
        let d = (mx - sc).clamp(0, 255) as usize;
        let wu = exp_lut[d];
        let w = wu as i64;
        sum_w += w;
        if wu == 0 {
            continue;
        }
        let row = vp.add(j * hd);
        if wu > i32::MAX as u32 {
            for di in 0..hd {
                *ap.add(di) += w * (*row.add(di) as i64);
            }
            continue;
        }
        let wv = _mm256_set1_epi64x(w);
        let mut di = 0usize;
        while di + 4 <= hd {
            let v_bytes = std::ptr::read_unaligned(row.add(di) as *const i32);
            let v_vec = _mm256_cvtepi8_epi64(_mm_cvtsi32_si128(v_bytes));
            let cur = _mm256_loadu_si256(ap.add(di) as *const __m256i);
            let next = _mm256_add_epi64(cur, _mm256_mul_epi32(wv, v_vec));
            _mm256_storeu_si256(ap.add(di) as *mut __m256i, next);
            di += 4;
        }
    }
    sum_w
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_i8_x4_vnni_u8(
    u0: *const u8,
    u1: *const u8,
    u2: *const u8,
    u3: *const u8,
    x0: &[i8],
    x1: &[i8],
    x2: &[i8],
    x3: &[i8],
    w: &[i8],
) -> [i32; 4] {
    use std::arch::x86_64::*;
    let len = w.len();
    let wp = w.as_ptr();
    let ones = _mm512_set1_epi8(1);
    let mut acc_w = _mm512_setzero_si512();
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let mut acc2 = _mm512_setzero_si512();
    let mut acc3 = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= len {
        let vw = _mm512_loadu_si512(wp.add(i) as *const _);
        acc_w = _mm512_dpbusd_epi32(acc_w, ones, vw);
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(u0.add(i) as *const _), vw);
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(u1.add(i) as *const _), vw);
        acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512(u2.add(i) as *const _), vw);
        acc3 = _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512(u3.add(i) as *const _), vw);
        i += 64;
    }
    let bias = hsum_avx512_i32(acc_w).wrapping_mul(128);
    let mut s0 = hsum_avx512_i32(acc0).wrapping_sub(bias);
    let mut s1 = hsum_avx512_i32(acc1).wrapping_sub(bias);
    let mut s2 = hsum_avx512_i32(acc2).wrapping_sub(bias);
    let mut s3 = hsum_avx512_i32(acc3).wrapping_sub(bias);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        s2 = s2.wrapping_add((x2[i] as i32) * wi);
        s3 = s3.wrapping_add((x3[i] as i32) * wi);
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_i8_x8_vnni_u8(u_base: *const u8, xs: &[&[i8]], d: usize, w: &[i8]) -> [i32; 8] {
    use std::arch::x86_64::*;
    let len = w.len();
    let wp = w.as_ptr();
    let ones = _mm512_set1_epi8(1);
    let mut acc_w = _mm512_setzero_si512();
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a2 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();
    let mut a4 = _mm512_setzero_si512();
    let mut a5 = _mm512_setzero_si512();
    let mut a6 = _mm512_setzero_si512();
    let mut a7 = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= len {
        let vw = _mm512_loadu_si512(wp.add(i) as *const _);
        acc_w = _mm512_dpbusd_epi32(acc_w, ones, vw);
        a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(u_base.add(i) as *const _), vw);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(u_base.add(d + i) as *const _), vw);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(u_base.add(2 * d + i) as *const _), vw);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(u_base.add(3 * d + i) as *const _), vw);
        a4 = _mm512_dpbusd_epi32(a4, _mm512_loadu_si512(u_base.add(4 * d + i) as *const _), vw);
        a5 = _mm512_dpbusd_epi32(a5, _mm512_loadu_si512(u_base.add(5 * d + i) as *const _), vw);
        a6 = _mm512_dpbusd_epi32(a6, _mm512_loadu_si512(u_base.add(6 * d + i) as *const _), vw);
        a7 = _mm512_dpbusd_epi32(a7, _mm512_loadu_si512(u_base.add(7 * d + i) as *const _), vw);
        i += 64;
    }
    let bias = hsum_avx512_i32(acc_w).wrapping_mul(128);
    let mut out = [
        hsum_avx512_i32(a0).wrapping_sub(bias),
        hsum_avx512_i32(a1).wrapping_sub(bias),
        hsum_avx512_i32(a2).wrapping_sub(bias),
        hsum_avx512_i32(a3).wrapping_sub(bias),
        hsum_avx512_i32(a4).wrapping_sub(bias),
        hsum_avx512_i32(a5).wrapping_sub(bias),
        hsum_avx512_i32(a6).wrapping_sub(bias),
        hsum_avx512_i32(a7).wrapping_sub(bias),
    ];
    while i < len {
        let wi = w[i] as i32;
        for b in 0..8 {
            out[b] = out[b].wrapping_add((xs[b][i] as i32) * wi);
        }
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_i8_x3_vnni_u8(
    u0: *const u8,
    u1: *const u8,
    u2: *const u8,
    x0: &[i8],
    x1: &[i8],
    x2: &[i8],
    w: &[i8],
) -> [i32; 3] {
    use std::arch::x86_64::*;
    let len = w.len();
    let wp = w.as_ptr();
    let ones = _mm512_set1_epi8(1);
    let mut acc_w = _mm512_setzero_si512();
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let mut acc2 = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= len {
        let vw = _mm512_loadu_si512(wp.add(i) as *const _);
        acc_w = _mm512_dpbusd_epi32(acc_w, ones, vw);
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(u0.add(i) as *const _), vw);
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(u1.add(i) as *const _), vw);
        acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512(u2.add(i) as *const _), vw);
        i += 64;
    }
    let bias = hsum_avx512_i32(acc_w).wrapping_mul(128);
    let mut s0 = hsum_avx512_i32(acc0).wrapping_sub(bias);
    let mut s1 = hsum_avx512_i32(acc1).wrapping_sub(bias);
    let mut s2 = hsum_avx512_i32(acc2).wrapping_sub(bias);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        s2 = s2.wrapping_add((x2[i] as i32) * wi);
        i += 1;
    }
    [s0, s1, s2]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_i8_x2_vnni_u8(u0: *const u8, u1: *const u8, x0: &[i8], x1: &[i8], w: &[i8]) -> [i32; 2] {
    use std::arch::x86_64::*;
    let len = w.len();
    let wp = w.as_ptr();
    let ones = _mm512_set1_epi8(1);
    let mut acc_w = _mm512_setzero_si512();
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= len {
        let vw = _mm512_loadu_si512(wp.add(i) as *const _);
        acc_w = _mm512_dpbusd_epi32(acc_w, ones, vw);
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(u0.add(i) as *const _), vw);
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(u1.add(i) as *const _), vw);
        i += 64;
    }
    let bias = hsum_avx512_i32(acc_w).wrapping_mul(128);
    let mut s0 = hsum_avx512_i32(acc0).wrapping_sub(bias);
    let mut s1 = hsum_avx512_i32(acc1).wrapping_sub(bias);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        i += 1;
    }
    [s0, s1]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_i8_x1_vnni_u8(u0: *const u8, x0: &[i8], w: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let len = w.len();
    let wp = w.as_ptr();
    let ones = _mm512_set1_epi8(1);
    let mut acc_w = _mm512_setzero_si512();
    let mut acc0 = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= len {
        let vw = _mm512_loadu_si512(wp.add(i) as *const _);
        acc_w = _mm512_dpbusd_epi32(acc_w, ones, vw);
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(u0.add(i) as *const _), vw);
        i += 64;
    }
    let mut s0 = hsum_avx512_i32(acc0).wrapping_sub(hsum_avx512_i32(acc_w).wrapping_mul(128));
    while i < len {
        s0 = s0.wrapping_add((x0[i] as i32) * (w[i] as i32));
        i += 1;
    }
    s0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_i8_batch_multi_avx512vnni(xs: &[&[i8]], w: &[i8], outs: &mut [&mut [i32]]) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    with_x_bias_u8(xs, d, |up| {
    if k == 4 {
        for r in 0..out_len {
            let acc = dot_i8_x4_vnni_u8(
                up, up.add(d), up.add(2 * d), up.add(3 * d),
                xs[0], xs[1], xs[2], xs[3], &w[r * d..(r + 1) * d],
            );
            outs[0][r] = acc[0];
            outs[1][r] = acc[1];
            outs[2][r] = acc[2];
            outs[3][r] = acc[3];
        }
        return;
    }
    if k == 8 {
        for r in 0..out_len {
            let acc = dot_i8_x8_vnni_u8(up, xs, d, &w[r * d..(r + 1) * d]);
            for b in 0..8 {
                outs[b][r] = acc[b];
            }
        }
        return;
    }
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mut base = 0usize;
        while base + 8 <= k {
            let acc = dot_i8_x8_vnni_u8(up.add(base * d), &xs[base..base + 8], d, w_row);
            for j in 0..8 {
                outs[base + j][r] = acc[j];
            }
            base += 8;
        }
        while base + 4 <= k {
            let acc = dot_i8_x4_vnni_u8(
                up.add(base * d), up.add((base + 1) * d), up.add((base + 2) * d), up.add((base + 3) * d),
                xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row,
            );
            for j in 0..4 {
                outs[base + j][r] = acc[j];
            }
            base += 4;
        }
        match k - base {
            3 => {
                let acc = dot_i8_x3_vnni_u8(
                    up.add(base * d), up.add((base + 1) * d), up.add((base + 2) * d),
                    xs[base], xs[base + 1], xs[base + 2], w_row,
                );
                for j in 0..3 {
                    outs[base + j][r] = acc[j];
                }
            }
            2 => {
                let acc = dot_i8_x2_vnni_u8(
                    up.add(base * d), up.add((base + 1) * d), xs[base], xs[base + 1], w_row,
                );
                outs[base][r] = acc[0];
                outs[base + 1][r] = acc[1];
            }
            1 => outs[base][r] = dot_i8_x1_vnni_u8(up.add(base * d), xs[base], w_row),
            _ => {}
        }
    }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn linear_i8_requant_multi_avx512vnni(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i8]],
) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    with_x_bias_u8(xs, d, |up| {
    if k == 4 {
        for r in 0..out_len {
            let acc = dot_i8_x4_vnni_u8(
                up, up.add(d), up.add(2 * d), up.add(3 * d),
                xs[0], xs[1], xs[2], xs[3], &w[r * d..(r + 1) * d],
            );
            let mr = m[r];
            let s = sh[r];
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            for b in 0..4 {
                outs[b][r] = requant_i8(acc[b], mr, s, rnd);
            }
        }
        return;
    }
    if k == 8 {
        for r in 0..out_len {
            let acc = dot_i8_x8_vnni_u8(up, xs, d, &w[r * d..(r + 1) * d]);
            let mr = m[r];
            let s = sh[r];
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            for b in 0..8 {
                outs[b][r] = requant_i8(acc[b], mr, s, rnd);
            }
        }
        return;
    }
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mr = m[r];
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        let mut base = 0usize;
        while base + 8 <= k {
            let acc = dot_i8_x8_vnni_u8(up.add(base * d), &xs[base..base + 8], d, w_row);
            for j in 0..8 {
                outs[base + j][r] = requant_i8(acc[j], mr, s, rnd);
            }
            base += 8;
        }
        while base + 4 <= k {
            let acc = dot_i8_x4_vnni_u8(
                up.add(base * d), up.add((base + 1) * d), up.add((base + 2) * d), up.add((base + 3) * d),
                xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row,
            );
            for j in 0..4 {
                outs[base + j][r] = requant_i8(acc[j], mr, s, rnd);
            }
            base += 4;
        }
        match k - base {
            3 => {
                let acc = dot_i8_x3_vnni_u8(
                    up.add(base * d), up.add((base + 1) * d), up.add((base + 2) * d),
                    xs[base], xs[base + 1], xs[base + 2], w_row,
                );
                for j in 0..3 {
                    outs[base + j][r] = requant_i8(acc[j], mr, s, rnd);
                }
            }
            2 => {
                let acc = dot_i8_x2_vnni_u8(
                    up.add(base * d), up.add((base + 1) * d), xs[base], xs[base + 1], w_row,
                );
                outs[base][r] = requant_i8(acc[0], mr, s, rnd);
                outs[base + 1][r] = requant_i8(acc[1], mr, s, rnd);
            }
            1 => outs[base][r] = requant_i8(dot_i8_x1_vnni_u8(up.add(base * d), xs[base], w_row), mr, s, rnd),
            _ => {}
        }
    }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn linear_i16_requant_multi_avx512vnni(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i16]],
) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    with_x_bias_u8(xs, d, |up| {
    if k == 4 {
        for r in 0..out_len {
            let acc = dot_i8_x4_vnni_u8(
                up, up.add(d), up.add(2 * d), up.add(3 * d),
                xs[0], xs[1], xs[2], xs[3], &w[r * d..(r + 1) * d],
            );
            let mr = m[r];
            let s = sh[r];
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            for b in 0..4 {
                outs[b][r] = requant_i16(acc[b], mr, s, rnd);
            }
        }
        return;
    }
    if k == 8 {
        for r in 0..out_len {
            let acc = dot_i8_x8_vnni_u8(up, xs, d, &w[r * d..(r + 1) * d]);
            let mr = m[r];
            let s = sh[r];
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            for b in 0..8 {
                outs[b][r] = requant_i16(acc[b], mr, s, rnd);
            }
        }
        return;
    }
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mr = m[r];
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        let mut base = 0usize;
        while base + 8 <= k {
            let acc = dot_i8_x8_vnni_u8(up.add(base * d), &xs[base..base + 8], d, w_row);
            for j in 0..8 {
                outs[base + j][r] = requant_i16(acc[j], mr, s, rnd);
            }
            base += 8;
        }
        while base + 4 <= k {
            let acc = dot_i8_x4_vnni_u8(
                up.add(base * d), up.add((base + 1) * d), up.add((base + 2) * d), up.add((base + 3) * d),
                xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row,
            );
            for j in 0..4 {
                outs[base + j][r] = requant_i16(acc[j], mr, s, rnd);
            }
            base += 4;
        }
        match k - base {
            3 => {
                let acc = dot_i8_x3_vnni_u8(
                    up.add(base * d), up.add((base + 1) * d), up.add((base + 2) * d),
                    xs[base], xs[base + 1], xs[base + 2], w_row,
                );
                for j in 0..3 {
                    outs[base + j][r] = requant_i16(acc[j], mr, s, rnd);
                }
            }
            2 => {
                let acc = dot_i8_x2_vnni_u8(
                    up.add(base * d), up.add((base + 1) * d), xs[base], xs[base + 1], w_row,
                );
                outs[base][r] = requant_i16(acc[0], mr, s, rnd);
                outs[base + 1][r] = requant_i16(acc[1], mr, s, rnd);
            }
            1 => outs[base][r] = requant_i16(dot_i8_x1_vnni_u8(up.add(base * d), xs[base], w_row), mr, s, rnd),
            _ => {}
        }
    }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_x4_avx2(x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8], w: &[i8]) -> [i32; 4] {
    use std::arch::x86_64::*;
    let len = w.len();
    debug_assert_eq!(x0.len(), len);
    debug_assert_eq!(x1.len(), len);
    debug_assert_eq!(x2.len(), len);
    debug_assert_eq!(x3.len(), len);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let p2 = x2.as_ptr();
    let p3 = x3.as_ptr();
    let wp = w.as_ptr();
    let mut i = 0usize;
    // 32 B/iter sharing each weight load across all 4 chapters (9 YMM live max, exact for -128 * -128).
    while i + 32 <= len {
        let vb0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(i) as *const __m128i));
        let va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(i) as *const __m128i));
        let va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(i) as *const __m128i));
        let va2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(i) as *const __m128i));
        let va3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(i) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1, vb0));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(va2, vb0));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(va3, vb0));

        let vb1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(i + 16) as *const __m128i));
        let va0b = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(i + 16) as *const __m128i));
        let va1b = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(i + 16) as *const __m128i));
        let va2b = _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(i + 16) as *const __m128i));
        let va3b = _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(i + 16) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0b, vb1));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1b, vb1));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(va2b, vb1));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(va3b, vb1));
        i += 32;
    }
    while i + 16 <= len {
        let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(i) as *const __m128i));
        let va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(i) as *const __m128i));
        let va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(i) as *const __m128i));
        let va2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(i) as *const __m128i));
        let va3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(i) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1, vb));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(va2, vb));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(va3, vb));
        i += 16;
    }
    let mut s0 = hsum_avx2_i32(acc0);
    let mut s1 = hsum_avx2_i32(acc1);
    let mut s2 = hsum_avx2_i32(acc2);
    let mut s3 = hsum_avx2_i32(acc3);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        s2 = s2.wrapping_add((x2[i] as i32) * wi);
        s3 = s3.wrapping_add((x3[i] as i32) * wi);
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_x3_avx2(x0: &[i8], x1: &[i8], x2: &[i8], w: &[i8]) -> [i32; 3] {
    use std::arch::x86_64::*;
    let len = w.len();
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let p2 = x2.as_ptr();
    let wp = w.as_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(i) as *const __m128i));
        let va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(i) as *const __m128i));
        let va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(i) as *const __m128i));
        let va2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(i) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1, vb));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(va2, vb));
        i += 16;
    }
    let mut s0 = hsum_avx2_i32(acc0);
    let mut s1 = hsum_avx2_i32(acc1);
    let mut s2 = hsum_avx2_i32(acc2);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        s2 = s2.wrapping_add((x2[i] as i32) * wi);
        i += 1;
    }
    [s0, s1, s2]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_x2_avx2(x0: &[i8], x1: &[i8], w: &[i8]) -> [i32; 2] {
    use std::arch::x86_64::*;
    let len = w.len();
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let wp = w.as_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(i) as *const __m128i));
        let va0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(i) as *const __m128i));
        let va1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(i) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(va0, vb));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(va1, vb));
        i += 16;
    }
    let mut s0 = hsum_avx2_i32(acc0);
    let mut s1 = hsum_avx2_i32(acc1);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        i += 1;
    }
    [s0, s1]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_batch_multi_avx2(xs: &[&[i8]], w: &[i8], outs: &mut [&mut [i32]]) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    if k == 4 {
        let (x0, x1, x2, x3) = (xs[0], xs[1], xs[2], xs[3]);
        for r in 0..out_len {
            let acc = dot_i8_x4_avx2(x0, x1, x2, x3, &w[r * d..(r + 1) * d]);
            outs[0][r] = acc[0];
            outs[1][r] = acc[1];
            outs[2][r] = acc[2];
            outs[3][r] = acc[3];
        }
        return;
    }
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_avx2(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            outs[base][r] = acc[0];
            outs[base + 1][r] = acc[1];
            outs[base + 2][r] = acc[2];
            outs[base + 3][r] = acc[3];
            base += 4;
        }
        match k - base {
            3 => {
                let acc = dot_i8_x3_avx2(xs[base], xs[base + 1], xs[base + 2], w_row);
                outs[base][r] = acc[0];
                outs[base + 1][r] = acc[1];
                outs[base + 2][r] = acc[2];
            }
            2 => {
                let acc = dot_i8_x2_avx2(xs[base], xs[base + 1], w_row);
                outs[base][r] = acc[0];
                outs[base + 1][r] = acc[1];
            }
            1 => {
                outs[base][r] = dot_i8_avx2(xs[base], w_row);
            }
            _ => {}
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn linear_i8_requant_multi_avx2(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i8]],
) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    if k == 4 {
        let (x0, x1, x2, x3) = (xs[0], xs[1], xs[2], xs[3]);
        for r in 0..out_len {
            let acc = dot_i8_x4_avx2(x0, x1, x2, x3, &w[r * d..(r + 1) * d]);
            let mr = m[r];
            let s = sh[r];
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            outs[0][r] = requant_i8(acc[0], mr, s, rnd);
            outs[1][r] = requant_i8(acc[1], mr, s, rnd);
            outs[2][r] = requant_i8(acc[2], mr, s, rnd);
            outs[3][r] = requant_i8(acc[3], mr, s, rnd);
        }
        return;
    }
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mr = m[r];
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_avx2(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            for j in 0..4 {
                outs[base + j][r] = requant_i8(acc[j], mr, s, rnd);
            }
            base += 4;
        }
        match k - base {
            3 => {
                let acc = dot_i8_x3_avx2(xs[base], xs[base + 1], xs[base + 2], w_row);
                for j in 0..3 {
                    outs[base + j][r] = requant_i8(acc[j], mr, s, rnd);
                }
            }
            2 => {
                let acc = dot_i8_x2_avx2(xs[base], xs[base + 1], w_row);
                outs[base][r] = requant_i8(acc[0], mr, s, rnd);
                outs[base + 1][r] = requant_i8(acc[1], mr, s, rnd);
            }
            1 => {
                outs[base][r] = requant_i8(dot_i8_avx2(xs[base], w_row), mr, s, rnd);
            }
            _ => {}
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn linear_i16_requant_multi_avx2(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i16]],
) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    if k == 4 {
        let (x0, x1, x2, x3) = (xs[0], xs[1], xs[2], xs[3]);
        for r in 0..out_len {
            let acc = dot_i8_x4_avx2(x0, x1, x2, x3, &w[r * d..(r + 1) * d]);
            let mr = m[r];
            let s = sh[r];
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            outs[0][r] = requant_i16(acc[0], mr, s, rnd);
            outs[1][r] = requant_i16(acc[1], mr, s, rnd);
            outs[2][r] = requant_i16(acc[2], mr, s, rnd);
            outs[3][r] = requant_i16(acc[3], mr, s, rnd);
        }
        return;
    }
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mr = m[r];
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_avx2(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            for j in 0..4 {
                outs[base + j][r] = requant_i16(acc[j], mr, s, rnd);
            }
            base += 4;
        }
        match k - base {
            3 => {
                let acc = dot_i8_x3_avx2(xs[base], xs[base + 1], xs[base + 2], w_row);
                for j in 0..3 {
                    outs[base + j][r] = requant_i16(acc[j], mr, s, rnd);
                }
            }
            2 => {
                let acc = dot_i8_x2_avx2(xs[base], xs[base + 1], w_row);
                outs[base][r] = requant_i16(acc[0], mr, s, rnd);
                outs[base + 1][r] = requant_i16(acc[1], mr, s, rnd);
            }
            1 => {
                outs[base][r] = requant_i16(dot_i8_avx2(xs[base], w_row), mr, s, rnd);
            }
            _ => {}
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_x4_neon_sdot(x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8], w: &[i8]) -> [i32; 4] {
    use std::arch::aarch64::*;
    use std::arch::asm;
    let len = w.len();
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut acc2 = vdupq_n_s32(0);
    let mut acc3 = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 32 <= len {
        let vb0 = vld1q_s8(w.as_ptr().add(i));
        let a00 = vld1q_s8(x0.as_ptr().add(i));
        let a10 = vld1q_s8(x1.as_ptr().add(i));
        let a20 = vld1q_s8(x2.as_ptr().add(i));
        let a30 = vld1q_s8(x3.as_ptr().add(i));
        let vb1 = vld1q_s8(w.as_ptr().add(i + 16));
        let a01 = vld1q_s8(x0.as_ptr().add(i + 16));
        let a11 = vld1q_s8(x1.as_ptr().add(i + 16));
        let a21 = vld1q_s8(x2.as_ptr().add(i + 16));
        let a31 = vld1q_s8(x3.as_ptr().add(i + 16));
        asm!(
            "sdot {acc0:v}.4s, {a00:v}.16b, {vb0:v}.16b",
            "sdot {acc1:v}.4s, {a10:v}.16b, {vb0:v}.16b",
            "sdot {acc2:v}.4s, {a20:v}.16b, {vb0:v}.16b",
            "sdot {acc3:v}.4s, {a30:v}.16b, {vb0:v}.16b",
            "sdot {acc0:v}.4s, {a01:v}.16b, {vb1:v}.16b",
            "sdot {acc1:v}.4s, {a11:v}.16b, {vb1:v}.16b",
            "sdot {acc2:v}.4s, {a21:v}.16b, {vb1:v}.16b",
            "sdot {acc3:v}.4s, {a31:v}.16b, {vb1:v}.16b",
            acc0 = inout(vreg) acc0,
            acc1 = inout(vreg) acc1,
            acc2 = inout(vreg) acc2,
            acc3 = inout(vreg) acc3,
            vb0 = in(vreg) vb0,
            vb1 = in(vreg) vb1,
            a00 = in(vreg) a00,
            a10 = in(vreg) a10,
            a20 = in(vreg) a20,
            a30 = in(vreg) a30,
            a01 = in(vreg) a01,
            a11 = in(vreg) a11,
            a21 = in(vreg) a21,
            a31 = in(vreg) a31,
            options(pure, nomem, nostack),
        );
        i += 32;
    }
    while i + 16 <= len {
        let vb = vld1q_s8(w.as_ptr().add(i));
        let a0 = vld1q_s8(x0.as_ptr().add(i));
        let a1 = vld1q_s8(x1.as_ptr().add(i));
        let a2 = vld1q_s8(x2.as_ptr().add(i));
        let a3 = vld1q_s8(x3.as_ptr().add(i));
        asm!(
            "sdot {acc0:v}.4s, {a0:v}.16b, {vb:v}.16b",
            "sdot {acc1:v}.4s, {a1:v}.16b, {vb:v}.16b",
            "sdot {acc2:v}.4s, {a2:v}.16b, {vb:v}.16b",
            "sdot {acc3:v}.4s, {a3:v}.16b, {vb:v}.16b",
            acc0 = inout(vreg) acc0,
            acc1 = inout(vreg) acc1,
            acc2 = inout(vreg) acc2,
            acc3 = inout(vreg) acc3,
            vb = in(vreg) vb,
            a0 = in(vreg) a0,
            a1 = in(vreg) a1,
            a2 = in(vreg) a2,
            a3 = in(vreg) a3,
            options(pure, nomem, nostack),
        );
        i += 16;
    }
    let mut s0 = vaddvq_s32(acc0);
    let mut s1 = vaddvq_s32(acc1);
    let mut s2 = vaddvq_s32(acc2);
    let mut s3 = vaddvq_s32(acc3);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        s2 = s2.wrapping_add((x2[i] as i32) * wi);
        s3 = s3.wrapping_add((x3[i] as i32) * wi);
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_x3_neon_sdot(x0: &[i8], x1: &[i8], x2: &[i8], w: &[i8]) -> [i32; 3] {
    use std::arch::aarch64::*;
    use std::arch::asm;
    let len = w.len();
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut acc2 = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= len {
        let vb = vld1q_s8(w.as_ptr().add(i));
        let a0 = vld1q_s8(x0.as_ptr().add(i));
        let a1 = vld1q_s8(x1.as_ptr().add(i));
        let a2 = vld1q_s8(x2.as_ptr().add(i));
        asm!(
            "sdot {acc0:v}.4s, {a0:v}.16b, {vb:v}.16b",
            "sdot {acc1:v}.4s, {a1:v}.16b, {vb:v}.16b",
            "sdot {acc2:v}.4s, {a2:v}.16b, {vb:v}.16b",
            acc0 = inout(vreg) acc0,
            acc1 = inout(vreg) acc1,
            acc2 = inout(vreg) acc2,
            vb = in(vreg) vb,
            a0 = in(vreg) a0,
            a1 = in(vreg) a1,
            a2 = in(vreg) a2,
            options(pure, nomem, nostack),
        );
        i += 16;
    }
    let mut s0 = vaddvq_s32(acc0);
    let mut s1 = vaddvq_s32(acc1);
    let mut s2 = vaddvq_s32(acc2);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        s2 = s2.wrapping_add((x2[i] as i32) * wi);
        i += 1;
    }
    [s0, s1, s2]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_x2_neon_sdot(x0: &[i8], x1: &[i8], w: &[i8]) -> [i32; 2] {
    use std::arch::aarch64::*;
    use std::arch::asm;
    let len = w.len();
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= len {
        let vb = vld1q_s8(w.as_ptr().add(i));
        let a0 = vld1q_s8(x0.as_ptr().add(i));
        let a1 = vld1q_s8(x1.as_ptr().add(i));
        asm!(
            "sdot {acc0:v}.4s, {a0:v}.16b, {vb:v}.16b",
            "sdot {acc1:v}.4s, {a1:v}.16b, {vb:v}.16b",
            acc0 = inout(vreg) acc0,
            acc1 = inout(vreg) acc1,
            vb = in(vreg) vb,
            a0 = in(vreg) a0,
            a1 = in(vreg) a1,
            options(pure, nomem, nostack),
        );
        i += 16;
    }
    let mut s0 = vaddvq_s32(acc0);
    let mut s1 = vaddvq_s32(acc1);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        i += 1;
    }
    [s0, s1]
}

/// Dual-row 4-lane ARMv8.2-A SDOT kernel sharing 4 input loads across 2 sequential weight rows
/// with 8 independent `int32x4_t` accumulators to hide SDOT latency on Cortex-X1/A78.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_2x4_neon_sdot(
    x0: &[i8],
    x1: &[i8],
    x2: &[i8],
    x3: &[i8],
    w0: &[i8],
    w1: &[i8],
) -> [[i32; 4]; 2] {
    use std::arch::aarch64::*;
    use std::arch::asm;
    let len = w0.len();
    let mut a00 = vdupq_n_s32(0);
    let mut a01 = vdupq_n_s32(0);
    let mut a02 = vdupq_n_s32(0);
    let mut a03 = vdupq_n_s32(0);
    let mut a10 = vdupq_n_s32(0);
    let mut a11 = vdupq_n_s32(0);
    let mut a12 = vdupq_n_s32(0);
    let mut a13 = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= len {
        let vx0 = vld1q_s8(x0.as_ptr().add(i));
        let vx1 = vld1q_s8(x1.as_ptr().add(i));
        let vx2 = vld1q_s8(x2.as_ptr().add(i));
        let vx3 = vld1q_s8(x3.as_ptr().add(i));
        let vw0 = vld1q_s8(w0.as_ptr().add(i));
        let vw1 = vld1q_s8(w1.as_ptr().add(i));
        asm!(
            "sdot {a00:v}.4s, {vx0:v}.16b, {vw0:v}.16b",
            "sdot {a10:v}.4s, {vx0:v}.16b, {vw1:v}.16b",
            "sdot {a01:v}.4s, {vx1:v}.16b, {vw0:v}.16b",
            "sdot {a11:v}.4s, {vx1:v}.16b, {vw1:v}.16b",
            "sdot {a02:v}.4s, {vx2:v}.16b, {vw0:v}.16b",
            "sdot {a12:v}.4s, {vx2:v}.16b, {vw1:v}.16b",
            "sdot {a03:v}.4s, {vx3:v}.16b, {vw0:v}.16b",
            "sdot {a13:v}.4s, {vx3:v}.16b, {vw1:v}.16b",
            a00 = inout(vreg) a00,
            a01 = inout(vreg) a01,
            a02 = inout(vreg) a02,
            a03 = inout(vreg) a03,
            a10 = inout(vreg) a10,
            a11 = inout(vreg) a11,
            a12 = inout(vreg) a12,
            a13 = inout(vreg) a13,
            vx0 = in(vreg) vx0,
            vx1 = in(vreg) vx1,
            vx2 = in(vreg) vx2,
            vx3 = in(vreg) vx3,
            vw0 = in(vreg) vw0,
            vw1 = in(vreg) vw1,
            options(pure, nomem, nostack),
        );
        i += 16;
    }
    let mut s0 = [
        vaddvq_s32(a00),
        vaddvq_s32(a01),
        vaddvq_s32(a02),
        vaddvq_s32(a03),
    ];
    let mut s1 = [
        vaddvq_s32(a10),
        vaddvq_s32(a11),
        vaddvq_s32(a12),
        vaddvq_s32(a13),
    ];
    while i < len {
        let wi0 = w0[i] as i32;
        let wi1 = w1[i] as i32;
        let b0 = x0[i] as i32;
        let b1 = x1[i] as i32;
        let b2 = x2[i] as i32;
        let b3 = x3[i] as i32;
        s0[0] = s0[0].wrapping_add(b0 * wi0);
        s0[1] = s0[1].wrapping_add(b1 * wi0);
        s0[2] = s0[2].wrapping_add(b2 * wi0);
        s0[3] = s0[3].wrapping_add(b3 * wi0);
        s1[0] = s1[0].wrapping_add(b0 * wi1);
        s1[1] = s1[1].wrapping_add(b1 * wi1);
        s1[2] = s1[2].wrapping_add(b2 * wi1);
        s1[3] = s1[3].wrapping_add(b3 * wi1);
        i += 1;
    }
    [s0, s1]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_batch_multi_neon_sdot(xs: &[&[i8]], w: &[i8], outs: &mut [&mut [i32]]) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    if k == 4 {
        let (x0, x1, x2, x3) = (xs[0], xs[1], xs[2], xs[3]);
        let mut r = 0usize;
        while r + 2 <= out_len {
            let acc = dot_i8_2x4_neon_sdot(
                x0,
                x1,
                x2,
                x3,
                &w[r * d..(r + 1) * d],
                &w[(r + 1) * d..(r + 2) * d],
            );
            for j in 0..4 {
                outs[j][r] = acc[0][j];
                outs[j][r + 1] = acc[1][j];
            }
            r += 2;
        }
        if r < out_len {
            let acc = dot_i8_x4_neon_sdot(x0, x1, x2, x3, &w[r * d..(r + 1) * d]);
            for j in 0..4 {
                outs[j][r] = acc[j];
            }
        }
        return;
    }
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_neon_sdot(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            for j in 0..4 {
                outs[base + j][r] = acc[j];
            }
            base += 4;
        }
        match k - base {
            3 => {
                let acc = dot_i8_x3_neon_sdot(xs[base], xs[base + 1], xs[base + 2], w_row);
                for j in 0..3 {
                    outs[base + j][r] = acc[j];
                }
            }
            2 => {
                let acc = dot_i8_x2_neon_sdot(xs[base], xs[base + 1], w_row);
                outs[base][r] = acc[0];
                outs[base + 1][r] = acc[1];
            }
            1 => outs[base][r] = dot_i8_neon_sdot(xs[base], w_row),
            _ => {}
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn linear_i8_requant_multi_neon_sdot(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i8]],
) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    if k == 4 {
        let (x0, x1, x2, x3) = (xs[0], xs[1], xs[2], xs[3]);
        let mut r = 0usize;
        while r + 2 <= out_len {
            let acc = dot_i8_2x4_neon_sdot(
                x0,
                x1,
                x2,
                x3,
                &w[r * d..(r + 1) * d],
                &w[(r + 1) * d..(r + 2) * d],
            );
            let (m0, s0) = (m[r], sh[r]);
            let rnd0 = if s0 > 0 { 1i64 << (s0 - 1) } else { 0 };
            let (m1, s1) = (m[r + 1], sh[r + 1]);
            let rnd1 = if s1 > 0 { 1i64 << (s1 - 1) } else { 0 };
            for j in 0..4 {
                outs[j][r] = requant_i8(acc[0][j], m0, s0, rnd0);
                outs[j][r + 1] = requant_i8(acc[1][j], m1, s1, rnd1);
            }
            r += 2;
        }
        if r < out_len {
            let acc = dot_i8_x4_neon_sdot(x0, x1, x2, x3, &w[r * d..(r + 1) * d]);
            let (mr, s) = (m[r], sh[r]);
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            for j in 0..4 {
                outs[j][r] = requant_i8(acc[j], mr, s, rnd);
            }
        }
        return;
    }
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mr = m[r];
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_neon_sdot(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            for j in 0..4 {
                outs[base + j][r] = requant_i8(acc[j], mr, s, rnd);
            }
            base += 4;
        }
        match k - base {
            3 => {
                let acc = dot_i8_x3_neon_sdot(xs[base], xs[base + 1], xs[base + 2], w_row);
                for j in 0..3 {
                    outs[base + j][r] = requant_i8(acc[j], mr, s, rnd);
                }
            }
            2 => {
                let acc = dot_i8_x2_neon_sdot(xs[base], xs[base + 1], w_row);
                outs[base][r] = requant_i8(acc[0], mr, s, rnd);
                outs[base + 1][r] = requant_i8(acc[1], mr, s, rnd);
            }
            1 => outs[base][r] = requant_i8(dot_i8_neon_sdot(xs[base], w_row), mr, s, rnd),
            _ => {}
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn linear_i16_requant_multi_neon_sdot(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i16]],
) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    if k == 4 {
        let (x0, x1, x2, x3) = (xs[0], xs[1], xs[2], xs[3]);
        let mut r = 0usize;
        while r + 2 <= out_len {
            let acc = dot_i8_2x4_neon_sdot(
                x0,
                x1,
                x2,
                x3,
                &w[r * d..(r + 1) * d],
                &w[(r + 1) * d..(r + 2) * d],
            );
            let (m0, s0) = (m[r], sh[r]);
            let rnd0 = if s0 > 0 { 1i64 << (s0 - 1) } else { 0 };
            let (m1, s1) = (m[r + 1], sh[r + 1]);
            let rnd1 = if s1 > 0 { 1i64 << (s1 - 1) } else { 0 };
            for j in 0..4 {
                outs[j][r] = requant_i16(acc[0][j], m0, s0, rnd0);
                outs[j][r + 1] = requant_i16(acc[1][j], m1, s1, rnd1);
            }
            r += 2;
        }
        if r < out_len {
            let acc = dot_i8_x4_neon_sdot(x0, x1, x2, x3, &w[r * d..(r + 1) * d]);
            let (mr, s) = (m[r], sh[r]);
            let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
            for j in 0..4 {
                outs[j][r] = requant_i16(acc[j], mr, s, rnd);
            }
        }
        return;
    }
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mr = m[r];
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_neon_sdot(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            for j in 0..4 {
                outs[base + j][r] = requant_i16(acc[j], mr, s, rnd);
            }
            base += 4;
        }
        match k - base {
            3 => {
                let acc = dot_i8_x3_neon_sdot(xs[base], xs[base + 1], xs[base + 2], w_row);
                for j in 0..3 {
                    outs[base + j][r] = requant_i16(acc[j], mr, s, rnd);
                }
            }
            2 => {
                let acc = dot_i8_x2_neon_sdot(xs[base], xs[base + 1], w_row);
                outs[base][r] = requant_i16(acc[0], mr, s, rnd);
                outs[base + 1][r] = requant_i16(acc[1], mr, s, rnd);
            }
            1 => outs[base][r] = requant_i16(dot_i8_neon_sdot(xs[base], w_row), mr, s, rnd),
            _ => {}
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_x4_neon(x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8], w: &[i8]) -> [i32; 4] {
    use std::arch::aarch64::*;
    let len = w.len();
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut acc2 = vdupq_n_s32(0);
    let mut acc3 = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 8 <= len {
        let vb = vld1_s8(w.as_ptr().add(i));
        acc0 = vpadalq_s16(acc0, vmull_s8(vld1_s8(x0.as_ptr().add(i)), vb));
        acc1 = vpadalq_s16(acc1, vmull_s8(vld1_s8(x1.as_ptr().add(i)), vb));
        acc2 = vpadalq_s16(acc2, vmull_s8(vld1_s8(x2.as_ptr().add(i)), vb));
        acc3 = vpadalq_s16(acc3, vmull_s8(vld1_s8(x3.as_ptr().add(i)), vb));
        i += 8;
    }
    let mut s0 = vaddvq_s32(acc0);
    let mut s1 = vaddvq_s32(acc1);
    let mut s2 = vaddvq_s32(acc2);
    let mut s3 = vaddvq_s32(acc3);
    while i < len {
        let wi = w[i] as i32;
        s0 = s0.wrapping_add((x0[i] as i32) * wi);
        s1 = s1.wrapping_add((x1[i] as i32) * wi);
        s2 = s2.wrapping_add((x2[i] as i32) * wi);
        s3 = s3.wrapping_add((x3[i] as i32) * wi);
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_batch_multi_neon(xs: &[&[i8]], w: &[i8], outs: &mut [&mut [i32]]) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_neon(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            for j in 0..4 {
                outs[base + j][r] = acc[j];
            }
            base += 4;
        }
        for b in base..k {
            outs[b][r] = dot_i8_neon(xs[b], w_row);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn linear_i8_requant_multi_neon(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i8]],
) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mr = m[r];
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_neon(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            for j in 0..4 {
                outs[base + j][r] = requant_i8(acc[j], mr, s, rnd);
            }
            base += 4;
        }
        for b in base..k {
            outs[b][r] = requant_i8(dot_i8_neon(xs[b], w_row), mr, s, rnd);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn linear_i16_requant_multi_neon(
    xs: &[&[i8]],
    w: &[i8],
    m: &[i64],
    sh: &[u8],
    outs: &mut [&mut [i16]],
) {
    let k = xs.len();
    let d = xs[0].len();
    let out_len = outs[0].len();
    for r in 0..out_len {
        let w_row = &w[r * d..(r + 1) * d];
        let mr = m[r];
        let s = sh[r];
        let rnd = if s > 0 { 1i64 << (s - 1) } else { 0 };
        let mut base = 0usize;
        while base + 4 <= k {
            let acc = dot_i8_x4_neon(xs[base], xs[base + 1], xs[base + 2], xs[base + 3], w_row);
            for j in 0..4 {
                outs[base + j][r] = requant_i16(acc[j], mr, s, rnd);
            }
            base += 4;
        }
        for b in base..k {
            outs[b][r] = requant_i16(dot_i8_neon(xs[b], w_row), mr, s, rnd);
        }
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

    #[test]
    fn dot_i8_multi_simd_matches_scalar_bit_exact() {
        let len = 259usize;
        let out_rows = 7usize;
        let xs_data: Vec<Vec<i8>> = (0..16)
            .map(|b| {
                if b == 3 {
                    vec![-128i8; len]
                } else {
                    (0..len)
                        .map(|i| ((i * (29 + b * 11) + b * 19) % 255) as i8)
                        .collect()
                }
            })
            .collect();
        let mut w = Vec::with_capacity(out_rows * len);
        for r in 0..out_rows {
            if r == 2 {
                w.extend(std::iter::repeat_n(-128i8, len));
            } else {
                w.extend((0..len).map(|i| ((i * (37 + r * 17) + r * 13) % 255) as i8));
            }
        }
        let m: Vec<i64> = (0..out_rows).map(|r| 1024 + (r as i64) * 313).collect();
        let sh: Vec<u8> = (0..out_rows).map(|r| 10 + (r as u8 % 5)).collect();

        for k in [1usize, 2, 3, 4, 5, 7, 8, 16] {
            let xs: Vec<&[i8]> = xs_data[..k].iter().map(|v| v.as_slice()).collect();
            let mut out_simd: Vec<Vec<i32>> = (0..k).map(|_| vec![0i32; out_rows]).collect();
            let mut out_scalar: Vec<Vec<i32>> = (0..k).map(|_| vec![0i32; out_rows]).collect();
            {
                let mut refs_simd: Vec<&mut [i32]> =
                    out_simd.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut refs_scalar: Vec<&mut [i32]> =
                    out_scalar.iter_mut().map(|v| v.as_mut_slice()).collect();
                dot_i8_batch_multi_i32(&xs, &w, &mut refs_simd);
                dot_i8_batch_multi_scalar(&xs, &w, &mut refs_scalar);
            }
            assert_eq!(out_simd, out_scalar, "dot_i8_batch_multi mismatch at k={k}");

            let mut ri8_multi: Vec<Vec<i8>> = (0..k).map(|_| vec![0i8; out_rows]).collect();
            let mut ri8_single: Vec<Vec<i8>> = (0..k).map(|_| vec![0i8; out_rows]).collect();
            {
                let mut refs: Vec<&mut [i8]> =
                    ri8_multi.iter_mut().map(|v| v.as_mut_slice()).collect();
                linear_i8_requant_multi(&xs, &w, &m, &sh, &mut refs);
            }
            for b in 0..k {
                linear_i8_requant(xs[b], &w, &m, &sh, &mut ri8_single[b]);
            }
            assert_eq!(ri8_multi, ri8_single, "linear_i8_requant_multi mismatch at k={k}");

            let mut ri16_multi: Vec<Vec<i16>> = (0..k).map(|_| vec![0i16; out_rows]).collect();
            let mut ri16_single: Vec<Vec<i16>> = (0..k).map(|_| vec![0i16; out_rows]).collect();
            {
                let mut refs: Vec<&mut [i16]> =
                    ri16_multi.iter_mut().map(|v| v.as_mut_slice()).collect();
                linear_i16_requant_multi(&xs, &w, &m, &sh, &mut refs);
            }
            for b in 0..k {
                linear_i16_requant(xs[b], &w, &m, &sh, &mut ri16_single[b]);
            }
            assert_eq!(ri16_multi, ri16_single, "linear_i16_requant_multi mismatch at k={k}");
        }
    }

    #[test]
    fn attn_gqa_scores_and_weighted_v_match_scalar_bit_exact() {
        let seq_len = 19usize;
        for hd in [16usize, 64usize] {
            let g = 4usize;
            let q_data: Vec<Vec<i8>> = (0..g)
                .map(|h| {
                    if h == 2 {
                        vec![-128i8; hd]
                    } else {
                        (0..hd).map(|i| ((i * (19 + h * 7) + h * 11) % 255) as i8).collect()
                    }
                })
                .collect();
            let k_mat: Vec<i8> = (0..seq_len * hd)
                .map(|i| if i / hd == 5 { -128 } else { ((i * 37 + 3) % 255) as i8 })
                .collect();
            let v_mat: Vec<i8> = (0..seq_len * hd)
                .map(|i| if i / hd == 3 { -128 } else { ((i * 53 + 7) % 255) as i8 })
                .collect();
            let qs: Vec<&[i8]> = q_data.iter().map(|q| q.as_slice()).collect();

            let mut sc_simd: Vec<Vec<i64>> = (0..g).map(|_| vec![0i64; seq_len]).collect();
            let mut sc_scalar: Vec<Vec<i64>> = (0..g).map(|_| vec![0i64; seq_len]).collect();
            let mut mx_simd = vec![0i64; g];
            let mut mx_scalar = vec![0i64; g];
            {
                let mut rs: Vec<&mut [i64]> = sc_simd.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut rr: Vec<&mut [i64]> = sc_scalar.iter_mut().map(|v| v.as_mut_slice()).collect();
                attn_scores_gqa_i8(&qs, &k_mat, hd, seq_len, 4, &mut rs, &mut mx_simd);
                attn_scores_gqa_scalar(&qs, &k_mat, hd, seq_len, 4, &mut rr, &mut mx_scalar);
            }
            assert_eq!(sc_simd, sc_scalar, "attn_scores_gqa mismatch hd={hd}");
            assert_eq!(mx_simd, mx_scalar, "attn_max mismatch hd={hd}");

            let mut lut = [0u32; 256];
            lut[0] = (1u32 << 31) + 7; // exercise > i32::MAX path
            for i in 1..256 {
                lut[i] = if i % 5 == 0 { 0 } else { (1u32 << 14).checked_shr((i / 8) as u32).unwrap_or(0) };
            }
            let mut acc_simd = vec![0i64; hd];
            let mut acc_scalar = vec![0i64; hd];
            let sw_simd = attn_weighted_v_i8(&sc_simd[0], mx_simd[0], &lut, &v_mat, hd, &mut acc_simd);
            let sw_scalar = attn_weighted_v_scalar(&sc_scalar[0], mx_scalar[0], &lut, &v_mat, hd, &mut acc_scalar);
            assert_eq!(sw_simd, sw_scalar, "sum_w mismatch hd={hd}");
            assert_eq!(acc_simd, acc_scalar, "acc_v mismatch hd={hd}");
        }
    }
}
