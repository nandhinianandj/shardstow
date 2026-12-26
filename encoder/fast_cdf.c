// Fast deterministic C11 packer for PLM1 online 1..4-gram skip + CDF-24 arithmetic coding.
// Bit-for-bit identical to `crates/pocketlib-codecs/src/int_coder.rs` and `encoder/plm_codec.py`.
// Compiled on demand by `encoder/fast_cdf.py` with `-O3 -shared -fPIC` (zero external deps).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CDF_TOTAL 16777216u
#define MAX_CONT 64u
#define HASH_BASE 1000003ULL
#define RANGE_HALF 0x80000000ULL
#define RANGE_QUARTER 0x40000000ULL
#define RANGE_THREE_QUARTER 0xC0000000ULL
#define RANGE_MASK 0xFFFFFFFFULL

static uint64_t log2_q16(uint64_t x) {
    uint64_t int_log = (uint64_t)(63 - __builtin_clzll(x));
    __uint128_t m = (int_log <= 32)
        ? ((__uint128_t)x << (32 - int_log))
        : ((__uint128_t)x >> (int_log - 32));
    const __uint128_t one = (__uint128_t)1u << 32;
    const __uint128_t two = (__uint128_t)2u << 32;
    uint64_t frac = 0;
    for (int bit = 15; bit >= 0; bit--) {
        m = (m * m) >> 32;
        if (m >= two) {
            frac |= (1ULL << bit);
            m >>= 1;
        } else if (m < one) {
            m = one;
        }
    }
    return (int_log << 16) | frac;
}

typedef struct {
    uint32_t *tok;
    uint32_t *cnt;
    uint32_t len;
    uint32_t cap;
} Bucket;

typedef struct {
    uint64_t key;
    uint8_t used;
    Bucket b;
} Slot;

typedef struct {
    Slot *slots;
    size_t cap;
    size_t len;
} Map;

static int map_init(Map *m, size_t cap) {
    m->slots = (Slot *)calloc(cap, sizeof(Slot));
    if (!m->slots) return -1;
    m->cap = cap;
    m->len = 0;
    return 0;
}

static void map_free(Map *m) {
    if (!m->slots) return;
    for (size_t i = 0; i < m->cap; i++) {
        if (m->slots[i].used) {
            free(m->slots[i].b.tok);
            free(m->slots[i].b.cnt);
        }
    }
    free(m->slots);
    m->slots = NULL;
    m->cap = 0;
    m->len = 0;
}

static inline size_t slot_index(uint64_t key, size_t mask) {
    uint64_t h = key;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (size_t)(h & mask);
}

static int map_grow(Map *m) {
    size_t ncap = m->cap * 2;
    Slot *nslots = (Slot *)calloc(ncap, sizeof(Slot));
    if (!nslots) return -1;
    size_t mask = ncap - 1;
    for (size_t i = 0; i < m->cap; i++) {
        if (!m->slots[i].used) continue;
        size_t idx = slot_index(m->slots[i].key, mask);
        while (nslots[idx].used) idx = (idx + 1) & mask;
        nslots[idx] = m->slots[i];
    }
    free(m->slots);
    m->slots = nslots;
    m->cap = ncap;
    return 0;
}

static Bucket *map_get(const Map *m, uint64_t key) {
    size_t mask = m->cap - 1;
    size_t idx = slot_index(key, mask);
    while (m->slots[idx].used) {
        if (m->slots[idx].key == key) return &m->slots[idx].b;
        idx = (idx + 1) & mask;
    }
    return NULL;
}

static int map_observe(Map *m, uint64_t key, uint32_t next_tok) {
    if ((m->len + 1) * 2 > m->cap) {
        if (map_grow(m) != 0) return -1;
    }
    size_t mask = m->cap - 1;
    size_t idx = slot_index(key, mask);
    while (m->slots[idx].used) {
        if (m->slots[idx].key == key) {
            Bucket *b = &m->slots[idx].b;
            for (uint32_t i = 0; i < b->len; i++) {
                if (b->tok[i] == next_tok) {
                    if (b->cnt[i] < 0xFFFFFFFFu) b->cnt[i]++;
                    return 0;
                }
            }
            if (b->len < MAX_CONT) {
                if (b->len == b->cap) {
                    uint32_t ncap = b->cap * 2;
                    if (ncap > MAX_CONT) ncap = MAX_CONT;
                    uint32_t *nt = (uint32_t *)realloc(b->tok, ncap * sizeof(uint32_t));
                    uint32_t *nc = (uint32_t *)realloc(b->cnt, ncap * sizeof(uint32_t));
                    if (!nt || !nc) { free(nt); free(nc); return -1; }
                    b->tok = nt;
                    b->cnt = nc;
                    b->cap = ncap;
                }
                b->tok[b->len] = next_tok;
                b->cnt[b->len] = 1;
                b->len++;
            }
            return 0;
        }
        idx = (idx + 1) & mask;
    }
    Slot *s = &m->slots[idx];
    s->used = 1;
    s->key = key;
    s->b.tok = (uint32_t *)malloc(4 * sizeof(uint32_t));
    s->b.cnt = (uint32_t *)malloc(4 * sizeof(uint32_t));
    if (!s->b.tok || !s->b.cnt) { free(s->b.tok); free(s->b.cnt); return -1; }
    s->b.tok[0] = next_tok;
    s->b.cnt[0] = 1;
    s->b.len = 1;
    s->b.cap = 4;
    m->len++;
    return 0;
}

static inline uint64_t hash_ctx(const int32_t *hist, size_t n, int order) {
    uint64_t h = 0;
    const int32_t *p = hist + (n - (size_t)order);
    for (int i = 0; i < order; i++) {
        h = h * HASH_BASE + ((uint64_t)(uint32_t)p[i] + 1ULL);
    }
    return h;
}

typedef struct {
    uint64_t low;
    uint64_t high;
    uint64_t pending;
    uint8_t *buf;
    size_t len;
    size_t cap;
    uint8_t cur_byte;
    uint8_t bit_pos;
} ArithEnc;

static int enc_init(ArithEnc *e, size_t init_cap) {
    e->low = 0;
    e->high = RANGE_MASK;
    e->pending = 0;
    e->len = 0;
    e->cap = init_cap > 64 ? init_cap : 64;
    e->buf = (uint8_t *)malloc(e->cap);
    e->cur_byte = 0;
    e->bit_pos = 0;
    return e->buf ? 0 : -1;
}

static inline int enc_push_byte(ArithEnc *e, uint8_t b) {
    if (e->len == e->cap) {
        size_t ncap = e->cap * 2;
        uint8_t *nb = (uint8_t *)realloc(e->buf, ncap);
        if (!nb) return -1;
        e->buf = nb;
        e->cap = ncap;
    }
    e->buf[e->len++] = b;
    return 0;
}

static inline int enc_push_bit(ArithEnc *e, uint8_t bit) {
    e->cur_byte = (uint8_t)((e->cur_byte << 1) | (bit & 1));
    e->bit_pos++;
    if (e->bit_pos == 8) {
        if (enc_push_byte(e, e->cur_byte) != 0) return -1;
        e->cur_byte = 0;
        e->bit_pos = 0;
    }
    return 0;
}

static inline int enc_emit_pending(ArithEnc *e, uint8_t bit) {
    if (enc_push_bit(e, bit) != 0) return -1;
    uint8_t opp = (uint8_t)(bit ^ 1);
    while (e->pending > 0) {
        if (enc_push_bit(e, opp) != 0) return -1;
        e->pending--;
    }
    return 0;
}

static inline int enc_symbol(ArithEnc *e, uint32_t cum_lo, uint32_t cum_hi) {
    uint64_t range = (e->high - e->low) + 1ULL;
    __uint128_t t = (__uint128_t)CDF_TOTAL;
    uint64_t new_high = e->low + (uint64_t)(((__uint128_t)range * cum_hi) / t) - 1ULL;
    uint64_t new_low = e->low + (uint64_t)(((__uint128_t)range * cum_lo) / t);
    e->low = new_low;
    e->high = new_high;
    for (;;) {
        if (e->high < RANGE_HALF) {
            if (enc_emit_pending(e, 0) != 0) return -1;
        } else if (e->low >= RANGE_HALF) {
            if (enc_emit_pending(e, 1) != 0) return -1;
            e->low -= RANGE_HALF;
            e->high -= RANGE_HALF;
        } else if (e->low >= RANGE_QUARTER && e->high < RANGE_THREE_QUARTER) {
            e->pending++;
            e->low -= RANGE_QUARTER;
            e->high -= RANGE_QUARTER;
        } else {
            break;
        }
        e->low = (e->low << 1) & RANGE_MASK;
        e->high = ((e->high << 1) | 1ULL) & RANGE_MASK;
    }
    return 0;
}

static int enc_finish(ArithEnc *e) {
    e->pending++;
    if (e->low < RANGE_QUARTER) {
        if (enc_emit_pending(e, 0) != 0) return -1;
    } else {
        if (enc_emit_pending(e, 1) != 0) return -1;
    }
    if (e->bit_pos > 0) {
        e->cur_byte = (uint8_t)(e->cur_byte << (8 - e->bit_pos));
        if (enc_push_byte(e, e->cur_byte) != 0) return -1;
    }
    return 0;
}

int pl_pack_chapter(
    const int32_t *tokens,
    size_t n_tok,
    const uint32_t *gpu_lo,
    const uint32_t *gpu_hi,
    uint32_t vocab_size,
    int max_order,
    uint64_t skip_entropy_q16,
    uint8_t **out_buf,
    size_t *out_len,
    size_t *out_skipped
) {
    if (max_order < 1) max_order = 1;
    if (max_order > 4) max_order = 4;

    Map maps[4];
    memset(maps, 0, sizeof(maps));
    for (int i = 0; i < max_order; i++) {
        if (map_init(&maps[i], 1024) != 0) {
            for (int j = 0; j < i; j++) map_free(&maps[j]);
            return -1;
        }
    }

    ArithEnc enc;
    if (enc_init(&enc, 4 + n_tok) != 0) {
        for (int i = 0; i < max_order; i++) map_free(&maps[i]);
        return -1;
    }
    // 4-byte LE token_count header matching PLM1 frame payload layout
    uint32_t n_u32 = (uint32_t)n_tok;
    enc.buf[0] = (uint8_t)(n_u32 & 0xFF);
    enc.buf[1] = (uint8_t)((n_u32 >> 8) & 0xFF);
    enc.buf[2] = (uint8_t)((n_u32 >> 16) & 0xFF);
    enc.buf[3] = (uint8_t)((n_u32 >> 24) & 0xFF);
    enc.len = 4;

    uint64_t rem = (uint64_t)(CDF_TOTAL - vocab_size);
    size_t skipped = 0;
    int rc = 0;

    for (size_t i = 0; i < n_tok; i++) {
        uint32_t tok = (uint32_t)tokens[i];
        uint32_t lo = gpu_lo[i];
        uint32_t hi = gpu_hi[i];

        // Match IntNgramSkip::query_table (check highest order down, stop at first total >= 4)
        for (int ord = max_order; ord >= 1; ord--) {
            if (i < (size_t)ord) continue;
            uint64_t key = hash_ctx(tokens, i, ord);
            Bucket *b = map_get(&maps[ord - 1], key);
            if (!b || b->len == 0) continue;
            uint64_t total = 0;
            for (uint32_t k = 0; k < b->len; k++) total += b->cnt[k];
            if (total < 4) continue;
            uint64_t log_tot = log2_q16(total);
            __uint128_t weighted = 0;
            uint32_t best_tok = b->tok[0];
            uint32_t best_cnt = b->cnt[0];
            for (uint32_t k = 0; k < b->len; k++) {
                weighted += (__uint128_t)b->cnt[k] * log2_q16(b->cnt[k]);
                if (b->cnt[k] >= best_cnt) { // last maximum wins (matches Rust max_by_key)
                    best_cnt = b->cnt[k];
                    best_tok = b->tok[k];
                }
            }
            uint64_t mean_log = (uint64_t)(weighted / (__uint128_t)total);
            uint64_t h_q16 = (log_tot > mean_log) ? (log_tot - mean_log) : 0;
            if (h_q16 <= skip_entropy_q16) {
                uint64_t lo64 = (uint64_t)tok;
                uint64_t tok_extra = 0;
                uint64_t used = 0;
                for (uint32_t k = 0; k < b->len; k++) {
                    uint32_t tk = b->tok[k];
                    uint64_t add = ((uint64_t)b->cnt[k] * rem) / total;
                    used += add;
                    if (tk < tok) lo64 += add;
                    else if (tk == tok) tok_extra += add;
                }
                uint64_t leftover = rem - used;
                if (best_tok < tok) lo64 += leftover;
                else if (best_tok == tok) tok_extra += leftover;
                lo = (uint32_t)lo64;
                hi = (uint32_t)(lo64 + 1ULL + tok_extra);
                skipped++;
            }
            break;
        }

        if (enc_symbol(&enc, lo, hi) != 0) { rc = -1; break; }

        for (int ord = 1; ord <= max_order; ord++) {
            if (i < (size_t)ord) continue;
            uint64_t key = hash_ctx(tokens, i, ord);
            if (map_observe(&maps[ord - 1], key, tok) != 0) { rc = -1; break; }
        }
        if (rc != 0) break;
    }

    if (rc == 0) rc = enc_finish(&enc);
    for (int i = 0; i < max_order; i++) map_free(&maps[i]);
    if (rc != 0) {
        free(enc.buf);
        return rc;
    }
    *out_buf = enc.buf;
    *out_len = enc.len;
    *out_skipped = skipped;
    return 0;
}

void pl_pack_free(void *ptr) {
    free(ptr);
}
