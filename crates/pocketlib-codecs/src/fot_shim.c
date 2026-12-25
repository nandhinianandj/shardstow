// Thin C shim over vendored avocardio/fot (fot.h) so Rust avoids mirroring struct layouts
// or linking libc directly for free().
#include "fot.h"
#include <stdlib.h>

int pl_fot_encode_default(const fot_vocab *v, const fot_table *t,
                          const uint8_t *in, size_t n,
                          uint8_t **out, size_t *out_n) {
    fot_params p = fot_default_params();
    p.threads = 1;
    return fot_encode(v, t, &p, in, n, out, out_n, NULL);
}

int pl_fot_decode_single(const fot_vocab *v, const fot_table *t,
                         const uint8_t *in, size_t n,
                         uint8_t **out, size_t *out_n) {
    return fot_decode(v, t, 1, in, n, out, out_n);
}

void pl_fot_free(void *ptr) {
    free(ptr);
}

void pl_fot_hashes(const fot_vocab *v, const fot_table *t, uint32_t *vh, uint32_t *th) {
    if (vh) *vh = v ? v->hash : 0;
    if (th) *th = t ? t->hash : 0;
}

uint32_t pl_fot_vocab_n(const fot_vocab *v) {
    return v ? v->n : 0;
}

uint32_t pl_fot_vocab_maxlen(const fot_vocab *v) {
    return v ? v->maxlen : 0;
}
