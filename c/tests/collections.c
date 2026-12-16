#include "collections.h"
#undef NDEBUG
#include <assert.h>

/* Compare all widths, including every possible alignment of 63-bit
 * slots, with a simple bit-at-a-time reference representation. */
static void packing(void)
{
    enum { N = 65 };
    uint64_t seed = 42, v;
    ThSeq s;
    assert(!th_seq_init(&s, NULL, 1, 8));
    assert(!th_seq_init(&s, &v, SIZE_MAX, 8));
    assert(!th_seq_init(&s, &v, 1, 0));
    assert(!th_seq_init(&s, &v, 1, 65));
    assert(th_seq_init(&s, NULL, 0, 1) && !th_append(&s, 0));

    for (unsigned w = 1; w <= 64; ++w) {
        uint64_t data[N+2], expected[N] = { 0 }, original[N*64];
        for (size_t i = 0; i < N+2; ++i) data[i] = UINT64_MAX;
        assert(th_seq_init(&s, data+1, N, w));
        assert(s.cap == N*64 / w);
        for (size_t i = 0; i < s.cap; ++i) {
            original[i] = th_random(&seed) & th_mask(w);
            assert(th_append(&s, original[i]));
        }
        assert(s.len == s.cap && !th_append(&s, 0));
        assert(!th_seq_set(&s, s.len, 0));
        if (w < 64) assert(!th_seq_set(&s, 0, UINT64_C(1) << w));
        for (size_t i = 0; i < s.len; i += 3) {
            original[i] ^= th_mask(w);
            assert(th_seq_set(&s, i, original[i]));
        }
        for (size_t i = 0; i < s.len; ++i) {
            assert(th_seq_get(&s, i, &v) && v == original[i]);
            for (unsigned b = 0; b < w; ++b) {
                size_t bit = i*w + b;
                expected[bit/64] |= ((original[i] >> b) & 1u) << (bit%64);
            }
        }
        for (size_t i = 0; i < N; ++i) assert(data[i+1] == expected[i]);
        assert(data[0] == UINT64_MAX && data[N+1] == UINT64_MAX);
    }
}

static void sequences(void)
{
    uint64_t abuf, bbuf, v;
    ThSeq a, b;
    assert(th_seq_init(&a, &abuf, 1, 8) && th_seq_init(&b, &bbuf, 1, 9));
    for (unsigned i = 0; i < 6; ++i) {
        assert(th_append(&a, (unsigned)"jababa"[i]));
        assert(th_append(&b, (unsigned)"jabaga"[i]));
    }
    assert(th_seq_matches(&a, &b) == 5);
    size_t cur = 0;
    while (th_next(&a, &cur, &v)) assert(v == (unsigned)"jababa"[cur-1]);
    assert(cur == a.len);
    while (th_prev(&a, &cur, &v)) assert(v == (unsigned)"jababa"[cur]);
    assert(!cur);
    assert(th_seq_init(&a, &abuf, 1, 32) && th_seq_init(&b, &bbuf, 1, 4));
    assert(th_set_add(&a, 0) && th_set_add(&a, 10) && th_set_add(&a, 0));
    assert(!th_set_add(&a, 1) && a.len == 2);
    assert(th_set_add(&b, 10) && th_set_add(&b, 4));
    assert(th_set_overlap(&a, &b) == 1);
}

static void dictionary(void)
{
    uint64_t keys[2], vals[2], k = 55, v = 66;
    ThDict d;
    assert(th_dict_init(&d, keys, 2, 33, vals, 2, 43));
    assert(!th_item(&d, 0, &k, &v) && k == 55 && v == 66);
    assert(!th_insert(&d, UINT64_MAX, 0) && !th_insert(&d, 0, UINT64_MAX));
    assert(th_insert(&d, 200, 201) && th_insert(&d, 42, 43));
    assert(!th_insert(&d, 0, 0) && d.keys.len == 2 && d.values.len == 2);
    assert(th_insert(&d, 200, 99) && !th_insert(&d, 200, UINT64_MAX));
    assert(th_lookup(&d, 200, &v) && v == 99);
    assert(!th_lookup(&d, 201, &v) && v == 99);
    assert(th_item(&d, 0, &k, &v) && k == 200 && v == 99);
    assert(th_item(&d, 1, &k, &v) && k == 42 && v == 43);
}

int main(void)
{
    packing();
    sequences();
    dictionary();
    return 0;
}
