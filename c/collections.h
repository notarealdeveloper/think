#ifndef THINK_COLLECTIONS_H
#define THINK_COLLECTIONS_H

#include <stddef.h>
#include "bits.h"

/* Fixed-width unsigned values or interned IDs. Slot i starts at bit
 * i * width, low bits first. Only the words used by len belong to the
 * embedding. Appending clears unused high bits in the last such word. */
typedef struct {
    uint64_t *data;
    size_t len, cap;
    unsigned width;
} ThSeq;

typedef struct { ThSeq keys, values; } ThDict;

static inline int th_seq_init(ThSeq *s, uint64_t *buf, size_t words, unsigned width)
{
    if (!s || (words && !buf) || words > SIZE_MAX / 64 || !width || width > 64)
        return 0;
    *s = (ThSeq){ buf, 0, words * 64 / width, width };
    return 1;
}

static inline uint64_t th_seq_at(const ThSeq *s, size_t i)
{
    size_t bit = i * s->width;
    unsigned off = bit % 64;
    const uint64_t *p = s->data + bit / 64;
    uint64_t value = *p >> off;
    if (off + s->width > 64)
        value |= s->data[(bit + s->width - 1) / 64] << (64 - off);
    return value & th_mask(s->width);
}

static inline int th_seq_get(const ThSeq *s, size_t i, uint64_t *out)
{
    if (!s || !out || i >= s->len) return 0;
    *out = th_seq_at(s, i);
    return 1;
}

/* Only th_seq_store and th_seq_at assume valid indices and values. */
static inline void th_seq_store(ThSeq *s, size_t i, uint64_t value)
{
    size_t bit = i * s->width;
    unsigned off = bit % 64;
    uint64_t *p = s->data + bit / 64;
    if (i == s->len && !off) *p = 0;
    *p = th_put(*p, th_mask(s->width) << off, value << off);
    if (off + s->width > 64) {
        if (i == s->len) p[1] = 0;
        p[1] = th_put(p[1], th_mask(off + s->width - 64), value >> (64 - off));
    }
}

static inline int th_seq_set(ThSeq *s, size_t i, uint64_t value)
{
    if (!s || i >= s->len || value > th_mask(s->width)) return 0;
    th_seq_store(s, i, value);
    return 1;
}

static inline int th_append(ThSeq *s, uint64_t value)
{
    if (!s || s->len >= s->cap || value > th_mask(s->width)) return 0;
    th_seq_store(s, s->len, value);
    ++s->len;
    return 1;
}

/* The cursor names a gap. Start at zero for forward or len for reverse.
 * This also works when several elements have the same value. */
static inline int th_next(const ThSeq *s, size_t *cursor, uint64_t *out)
{
    if (!cursor || !th_seq_get(s, *cursor, out)) return 0;
    ++*cursor;
    return 1;
}

static inline int th_prev(const ThSeq *s, size_t *cursor, uint64_t *out)
{
    if (!cursor || !*cursor || !th_seq_get(s, *cursor - 1, out)) return 0;
    --*cursor;
    return 1;
}

/* Exact inner product of one-hot values at corresponding positions. */
static inline size_t th_seq_matches(const ThSeq *a, const ThSeq *b)
{
    size_t matches = 0;
    for (size_t i = 0; i < a->len && i < b->len; ++i)
        matches += th_seq_at(a, i) == th_seq_at(b, i);
    return matches;
}

/* The first matching position, or len if absent. */
static inline size_t th_seq_find(const ThSeq *s, uint64_t value)
{
    for (size_t i = 0; i < s->len; ++i)
        if (th_seq_at(s, i) == value) return i;
    return s->len;
}

static inline int th_set_add(ThSeq *s, uint64_t value)
{
    return s && (th_seq_find(s, value) < s->len || th_append(s, value));
}

static inline size_t th_set_overlap(const ThSeq *a, const ThSeq *b)
{
    size_t matches = 0;
    for (size_t i = 0; i < a->len; ++i)
        matches += th_seq_find(b, th_seq_at(a, i)) < b->len;
    return matches;
}

/* Use separate storage for the two columns. Dictionary entries stay
 * in insertion order. A failed insert changes neither column. */
static inline int th_dict_init(ThDict *d, uint64_t *keys, size_t kw, unsigned kb,
                              uint64_t *values, size_t vw, unsigned vb)
{
    ThDict t;
    if (!d || !th_seq_init(&t.keys, keys, kw, kb) ||
        !th_seq_init(&t.values, values, vw, vb)) return 0;
    *d = t;
    return 1;
}

static inline int th_insert(ThDict *d, uint64_t key, uint64_t value)
{
    if (!d || value > th_mask(d->values.width)) return 0;
    size_t i = th_seq_find(&d->keys, key);
    if (i < d->keys.len) return th_seq_set(&d->values, i, value);
    if (i >= d->values.cap || !th_append(&d->keys, key)) return 0;
    return th_append(&d->values, value);
}

static inline int th_lookup(const ThDict *d, uint64_t key, uint64_t *out)
{
    return d && th_seq_get(&d->values, th_seq_find(&d->keys, key), out);
}

static inline int th_item(const ThDict *d, size_t i, uint64_t *key, uint64_t *value)
{
    if (!d || !key || !value || i >= d->keys.len) return 0;
    *key = th_seq_at(&d->keys, i);
    *value = th_seq_at(&d->values, i);
    return 1;
}

#endif
