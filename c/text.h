#ifndef THINK_TEXT_H
#define THINK_TEXT_H

#include <stddef.h>
#include <stdint.h>
#include "bits.h"

/* Twelve lowercase ASCII letters. Bit plane p occupies bits 12p..12p+11.
 * Each column encodes a=1 through z=26. Zero marks an empty slot. */
static inline char th_letter(uint64_t word, unsigned i)
{
    unsigned c = 0;
    if (i >= 12) return 0;
    for (unsigned p = 0; p < 5; ++p)
        c |= (unsigned)((word >> (i + p * 12)) & 1) << p;
    return c && c <= 26 ? (char)('a' + c - 1) : 0;
}

static inline int th_set_letter(uint64_t *word, unsigned i, char c)
{
    if (!word || i >= 12 || (c && (c < 'a' || c > 'z'))) return 0;
    unsigned code = c ? (unsigned)(c - 'a' + 1) : 0;
    uint64_t column = 0, mask = UINT64_C(0x0001001001001001) << i;
    for (unsigned p = 0; p < 5; ++p)
        column |= (uint64_t)((code >> p) & 1u) << (i + p * 12);
    *word = th_put(*word, mask, column);
    return 1;
}

static inline int th_word(const char *s, uint64_t *out)
{
    uint64_t w = 0;
    if (!s || !out) return 0;
    for (unsigned i = 0; s[i]; ++i)
        if (!th_set_letter(&w, i, s[i])) return 0;
    *out = w;
    return 1;
}

static inline uint64_t th_columns(uint64_t w)
{
    return (w | (w >> 12) | (w >> 24) | (w >> 36) | (w >> 48)) & 0xfff;
}

/* Codes 27..31 have both high bits set and at least 3 in the low bits. */
static inline int th_word_valid(uint64_t w)
{
    uint64_t bad = (w >> 48) & (w >> 36) & ((w >> 24) | ((w >> 12) & w));
    return !(w >> 60) && !(bad & 0xfff);
}

/* Exact positional one-hot dot product. Two empty slots earn no points. */
static inline unsigned th_matches(uint64_t a, uint64_t b)
{
    return th_pop(th_columns(a) & ~th_columns(a ^ b));
}

/* Arbitrary nonzero bytes, eight per word, low byte first. Each ThText
 * borrows its buffer. Positions count bytes, including within UTF-8. */
typedef struct { uint64_t *words; size_t len; } ThText;

static inline size_t th_text_size(size_t len)
{
    return len / 8 + (len % 8 != 0);
}

static inline char th_text_get(ThText t, size_t i)
{
    if (i >= t.len || !t.words) return 0;
    return (char)(uint8_t)(t.words[i / 8] >> (8 * (i % 8)));
}

static inline int th_text_set(ThText t, size_t i, char c)
{
    if (i >= t.len || !t.words || !c) return 0;
    unsigned shift = 8 * (i % 8);
    uint64_t *x = &t.words[i / 8];
    *x = th_put(*x, UINT64_C(255) << shift, (uint64_t)(uint8_t)c << shift);
    return 1;
}

/* Mark each nonzero byte's high bit. Masking first prevents carries. */
static inline uint64_t th_byte_marks(uint64_t x)
{
    const uint64_t m = UINT64_C(0x7f7f7f7f7f7f7f7f);
    return (((x & m) + m) | x) & ~m;
}

static inline size_t th_text_matches(ThText a, ThText b)
{
    if (!a.words || !b.words) return 0;
    size_t n = a.len < b.len ? a.len : b.len, count = 0;
    for (size_t i = 0; i < n / 8; ++i)
        count += 8 - th_pop(th_byte_marks(a.words[i] ^ b.words[i]));
    for (size_t i = n - n % 8; i < n; ++i)
        count += th_text_get(a, i) == th_text_get(b, i);
    return count;
}

static inline int th_spell(ThText t, char *dst, size_t cap)
{
    if (!dst || cap <= t.len || (!t.words && t.len)) return 0;
    for (size_t i = 0; i < t.len; ++i) dst[i] = th_text_get(t, i);
    dst[t.len] = 0;
    return 1;
}

/* Input and storage must be disjoint. Capacity counts uint64_t words. */
static inline int th_text_n(const char *s, size_t n, uint64_t *buf, size_t cap, ThText *out)
{
    if (!s || !out || (!buf && n) || th_text_size(n) > cap) return 0;
    for (size_t i = 0; i < n; ++i) {
        if (!s[i]) return 0;
        if (i % 8 == 0) buf[i / 8] = 0;
        buf[i / 8] |= (uint64_t)(uint8_t)s[i] << (8 * (i % 8));
    }
    *out = (ThText){buf, n};
    return 1;
}

static inline int th_text(const char *s, uint64_t *buf, size_t cap, ThText *out)
{
    size_t n = 0;
    if (!s) return 0;
    while (s[n]) ++n;
    return th_text_n(s, n, buf, cap, out);
}

static inline int th_word_char(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || (unsigned char)c >= 128;
}

/* Split on ASCII whitespace. Punctuation gets its own slot except for
 * apostrophes inside a word. Each token starts at a fresh word boundary.
 * On failure, count is zero and the caller's buffers may be partly filled. */
static inline int th_sentence(const char *s, uint64_t *buf, size_t cap,
                              ThText *tokens, size_t limit, size_t *count)
{
    if (!count) return 0;
    *count = 0;
    if (!s) return 0;
    size_t used = 0, n = 0;
    while (*s) {
        if (*s == ' ' || (*s >= '\t' && *s <= '\r')) { ++s; continue; }
        if (!buf || !tokens || n >= limit) return 0;
        size_t len = 1;
        if (th_word_char(*s)) {
            while (th_word_char(s[len]) ||
                   (s[len] == '\'' && th_word_char(s[len+1]))) ++len;
        }
        if (!th_text_n(s, len, buf + used, cap - used, &tokens[n])) return 0;
        used += th_text_size(len);
        ++n;
        s += len;
    }
    *count = n;
    return 1;
}

#endif
