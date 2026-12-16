#ifndef THINK_BITS_H
#define THINK_BITS_H

#include <stdint.h>

/* Select a hardware intrinsic when available. Otherwise count within
 * pairs, nibbles and bytes, then sum the byte counts without libgcc. */
static inline unsigned th_pop(uint64_t x)
{
#if !defined(TH_PORTABLE) && (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__POPCNT__) || defined(__ARM_NEON) || defined(__riscv_zbb))
    return (unsigned)__builtin_popcountll(x);
#else
    x -= (x >> 1) & UINT64_C(0x5555555555555555);
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    x += x >> 8;
    x += x >> 16;
    x += x >> 32;
    return (unsigned)x & 127u;
#endif
}

static inline uint64_t th_mask(unsigned n)
{
    return n >= 64 ? UINT64_MAX : (UINT64_C(1) << n) - 1;
}

/* Replace the masked coordinates with those of an aligned donor. */
static inline uint64_t th_put(uint64_t x, uint64_t mask, uint64_t donor)
{
    return x ^ ((x ^ donor) & mask);
}

/* Ordinary dot product when each bit represents a sign. */
static inline int th_dot(uint64_t x, uint64_t y)
{
    return 64 - 2 * (int)th_pop(x ^ y);
}

/* Bit j is parity(v & j). Any two different symbols differ in four bits. */
static inline uint8_t th_walsh(unsigned v)
{
    static const uint8_t code[8] = {0x00, 0xaa, 0xcc, 0x66, 0xf0, 0x5a, 0x3c, 0x96};
    return code[v & 7u];
}

static inline int th_unwalsh(uint8_t c)
{
    unsigned v = ((c >> 1) & 3u) | ((c >> 2) & 4u);
    return c == th_walsh(v) ? (int)v : -1;
}

/* Correct a single flipped bit. Reject words outside all radius-one balls. */
static inline int th_recover(uint8_t c)
{
    for (unsigned v = 0; v < 8; ++v)
        if (th_pop(c ^ th_walsh(v)) <= 1) return (int)v;
    return -1;
}

/* SplitMix64. The caller owns the state. */
static inline uint64_t th_random(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

/* GF(2) dot product. Orthonormal keys have odd weight and even overlap. */
static inline unsigned th_read(uint64_t x, uint64_t key)
{
    return th_pop(x & key) & 1u;
}

static inline uint64_t th_write(uint64_t x, uint64_t key, unsigned bit)
{
    uint64_t flip = th_read(x, key) ^ (bit & 1u);
    return x ^ (key & (UINT64_C(0) - flip));
}

/* Copy n logical coordinates. The caller supplies n orthonormal keys. */
static inline uint64_t th_copy(uint64_t x, const uint64_t *keys, unsigned n, uint64_t donor)
{
    uint64_t delta = x ^ donor;
    for (unsigned i = 0; i < n; ++i)
        x ^= keys[i] & (UINT64_C(0) - th_read(delta, keys[i]));
    return x;
}

/* Decode before comparing logical bits. Mixing changes Hamming distances. */
static inline uint64_t th_decode(uint64_t x, const uint64_t keys[64])
{
    uint64_t result = 0;
    for (unsigned i = 0; i < 64; ++i)
        result |= (uint64_t)th_read(x, keys[i]) << i;
    return result;
}

/* Start with the identity. Each even-weight u makes I + uu^T orthogonal
 * over GF(2), so all 64 rows remain orthonormal after every round. */
static inline void th_basis(uint64_t keys[64], uint64_t seed)
{
    for (unsigned i = 0; i < 64; ++i) keys[i] = UINT64_C(1) << i;
    for (unsigned round = 0; round < 128; ++round) {
        uint64_t u = th_random(&seed);
        u ^= th_pop(u) & 1u;
        for (unsigned i = 0; i < 64; ++i)
            if (th_read(keys[i], u)) keys[i] ^= u;
    }
}

#endif
