/* Integer MQAR experiment. See README.md for protocol and caveats. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <time.h>
#include "../../bits.h"

#ifndef REPEATS
#define REPEATS 5
#endif
enum { VOCAB = 8192, MAXLEN = 512, CASES = 3000, NBUCKET = 1024 };
typedef uint16_t Token;
static Token input[CASES][MAXLEN], target[CASES][MAXLEN], output[CASES][MAXLEN];
static uint64_t query[VOCAB], key[VOCAB];
static uint64_t seed;

static uint64_t below(uint64_t bound)
{
    uint64_t r;
    do r = th_random(&seed); while (r < (0 - bound) % bound);
    return r % bound;
}

/* The relative weight of one-based gap rank i is i^(-0.99).
 * Approximate the hundredth root of i by integer bisection in Q26.
 * Only used to generate examples. Intermediates fit in 64 bits here. */
static uint64_t weight(unsigned i)
{
    const uint64_t one = UINT64_C(1) << 26;
    uint64_t lo = one, hi = one + one/8;
    while (hi > lo + 1) {
        uint64_t mid = (lo + hi)/2, x = one;
        for (unsigned j = 0; j < 100 && x <= i * one; ++j)
            x = x * mid / one;
        if (x <= i * one) lo = mid;
        else hi = mid;
    }
    return (lo << 16) / i;
}

static void generate(unsigned len, unsigned pairs, int noise)
{
    assert(len <= MAXLEN && 4 * pairs <= len);
    unsigned slots = len/2 - pairs;
    uint64_t weights[MAXLEN/2], sum = 0;
    for (unsigned i = 0; i < slots; ++i) sum += weights[i] = weight(i+1);
    seed = 12345 + len;
    uint64_t filler = 76543;
    for (unsigned r = 0; r < CASES; ++r) {
        Token *x = input[r], *y = target[r];
        for (unsigned i = 0; i < len; ++i) {
            x[i] = noise ? th_random(&filler) % VOCAB : 0;
            y[i] = 0; /* value labels are always nonzero */
        }
        for (unsigned i = 0; i < 2*pairs; ++i) {
            unsigned j;
            do {
                x[i] = i%2 ? VOCAB/2 + below(VOCAB/2) : 1 + below(VOCAB/2-1);
                for (j = i%2; j < i && x[j] != x[i]; j += 2) {}
            } while (j != i);
        }
        uint64_t left = sum;
        for (unsigned i = 0; i < pairs; ++i) {
            uint64_t ticket = below(left);
            unsigned j = 0;
            for (;; ++j) {
                unsigned t = 2*(pairs+j);
                if (y[t]) continue;
                if (ticket < weights[j]) {
                    left -= weights[j];
                    x[t] = x[2*i];
                    y[t] = x[2*i+1];
                    break;
                }
                ticket -= weights[j];
            }
        }
    }
}

/* Every adjacent bigram (x[j], x[j+1]) is eligible once observed.
 * No pair count, query positions, training labels or role masks.
 * Minimize Hamming distance = maximize bipolar dot product.
 * Break ties toward the first occurrence unless testing recency. */
static void attend(const Token *x, Token *out, unsigned n, int recent)
{
    uint64_t keys[MAXLEN];
    for (unsigned t = 0; t < n; ++t) {
        keys[t] = key[x[t]];
        uint64_t q = query[x[t]];
        unsigned best = 65;
        Token answer = 0;
        for (unsigned j = 0; j+1 < t; ++j) {
            unsigned d = th_pop(q ^ keys[j]);
            if (d < best || (recent && d == best)) {
                best = d;
                answer = x[j+1];
            }
        }
        out[t] = answer;
    }
}

/* Same earliest exact match using open addressing. The position plus
 * one doubles as the location of the answer, leaving zero for empty. */
static unsigned bucket(const Token *x, const Token *tab, Token k)
{
    unsigned h = ((uint32_t)k * UINT32_C(2654435769)) >> 22;
    while (tab[h] && x[tab[h]-1] != k) h = (h+1) & (NBUCKET-1);
    return h;
}

static void indexed(const Token *x, Token *out, unsigned n, int unused)
{
    (void)unused;
    Token tab[NBUCKET] = {0};
    for (unsigned t = 0; t < n; ++t) {
        if (t >= 2) {
            unsigned h = bucket(x,tab,x[t-2]);
            if (!tab[h]) tab[h] = t-1;
        }
        Token pos = tab[bucket(x,tab,x[t])];
        out[t] = pos ? x[pos] : 0;
    }
}

static uint64_t now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t)) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + t.tv_nsec;
}

typedef void (*Predict)(const Token *,Token *,unsigned,int);

static unsigned run(unsigned n, unsigned pairs, int noise, const char *name,
                    Predict fn, int bits, int untied, int latest)
{
    uint64_t state = 42;
    for (unsigned i = 0; i < VOCAB; ++i) {
        key[i] = bits > 0 ? th_random(&state) & th_mask(bits) : i;
        query[i] = untied ? th_random(&state) : key[i];
    }
    if (bits == -1) {
        for (unsigned i = VOCAB-1; i; --i) {
            unsigned j = (unsigned)below(i+1);
            uint64_t old = key[j];
            key[j] = query[j] = key[i];
            key[i] = query[i] = old;
        }
    }
    uint64_t elapsed[REPEATS];
    for (unsigned rep = 0; rep < REPEATS; ++rep) {
        uint64_t t = now();
        for (unsigned r = 0; r < CASES; ++r) fn(input[r],output[r],n,latest);
        uint64_t dt = now() - t;
        unsigned i = rep;
        while (i && elapsed[i-1] > dt) { elapsed[i] = elapsed[i-1]; --i; }
        elapsed[i] = dt;
    }
    uint64_t ns = elapsed[REPEATS/2];
    unsigned hit = 0, count = 0;
    for (unsigned r = 0; r < CASES; ++r) {
        for (unsigned j = 0; j < n; ++j) {
            if (!target[r][j]) continue;
            ++count;
            hit += target[r][j] == output[r][j];
        }
    }
    assert(count == pairs * CASES);
    unsigned bp = ((uint64_t)hit * 10000 + count/2) / count;
    printf("%u,%u,%d,%s,%u,%u,%u.%02u,%" PRIu64 "\n",n,pairs,noise,
           name,hit,count,bp/100,bp%100,ns);
    fflush(stdout);
    return count-hit;
}

int main(void)
{
    unsigned errors = 0;
    puts("length,pairs,noise,method,correct,queries,accuracy_pct,median_cpu_ns");
    for (unsigned n = 64; n <= 512; n *= 2) {
        unsigned pairs = n == 512 ? 64 : n/16;
        for (int noise = 0; noise <= (n == 512); ++noise) {
            generate(n,pairs,noise);
            errors += run(n,pairs,noise,"id13",attend,0,0,0);
            errors += run(n,pairs,noise,"hash",indexed,0,0,0);
            errors += run(n,pairs,noise,"shuffle13",attend,-1,0,0);
            run(n,pairs,noise,"shared8",attend,8,0,0);
            run(n,pairs,noise,"shared13",attend,13,0,0);
            run(n,pairs,noise,"shared64",attend,64,0,0);
            run(n,pairs,noise,"untied64",attend,64,1,0);
            if (noise) run(n,pairs,noise,"latest13",attend,0,0,1);
        }
    }
    return errors != 0;
}
