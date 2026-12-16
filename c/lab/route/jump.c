/* Hard attention over a shuffled tree, with and without a key index.
 * cc -std=c99 -O3 -march=native -I../.. jump.c ../../think.c -o jump
 * ./jump icons.txt
 */
#include "think.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <time.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr,"failed line %d: %s\n", __LINE__, #c); exit(1); } } while (0)
enum { REPS = 5, MAX_N = 1 << 20 };
enum { DENSE, INDEXED, MEMO };
typedef uint32_t U;
typedef struct { uint64_t links, settings; } Token;
typedef struct { U up, mask, value; } State;
typedef struct {
    U n, slots;
    Token *x;
    U *truth, *table, *path;
    State *a, *b;
} Run;

static void *space(size_t n, size_t bytes)
{
    void *p = calloc(n, bytes);
    CHECK(p);
    return p;
}

/* Permutation of 32-bit words. The same codebook is used for both roles. */
static U permute(U v)
{
    v ^= v >> 16;
    v *= UINT32_C(0x7feb352d);
    v ^= v >> 15;
    v *= UINT32_C(0x846ca68b);
    return v ^ (v >> 16);
}

static U id(U i) { return permute(i ^ UINT32_C(0x612eaf57)); }

/* The generator alone sees topological order. Resolve the truth bit by bit
 * here, then shuffle answers and input in lockstep. */
static U generate(Run *r, const U *parents, int chain, uint64_t seed)
{
    ThWorld w;
    th_init(&w);
    ThId row = th_subclass(&w, "Pair", TH_OBJECT);
    ThId lo = th_slots(&w, row, "Half", TH_BITS, 32, 2);
    CHECK(lo);
    U depth = 0;
    for (U i = 0; i < r->n; ++i) {
        U p = parents ? parents[i] : !i ? 0 : chain ? i-1 : (U)(th_random(&seed) % i);
        CHECK(i ? p < i : p == 0);
        r->path[i] = i ? r->path[p] + 1 : 0;
        if (r->path[i] > depth) depth = r->path[i];
        U mask = UINT32_MAX;
        if (i) {
            /* Override each of the lower 31 settings with probability 1/16.
             * The last one is inherited from the root all the way down. */
            for (int j = 0; j < 4; ++j) mask &= (U)th_random(&seed);
            mask &= UINT32_MAX >> 1;
        }
        U value = (U)th_random(&seed) & mask;
        U answer = 0;
        for (unsigned b = 0; b < 32; ++b) {
            U bit = UINT32_C(1) << b;
            answer |= ((mask & bit) ? value : r->truth[p]) & bit;
        }
        r->truth[i] = answer;
        CHECK(th_set64(&w, &r->x[i].links, lo, id(i)));
        CHECK(th_set64(&w, &r->x[i].links, lo+1, id(p)));
        CHECK(th_set64(&w, &r->x[i].settings, lo, mask));
        CHECK(th_set64(&w, &r->x[i].settings, lo+1, value));
    }
    for (U i = r->n-1; i; --i) {
        U j = (U)(th_random(&seed) % (i+1));
        Token a = r->x[i]; r->x[i] = r->x[j]; r->x[j] = a;
        U v = r->truth[i]; r->truth[i] = r->truth[j]; r->truth[j] = v;
    }
    return depth;
}

static U key(const Run *r, U i) { return (U)r->x[i].links; }

/* Resolve all logical addresses once. Repeated lookups can subsequently
 * use the shuffled row number as an exact alias for the key. */
static void prepare(Run *r, int method)
{
    U mask = r->slots - 1;
    if (method != DENSE) {
        memset(r->table, 0, r->slots * sizeof(U));
        for (U i = 0; i < r->n; ++i) {
            U slot = permute(key(r,i)) & mask;
            while (r->table[slot]) slot = (slot+1) & mask;
            r->table[slot] = i+1;
        }
    }
    for (U i = 0; i < r->n; ++i) {
        U q = (U)(r->x[i].links >> 32);
        if (method != DENSE) {
            U slot = permute(q) & mask;
            while (r->table[slot] && key(r,r->table[slot]-1) != q)
                slot = (slot+1) & mask;
            CHECK(r->table[slot]);
            q = r->table[slot]-1;
        }
        uint64_t s = r->x[i].settings;
        r->a[i] = (State){q, (U)s, (U)(s >> 32)};
    }
}

/* Maximize the bipolar dot product 32 - 2*popcount(q XOR k).
 * Score every pair, even when an exact match is found early. */
static U attend(const Run *r, U q)
{
    U best = 0, distance = 33;
    for (U j = 0; j < r->n; ++j) {
        U d = th_pop(q ^ key(r,j));
        if (d < distance) { best = j; distance = d; }
    }
    return best;
}

/* One synchronous layer doubles the length of each summarized path. */
static U jump(Run *r, int dense, U limit)
{
    U rounds = 0, unresolved = r->n;
    while (unresolved && rounds < limit) {
        unresolved = 0;
        for (U i = 0; i < r->n; ++i) {
            State x = r->a[i];
            State y = r->a[dense ? attend(r,x.up) : x.up];
            U mask = x.mask | y.mask;
            U value = (U)th_put(y.value, x.mask, x.value);
            r->b[i] = (State){y.up,mask,value};
            unresolved += mask != UINT32_MAX;
        }
        State *old = r->a; r->a = r->b; r->b = old;
        ++rounds;
    }
    return rounds;
}

/* Strong scalar baseline. Trace each unresolved path once and fill the
 * ancestors first, so even a chain needs only O(N) work. */
static void memo(Run *r)
{
    for (U i = 0; i < r->n; ++i) {
        U j = i, len = 0;
        while (r->a[j].mask != UINT32_MAX) {
            r->path[len++] = j;
            j = r->a[j].up;
        }
        U v = r->a[j].value;
        while (len) {
            State *x = &r->a[r->path[--len]];
            x->value = v = (v & ~x->mask) | x->value;
            x->mask = UINT32_MAX;
        }
    }
}

static uint64_t median_us(clock_t a[REPS])
{
    for (int i = 0; i < REPS; ++i)
        for (int j = i+1; j < REPS; ++j)
            if (a[j] < a[i]) { clock_t t = a[i]; a[i] = a[j]; a[j] = t; }
    return (uint64_t)a[REPS/2] * 1000000 / CLOCKS_PER_SEC;
}

static void measure(Run *r, const char *tree, U depth, int method, U limit)
{
    clock_t setup[REPS], total[REPS];
    U rounds = 0, exact = 0;
    uint64_t missing = 0;
    for (int trial = -1; trial < REPS; ++trial) {
        clock_t start = clock();
        prepare(r,method);
        clock_t ready = clock();
        if (method == MEMO) memo(r);
        else rounds = jump(r,method == DENSE,limit);
        clock_t end = clock();
        if (trial >= 0) {
            setup[trial] = ready-start;
            total[trial] = end-start;
        }
        exact = 0;
        missing = 0;
        for (U i = 0; i < r->n; ++i) {
            State x = r->a[i];
            CHECK(((x.value ^ r->truth[i]) & x.mask) == 0);
            exact += x.mask == UINT32_MAX;
            missing += th_pop(~x.mask);
        }
        if (limit == 32) CHECK(exact == r->n);
    }
    const char *name = method == MEMO ? "memo" : method == DENSE ? "dense" :
                       limit == 32 ? "indexed" : "truncated";
    uint64_t work = (uint64_t)r->n * (method == MEMO ? sizeof(State)+sizeof(U) : 2*sizeof(State));
    if (method != DENSE) work += r->slots * sizeof(U);
    printf("%s,%u,%u,%s,%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
           tree,r->n,depth,name,rounds,exact,missing,median_us(setup),median_us(total),work);
}

static void run(const char *tree, U n, const U *parents, int chain)
{
    CHECK(n && n <= MAX_N);
    Run r = { .n = n, .slots = 2 };
    while (r.slots < 2*n) r.slots *= 2;
    r.x = space(n,sizeof(Token));
    r.truth = space(n,sizeof(U));
    r.table = space(r.slots,sizeof(U));
    r.path = space(n,sizeof(U));
    r.a = space(n,sizeof(State));
    r.b = space(n,sizeof(State));
    U depth = generate(&r,parents,chain,20261216 + n);
    measure(&r,tree,depth,INDEXED,1);
    measure(&r,tree,depth,INDEXED,3);
    if (n <= 4096) measure(&r,tree,depth,DENSE,32);
    measure(&r,tree,depth,INDEXED,32);
    measure(&r,tree,depth,MEMO,32);
    free(r.x); free(r.truth); free(r.table); free(r.path); free(r.a); free(r.b);
}

int main(int argc, char **argv)
{
    puts("tree,n,depth,method,layers,exact_rows,missing_bits,setup_us,total_us,scratch_bytes");
    run("small",2048,NULL,0);
    if (argc > 1) {
        FILE *fp = fopen(argv[1],"r");
        CHECK(fp);
        U *p = space(MAX_N,sizeof(U)), n = 0, v;
        int rc;
        while ((rc = fscanf(fp,"%" SCNu32,&v)) == 1) {
            CHECK(n < MAX_N);
            p[n++] = v;
        }
        CHECK(rc == EOF && !ferror(fp));
        fclose(fp);
        run("icons",n,p,0);
        free(p);
    }
    run("chain",65536,NULL,1);
    run("million",MAX_N,NULL,0);
    return 0;
}
