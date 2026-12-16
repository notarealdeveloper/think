/* Recode an address without changing the value stored there. */
#include "../../bits.h"
#include <stddef.h>

static uint32_t spread[4][256];
static uint64_t rs[4][256];

/* GF(16) multiplication modulo x^4+x+1. An address gives the eight
 * coefficients of a degree <=7 polynomial. Evaluate it everywhere. */
static unsigned mul(unsigned a, unsigned b)
{
    unsigned c=0;
    for (; b; b>>=1) {
        if (b&1) c^=a;
        a<<=1;
        if (a&16) a^=19;
    }
    return c;
}

static uint64_t encode(uint32_t x)
{
    uint64_t word=0;
    for (unsigned v=0; v<16; ++v) {
        unsigned y=0;
        for (int i=7; i>=0; --i) y=mul(y,v)^((x>>(4*i))&15u);
        word |= (uint64_t)y << (4*v);
    }
    return word;
}

/* 32-dimensional version of th_basis. Compose parity-preserving
 * transvections. Linear maps can use four table lookups per token. */
int init_keys(uint64_t seed)
{
    uint32_t row[32];
    for (unsigned i=0; i<32; ++i) row[i]=UINT32_C(1)<<i;
    for (unsigned i=0; i<128; ++i) {
        uint32_t u=(uint32_t)th_random(&seed);
        u^=th_pop(u)&1;
        for (unsigned j=0; j<32; ++j) if(th_read(u,row[j])) row[j]^=u;
    }
    for (unsigned i=0; i<32; ++i)
        for (unsigned j=0; j<32; ++j)
            if(th_read(row[i],row[j])!=(i==j)) return 0;
    for (unsigned i=0; i<4; ++i)
        for (unsigned j=0; j<256; ++j) {
            uint32_t x=(uint32_t)j<<(8*i), y=0;
            for (unsigned k=0; k<32; ++k) if((x>>k)&1) y^=row[k];
            spread[i][j]=y;
            rs[i][j]=encode(x);
        }
    return 1;
}

void recode(size_t n,const uint32_t *ids,uint32_t *mixed,uint64_t *out)
{
    for (size_t i=0; i<n; ++i) {
        uint32_t x=ids[i], m=0;
        uint64_t r=0;
        for (unsigned j=0; j<4; ++j) {
            m^=spread[j][x&255]; r^=rs[j][x&255]; x>>=8;
        }
        mixed[i]=m; out[i]=r;
    }
}

/* Each nibble selects one of 16 orthogonal Walsh rows of length 16.
 * The virtual 256-dimensional bipolar dot divided by sqrt(256) is
 * exactly the number of equal nibbles. No floating point required. */
static unsigned logit(uint64_t q,uint64_t k)
{
    uint64_t a=q^k;
    return 16-th_pop((a|(a>>1)|(a>>2)|(a>>3)) & UINT64_C(0x1111111111111111));
}

void score_keys(size_t rows,size_t n,const uint64_t *x,const int64_t *y,uint8_t *scores)
{
    for (size_t i=0; i<rows; ++i) {
        uint64_t q=x[i*n+y[i]];
        for (size_t j=0; j<n; ++j) scores[i*n+j]=(uint8_t)logit(q,x[i*n+j]);
    }
}

#ifdef CHECK
#include <assert.h>
int main(void)
{
    uint64_t seed=77;
    assert(init_keys(seed));
    for (int i=0; i<100000; ++i) {
        uint32_t x=(uint32_t)th_random(&seed), y=(uint32_t)th_random(&seed), m;
        uint64_t r;
        recode(1,&x,&m,&r);
        assert(r==encode(x) && logit(r,r)==16);
        assert(x==y || logit(r,encode(y))<=7);
    }
    return 0;
}
#endif
