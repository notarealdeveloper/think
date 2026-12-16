/* Exact temporary word slots and membership pages. Compress them into
 * 64 simultaneous votes. Bit i of a base symbol is a sign, not a float. */
#include "../../think.h"
#include <string.h>

#define PAGE 16
#define MAX_IDS 8192
#define MAX_WORDS 64

static void vote(int *score, uint64_t sign)
{
    for (int i=0; i<64; ++i) score[i] += ((sign >> i)&1) ? 1 : -1;
}

static uint64_t position(uint64_t word, unsigned j)
{
    unsigned k = (j*17+1)%64;
    return k ? (word<<k)|(word>>(64-k)) : word;
}

/* ids: vocabulary first, then definition-only symbols. Offsets have n+1
 * entries. flags = 1 for Word[j], 2 for Contains[w], 3 for both. */
int definitions(uint64_t *out, unsigned n, unsigned nids, const uint32_t *offsets,
                const uint16_t *words, unsigned flags, uint64_t seed)
{
    uint64_t symbol[MAX_IDS];
    if (n>nids || nids>MAX_IDS || flags>3) return 0;
    for (unsigned i=0; i<nids; ++i) symbol[i]=th_random(&seed);
    memcpy(out,symbol,n*sizeof *out);
    if (!flags) return 1;
    ThWorld w;
    th_init(&w);
    ThId d=th_subclass(&w,"Definition",TH_OBJECT);
    ThId slot=th_slots(&w,d,"Word",TH_CAT,16,PAGE);
    if (!slot) return 0;
    for (unsigned i=0; i<n; ++i) {
        unsigned count=offsets[i+1]-offsets[i];
        if (count==0) continue;
        if (count>MAX_WORDS) return 0;
        ThObj part[MAX_WORDS/PAGE];
        uint64_t contains[MAX_IDS/64]={0};
        int score[64]={0};
        for (unsigned j=0; j<count; ++j) {
            unsigned id=words[offsets[i]+j];
            if (id>=nids) return 0;
            if (flags&1) {
                if (!(j%PAGE)) part[j/PAGE]=th_new(&w,d,0);
                if (!th_set(&w,&part[j/PAGE],slot+j%PAGE,id)) return 0;
            }
            if (flags&2) contains[id/64] |= UINT64_C(1)<<(id%64);
        }
        if (flags&1) for (unsigned j=0; j<count; ++j) {
            uint64_t id;
            if (!th_get(&w,&part[j/PAGE],slot+j%PAGE,&id)) return 0;
            vote(score,position(symbol[id],j));
        }
        if (flags&2) for (unsigned j=0; j<count; ++j) {
            unsigned id=words[offsets[i]+j];
            uint64_t bit=UINT64_C(1)<<(id%64);
            if (contains[id/64]&bit) {
                vote(score,symbol[id]);
                contains[id/64] ^= bit; /* One vote per distinct word. */
            }
        }
        /* Break exact ties using this headword's original random bits. */
        for (unsigned k=0;k<64;++k) {
            uint64_t b=UINT64_C(1)<<k;
            if (score[k]) out[i]=th_put(out[i],b,score[k]>0?b:0);
        }
    }
    return 1;
}
