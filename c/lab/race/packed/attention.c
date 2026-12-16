/* Online memory with one key per past training event. No float operations. */
#define _POSIX_C_SOURCE 200809L
#include "../../../bits.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <time.h>

int encode(uint64_t *, const uint8_t *, size_t, int, uint64_t);
enum { SEEN=2420, V=3141, TRAIN=229, TEST=77, MAXLEN=512, CAP=12000, K=448, Q=20 };
typedef struct { unsigned len; uint16_t x[MAXLEN]; } Piece;
typedef struct { uint64_t x[3]; } Key;
typedef struct {
    uint64_t word[V];
    Key keys[CAP];
    uint16_t values[CAP], freq[V], ones[64];
    unsigned n, weights[K+1];
} Memory;
static Piece train[TRAIN], test[TEST];
static uint8_t pitches[4*V];
static uint64_t now(void)
{
    struct timespec t;
    int rc=clock_gettime(CLOCK_MONOTONIC,&t);
    assert(!rc);
    return (uint64_t)t.tv_sec*1000000000 + t.tv_nsec;
}
static unsigned number(void)
{
    unsigned x;
    int rc=scanf("%u",&x);
    assert(rc==1);
    return x;
}
static void load(Piece *pieces, unsigned n)
{
    unsigned count=number();
    assert(count==n);
    for (unsigned i=0;i<n;i++) {
        Piece *p=&pieces[i];
        p->len=number();
        assert(1<p->len && p->len<=MAXLEN);
        for (unsigned j=0;j<p->len;j++) {
            unsigned id=number();
            assert(id<V && (!j || id!=p->x[j-1]));
            p->x[j]=id;
        }
    }
}
/* Return log2(x) in Q20. Scale mantissa to [1,2) in Q31. */
static unsigned log2q(uint64_t x)
{
    assert(x);
    unsigned n=0;
    for (uint64_t t=x; t>>=1;) ++n;
    x=n>=31 ? x>>(n-31) : x<<(31-n);
    unsigned out=n<<Q;
    for (unsigned i=Q;i--;) {
        x=x*x>>31;
        if (x>>32) { x>>=1; out|=1u<<i; }
    }
    return out;
}
static Key key(const Memory *m,const Piece *p,unsigned t)
{
    Key k;
    for (unsigned i=0;i<3;i++) k.x[i]=m->word[p->x[t>i ? t-i : 0]];
    return k;
}
static void learn(Memory *m,const Piece *p)
{
    for (unsigned t=0;t+1<p->len;t++) {
        assert(m->n<CAP);
        Key k=key(m,p,t);
        unsigned next=p->x[t+1];
        m->keys[m->n]=k;
        m->values[m->n++]=next;
        ++m->freq[next];
        for (unsigned j=0;j<64;j++) m->ones[j]+=(k.x[0]>>j)&1u;
    }
}
/* Expected distance between two training inputs, sampled with replacement.
 * Weight of a key at mean distance at all three positions is 2^(-16). */
static void fit_kernel(Memory *m)
{
    uint64_t sum=0;
    for (unsigned j=0;j<64;j++) sum+=2ull*m->ones[j]*(m->n-m->ones[j]);
    assert(sum);
    for (unsigned d=0;d<=K;d++) {
        uint64_t q=16ull*256*d*m->n*m->n/(7*sum);
        /* Piecewise linear interpolation between successive powers of two. */
        m->weights[d]=(q>>8)>=24 ? 1 : ((512u-(q&255))<<15)>>(q>>8);
    }
}
static unsigned distance(Key x,Key y)
{
    return 4*th_pop(x.x[0]^y.x[0])+2*th_pop(x.x[1]^y.x[1])+th_pop(x.x[2]^y.x[2]);
}
typedef struct { uint64_t loss; unsigned n,hits; } Result;
static Result evaluate(const Memory *m,int mode)
{
    Result r={0};
    for (unsigned i=0;i<TEST;i++) {
        const Piece *p=&test[i];
        for (unsigned t=0;t+1<p->len;t++) {
            Key q=key(m,p,t);
            uint64_t votes[V]={0},mass=0;
            for (unsigned j=0;j<m->n;j++) {
                unsigned w=mode==4 ? (q.x[0]==m->keys[j].x[0]) :
                          m->weights[distance(q,m->keys[j])];
                votes[m->values[j]]+=w;
                mass+=w;
            }
            /* Mix eight parts attention with one part add-half unigram.
             * If no exact match in the bigram control, use only the prior. */
            unsigned best=0;
            uint64_t sum=0;
            for (unsigned j=0;j<V;j++) {
                votes[j]=votes[j]*8*(2*m->n+V)+(mass?mass:1)*(2*m->freq[j]+1);
                sum+=votes[j];
                if (votes[j]>votes[best]) best=j;
            }
            unsigned next=p->x[t+1];
            r.loss+=log2q(sum)-log2q(votes[next]);
            r.hits+=(best==next);
            ++r.n;
        }
    }
    assert(r.n==4152);
    return r;
}
static void run(unsigned mode,uint64_t seed)
{
    static const char *names[]={"random","think","roll","shuffled","bigram"};
    static Memory m;
    uint64_t start=now();
    m=(Memory){0};
    int ok=encode(m.word,pitches,V,(mode==3?1:mode==4?0:mode),seed);
    assert(ok);
    uint64_t init=now()-start;
    start=now();
    unsigned order[TRAIN];
    uint64_t shuffle=seed+98765;
    for (unsigned i=0;i<TRAIN;i++) {
        unsigned j=th_random(&shuffle)%(i+1);
        if (i!=j) order[i]=order[j];
        order[j]=i;
    }
    uint64_t fit=now()-start;
    start=now();
    if (mode==3) {
        uint64_t state=seed;
        for (unsigned i=V-1;i>0;i--) {
            unsigned base=i>=SEEN?SEEN:0;
            unsigned j=base+th_random(&state)%(i-base+1);
            uint64_t tmp=m.word[i]; m.word[i]=m.word[j]; m.word[j]=tmp;
        }
    }
    init+=now()-start;
    fit+=init;
    unsigned seen=0;
    const unsigned stops[]={1,4,16,64,TRAIN};
    for (unsigned s=0;s<sizeof stops/sizeof stops[0];s++) {
        start=now();
        while (seen<stops[s]) learn(&m,&train[order[seen++]]);
        if (mode!=4) fit_kernel(&m);
        fit+=now()-start;
        start=now();
        Result r=evaluate(&m,mode);
        uint64_t elapsed=now()-start;
        printf("%s,%u,%u,%u,%"PRIu64",%"PRIu64",%"PRIu64",%u,%u,%"PRIu64"\n",
               names[mode],(unsigned)seed,seen,m.n,init,fit,elapsed,r.n,r.hits,r.loss);
        fflush(stdout);
    }
    assert(m.n==11859);
}
int main(void)
{
    fprintf(stderr,"model bytes %zu\n",sizeof(Memory));
    unsigned count=number();
    assert(count==V);
    for (unsigned i=0;i<4*V;i++) {
        unsigned x=number();
        assert(!x || (x>=43 && x<=96));
        pitches[i]=x;
    }
    load(train,TRAIN);
    load(test,TEST);
    puts("mode,seed,pieces,writes,init_ns,fit_ns,test_ns,n,hits,total_bits_q20");
    for (unsigned i=0;i<5;i++)
        for (unsigned j=0;j<5;j++) run((i+j)%5,i+19);
    return 0;
}
