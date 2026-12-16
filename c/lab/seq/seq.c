#include "seq.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#define D 4096u
typedef uint32_t U;
typedef uint64_t L;

/* Each node is also a nonzero coordinate of its prefix's Next vector.
 * Root index 0 doubles as the null link. No probabilities are stored. */
typedef struct {
    U prefix, first, link, count, distinct;
    Token value;
    uint8_t level;
} Row;
struct Seq {
    U vocab, n, size, order, events;
    U discount[SEQ_HISTORY+2][4];
    Row *rows;
    U *table;
};

Phrase phrase(const Token *x, size_t n)
{
    Phrase p = {{0},0};
    if (n>SEQ_HISTORY) { x+=n-SEQ_HISTORY; n=SEQ_HISTORY; }
    if (n) memcpy(p.token,x,n*sizeof(Token));
    p.n=(U)n;
    return p;
}
Phrase join(Phrase a, Phrase b)
{
    assert(a.n<=SEQ_HISTORY && b.n<=SEQ_HISTORY);
    Token x[2*SEQ_HISTORY];
    memcpy(x,a.token,a.n*sizeof(Token));
    memcpy(x+a.n,b.token,b.n*sizeof(Token));
    return phrase(x,a.n+b.n);
}
static void *space(size_t n, size_t bytes)
{
    void *p=calloc(n,bytes);
    if (!p) abort();
    return p;
}
static U slot(const Seq *m, U prefix, Token t)
{
    L seed=((L)prefix<<16)|t;
    U mask=m->size*2-1, i=(U)th_random(&seed)&mask;
    for (;;) {
        U id=m->table[i];
        if (!id || (m->rows[id].prefix==prefix && m->rows[id].value==t)) return i;
        i=(i+1)&mask;
    }
}
static void reserve(Seq *m, U size)
{
    Row *old=m->rows;
    m->rows=space(size,sizeof(Row));
    if (old) memcpy(m->rows,old,m->n*sizeof(Row));
    free(old);
    free(m->table);
    m->size=size;
    m->table=space(size*2,sizeof(U));
    for (U i=1;i<m->n;++i)
        m->table[slot(m,m->rows[i].prefix,m->rows[i].value)]=i;
}
Seq *seq_new(unsigned vocab, unsigned order)
{
    if (!vocab || vocab>65535 || order<2 || order>SEQ_HISTORY+1) return NULL;
    Seq *m=space(1,sizeof(*m));
    m->order=order;
    m->vocab=vocab;
    reserve(m,256);
    m->n=1;
    for (U i=2;i<=order;++i)
        for (U j=1;j<=3;++j) m->discount[i][j]=3*D/4;
    return m;
}
void seq_free(Seq *m)
{
    if (m) { free(m->rows); free(m->table); free(m); }
}
size_t seq_bytes(const Seq *m)
{
    return sizeof(*m)+(size_t)m->size*(sizeof(Row)+2*sizeof(U));
}
unsigned seq_rows(const Seq *m) { return m->n; }

static U intern(Seq *m, U parent, Token t)
{
    assert(t<m->vocab);
    if (m->n>=m->size) reserve(m,m->size*2);
    U *e=&m->table[slot(m,parent,t)];
    if (!*e) {
        *e=m->n++;
        Row *r=&m->rows[*e];
        r->prefix=parent;
        r->level=m->rows[parent].level+1;
        r->value=t;
        r->link=m->rows[parent].first;
        m->rows[parent].first=*e;
    }
    return *e;
}
void observe(Seq *m, Phrase s, Token next)
{
    assert(s.n<=SEQ_HISTORY && m->events<(1u<<24));
    ++m->events;
    U shorter=0;
    for (U k=0;k<m->order && k<=s.n;++k) {
        U p=0;
        for (U i=s.n-k;i<s.n;++i) p=intern(m,p,s.token[i]);
        U longer=intern(m,p,next);
        /* Only the first sighting of (a, tail, next) contributes a new
         * left context to (tail, next). Repetitions still affect counts. */
        if (m->rows[longer].count++==0 && k) ++m->rows[shorter].distinct;
        shorter=longer;
    }
}
static U lookup(const Seq *m, Phrase s, U k)
{
    U p=0;
    for (U i=s.n-k;i<s.n;++i) {
        p=m->table[slot(m,p,s.token[i])];
        if (!p) break;
    }
    return p;
}
unsigned evidence(const Seq *m, Phrase s, Token next)
{
    if (s.n>=m->order) return 0;
    U p=lookup(m,s,s.n);
    if (!p && s.n) return 0;
    U i=m->table[slot(m,p,next)];
    return i ? m->rows[i].count : 0;
}
static U freq(const Seq *m, const Row *r)
{
    return (r->level==m->order || !r->distinct) ? r->count : r->distinct;
}
void calibrate(Seq *m)
{
    U bins[SEQ_HISTORY+2][5]={{0}};
    for (U i=1;i<m->n;++i) {
        Row *r=&m->rows[i];
        U n=freq(m,r);
        if (n && n<=4) ++bins[r->level][n];
    }
    for (U i=2;i<=m->order;++i) {
        U *h=bins[i];
        U y=h[1]? (L)D*h[1]/(h[1]+2*h[2]):0;
        for (U j=1;j<=3;++j) {
            U d=h[j] ? (L)(j+1)*y*h[j+1]/h[j]:0;
            m->discount[i][j]=d && d<j*D ? j*D-d : 3*D/4;
        }
    }
}
uint64_t predict(const Seq *m, Phrase s, unsigned cap, U *out)
{
    assert(s.n<=SEQ_HISTORY);
    const Row *r=m->rows;
    L sum=1;
    for (U i=r[0].first;i;i=r[i].link) sum+=freq(m,&r[i]);
    for (U i=0;i<m->vocab;++i) out[i]=(U)(SEQ_SCALE/(sum*m->vocab));
    for (U i=r[0].first;i;i=r[i].link)
        out[r[i].value]+=(U)(((L)SEQ_SCALE*freq(m,&r[i]))/sum);
    for (U k=1;k<m->order && k<=s.n && k<=cap;++k) {
        U p=lookup(m,s,k);
        if (!p) continue;
        const U *discount=m->discount[k+1];
        L total=0, back=0;
        for (U i=r[p].first;i;i=r[i].link) {
            U n=freq(m,&r[i]);
            total+=(L)n*D;
            back+=discount[n>3?3:n];
        }
        if (!total) continue;
        U a=(U)((back*65536+total/2)/total);
        for (U j=0;j<m->vocab;++j) out[j]=(U)(((L)out[j]*a+32768)>>16);
        for (U i=r[p].first;i;i=r[i].link) {
            U n=freq(m,&r[i]);
            L mass=(L)n*D-discount[n>3?3:n];
            /* At most 2^24 observations and a positive discount fit in Q28. */
            out[r[i].value]+=(U)((mass*SEQ_SCALE)/total);
        }
    }
    L z=0;
    for (U i=0;i<m->vocab;++i) {
        if (!out[i]) out[i]=1;
        z+=out[i];
    }
    return z;
}
