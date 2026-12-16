/* A calibration layer for ANY next-word distribution.
 * Fit counts on a separate split. The read never sees the target. */
#include "episode.h"
#include <assert.h>
#include <string.h>
#include <stdlib.h>
typedef uint32_t U;
typedef uint64_t L;
static U lg(U x)
{
#if defined(__GNUC__) || defined(__clang__)
    return x ? 31u-(U)__builtin_clz(x) : 0;
#else
    U k=0;
    while (x>>=1) ++k;
    return k;
#endif
}
static U min(U a,U b) { return a<b?a:b; }

/* t[y] records recency, multiplicity and the best contextual match
 * across all earlier occurrences of y. Caller supplies the prefix only. */
void trace(const Token *text, U n, U v, Trace *t)
{
    memset(t,0,sizeof(*t)*v);
    for (U d=1;d<=n && d<=WINDOW;++d) {
        U j=n-d;
        Trace *a=&t[text[j]];
        if (!a->count++) a->distance=(uint16_t)d;
        U k=0;
        while (k<j && k<SEQ_HISTORY && text[j-1-k]==text[n-1-k]) ++k;
        if (k>a->match) a->match=(uint16_t)k;
    }
}
/* Number of doublings is the coordinate. Zero has its own bin for trace. */
static U feature(U stage, U prob, U f, Trace a)
{
    U freq=min(lg(f),15), strength=min(lg(prob),28);
    if (stage==0) return freq*32+strength;
    if (stage==1) {
        U count=a.count?1+min(lg(a.count),6):0;
        U age=a.distance?min(lg(a.distance)/2,4):5;
        return (freq*8+count)*6+age;
    }
    return (min(a.match,4)*8+freq/2)*16+strength/2;
}
static L total(const U *p, U v)
{
    L z=0;
    for (U j=0;j<v;++j) z+=p[j];
    return z;
}
/* Multipliers are in units of 1/1024. Normalize back near 2^28 with
 * a shared integer reciprocal. Read actual probabilities as p[j]/sum(p). */
static void scale(U *p, U v, const U *idx, const U *g)
{
    L z=0;
    for (U j=0;j<v;++j) z+=((L)p[j]*g[idx[j]]+512)>>10;
    L inv=((L)SEQ_SCALE<<24)/(z?z:1);
    for (U j=0;j<v;++j) {
        L x=(((L)p[j]*g[idx[j]]+512)>>10);
        U q=(U)((x*inv)>>24);
        p[j]=q?q:1;
    }
}
static void stage_apply(U *p,const U *freq,const Trace *t,U v,
                        const Rule *rule,U s,U *idx)
{
    for (U j=0;j<v;++j) idx[j]=feature(s,p[j],freq[j],t[j]);
    scale(p,v,idx,rule->gain[s]);
}
void correct(U *p,const U *freq,const Trace *t,U v,const Rule *rule,U stages)
{
    assert(v && v<=65535 && stages<=3);
    U idx[v];
    for (U s=0;s<stages;++s) stage_apply(p,freq,t,v,rule,s,idx);
}
void tally(Ledger *l, const U *row, const U *freq, const Trace *tmp,
           U v, U s, Token target)
{
    L inv=((L)SEQ_SCALE<<24)/total(row,v);
    for (U j=0;j<v;++j) {
        U b=feature(s,row[j],freq[j],tmp[j]);
        l->mass[b]+=((L)row[j]*inv)>>24;
        l->hit[b]+=(j==target);
    }
}
void finish(const Ledger *l, Rule *rule, U s, U prior)
{
    for (U i=0;i<BINS;++i) {
        L num=(L)(l->hit[i]+prior)*SEQ_SCALE;
        L den=l->mass[i]+(L)prior*SEQ_SCALE;
        L gain=num*1024/den;
        rule->gain[s][i]=(U)(gain<128?128:gain>65536?65536:gain);
    }
}
/* Offline evaluation helper. Summation rather than an optimizer.
 * For bin b, estimate gain = (actual + prior)/(expected + prior).
 * Apply one stage in place before fitting the next. */
void batch(U *matrix,const Token *x,U n,U v,const U *freq,Rule *rule,
           U s,U learn,U prior)
{
    assert(v && v<=65535 && n && n<(1u<<24) && s<3);
    U idx[v];
    Ledger l={{0},{0}};
    Trace tmp[v];
    for (U i=1;i<n;++i) {
        U *row=matrix+(size_t)(i-1)*v;
        if (s) trace(x,i,v,tmp);
        else memset(tmp,0,sizeof(tmp));
        if (!learn) {
            stage_apply(row,freq,tmp,v,rule,s,idx);
            continue;
        }
        tally(&l,row,freq,tmp,v,s,x[i]);
    }
    if (learn) finish(&l,rule,s,prior);
}
