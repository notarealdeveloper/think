#include "seq.h"
#include "episode.h"
#include <assert.h>
#include <string.h>
#include <stdio.h>

static int equal(Phrase a, Phrase b)
{
    return a.n==b.n && !memcmp(a.token,b.token,a.n*sizeof(Token));
}
int main(void)
{
    enum { LIKE, MILK, IN, MY, COFFEE, TEA, V };
    Token text[]={LIKE,MILK,IN,MY,COFFEE};
    Token reverse[]={IN,MILK,LIKE,MY};
    Seq *m=seq_new(V,5);
    assert(m && !seq_new(V,1) && !seq_new(V,10));
    Phrase a=phrase(text,1),b=phrase(text+1,2),c=phrase(text+3,1);
    Phrase s=join(a,join(b,c));
    assert(equal(s,join(join(a,b),c)) && equal(s,phrase(text,4)));
    assert(!equal(s,phrase(reverse,4)));
    observe(m,s,COFFEE);
    assert(evidence(m,s,COFFEE)==1 && evidence(m,c,COFFEE)==1);
    assert(!evidence(m,phrase(reverse,4),COFFEE));
    observe(m,s,TEA);
    observe(m,s,COFFEE);
    assert(evidence(m,s,COFFEE)==2 && evidence(m,s,TEA)==1);
    uint32_t p[V],q[V];
    calibrate(m);
    uint64_t z=predict(m,s,8,p);
    assert(p[COFFEE]>p[TEA] && p[TEA]>p[IN] && p[IN]);
    uint64_t total=0;
    for(unsigned i=0;i<V;++i) total+=p[i];
    assert(total==z);
    predict(m,phrase(reverse,4),8,p);
    predict(m,c,8,q);
    assert(!memcmp(p,q,sizeof(p)));
    seq_free(m);
    /* Exhaustively compare streaming writes to brute-force substring counts. */
    Token x[700];
    uint64_t seed=41;
    m=seq_new(V,9);
    for (unsigned i=0;i<700;++i) {
        x[i]=th_random(&seed)%V;
        observe(m,phrase(x,i),x[i]);
    }
    assert(seq_rows(m)>1024);
    calibrate(m);
    for(unsigned i=9;i<700;i+=17) {
        Phrase u=join(phrase(x,5),join(phrase(x+5,2),phrase(x+7,i-7)));
        assert(equal(u,phrase(x,i)));
        for(unsigned n=0;n<=8;++n) {
            Phrase f=phrase(x+i-n,n);
            unsigned counts[V]={0};
            for(unsigned j=n;j<700;++j)
                if (!memcmp(f.token,x+j-n,n*sizeof(Token))) ++counts[x[j]];
            for(unsigned j=0;j<V;++j) assert(evidence(m,f,j)==counts[j]);
        }
        uint64_t den=predict(m,u,8,p);
        assert(den>SEQ_SCALE-100000 && den<SEQ_SCALE+100000);
    }
    seq_free(m);
    /* The future is unavailable to the episodic reader. */
    Trace t[V],t2[V];
    Token h[]={LIKE,MILK,IN,MY,TEA,LIKE,MILK,IN,MY,COFFEE};
    trace(h,9,V,t);
    assert(t[TEA].distance==5 && t[TEA].match==4 && t[MY].count==2 && !t[COFFEE].count);
    h[9]=LIKE;
    trace(h,9,V,t2);
    assert(!memcmp(t,t2,sizeof(t)));
    puts("joins, observations, inheritance, rehash, normalization and causal traces passed");
}
