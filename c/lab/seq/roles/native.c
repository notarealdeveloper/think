/* Integer role model. cc -std=c99 -O3 native.c exchange.c ../seq.c -o native
 * ./native ../data/austen 2 --matrix */
#include "../seq.h"
#include "exchange.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <time.h>

typedef uint32_t U;
typedef uint64_t L;
enum { MAX_K = 192, NHEAD = 10, MAX_N = 1<<24 };
static const U sizes[NHEAD] = {64,128,48,80,96,112,144,160,176,192};

typedef struct { int *off, *key, *count; } Rows;
typedef struct { Seq *seq; uint8_t *role; U *prior; unsigned k; } Head;
typedef struct { Head head[NHEAD]; Rows lag[2]; unsigned n,v; size_t bytes; } Model;

#define CHECK(p) do { if (!(p)) {fprintf(stderr,"failed: %s at line %d\n", #p,__LINE__); exit(1);} } while(0)
static void *space(size_t n, size_t s)
{
    void *p=calloc(n,s); CHECK(p); return p;
}

#ifndef ROLE_LIBRARY
static FILE *openfile(const char *dir,const char *split,int write)
{
    char name[1024];
    int n=snprintf(name,sizeof(name),"%s/%s%s.bin",dir,write?"native_":"",split);
    CHECK(n>=0 && (size_t)n<sizeof(name));
    FILE *f=fopen(name,write?"wb":"rb");
    if (!f) {perror(name); exit(1);}
    return f;
}

static Token *readfile(const char *dir,const char *split,U *n)
{
    FILE *f=openfile(dir,split,0);
    CHECK(!fseek(f,0,SEEK_END));
    long len=ftell(f);
    CHECK(len>=4 && len<=2*MAX_N && !(len%2));
    rewind(f);
    *n=(U)len/2;
    Token *x=space(*n,sizeof(Token));
    CHECK(fread(x,sizeof(Token),*n,f)==*n);
    CHECK(!fclose(f));
    return x;
}

#endif

static int cmp(const void *a,const void *b)
{
    L x=*(const L*)a,y=*(const L*)b;
    return (x>y)-(x<y);
}

/* Row i is the sparse count of neighbors of word i. lag=0 includes
 * immediate neighbors in both directions, each in its own range. */
static Rows counts(const Token *x,U n,U v,U lag)
{
    U f=lag?v:2*v, size=lag?n-lag:2*(n-1);
    L *pairs=space(size,sizeof(L));
    if (!lag) for (U i=0;i+1<n;++i) {
        pairs[2*i]=(L)x[i]*f+x[i+1];
        pairs[2*i+1]=(L)x[i+1]*f+v+x[i];
    } else for (U i=0;i<size;++i) pairs[i]=(L)x[i]*f+x[i+lag];
    qsort(pairs,size,sizeof(L),cmp);
    U total=1;
    for (U i=1;i<size;++i) total+=pairs[i]!=pairs[i-1];
    Rows r={space(v+1,sizeof(int)),space(total,sizeof(int)),space(total,sizeof(int))};
    for (U i=0,j=0;i<size;++j) {
        L p=pairs[i];
        U start=i++;
        while(i<size && pairs[i]==p) ++i;
        r.key[j]=(int)(p%f); r.count[j]=(int)(i-start);
        ++r.off[p/f+1];
    }
    free(pairs);
    for (U w=1;w<=v;++w) r.off[w]+=r.off[w-1];
    return r;
}
static void release(Rows r)
{
    free(r.off); free(r.key); free(r.count);
}

static void train(Model *m,const Token *x,U n,U heads)
{
    U v=0;
    for (U i=0;i<n;++i) if (x[i]>=v) v=x[i]+1u;
    CHECK(v<=65535 && v>=2);
    m->n=heads; m->v=v; m->bytes=sizeof(*m);
    U *freq=space(v,sizeof(U));
    for (U i=0;i<n;++i) ++freq[x[i]];
    for (U w=0;w<v;++w) CHECK(freq[w]);
    Rows r=counts(x,n,v,0);
    Token *history=space(n,sizeof(Token));
    int *g=space(v,sizeof(int));
    for (U a=0;a<heads;++a) {
        Head *h=&m->head[a];
        U k=sizes[a];
        L seed=k+3;
        for (U w=0;w<v;++w) g[w]=(int)(th_random(&seed)%k);
        CHECK(exchange((int)v,(int)k,(int)(2*v),16,r.off,r.key,r.count,g)>=0);
        U total[MAX_K]={0}, remap[MAX_K]={0};
        for (U w=0;w<v;++w) total[g[w]]+=freq[w];
        h->k=0;
        for (U c=0;c<k;++c) if (total[c]) remap[c]=h->k++;
        h->role=space(v,1); h->prior=space(v,sizeof(U));
        for (U w=0;w<v;++w) {
            h->role[w]=(uint8_t)remap[g[w]];
            h->prior[w]=(U)(((L)freq[w]*SEQ_SCALE+total[g[w]]/2)/total[g[w]]);
        }
        h->seq=seq_new(h->k,5); CHECK(h->seq);
        for (U i=0;i<n;++i) {
            history[i]=h->role[x[i]];
            observe(h->seq,phrase(history,i),history[i]);
        }
        calibrate(h->seq);
        m->bytes+=seq_bytes(h->seq)+v*(sizeof(U)+1);
    }
    free(g);free(history);free(freq);release(r);
    for (U d=0;d<2;++d) {
        Rows s=m->lag[d]=counts(x,n,v,d+1);
        m->bytes+=sizeof(int)*(v+1+2*(size_t)s.off[v]);
    }
}

/* For a known cue, allocate part of each role's mass to observed
 * successors and leave the rest for the next cue or the unigram. */
static void emit(const Head *h,Rows r,Token cue,U a,U *q,U *out)
{
    U total[MAX_K]={0}, distinct[MAX_K]={0}, den[MAX_K];
    int i=r.off[cue],end=r.off[cue+1];
    for (int j=i;j<end;++j) {
        U c=h->role[r.key[j]];
        total[c]+=(U)r.count[j]; ++distinct[c];
    }
    for (U c=0;c<h->k;++c) den[c]=total[c]+a*(distinct[c]+1);
    for (int j=i;j<end;++j) {
        U w=(U)r.key[j],c=h->role[w];
        out[w]+=(U)(((L)q[c]*(U)r.count[j]+den[c]/2)/den[c]);
    }
    for (U c=0;c<h->k;++c) if (total[c])
        q[c]-=(U)(((L)q[c]*total[c]+den[c]/2)/den[c]);
}

static U next(const Model *m,Phrase p,U *out)
{
    memset(out,0,m->v*sizeof(U));
    for (U a=0;a<m->n;++a) {
        const Head *h=&m->head[a];
        Phrase roles=p;
        for (U j=0;j<p.n;++j) roles.token[j]=h->role[p.token[j]];
        U q[MAX_K];
        L den=predict(h->seq,roles,8,q);
        for (U c=0;c<h->k;++c) q[c]=(U)(((L)q[c]*SEQ_SCALE+den/2)/den);
        if (p.n) emit(h,m->lag[0],p.token[p.n-1],2,q,out);
        if (p.n>1) emit(h,m->lag[1],p.token[p.n-2],6,q,out);
        for (U w=0;w<m->v;++w)
            out[w]+=(U)(((L)q[h->role[w]]*h->prior[w]+SEQ_SCALE/2)/SEQ_SCALE);
    }
    L z=0;
    for (U w=0;w<m->v;++w) {
        out[w]=(out[w]+m->n/2)/m->n;
        if (!out[w]) out[w]=1;
        z+=out[w];
    }
    CHECK(z+4*m->v+MAX_K>=SEQ_SCALE && z<=SEQ_SCALE+4*m->v+MAX_K);
    return (U)z;
}

static void release_model(Model *m)
{
    for (U a=0;a<m->n;++a) {
        Head *h=&m->head[a];
        seq_free(h->seq);free(h->role);free(h->prior);
    }
    release(m->lag[0]); release(m->lag[1]);
}

#ifndef ROLE_LIBRARY
static L elapsed(clock_t start)
{
    return (L)(clock()-start)*1000000/CLOCKS_PER_SEC;
}
static void score(const Model *m,const char *dir,const char *split,int save)
{
    U n,hit=0;
    Token *x=readfile(dir,split,&n);
    U *out=space(m->v,sizeof(U));
    FILE *f=save?openfile(dir,split,1):NULL;
    L bits=0;
    clock_t start=clock();
    for (U i=1;i<n;++i) {
        CHECK(x[i-1]<m->v);
        U z=next(m,phrase(x,i),out);
        U best=0;
        for (U j=1;j<m->v;++j) if (out[j]>out[best]) best=j;
        CHECK(x[i]<m->v);
        hit+=best==x[i];
        bits+=role_log(z)-role_log(out[x[i]]);
        if (f) CHECK(fwrite(out,sizeof(U),m->v,f)==m->v);
    }
    if (f) CHECK(!fclose(f));
    fprintf(stderr,"%s n=%u hits=%u mean_bits_Q16=%" PRIu64 " eval_cpu_us=%" PRIu64 "\n",
            split,n-1,hit,bits/(n-1),elapsed(start));
    free(x);free(out);
}

int main(int argc,char **argv)
{
    U endian=1,n;
    CHECK(*(unsigned char*)&endian==1);
    if (argc<2 || argc>4) {
        fputs("usage: native DATA_DIR [1..10 [--matrix]]\n",stderr);
        return 1;
    }
    int count=argc>=3?atoi(argv[2]):2;
    CHECK(count>=1 && count<=NHEAD && (argc<4 || !strcmp(argv[3],"--matrix")));
    Token *x=readfile(argv[1],"train",&n);
    Model m;
    clock_t start=clock();
    train(&m,x,n,(U)count);
    fprintf(stderr,"%s heads=%d V=%u bytes=%zu fit_cpu_us=%" PRIu64 "\n",
            argv[1],count,m.v,m.bytes,elapsed(start));
    free(x);
    score(&m,argv[1],"valid",argc==4);
    score(&m,argv[1],"test",argc==4);
    release_model(&m);
    return 0;
}
#endif
