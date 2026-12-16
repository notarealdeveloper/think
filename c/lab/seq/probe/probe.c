/* Can an observed continuation teach us about two never-paired words?
 * cc -O3 -std=c99 -Wall -Wextra probe.c -o probe && ./probe */
#include "../../../bits.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { WORDS=64, MARKS=8, V=WORDS+MARKS, K=8, GAP=64, TRIALS=20,
       MAXLEN=2*(MARKS+GAP+1)+1, CAP=1<<16 };
typedef uint8_t Token;
typedef struct { int n; Token t[MAXLEN]; } Prefix;
typedef struct { unsigned n[K]; } Hist;
typedef struct { uint32_t key; Hist h; } Slot;
typedef struct { uint64_t mask[2][K][2]; } Signature;

static int best(const Hist *h)
{
    int b=0;
    for (int i=1;i<K;i++) if (h->n[i]>h->n[b]) b=i;
    return b;
}
static unsigned count(const Hist *h)
{
    unsigned s=0;
    for (int i=0;i<K;i++) s+=h->n[i];
    return s;
}

/* The learner sees one prefix and one completion at a time. Test every
 * observed token m as a cue for the word x immediately following m. */
static Hist evidence[V][V][V], terminal[V], all;
static Slot suffix[CAP];
static Slot *slot(uint32_t key)
{
    unsigned h=(key*UINT32_C(2654435761))>>16;
    while (suffix[h].key && suffix[h].key!=key) h=(h+1)%CAP;
    return &suffix[h];
}
static uint32_t tail(const Prefix *p, int length)
{
    uint32_t k=0;
    for (int i=0;i<length;i++) k=(k<<8)+(p->t[p->n-1-i]+1);
    return k;
}
static void observe(const Prefix *p,int z)
{
    int y=p->t[p->n-1];
    all.n[z]++; terminal[y].n[z]++;
    for (int i=0;i+2<p->n;i++) evidence[p->t[i]][p->t[i+1]][y].n[z]++;
    for (int l=2;l<=4;l++) {
        uint32_t k=tail(p,l);
        Slot *s=slot(k);
        s->key=k; s->h.n[z]++;
    }
}
static int literal(const Prefix *p)
{
    for (int l=4;l>=2;l--) {
        Hist *h=&slot(tail(p,l))->h;
        if (count(h)) return best(h);
    }
    Hist *h=&terminal[p->t[p->n-1]];
    return best(count(h)?h:&all);
}
static int cue;
static Token group[V], root[V], own[V][V];
static Hist shared[V][V];
static int find(int x)
{
    while (root[x]!=x) x=root[x];
    return x;
}
static void learn(void)
{
    uint64_t a=0,b=1;
    for (int m=0;m<V;m++) {
        uint64_t same=0, pairs=0;
        for (int x=0;x<V;x++) for (int y=0;y<V;y++) {
            Hist *h=&evidence[m][x][y]; unsigned n=count(h);
            pairs+=n*(n-1);
            for (int z=0;z<K;z++) same+=h->n[z]*(h->n[z]-1);
        }
        if (pairs && (same*b>a*pairs || (same*b==a*pairs && pairs>b))) {
            a=same; b=pairs; cue=m;
        }
    }
    Signature sig[V]={0};
    for (int x=0;x<V;x++) {
        root[x]=x;
        for (int y=0;y<V;y++) {
            Hist *h=&evidence[cue][x][y];
            if (!count(h)) continue;
            int z=best(h);
            sig[x].mask[0][z][y>>6] |= UINT64_C(1)<<(y&63);
            sig[y].mask[1][z][x>>6] |= UINT64_C(1)<<(x&63);
        }
    }
    /* Two words are substitutable if they predict the same completions
     * with enough shared partners. Keep left and right roles distinct. */
    for (int x=0;x<V;x++) for (int y=0;y<x;y++) {
        unsigned matches=0, overlap=0;
        for (int r=0;r<2;r++) for (int i=0;i<2;i++) {
            uint64_t u=0,v=0;
            for (int z=0;z<K;z++) {
                uint64_t p=sig[x].mask[r][z][i], q=sig[y].mask[r][z][i];
                matches+=th_pop(p&q); u|=p; v|=q;
            }
            overlap+=th_pop(u&v);
        }
        if (matches>=5 && 3*matches>=2*overlap) root[find(x)]=find(y);
    }
    memset(shared,0,sizeof(shared)); memset(own,0,sizeof(own));
    for (int x=0;x<V;x++) group[x]=find(x);
    for (int x=0;x<V;x++) for (int y=0;y<V;y++) {
        Hist *h=&evidence[cue][x][y], *g=&shared[group[x]][group[y]];
        for (int z=0;z<K;z++) g->n[z]+=h->n[z];
    }
    for (int x=0;x<V;x++) for (int y=0;y<V;y++) {
        Hist *h=&evidence[cue][x][y], *g=&shared[group[x]][group[y]];
        if (count(h)>=2 && best(h)!=best(g)) own[x][y]=best(h)+1;
    }
}
static int first_arg(const Prefix *p)
{
    for (int i=p->n-3;i>=0;i--) if (p->t[i]==cue) return p->t[i+1];
    return p->t[p->n-2];
}
static int inherit(int x,int y)
{
    Hist *h=&shared[group[x]][group[y]];
    return best(count(h)?h:count(&terminal[y])?&terminal[y]:&all);
}
static int predict(int x,int y)
{
    return own[x][y]?own[x][y]-1:inherit(x,y);
}
static int copy_pair(int x,int y)
{
    Hist *h=&evidence[cue][x][y];
    return best(count(h)?h:count(&terminal[y])?&terminal[y]:&all);
}

/* Freeze to bytes. The first 2+2*V bytes are cue, number of types,
 * token->type and last-word fallback. Each type pair stores K uint16
 * completion counts. Each exception costs three more bytes. */
static Token model[2+2*V+V*V*(2*K+3)];
static unsigned freeze(Token *out)
{
    Token idx[V], key[V], n=0;
    memset(idx,255,sizeof(idx));
    out[0]=cue;
    for (int t=0;t<V;t++) {
        if (count(&terminal[t]) && idx[group[t]]==255) {
            key[n]=group[t]; idx[group[t]]=n++;
        }
        out[2+t]=idx[group[t]];
        out[2+V+t]=best(count(&terminal[t])?&terminal[t]:&all);
    }
    out[1]=n;
    unsigned len=2+2*V;
    for (int i=0;i<n;i++) for (int j=0;j<n;j++) for (int z=0;z<K;z++) {
        unsigned v=shared[key[i]][key[j]].n[z];
        assert(v<=65535);
        out[len++]=v&255; out[len++]=v>>8;
    }
    for (int i=0;i<V;i++) for (int j=0;j<V;j++) if (own[i][j]) {
        out[len++]=i; out[len++]=j; out[len++]=own[i][j]-1;
    }
    return len;
}

/* Positive integer weights for Next. Divide by their sum for probabilities. */
static Hist next(const Token *m,unsigned len,const Prefix *p)
{
    int x=p->t[p->n-2], y=p->t[p->n-1], n=m[1];
    for (int i=p->n-3;i>=0;i--) if (p->t[i]==m[0]) { x=p->t[i+1]; break; }
    Hist h;
    for (int z=0;z<K;z++) h.n[z]=1;
    for (unsigned i=2+2*V+2*K*n*n;i<len;i+=3)
        if (x==m[i] && y==m[i+1]) { h.n[m[i+2]]+=3; return h; }
    if (m[2+x]<n && m[2+y]<n) {
        int i=2+2*V+2*K*(m[2+x]*n+m[2+y]);
        for (int z=0;z<K;z++) h.n[z]+=m[i+2*z]+256*m[i+2*z+1];
    }
    if (count(&h)==K) h.n[m[2+V+y]]++;
    return h;
}

/* World generator and evaluation only. The functions above have no access
 * to these tables. Cue IDs, words and output IDs have no numeric semantics. */
static uint64_t seed;
static unsigned draw(unsigned n) { return th_random(&seed)%n; }
static void shuffle(Token *t,int n)
{
    while (n>1) {
        int j=draw(n);
        Token a=t[j]; t[j]=t[--n]; t[n]=a;
    }
}
static Token ids[V], klass[WORDS], target[WORDS][WORDS], idiom[WORDS][WORDS], split[WORDS][WORDS];
static void world(int trial)
{
    seed=19991+trial;
    Token rows[K],cols[K],answer[K];
    for (int i=0;i<V;i++) ids[i]=i;
    for (int i=0;i<WORDS;i++) klass[i]=i%K;
    for (int i=0;i<K;i++) rows[i]=cols[i]=answer[i]=i;
    shuffle(ids,V); shuffle(klass,WORDS);
    shuffle(rows,K); shuffle(cols,K); shuffle(answer,K);
    for (int i=0;i<WORDS;i++) for (int j=0;j<WORDS;j++) {
        int z=answer[(rows[klass[i]]+cols[klass[j]])%K];
        idiom[i][j]=draw(10)==0;
        if (idiom[i][j]) z=(z+1+draw(K-1))%K;
        target[i][j]=z;
        if (j<=i) split[i][j]=split[j][i]=draw(8);
    }
}
static Prefix sample(int i,int j,int gap)
{
    Prefix p={0};
    Token order[MARKS];
    for (int m=0;m<MARKS;m++) order[m]=m;
    shuffle(order,MARKS);
    for (int m=0;m<MARKS;m++) {
        p.t[p.n++]=ids[WORDS+order[m]];
        p.t[p.n++]=order[m]?ids[draw(WORDS)]:ids[i];
    }
    while (gap--) {
        p.t[p.n++]=ids[WORDS+1+draw(MARKS-1)];
        p.t[p.n++]=ids[draw(WORDS)];
    }
    p.t[p.n++]=ids[j];
    return p;
}
enum { LITERAL, COPY, SHUFFLE, SWAP, TYPE, FULL, EXTRA, METHODS };
enum { NEW, REVERSE, OLD_EXCEPTION, NEW_EXCEPTION, SETS };
typedef struct { unsigned n,hit[METHODS]; } Results;
static Results sets[SETS];
static void record(int id,int z,int predictions[METHODS])
{
    Results *r=sets+id;
    r->n++;
    for (int a=0;a<METHODS;a++) r->hit[a]+=predictions[a]==z;
}
static void run(int frac)
{
    unsigned total_bytes=0,max_bytes=0,cues=0,exact=0,training=0,overrides=0,true_own=0;
    memset(sets,0,sizeof(sets));
    for (int trial=0;trial<TRIALS;trial++) {
        world(trial);
        memset(evidence,0,sizeof(evidence)); memset(terminal,0,sizeof(terminal));
        memset(suffix,0,sizeof(suffix)); memset(&all,0,sizeof(all));
        for (int i=0;i<WORDS;i++) for (int j=0;j<WORDS;j++) if (split[i][j]<frac) {
            training++;
            for (int rep=0;rep<3;rep++) {
                Prefix p=sample(i,j,0);
                observe(&p,target[i][j]);
            }
        }
        learn();
        unsigned len=freeze(model);
        total_bytes+=len;
        if (len>max_bytes) max_bytes=len;
        cues+=cue==ids[WORDS];
        int ok=1;
        for (int i=0;i<WORDS;i++) for (int j=0;j<WORDS;j++) {
            if ((group[ids[i]]==group[ids[j]])!=(klass[i]==klass[j])) ok=0;
            if (own[ids[i]][ids[j]]) { overrides++; true_own+=idiom[i][j]; }
        }
        exact+=ok;
        Token remap[V]={0}, perm[WORDS];
        for (int i=0;i<WORDS;i++) perm[i]=ids[i];
        shuffle(perm,WORDS);
        for (int i=0;i<WORDS;i++) remap[ids[i]]=perm[i];
        for (int i=0;i<WORDS;i++) for (int j=0;j<WORDS;j++) {
            int seen=split[i][j]<frac, exc=idiom[i][j], z=target[i][j];
            if (seen&&!exc) continue;
            Prefix p=sample(i,j,GAP);
            int x=first_arg(&p), y=p.t[p.n-1], guess[METHODS]={
                literal(&p),copy_pair(x,y),inherit(remap[x],remap[y]),inherit(y,x),
                inherit(x,y),predict(x,y),0
            };
            Hist weights=next(model,len,&p);
            assert(best(&weights)==guess[FULL]);
            guess[FULL]=best(&weights);
            /* Same answer, but insert a second, misleading cue before y.
             * The learner has no training evidence about which one matters. */
            p.n+=2; p.t[p.n-3]=ids[WORDS]; p.t[p.n-2]=ids[draw(WORDS)]; p.t[p.n-1]=y;
            guess[EXTRA]=predict(first_arg(&p),y);
            record(seen?OLD_EXCEPTION:exc?NEW_EXCEPTION:NEW,z,guess);
            if (!seen&&!exc&&!idiom[j][i]&&target[j][i]!=z) record(REVERSE,z,guess);
        }
    }
    printf("train_eighths=%d worlds=%d pairs=%u cues=%u perfect_partitions=%u overrides=%u true_overrides=%u\n",
           frac,TRIALS,training,cues,exact,overrides,true_own);
    printf("total_bytes=%u max_bytes=%u\n",total_bytes,max_bytes);
    const char *names[]={"new_regular","reverse_sensitive","known_idiom","new_idiom"};
    puts("set trials suffix5 skip_copy shuffled swap types types_own duplicate_cue");
    for (int k=0;k<SETS;k++) {
        printf("%s %u",names[k],sets[k].n);
        for (int m=0;m<METHODS;m++) printf(" %u",sets[k].hit[m]);
        puts("");
    }
}
int main(void)
{
    for (int n=1;n<=4;n++) run(n);
    return 0;
}
