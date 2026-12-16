/* Integer interactive reader + benchmark. Uses only the split files.
 * CLI expects lower-case, space-separated tokens. Punctuation is a token. */
#define ROLE_LIBRARY
#include "roles/native.c"
#include "episode.h"
#include "../../think.h"

typedef struct {
    Model roles;
    Seq *literal;
    Rule rule;
    U *freq, *p, *raw;
    Trace *t;
    U v, stages;
    ThWorld world;
    ThId type, length, words;
} Reader;

static FILE *file(const char *dir,const char *name)
{
    char path[1024];
    int m=snprintf(path,sizeof(path),"%s/%s",dir,name);
    CHECK(m>0 && (size_t)m<sizeof(path));
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); exit(1); }
    return f;
}
static Token *read_ids(const char *dir,const char *name,U *n)
{
    FILE *f=file(dir,name);
    CHECK(!fseek(f,0,SEEK_END));
    long bytes=ftell(f);
    CHECK(bytes>=6 && bytes<=2*MAX_N && !(bytes%2));
    *n=(U)bytes/2;
    rewind(f);
    Token *x=space(*n,sizeof(*x));
    CHECK(fread(x,sizeof(*x),*n,f)==*n);
    fclose(f);
    return x;
}
static void init(Reader *r,const Token *x,U n,U heads)
{
    train(&r->roles,x,n,heads);
    U v=r->v=r->roles.v;
    r->freq=space(v,sizeof(U));
    r->p=space(v,sizeof(U));
    r->raw=space(v,sizeof(U));
    r->t=space(v,sizeof(Trace));
    r->literal=seq_new(v,5);
    CHECK(r->literal);
    for(U i=0;i<n;++i) {
        ++r->freq[x[i]];
        observe(r->literal,phrase(x,i),x[i]);
    }
    calibrate(r->literal);
    th_init(&r->world);
    r->type=th_subclass(&r->world,"Phrase",TH_OBJECT);
    r->length=th_field(&r->world,r->type,"Length",TH_ORD,SEQ_HISTORY);
    r->words=th_slots(&r->world,r->type,"Item",TH_CAT,16,SEQ_HISTORY);
    CHECK(r->type && r->length && r->words);
}
/* A transient think object. Its field order determines its lookup keys.
 * The potentially much longer episode stays outside the object. */
static Phrase read_phrase(Reader *r,const Token *x,U len)
{
    Phrase s=phrase(x,len);
    ThObj obj=th_new(&r->world,r->type,0);
    CHECK(th_set(&r->world,&obj,r->length,s.n));
    for(U j=0;j<s.n;++j) CHECK(th_set(&r->world,&obj,r->words+j,s.token[j]));
    L a;
    CHECK(th_get(&r->world,&obj,r->length,&a));
    Phrase out={{0},(U)a};
    for(U j=0;j<out.n;++j) {
        CHECK(th_get(&r->world,&obj,r->words+j,&a));
        out.token[j]=(Token)a;
    }
    return out;
}
static U query(Reader *r,const Token *x,U len)
{
    Phrase s=read_phrase(r,x,len);
    U v=r->v;
    L denA=predict(r->literal,s,8,r->raw),denB=next(&r->roles,s,r->p);
    /* Fixed mixture. No model selection or probability grid needed. */
    U wt=r->roles.n==2 ? 3 : 2;
    for (U j=0;j<v;++j) {
        L a=((L)r->raw[j]*SEQ_SCALE+denA/2)/denA;
        L b=((L)r->p[j]*SEQ_SCALE+denB/2)/denB;
        U w=(U)((wt*a+(6-wt)*b+3)/6);
        r->p[j]=w?w:1;
    }
    trace(x,len,v,r->t);
    correct(r->p,r->freq,r->t,v,&r->rule,r->stages);
    U z=0;
    for(U j=0;j<v;++j) z+=r->p[j];
    return z;
}
static void test(Reader *r,const Token *x,U n)
{
    U hits=0;
    L bits=0;
    for(U i=1;i<n;++i) {
        U z=query(r,x,i), best=0;
        for(U j=1;j<r->v;++j) if(r->p[j]>r->p[best]) best=j;
        hits+=best==x[i];
        bits+=role_log(z)-role_log(r->p[x[i]]);
    }
    printf("tokens=%u hits=%u bits_Q16=%" PRIu64 " ",n-1,hits,bits/(n-1));
}
static void chat(Reader *r,const char *dir)
{
    FILE *f=file(dir,"vocab.txt");
    char (*names)[512]=space(r->v,sizeof(*names));
    for(U j=0;j<r->v;++j) {
        CHECK(fgets(names[j],sizeof(*names),f));
        names[j][strcspn(names[j],"\n\r")]=0;
    }
    fclose(f);
    char line[8192];
    while(fgets(line,sizeof(line),stdin)) {
        Token x[4096];
        U n=0;
        for (char *w=strtok(line," \n\r\t");w;w=strtok(NULL," \n\r\t")) {
            U j=0;
            while(j<r->v && strcmp(names[j],w)) ++j;
            CHECK(n<4096);
            x[n++]=(Token)(j<r->v?j:0);
        }
        U z=query(r,x,n);
        printf("P(Next) in parts per million");
        for(U k=0;k<8 && k<r->v;++k) {
            U best=0;
            for(U j=1;j<r->v;++j) if(r->p[j]>r->p[best]) best=j;
            printf("   %s=%" PRIu64,names[best],(L)1000000*r->p[best]/z);
            r->p[best]=0;
        }
        puts(""); fflush(stdout);
    }
    free(names);
}
static L us(clock_t start) {return (L)(clock()-start)*1000000/CLOCKS_PER_SEC;}
int main(int argc,char **argv)
{
    if (argc<2 || argc>4) {
        fputs("usage: predict DATA_DIR [HEADS=2] [--test|--calibrate|--both]\n",stderr);
        return 1;
    }
    U heads=argc>=3?(U)atoi(argv[2]):2, n, le=1;
    CHECK(heads>=1 && heads<=NHEAD && *(unsigned char *)&le);
    const char *mode=argc>=4?argv[3]:"";
    int eval=!strcmp(mode,"--test") || !strcmp(mode,"--both");
    int adapt=!strcmp(mode,"--calibrate") || !strcmp(mode,"--both");
    CHECK(eval || adapt || !*mode);
    Reader r={0};
    Token *x=read_ids(argv[1],"train.bin",&n);
    clock_t tic=clock();
    init(&r,x,n,heads);
    free(x);
    printf("%s heads=%u fit_us=%" PRIu64 " live_bytes=%zu\n",argv[1],heads,us(tic),
           sizeof(r)-sizeof(Model)+r.roles.bytes+seq_bytes(r.literal)+r.v*(3*sizeof(U)+sizeof(Trace)));
    if (adapt) {
        x=read_ids(argv[1],"valid.bin",&n);
        for (U i=0;i<n;++i) CHECK(x[i]<r.v);
        tic=clock();
        for (U s=0;s<3;++s) {
            U priors[]={12,4,3};
            Ledger ledger={{0},{0}};
            for (U i=1;i<n;++i) {
                query(&r,x,i);
                tally(&ledger,r.p,r.freq,r.t,r.v,s,x[i]);
            }
            finish(&ledger,&r.rule,s,priors[s]);
            ++r.stages;
        }
        printf("calibration_us=%" PRIu64 "\n",us(tic));
        free(x);
    }
    if(eval) {
        x=read_ids(argv[1],"test.bin",&n);
        for (U i=0;i<n;++i) CHECK(x[i]<r.v);
        tic=clock(); test(&r,x,n);
        printf("predict_us=%" PRIu64 "\n",us(tic));
        free(x);
    } else chat(&r,argv[1]);
    release_model(&r.roles); seq_free(r.literal);
    free(r.t); free(r.freq); free(r.raw); free(r.p);
    return 0;
}
