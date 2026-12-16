/* Packed dictionary memory. Batch construction, scoring and cleanup are integer C. */
#include "../../think.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t W;
typedef uint32_t Id;
enum { PAGE=8, PLANES=32 };

/* Write Word[j] literally. Page the slots, then compact their exact IDs
 * into a temporary read-only tape shared by the alternative encoders. */
int write_words(Id *dst,const Id *off,const Id *src,unsigned n)
{
    ThWorld types;
    th_init(&types);
    ThId cl=th_subclass(&types,"Definition",TH_OBJECT);
    ThId slot=th_slots(&types,cl,"Word",TH_CAT,32,PAGE);
    if (!slot || off[0]) return 0;
    for (Id h=0;h<n;h++) {
        if (off[h]>off[h+1]) return 0;
        for (Id i=off[h];i<off[h+1];) {
            ThObj page=th_new(&types,cl,0);
            unsigned len=off[h+1]-i;
            if (len>PAGE) len=PAGE;
            for (unsigned j=0;j<len;j++)
                if (!th_set(&types,&page,slot+j,src[i+j])) return 0;
            for (unsigned j=0;j<len;j++) {
                W id;
                if (!th_get(&types,&page,slot+j,&id)) return 0;
                dst[i+j]=(Id)id;
            }
            i+=len;
        }
    }
    return 1;
}

/* Every symbol gets an independent reproducible stream. Smaller widths
 * are exact prefixes of the same random tape. */
void random_words(W *out,Id rows,unsigned width,W seed)
{
    #pragma omp parallel for schedule(static)
    for (Id i=0;i<rows;i++) {
        W s=seed^(UINT64_C(0xd6e8feb86659fd93)*(i+1));
        for (unsigned j=0;j<width;j++) out[(size_t)i*width+j]=th_random(&s);
    }
}

/* One lane per bit. Add 64 simultaneous votes to a bit-sliced integer. */
static inline void count(W c[],W v)
{
    for (int j=0;v;j++) {
        W carry=c[j]&v;
        c[j]^=v;
        v=carry;
    }
}
static inline W at_least(const W c[],unsigned threshold,int bits)
{
    W ok=~(W)0;
    for (int j=0;j<bits;j++)
        ok=(threshold>>j)&1 ? ok&c[j] : ok|c[j];
    return ok;
}

/* ids and offsets are a ragged list for each object. Role j, if present,
 * is a random XOR mask. keep[i] adds votes for the input row itself.
 * Empty rows retain their input. Independent identity bits break ties. */
void bundle(W *out,const W *input,const W *identity,const W *role,
            const Id *off,const Id *ids,const Id *keep,Id n,unsigned width)
{
    #pragma omp parallel for schedule(dynamic,32)
    for (Id i=0;i<n;i++) {
        size_t base=(size_t)i*width;
        Id degree=off[i+1]-off[i], self=keep?keep[i]:0;
        if (!degree) {
            memcpy(out+base,input+base,width*sizeof(W));
            continue;
        }
        unsigned size=degree+self, tie=!(size&1), threshold=size/2+1;
        int bits=0;
        for (unsigned k=size+tie;k;k>>=1) ++bits;
        for (unsigned j=0;j<width;j++) {
            W c[PLANES];
            for (int k=0;k<bits;k++) c[k]=(self>>k)&1?input[base+j]:0;
            if (tie) count(c,identity[base+j]);
            for (Id p=0;p<degree;p++) {
                W value=input[(size_t)ids[off[i]+p]*width+j];
                if (role) value^=role[(size_t)p*width+j];
                count(c,value);
            }
            out[base+j]=at_least(c,threshold,bits);
        }
    }
}

void scores(const W *rows, const Id *left, const Id *right, int *out,Id n,unsigned width)
{
    #pragma omp parallel for schedule(static) if(n>20000)
    for (Id i=0;i<n;i++) {
        const W *a=rows+(size_t)left[i]*width,*b=rows+(size_t)right[i]*width;
        unsigned d=0;
        for (unsigned j=0;j<width;j++) d+=th_pop(a[j]^b[j]);
        out[i]=(int)(width*64-2*d);
    }
}

/* Rank the true answer among ALL symbol IDs. Include words without
 * definitions. A tie for first splits the credit. */
void cleanup(const W *rows,const W *identity,const W *role,
             const Id *query,const Id *slot,const Id *gold,
             Id *above,Id *tie,Id samples,Id vocab,unsigned width)
{
    #pragma omp parallel for schedule(dynamic,1)
    for (Id i=0;i<samples;i++) {
        W probe[512];
        assert(width<=512);
        unsigned d=0;
        for (unsigned j=0;j<width;j++) {
            probe[j]=rows[(size_t)query[i]*width+j]^role[(size_t)slot[i]*width+j];
            d+=th_pop(probe[j]^identity[(size_t)gold[i]*width+j]);
        }
        Id a=0,b=0;
        for (Id k=0;k<vocab;k++) {
            unsigned cost=0;
            for (unsigned j=0;j<width;j++) cost+=th_pop(probe[j]^identity[(size_t)k*width+j]);
            a+=(cost<d);
            b+=(cost==d);
        }
        above[i]=a; tie[i]=b;
    }
}

/* Center each bit against its actual share of votes over the graph.
 * Round the expected number of positive votes to the nearest half vote.
 * No labels, statistics from other datasets or floating-point thresholds. */
void center(W *out,const W *x,const W *identity,const Id *off,
            const Id *ids,const Id *keep,Id n,unsigned width)
{
    Id max=0;
    uint64_t total=0;
    for (Id i=0;i<n;i++) {
        Id size=off[i+1]-off[i]+keep[i];
        if (size>max) max=size;
        total+=size;
    }
    assert(max && max<2047);
    enum { P=12 };
    W *threshold=calloc((size_t)(max+1)*width*P,sizeof(W));
    assert(threshold);
    #pragma omp parallel for schedule(dynamic,8)
    for (unsigned j=0;j<width;j++) {
        uint32_t ones[64]={0};
        for (Id i=0;i<n;i++) {
            W raw=x[(size_t)i*width+j];
            Id size=off[i+1]-off[i]+keep[i];
            for (unsigned k=0;k<64;k++) ones[k]+=size*((raw>>k)&1);
        }
        for (unsigned s=1;s<=max;s++) {
            W *v=threshold+((size_t)s*width+j)*P;
            for (unsigned k=0;k<64;k++) {
                unsigned twice=(2ull*s*ones[k]+total/2)/total;
                v[0]|=(W)(!(twice&1))<<k;
                unsigned goal=twice/2+1;
                for (int b=0;goal;goal>>=1,b++) v[b+1]|=(W)(goal&1)<<k;
            }
        }
    }
    #pragma omp parallel for schedule(dynamic,32)
    for (Id i=0;i<n;i++) {
        size_t base=(size_t)i*width;
        Id d=off[i+1]-off[i],s=d+keep[i];
        if (!d) {memcpy(out+base,x+base,width*sizeof(W));continue;}
        int bits=0;
        for (Id t=s+1;t;t>>=1) ++bits;
        for (unsigned j=0;j<width;j++) {
            W c[P],ok=~(W)0;
            const W *goal=threshold+((size_t)s*width+j)*P;
            for (int b=0;b<bits;b++) c[b]=(keep[i]>>b)&1?x[base+j]:0;
            count(c,identity[base+j]&goal[0]);
            for (Id t=off[i];t<off[i+1];t++) count(c,x[(size_t)ids[t]*width+j]);
            for (int b=0;b<bits;b++) ok=th_put(ok,c[b]^goal[b+1],c[b]);
            out[base+j]=ok;
        }
    }
    free(threshold);
}
