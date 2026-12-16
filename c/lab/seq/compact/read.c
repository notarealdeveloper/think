/* Scoring one frozen, native-endian model. No floating-point operations. */
#include <stdint.h>
#include <string.h>
#include <assert.h>
enum { VMAX=4096, D=20, P=40, FULL=0, MIXED=1 };
typedef uint64_t U;
typedef struct {
    uint32_t mode,v,off[6],discount[5][4];
    uint16_t book[5][16];
} Header;
#define ONE (UINT64_C(1)<<P)

void score(const Header *m, unsigned length, const uint16_t *s, U *out)
{
    const U *keys = (const U *)(m+1);
    const uint16_t *raw = (const uint16_t *)(keys+m->off[5]);
    U base[VMAX]={0}, p[VMAX], scale=0;
    unsigned v=m->v;
    assert(sizeof(Header)==272 && v<=VMAX);
    for (unsigned t=0;t+1<length;++t) {
        U h=0;
        if (t) memcpy(p,base,v*sizeof(U));
        for (unsigned k=0;k<=4 && k<=t+1;++k) {
            if (k) h |= (U)s[t+1-k]<<(12*(k-1));
            if (!k && t) continue;
            unsigned bits=m->mode==FULL?0:(m->mode==MIXED && k<4?16:4);
            unsigned lo=m->off[k], hi=m->off[k+1];
            unsigned shift=12+bits;
            while (lo<hi) {
                unsigned mid=lo+(hi-lo)/2;
                if ((keys[mid]>>shift)<h) lo=mid+1; else hi=mid;
            }
            unsigned end=lo;
            U total=0, back=0;
            uint16_t word[VMAX], count[VMAX];
            while (end<m->off[k+1] && keys[end]>>shift==h) {
                U x=keys[end];
                unsigned c=!bits?raw[end]:bits==16?(uint16_t)x:m->book[k][x&15];
                count[end-lo]=c;
                word[end-lo]=(x>>bits)&4095;
                back+=m->discount[k][c<3?c:3];
                total+=c;
                ++end;
            }
            if (!k) {
                for (unsigned j=0;j<end;++j) base[word[j]]=count[j];
                for (unsigned j=0;j<v;++j) base[j]=(base[j]*ONE + ONE/v)/(total+1);
                memcpy(p,base,v*sizeof(U));
            } else if (total) {
                U a=(back+total/2)/total;
                for (unsigned j=0;j<v;++j) p[j]=(p[j]*a+(1u<<(D-1)))>>D;
                for (unsigned j=0;j<end-lo;++j) {
                    unsigned c=count[j];
                    U d=m->discount[k][c<3?c:3];
                    p[word[j]]+=((((U)c<<D)-d)<<(P-D))/total;
                }
            }
        }
        unsigned best=0;
        scale=0;
        for (unsigned j=0;j<v;++j) {
            if (!p[j]) p[j]=1;
            scale+=p[j];
            if (p[j]>p[best]) best=j;
        }
        *out++=p[s[t+1]]; *out++=scale; *out++=best;
    }
}
