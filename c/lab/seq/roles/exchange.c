/* One assignment per word, chosen by minimizing empirical conditional
 * entropy of its immediate neighbor (including direction) given its class. */
#include "exchange.h"
#include <stdlib.h>

/* Q16 approximation to log2(n) via binary squaring, n>0. */
uint32_t role_log(uint32_t n)
{
    unsigned whole = 0;
    for (uint32_t t=n; t>1; t>>=1) ++whole;
    uint64_t y=(uint64_t)n << (31-whole);
    uint32_t bits=whole;
    for (int i=0;i<16;++i) {
        y=y*y>>31;
        bits<<=1;
        if (y >= (UINT64_C(1)<<32)) {y>>=1; ++bits;}
    }
    return bits;
}

/* off indexes each word's nonzero context IDs feat and counts num.
 * class totals are the last feature of each feature-major matrix. */
int exchange(int vocab, int k, int f, int passes, const int *off, const int *feat,
             const int *num, int *group)
{
    int size = 0;
    for (int i=0;i<off[vocab];i++) size+=num[i];
    int *a=calloc((size_t)(f+1)*k,sizeof(int));
    int64_t *gain=calloc(k,sizeof(int64_t)), *q=calloc(size+1,sizeof(int64_t));
    if (!a||!gain||!q) {free(a);free(gain);free(q);return -1;}
    for (int i=1;i<=size;++i) q[i]=(int64_t)i*role_log(i);
    int *np=a+f*k;
    for (int w=0;w<vocab;++w) {
        int g=group[w];
        for (int i=off[w];i<off[w+1];++i) {
            a[feat[i]*k+g]+=num[i]; np[g]+=num[i];
        }
    }
    int sweep=0;
    while(sweep<passes) {
        int changed=0; ++sweep;
        for (int w=0; w<vocab; ++w) {
            int old=group[w], total=0;
            for (int i=off[w]; i<off[w+1]; ++i) {
                a[feat[i]*k+old]-=num[i]; total+=num[i];
            }
            np[old]-=total;
            for (int g=0;g<k;++g) gain[g]=q[np[g]]-q[np[g]+total];
            for (int i=off[w];i<off[w+1];++i) {
                const int *row=a+feat[i]*k;
                int m=num[i];
                for (int g=0;g<k;++g) gain[g]+=q[row[g]+m]-q[row[g]];
            }
            int best=old;
            for (int g=0;g<k;++g) if (gain[g]>gain[best]) best=g;
            if (best!=old) ++changed;
            for (int i=off[w]; i<off[w+1]; ++i) a[feat[i]*k+best]+=num[i];
            np[best]+=total;
            group[w]=best;
        }
        if (!changed) break;
    }
    free(a);free(gain);free(q);
    return sweep;
}
