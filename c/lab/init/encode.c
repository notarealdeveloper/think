/* Two 32-bit stat fields in one word. Also yield a lossy, ordinal view
 * using only the first half of the vocabulary to set quantile boundaries. */
#include "../../think.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

enum { N = 2048, TRAIN = N/2 };
static ThWorld w;
static uint32_t meta[N][2];

static void require(int ok)
{
    if (!ok) { fputs("Bad fixture or schema\n",stderr); exit(1); }
}

static unsigned count_less(unsigned i, unsigned col)
{
    unsigned smaller = 0;
    for (unsigned j = 0; j < TRAIN; ++j) smaller += meta[j][col] < meta[i][col];
    return smaller;
}

/* 32 thresholds, at quadratic distances from the nearest endpoint.
 * Think of a ruler with fine marks at each end and coarse marks in the middle. */
static unsigned tails(unsigned n)
{
    unsigned m = 0;
    for (unsigned i=1; i<32; i+=2) {
        unsigned cut = (i*i+1)/2;
        m += (n >= cut) + (n >= TRAIN-cut);
    }
    return m;
}

int main(void)
{
    th_init(&w);
    ThId file = th_subclass(&w,"File",TH_OBJECT);
    ThId a = th_slots(&w,file,"stat",TH_BITS,32,2);
    ThId b = th_slots(&w,file,"rank",TH_ORD,32,2);
    ThId c = th_slots(&w,file,"tails",TH_ORD,32,2);
    ThId d = th_slots(&w,file,"count",TH_BITS,11,2);
    require(a && b && c && d);
    for (unsigned i = 0; i < N; ++i)
        require(scanf("%" SCNu32 " %" SCNu32,&meta[i][0],&meta[i][1]) == 2);
    for (unsigned i = 0; i < N; ++i) {
        ThObj x = th_new(&w,file,i);
        for (unsigned j = 0; j < 2; ++j) {
            require(th_set(&w,&x,a+j,meta[i][j]));
            unsigned less=count_less(i,j);
            require(th_set(&w,&x,b+j,32*less/TRAIN));
            require(th_set(&w,&x,c+j,tails(less)));
            require(th_set(&w,&x,d+j,less));
        }
        /* Last word needs only 22 bits. For a rank r, the anchored
         * initializer uses the signed numerator 2*r - 1024 with scale 1024. */
        printf("%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\n",
               x.v[0],x.v[1],x.v[2],x.v[3] & th_mask(22));
    }
}
