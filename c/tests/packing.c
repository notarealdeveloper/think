#include "think.h"
#undef NDEBUG
#include <assert.h>

/* Check every width at every alignment against separate scalar values.
 * Every write must preserve both neighbors, even across word boundaries. */
static void packing(const uint64_t *keys)
{
    ThWorld w;
    uint64_t seed = 123;
    th_init(&w);
    if (keys) assert(th_distribute(&w,keys));
    for (unsigned s = 0; s < 64; ++s) {
        for (unsigned n = 1; n <= 64; ++n) {
            w.nf = w.used = 0;
            ThId left = s ? th_field(&w,TH_INT,"left",TH_BITS,s) : 0;
            ThId key = th_field(&w,TH_INT,"x",TH_BITS,n);
            ThId right = th_field(&w,TH_INT,"right",TH_BITS,64);
            assert(key && right && (!s || left));
            ThObj x = th_new(&w,TH_INT,th_random(&seed));
            uint64_t a = th_random(&seed) & th_mask(s), b = th_random(&seed), v;
            if (left) assert(th_set(&w,&x,left,a));
            assert(th_set(&w,&x,right,b));
            for (unsigned pass = 0; pass < 4; ++pass) {
                uint64_t c = th_random(&seed) & th_mask(n);
                assert(th_set(&w,&x,key,c));
                assert(th_get(&w,&x,key,&v) && v == c);
                assert(th_get(&w,&x,right,&v) && v == b);
                if (left) assert(th_get(&w,&x,left,&v) && v == a);
            }
        }
    }
}

int main(void)
{
    uint64_t keys[64] = {0};
    ThWorld w;
    th_init(&w);
    assert(!th_distribute(&w,keys));
    th_basis(keys,42);
    packing(NULL);
    packing(keys);
    assert(th_slots(&w,TH_INT,"Bit",TH_BITS,1,64) == 1);
    assert(!th_field(&w,TH_INT,"Extra",TH_BITS,1));
    ThObj x = th_new(&w,TH_INT,0);
    for (ThId i = 1; i <= 64; ++i) assert(th_set(&w,&x,i,i%2));
    assert(x.v[0] == UINT64_C(0x5555555555555555) && th_valid(&w,&x));
    return 0;
}
