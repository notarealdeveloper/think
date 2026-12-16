#include "think.h"
#undef NDEBUG
#include <assert.h>

/* Full objects and uint64_t rows share the very same field encodings. */
int main(void)
{
    ThWorld w;
    uint64_t keys[64], seed = 33;
    th_basis(keys,11);
    for (int mode = 0; mode <= 1; ++mode) {
        th_init(&w);
        if (mode) assert(th_distribute(&w,keys));
        ThId t = th_subclass(&w,"Sample",TH_OBJECT);
        ThId k = th_slots(&w,t,"Channel",TH_WALSH,8,8);
        assert(k);
        ThId extra = th_field(&w,t,"More",TH_BITS,1);
        uint64_t row = 0, v = 10;
        assert(!th_set64(&w,&row,extra,1) && !th_get64(&w,row,extra,&v));
        assert(!th_set64(&w,&row,k,8) && !row && v == 10);
        ThObj x = th_new(&w,t,5);
        for (unsigned i = 0; i < 8; ++i) {
            assert(th_set(&w,&x,k+i,i) && th_set64(&w,&row,k+i,i));
            assert(th_get64(&w,row,k+i,&v) && v == i);
        }
        assert(x.v[0] == row);
        uint64_t logical = mode ? th_decode(row,keys) : row;
        for (unsigned i = 0; i < 1000; ++i) {
            unsigned slot = (unsigned)(th_random(&seed) % 8);
            uint64_t value = th_random(&seed) % 8;
            assert(th_set64(&w,&row,k+slot,value));
            assert(th_set(&w,&x,k+slot,value) && x.v[0] == row);
            assert(th_get64(&w,row,k+slot,&v) && v == value);
            uint64_t next = mode ? th_decode(row,keys) : row;
            assert(th_pop(logical ^ next) == 0 || th_pop(logical ^ next) == 4);
            logical = next;
        }
    }
    return 0;
}
