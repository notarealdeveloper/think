#include "bits.h"
#undef NDEBUG
#include <assert.h>

static void walsh(void)
{
    for (unsigned c = 0; c < 256; ++c) {
        int exact = -1, near = -1;
        for (unsigned v = 0; v < 8; ++v) {
            unsigned code = 0;
            for (unsigned j = 0; j < 8; ++j) {
                unsigned b = j & v;
                code |= ((b ^ (b >> 1) ^ (b >> 2)) & 1u) << j;
            }
            assert(th_walsh(v) == code);
            unsigned diff = c ^ code;
            if (!diff) exact = (int)v;
            if (!(diff & (diff - 1u))) {
                assert(near == -1);
                near = (int)v;
            }
        }
        assert(th_unwalsh((uint8_t)c) == exact);
        assert(th_recover((uint8_t)c) == near);
    }
}

int main(void)
{
    uint64_t seed = 42, keys[64], mask = 0;
    for (unsigned n = 0; n <= 64; ++n) {
        assert(th_mask(n) == mask);
        assert(th_pop(mask) == n);
        assert(th_dot(0, mask) == 64 - 2 * (int)n);
        mask = (mask << 1) | 1;
    }
    walsh();

    for (unsigned trial = 0; trial < 16; ++trial) {
        th_basis(keys, trial);
        for (unsigned i = 0; i < 64; ++i)
            assert(th_decode(keys[i], keys) == (UINT64_C(1) << i));

        uint64_t x = th_random(&seed), plain = th_decode(x, keys);
        for (unsigned k = 0; k < 6250; ++k) {
            uint64_t donor = th_random(&seed), m = th_random(&seed);
            assert(th_put(x, m, donor) == ((x & ~m) | (donor & m)));
            unsigned i = (unsigned)m % 64, b = (unsigned)donor & 1u;
            x = th_write(x, keys[i], b);
            plain = th_put(plain, UINT64_C(1) << i, (uint64_t)b << i);
            assert(th_decode(x, keys) == plain);
            assert(th_write(x, keys[i], b) == x);

            unsigned n = k % 65, start = (unsigned)m % (65 - n);
            uint64_t field = th_mask(start + n) ^ th_mask(start);
            x = th_copy(x, keys + start, n, donor);
            plain = th_put(plain, field, th_decode(donor, keys));
            assert(th_decode(x, keys) == plain);
            assert(th_copy(x, keys + start, n, donor) == x);
        }
    }
    return 0;
}
