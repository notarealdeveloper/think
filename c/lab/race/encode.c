/* One single-word embedding per simultaneous set of pitches.
 * Input records are four ascending bytes, right-padded with zero. */
#include "../../think.h"

int encode(uint64_t *out, const uint8_t *pitches, size_t n, int mode, uint64_t seed)
{
    if (!mode) {
        for (size_t i = 0; i < n; ++i) out[i] = th_random(&seed);
        return 1;
    }
    if (mode != 1 && mode != 2) return 0;
    ThWorld w;
    th_init(&w);
    ThId kind = th_subclass(&w, "Chord", TH_OBJECT);
    ThId pc[4], reg[4], note = 0;
    if (mode == 1) {
        /* 16 bits per pitch. An absent slot has both fields zero.
         * TH_RING always sets exactly six bits, so absence is distinct. */
        pc[0] = th_slots(&w,kind,"PitchClass",TH_RING,12,4);
        reg[0] = th_slots(&w,kind,"Register",TH_ORD,4,4);
        if (!pc[0] || !reg[0]) return 0;
        for (unsigned j=1; j<4; ++j) {
            pc[j] = pc[0] + j;
            reg[j] = reg[0] + j;
        }
    } else {
        note = th_slots(&w,kind,"Key",TH_BITS,1,64);
        if (!note) return 0;
    }
    for (size_t i=0; i<n; ++i) {
        unsigned last = 0;
        out[i] = 0;
        for (unsigned j=0; j<4; ++j) {
            unsigned p = pitches[4*i+j];
            if (!p) {
                for (unsigned k=j+1; k<4; ++k) if (pitches[4*i+k]) return 0;
                break;
            }
            if (p<43 || p>96 || p<=last) return 0;
            last = p;
            if (mode == 1) {
                if (!th_set64(&w,out+i,pc[j],p%12) ||
                    !th_set64(&w,out+i,reg[j],(p-43)/12)) return 0;
            } else if (!th_set64(&w,out+i,note+p-36,1)) return 0;
        }
    }
    return 1;
}
