/* A composable fingerprint for a byte span. Ordered, associative, no
 * vocabulary lookup. A fingerprint is not a reversible copy or a meaning.
 * For a fixed left length, join(x,y) = x XOR rotate(y, length(x)).
 */
#include "../../../bits.h"
#include <stddef.h>
enum { WIDTH=512 };
void join_words(uint64_t *out,const uint64_t *x,size_t count,const uint64_t *y)
{
    unsigned bits=count&63, words=(count>>6)&511;
    for (unsigned j=0;j<WIDTH;j++) {
        unsigned k=(j-words)&511;
        uint64_t value=y[k]<<bits;
        if (bits) value|=y[(k-1)&511]>>(64-bits);
        out[j]=x[j]^value;
    }
}
void byte_word(uint64_t *out,unsigned ch)
{
    uint64_t seed=UINT64_C(0x857423db183199cd)^ch;
    for (unsigned j=0;j<WIDTH;j++) out[j]=th_random(&seed);
}
