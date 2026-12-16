/* Batch adapters for the Python measurement harness. */
#include "seq.h"
void train(Seq *m, const Token *x, unsigned n)
{
    for (unsigned i=0;i<n;++i) observe(m,phrase(x,i),x[i]);
    calibrate(m);
}
void read_rows(const Seq *m, const Token *x, unsigned n, unsigned v,
               unsigned cap, uint32_t *scores)
{
    for (unsigned i=1;i<n;++i) predict(m,phrase(x,i),cap,scores+(size_t)(i-1)*v);
}
