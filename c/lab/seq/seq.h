#ifndef THINK_SEQ_H
#define THINK_SEQ_H
/* A bounded sequence object. Token IDs are assigned by the caller.
 * A live prefix carries both literal order and links to shared count rows.
 * max vocab 65535, max observations 2^24, order in [2,9]. */
#include <stddef.h>
#include <stdint.h>
#include "../../bits.h"

#define SEQ_HISTORY 8
#define SEQ_SCALE (1u<<28)
typedef uint16_t Token;
typedef struct { Token token[SEQ_HISTORY]; unsigned n; } Phrase;
typedef struct Seq Seq;
Phrase phrase(const Token *x, size_t n);
Phrase join(Phrase a, Phrase b);
Seq *seq_new(unsigned vocab, unsigned order);
void seq_free(Seq *m);
size_t seq_bytes(const Seq *m);
unsigned seq_rows(const Seq *m);
/* set evidence, do not replace the previous observation */
void observe(Seq *m, Phrase s, Token next);
/* Recompute three discount coefficients per level after a batch of writes. */
void calibrate(Seq *m);
/* Return the number of prior exact observations. */
unsigned evidence(const Seq *m, Phrase s, Token next);
/* Write V positive integer scores and return their sum, the denominator.
 * cap=0 gives unigram continuation probabilities. cap=8 uses every level. */
uint64_t predict(const Seq *m, Phrase s, unsigned cap, uint32_t *out);
#endif
