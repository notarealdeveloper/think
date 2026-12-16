#ifndef THINK_EPISODE_H
#define THINK_EPISODE_H
#include "seq.h"
#define WINDOW 512
#define BINS 1024
/* One temporary object per live word. Up to 512 occurrences. */
typedef struct { uint16_t count, distance, match; } Trace;
typedef struct { uint32_t gain[3][BINS]; } Rule;
void trace(const Token *text, unsigned n, unsigned v, Trace *t);
void correct(uint32_t *p, const uint32_t *freq, const Trace *t, unsigned v,
             const Rule *rule, unsigned stages);
typedef struct { uint32_t hit[BINS]; uint64_t mass[BINS]; } Ledger;
void tally(Ledger *l, const uint32_t *p, const uint32_t *freq, const Trace *t,
           unsigned v, unsigned stage, Token target);
void finish(const Ledger *l, Rule *rule, unsigned stage, unsigned prior);
#endif
