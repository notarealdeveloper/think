/* Induce an unknown 4-command language from demonstrations.
 * cc -O3 -std=c99 infer.c -o infer && ./infer < encoded.tsv
 */
#include "../../bits.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

enum { N = 1024, EPISODES = 25000 };
static uint64_t data[2*N][4], seed = 20261216;
typedef struct { unsigned ids[32], n, answer; } Query;

/* Comparator h. Even selects max, odd selects min. High bit selects mtime. */
static uint32_t score(unsigned id, unsigned h, unsigned encoding)
{
    uint32_t v = (uint32_t)(data[id][encoding] >> (32*(h/2)));
    return h & 1 ? ~v : v;
}

static unsigned pick(const Query *q, unsigned h, unsigned encoding)
{
    unsigned best = q->ids[0];
    for (unsigned i = 1; i < q->n; ++i)
        if (score(q->ids[i],h,encoding) > score(best,h,encoding)) best = q->ids[i];
    return best;  /* first in list breaks ties */
}

static Query sample(unsigned h, unsigned n, unsigned offset)
{
    Query q = {.n = n};
    for (;;) {
        for (unsigned i = 0; i < n; ++i) {
            unsigned j;
            do {
                q.ids[i] = offset + th_random(&seed) % N;
                for (j = 0; j < i && q.ids[i] != q.ids[j]; ++j) {}
            } while (j != i);
        }
        q.answer = pick(&q,h,0);
        unsigned ties = 0;
        for (unsigned i = 0; i < n; ++i)
            ties += score(q.ids[i],h,0) == score(q.answer,h,0);
        if (ties == 1) return q;
    }
}

/* Retain hypotheses under which the demonstration wins, allowing ties. */
static unsigned update(unsigned mask, Query q)
{
    for (unsigned h = 0; h < 4; ++h)
        if ((mask & (1u<<h)) && score(pick(&q,h,0),h,0) > score(q.answer,h,0))
            mask &= ~(1u<<h);
    return mask;
}

typedef struct { unsigned single, bijection, correct[2][4]; } Count;
static Count counts[9];

static void evaluate(unsigned k, const unsigned possible[4], Query test[4][2])
{
    Count *c = &counts[k];
    unsigned maps = 0, first = 0;
    /* Four 2-bit selectors pack into one byte. Enumerate valid permutations. */
    for (unsigned p = 0; p < 256; ++p) {
        unsigned used = 0;
        for (unsigned j = 0; j < 4; ++j)
            used |= possible[j] & (1u << ((p >> (2*j)) & 3));
        if (used == 15) {
            if (!maps) first = p;
            ++maps;
        }
    }
    if (!maps) abort();
    c->bijection += maps == 1;
    for (unsigned j = 0; j < 4; ++j) {
        unsigned solo = 0, joint = (first >> (2*j)) & 3;
        while (!(possible[j] & (1u << solo))) ++solo;
        c->single += th_pop(possible[j]) == 1;
        for (unsigned t = 0; t < 2; ++t) {
            Query *q = &test[j][t];
            c->correct[t][0] += pick(q,solo,0) == q->answer;
            for (unsigned a = 0; a < 3; ++a)
                c->correct[t][a+1] += pick(q,joint,a) == q->answer;
        }
    }
}

int main(void)
{
    for (unsigned i = 0; i < 2*N; ++i)
        for (unsigned a = 0; a < 4; ++a)
            if (scanf("%" SCNu64,&data[i][a]) != 1) return 1;
    for (unsigned trial = 0; trial < EPISODES; ++trial) {
        unsigned label[] = {0,1,2,3}, possible[] = {15,15,15,15};
        Query test[4][2];
        for (unsigned j = 3; j; --j) {
            unsigned i = th_random(&seed) % (j+1), tmp = label[i];
            label[i] = label[j]; label[j] = tmp;
        }
        for (unsigned j = 0; j < 4; ++j) {
            test[j][0] = sample(label[j],8,N);
            test[j][1] = sample(label[j],32,N);
        }
        evaluate(0,possible,test);
        for (unsigned k = 1; k <= 8; ++k) {
            for (unsigned j = 0; j < 4; ++j)
                possible[j] = update(possible[j],sample(label[j],8,0));
            if (!(k & (k-1))) evaluate(k,possible,test);
        }
    }
    puts("demos_per_command,list_size,maps,unique_maps,commands,unique_solo,solo_hits,joint_hits,joint_ranks,joint_tails");
    for (unsigned k = 0; k <= 8; k = k ? 2*k : 1) {
        Count *c = &counts[k];
        for (unsigned t = 0; t < 2; ++t) {
            printf("%u,%u,%u,%u,%u,%u",k,t?32u:8u,(unsigned)EPISODES,c->bijection,EPISODES*4u,c->single);
            for (unsigned i = 0; i < 4; ++i) printf(",%u",c->correct[t][i]);
            puts("");
        }
    }
}
