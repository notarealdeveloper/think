#ifndef THINK_MEMORY_H
#define THINK_MEMORY_H
#include "think.h"

/* A small, append-only vocabulary. Ids start at 1. Equal objects intern
 * together even when their unused random coordinates differ. */
typedef struct {
    ThObj *rows;
    size_t n, capacity;
} ThMemory;

static inline size_t th_intern(const ThWorld *w, ThMemory *m, const ThObj *x)
{
    if (!m || !m->rows || !th_valid(w,x)) return 0;
    for (size_t i = 0; i < m->n; ++i)
        if (th_sim(w,x,&m->rows[i]) == 1000) return i + 1;
    if (m->n == m->capacity) return 0;
    m->rows[m->n] = *x;
    return ++m->n;
}

static inline const ThObj *th_recall(const ThMemory *m, uint64_t id)
{
    return m && m->rows && id && id <= m->n ? m->rows + (size_t)id - 1 : NULL;
}

/* A link is an ordinary categorical field. Pass the same vocabulary and
 * required base class on both sides. The embedding compares link identity. */
static inline int th_link(const ThWorld *w, ThObj *x, ThId key,
                          const ThMemory *m, ThId base, size_t id)
{
    return w && key && key <= w->nf && w->fields[key].kind == TH_CAT &&
           th_is(th_recall(m,id),base) && th_set(w,x,key,id);
}

static inline const ThObj *th_follow(const ThWorld *w, const ThObj *x, ThId key,
                                     const ThMemory *m, ThId base)
{
    uint64_t id;
    if (!th_get(w,x,key,&id) || w->fields[key].kind != TH_CAT) return NULL;
    const ThObj *y = th_recall(m,id);
    return th_is(y,base) ? y : NULL;
}
#endif
