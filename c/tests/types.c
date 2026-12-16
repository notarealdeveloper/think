#include "think.h"
#undef NDEBUG
#include <assert.h>

static int twice(const ThWorld *w, ThObj *x, uint64_t arg, uint64_t *out)
{
    (void)w;
    (void)x;
    *out = arg * 2;
    return 1;
}

static int plus_rank(const ThWorld *w, ThObj *x, uint64_t arg, uint64_t *out)
{
    ThId key = th_attr(w, th_typeof(x), "rank", 0);
    if (!th_get(w, x, key, out)) return 0;
    *out += arg;
    return 1;
}

static void diamond(ThWorld *w)
{
    ThId a = th_class(w, "A", NULL, 0);
    ThId b = th_subclass(w, "B", a);
    ThId c = th_subclass(w, "C", a);
    ThId d = th_class(w, "D", (ThId[]){b, c}, 2);
    ThId e = th_class(w, "E", (ThId[]){c, b}, 2);
    assert(a && b && c && d && e && th_find(w, "D") == d);
    ThId order[] = {d, b, c, a, TH_OBJECT};
    assert(w->types[d].n == 5);
    for (unsigned i = 0; i < 5; ++i)
        assert(w->types[d].mro[i] == order[i] && th_issub(w, d, order[i]));

    unsigned before = w->nt;
    assert(!th_class(w, "Conflict", (ThId[]){d, e}, 2));
    assert(!th_class(w, "Duplicate", (ThId[]){a, a}, 2));
    assert(!th_class(w, "Unknown", (ThId[]){0}, 1));
    assert(w->nt == before && !th_find(w, "Conflict"));
    assert(th_subclass(w, "Conflict", d) == before + 1);

    ThId rank = th_field(w, a, "rank", TH_CAT, 5);
    assert(rank && th_default(w, a, rank, 1) && th_default(w, c, rank, 3));
    ThObj old = th_new(w, d, 17);
    uint64_t v;
    assert(th_get(w, &old, rank, &v) && v == 3);
    assert(th_default(w, b, rank, 2));
    ThObj x = th_new(w, d, 18), y = th_new(w, e, 19);
    assert(th_typeof(&x) == d && th_is(&x, b) && th_is(&x, c) && !th_is(&x, e));
    assert(th_get(w, &old, rank, &v) && v == 3);
    assert(th_get(w, &x, rank, &v) && v == 2);
    assert(th_get(w, &y, rank, &v) && v == 3);
    assert(th_set(w, &x, rank, 11));
    assert(th_bind(w, b, "f", plus_rank) && th_bind(w, c, "f", twice));
    assert(th_call(w, &x, "f", 7, &v) && v == 18);
    assert(th_call(w, &y, "f", 7, &v) && v == 14);
    assert(th_method(w, d, "f", b) == twice);
    assert(th_method(w, e, "f", c) == plus_rank);
    assert(!th_method(w, d, "f", c) && !th_call(w, &x, "missing", 7, &v));
}

static void metatypes(ThWorld *w)
{
    assert(th_typeof(th_class_object(w, TH_TYPE)) == TH_TYPE);
    assert(th_typeof(th_class_object(w, TH_OBJECT)) == TH_TYPE);
    assert(th_issub(w, TH_TYPE, TH_OBJECT) && th_issub(w, TH_BOOL, TH_INT));
    ThId m = th_subclass(w, "M", TH_TYPE), n = th_subclass(w, "N", TH_TYPE);
    ThId m2 = th_subclass(w, "M2", m);
    ThId a = th_metaclass(w, "A", m, NULL, 0);
    ThId b = th_metaclass(w, "B", m2, NULL, 0);
    ThId c = th_metaclass(w, "C", n, NULL, 0);
    ThId d = th_class(w, "D", (ThId[]){a, b}, 2);
    assert(m && n && m2 && a && b && c && d);
    ThObj *cls = th_class_object(w, d);
    assert(cls && th_typeof(cls) == m2 && th_is(cls, m) && th_is(cls, TH_TYPE));
    ThId rank = th_field(w, m, "rank", TH_CAT, 5);
    uint64_t v;
    assert(rank && th_set(w, cls, rank, 11) && th_bind(w, m, "f", plus_rank));
    assert(th_call(w, cls, "f", 1, &v) && v == 12);
    ThObj instance = th_new(w, d, 9);
    assert(!th_is(&instance, m) && !th_set(w, &instance, rank, 1));
    unsigned before = w->nt;
    assert(!th_class(w, "Mixed", (ThId[]){a, c}, 2));
    assert(!th_metaclass(w, "Mismatch", n, &a, 1));
    assert(!th_metaclass(w, "BadMeta", TH_INT, NULL, 0));
    assert(w->nt == before);
}

int main(void)
{
    ThWorld w;
    th_init(&w);
    diamond(&w);
    th_init(&w);
    metatypes(&w);
    return 0;
}
