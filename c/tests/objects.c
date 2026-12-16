#include "memory.h"
#include "text.h"
#undef NDEBUG
#include <assert.h>

static int same(const ThObj *a, const ThObj *b)
{
    if (a->types != b->types || a->has != b->has) return 0;
    for (size_t i = 0; i < TH_WORDS; ++i)
        if (a->v[i] != b->v[i]) return 0;
    return 1;
}

static void fields(ThWorld *w, const uint64_t *keys)
{
    ThId item = th_slots(w, TH_SEQUENCE, "Item", TH_CAT, 5, 3);
    assert(item && th_attr(w, TH_LIST, "Item", 2) == item + 2);
    assert(!th_attr(w, TH_LIST, "Item", 3) && !th_attr(w, TH_BOOL, "Item", 0));
    unsigned used = w->used, nf = w->nf;
    assert(!th_slots(w, TH_SEQUENCE, "Item", TH_CAT, 4, 2));
    assert(!th_field(w, TH_LIST, "bad", TH_WALSH, 7));
    assert(!th_field(w, TH_LIST, "bad", TH_RING, 1));
    assert(!th_field(w, TH_LIST, "bad", TH_LEX, 61));
    assert(!th_slots(w, TH_LIST, "bad", TH_BITS, 64, TH_WORDS));
    assert(!th_distribute(w, keys));
    assert(w->nf == nf && w->used == used);

    ThObj a = th_new(w, TH_LIST, 42), b = th_new(w, TH_TUPLE, 43);
    ThObj other = th_new(w, TH_BOOL, 44);
    uint64_t v = 123;
    assert(!th_get(w, &a, item, &v) && v == 123);
    assert(th_set(w, &a, item, 0) && th_has(&a, item));
    assert(th_set(w, &a, item+2, 31));
    assert(th_assign(w, &b, item+2, &a));
    assert(th_get(w, &b, item+2, &v) && v == 31);
    ThObj old = a;
    assert(!th_assign(w, &a, item, &b));
    assert(!th_set(w, &a, item+1, 32));
    assert(!th_set(w, &a, 0, 0) && !th_del(w, &a, nf+1));
    assert(!th_set(w, &other, item, 0) && !th_assign(w, &other, item, &a));
    assert(same(&a, &old));
    assert(th_del(w, &a, item) && !th_has(&a, item));
    assert(th_get(w, &a, item+2, &v) && v == 31);
}

static void signed_fields(ThWorld *w)
{
    ThId sign = th_field(w, TH_INT, "sign", TH_SIGNED, 1);
    ThId byte = th_field(w, TH_INT, "byte", TH_SIGNED, 8);
    ThId full = th_field(w, TH_INT, "full", TH_SIGNED, 64);
    ThId bits = th_field(w, TH_INT, "bits", TH_BITS, 4);
    ThObj x = th_new(w, TH_INT, 1);
    int64_t n;
    assert(th_set_int(w, &x, sign, -1) && th_get_int(w, &x, sign, &n) && n == -1);
    assert(th_set_int(w, &x, sign, 0) && th_get_int(w, &x, sign, &n) && n == 0);
    assert(th_set_int(w, &x, byte, -128) && th_get_int(w, &x, byte, &n) && n == -128);
    assert(th_set_int(w, &x, byte, 127) && th_get_int(w, &x, byte, &n) && n == 127);
    assert(th_set_int(w, &x, full, INT64_MIN) && th_get_int(w, &x, full, &n) && n == INT64_MIN);
    assert(th_set_int(w, &x, full, INT64_MAX) && th_get_int(w, &x, full, &n) && n == INT64_MAX);
    assert(th_set(w, &x, bits, 15));
    ThObj old = x;
    assert(!th_set_int(w, &x, sign, 1) && !th_set_int(w, &x, sign, -2));
    assert(!th_set_int(w, &x, byte, 128) && !th_set_int(w, &x, byte, -129));
    assert(!th_set_int(w, &x, bits, 1) && !th_get_int(w, &x, bits, &n));
    assert(same(&old, &x) && n == INT64_MAX);
}

static void geometry(ThWorld *w)
{
    ThId code = th_field(w, TH_WORD, "code", TH_WALSH, 8);
    ThId rank = th_field(w, TH_WORD, "rank", TH_ORD, 64);
    ThId hour = th_field(w, TH_WORD, "hour", TH_RING, 24);
    ThId name = th_field(w, TH_WORD, "name", TH_LEX, 60);
    ThObj a = th_new(w, TH_WORD, 7), b = th_new(w, TH_WORD, 8);
    uint64_t value;
    assert(th_sim(w, &a, &b) == 1000);
    for (unsigned i = 0; i < 8; ++i) {
        assert(th_set(w, &a, code, i));
        assert(th_get(w, &a, code, &value) && value == i);
        assert(th_sim(w, &a, &b) == 500);
    }
    assert(th_set(w, &b, code, 1) && th_sim(w, &a, &b) == 500);
    assert(th_assign(w, &b, code, &a) && th_sim(w, &a, &b) == 1000);
    assert(th_set(w, &b, rank, 0));
    int last = 1001;
    for (unsigned i = 0; i <= 64; ++i) {
        assert(th_set(w, &a, rank, i));
        assert(th_get(w, &a, rank, &value) && value == i);
        int score = th_sim(w, &a, &b);
        assert(score >= 0 && score < last);
        last = score;
    }
    assert(th_set(w, &b, hour, 0));
    int scores[24];
    for (unsigned i = 0; i < 24; ++i) {
        assert(th_set(w, &a, hour, i));
        assert(th_get(w, &a, hour, &value) && value == i);
        scores[i] = th_sim(w, &a, &b);
    }
    assert(scores[23] == scores[1] && scores[1] > scores[12]);
    ThObj old = a;
    assert(!th_set(w, &a, hour, 24) && !th_set(w, &a, rank, 65));
    assert(!th_set(w, &a, code, 8) && !th_set(w, &a, name, UINT64_C(0x1001001001001)));
    assert(same(&a, &old));

    const char *words[] = {"banana", "jabaga", "zyzygy"};
    ThObj rows[4] = {{0}};
    assert(th_word("jababa", &value) && th_set(w, &a, name, value));
    for (unsigned i = 0; i < 3; ++i) {
        rows[i] = a;
        assert(th_word(words[i], &value) && th_set(w, &rows[i], name, value));
    }
    assert(th_sim(w, &a, rows) > th_sim(w, &a, rows+2));
    assert(th_sim(w, &a, rows+3) == -1);
    assert(th_nearest(w, &a, rows, 4) == rows+1);
    assert(!th_nearest(w, &a, rows, 0));
}

static void snapshots(ThWorld *w)
{
    ThId k = th_field(w, TH_WORD, "color", TH_WALSH, 8);
    ThObj x = th_new(w, TH_WORD, 123), y = th_new(w, TH_WORD, 456);
    uint8_t bytes[TH_BYTES];
    assert(th_set(w, &x, k, 4));
    assert(!th_save(w, &x, bytes, TH_BYTES-1));
    assert(th_save(w, &x, bytes, TH_BYTES));
    assert(bytes[0] == (uint8_t)x.types && bytes[8] == 1);
    assert(th_load(w, &y, bytes, TH_BYTES) && same(&x, &y));
    assert(!th_load(w, &y, bytes, TH_BYTES-1));
    bytes[0] ^= 1;  /* Remove Object from the ancestry. */
    assert(!th_load(w, &y, bytes, TH_BYTES));
    bytes[0] ^= 1;
    bytes[8] |= 2;  /* Invent a field. */
    assert(!th_load(w, &y, bytes, TH_BYTES));
    bytes[8] = 1;
    /* Flip one logical coordinate in the Walsh code. */
    uint64_t flip = w->keys ? w->keys[0] : 1;
    for (unsigned i = 0; i < 8; ++i) bytes[16+i] ^= (uint8_t)(flip >> (8*i));
    assert(!th_load(w, &y, bytes, TH_BYTES) && same(&x, &y));
}

static void references(ThWorld *w)
{
    ThId tag = th_field(w, TH_WORD, "tag", TH_CAT, 4);
    ThId ref = th_field(w, TH_LIST, "member", TH_CAT, 2);
    ThId bad = th_field(w, TH_LIST, "count", TH_BITS, 2);
    ThObj rows[2], a = th_new(w, TH_WORD, 1), b = th_new(w, TH_WORD, 2);
    ThObj list = th_new(w, TH_LIST, 0);
    ThMemory m = {rows, 0, 2};
    assert(th_set(w, &a, tag, 7) && th_set(w, &b, tag, 7));
    assert(th_intern(w, &m, &a) == 1 && th_intern(w, &m, &b) == 1);
    assert(th_intern(w, &m, &list) == 2 && th_intern(w, &m, &a) == 1);
    assert(th_set(w, &a, tag, 8) && !th_intern(w, &m, &a) && m.n == 2);
    assert(!th_recall(&m, 0) && !th_recall(&m, 3));
    assert(th_link(w, &list, ref, &m, TH_STR, 1));
    ThObj old = list;
    assert(!th_link(w, &list, ref, &m, TH_STR, 2));
    assert(!th_link(w, &list, ref, &m, TH_STR, 3));
    assert(!th_link(w, &list, bad, &m, TH_STR, 1));
    assert(!th_follow(w, &list, ref, &m, TH_INT) && same(&old, &list));

    /* Move the vocabulary. The same stored ID now points into its copy. */
    ThObj copy[] = {rows[0], rows[1]};
    m.rows = copy;
    const ThObj *target = th_follow(w, &list, ref, &m, TH_WORD);
    uint64_t v;
    assert(target == copy && th_get(w, target, tag, &v) && v == 7);
}

int main(void)
{
    uint64_t keys[64], invalid[64] = {0};
    ThWorld w;
    th_basis(keys, 42);
    void (*tests[])(ThWorld *) = {signed_fields, geometry, snapshots, references};
    for (unsigned mode = 0; mode < 2; ++mode) {
        th_init(&w);
        assert(!th_distribute(&w, invalid));
        if (mode) assert(th_distribute(&w, keys));
        fields(&w, keys);
        for (size_t i = 0; i < sizeof tests / sizeof tests[0]; ++i) {
            th_init(&w);
            if (mode) assert(th_distribute(&w, keys));
            tests[i](&w);
        }
    }
    return 0;
}
