#include "think.h"
#include "text.h"

static uint64_t bit(ThId id)
{
    return UINT64_C(1) << (id - 1);
}

static int equal(const char *a, const char *b)
{
    while (*a && *a == *b) { ++a; ++b; }
    return *a == *b;
}

static int known(const ThWorld *w, ThId t)
{
    return w && t && t <= w->nt;
}

int th_is(const ThObj *x, ThId t)
{
    return x && t && t <= TH_TYPES && (x->types & bit(t)) != 0;
}

int th_has(const ThObj *x, ThId k)
{
    return x && k && k <= TH_FIELDS && (x->has & bit(k)) != 0;
}

ThId th_typeof(const ThObj *x)
{
    /* Parents are always registered before children. */
    uint64_t m = x ? x->types : 0;
    ThId id = 0;
    while (m) { ++id; m >>= 1; }
    return id;
}

int th_issub(const ThWorld *w, ThId t, ThId base)
{
    return known(w,t) && known(w,base) && (w->types[t].ancestors & bit(base)) != 0;
}

ThId th_find(const ThWorld *w, const char *name)
{
    if (w && name)
        for (ThId i = 1; i <= w->nt; ++i)
            if (equal(name,w->types[i].name)) return i;
    return 0;
}

ThObj *th_class_object(ThWorld *w, ThId t)
{
    return known(w,t) ? &w->types[t].self : NULL;
}

/* C3 merge. Each parent MRO is a list, and the direct bases form one
 * more list. A head wins only if it occurs in none of the tails. */
static int linearize(const ThWorld *w, ThType *t, const ThId *bases, unsigned n)
{
    unsigned pos[TH_TYPES] = {0}, direct = 0;
    for (;;) {
        uint64_t tails = 0;
        ThId next = 0;
        for (unsigned i = direct + 1; i < n; ++i) tails |= bit(bases[i]);
        for (unsigned i = 0; i < n; ++i) {
            const ThType *b = &w->types[bases[i]];
            for (unsigned j = pos[i] + 1; j < b->n; ++j) tails |= bit(b->mro[j]);
        }
        for (unsigned i = 0; i < n; ++i) {
            const ThType *b = &w->types[bases[i]];
            if (pos[i] < b->n && !(tails & bit(b->mro[pos[i]]))) {
                next = b->mro[pos[i]];
                break;
            }
        }
        if (!next) return !tails && direct == n;
        t->mro[t->n++] = (uint8_t)next;
        t->ancestors |= bit(next);
        for (unsigned i = 0; i < n; ++i) {
            const ThType *b = &w->types[bases[i]];
            if (pos[i] < b->n && b->mro[pos[i]] == next) ++pos[i];
        }
        if (direct < n && bases[direct] == next) ++direct;
    }
}

ThId th_metaclass(ThWorld *w, const char *name, ThId meta, const ThId *bases, unsigned n)
{
    ThId root = TH_OBJECT;
    if (!w || !name || !*name || w->nt >= TH_TYPES || n > w->nt ||
        (n && !bases) || th_find(w,name)) return 0;
    if (!n) { bases = &root; n = 1; }
    if (!meta) meta = TH_TYPE;
    if (!th_issub(w,meta,TH_TYPE)) return 0;
    uint64_t seen = 0;
    for (unsigned i = 0; i < n; ++i) {
        ThId b = bases[i];
        if (!known(w,b) || (seen & bit(b))) return 0;
        seen |= bit(b);
        ThId m = th_typeof(&w->types[b].self);
        if (th_issub(w,m,meta)) meta = m;
        else if (!th_issub(w,meta,m)) return 0;
    }
    ThId id = w->nt + 1;
    ThType *t = &w->types[id];
    t->name = name;
    t->n = 1;
    t->mro[0] = (uint8_t)id;
    t->ancestors = bit(id);
    if (!linearize(w,t,bases,n)) return 0;
    t->self = th_new(w,meta,id);
    t->defaults = (ThObj){.types = t->ancestors};
    w->nt = id;
    return id;
}

ThId th_class(ThWorld *w, const char *name, const ThId *bases, unsigned n)
{
    return th_metaclass(w,name,TH_TYPE,bases,n);
}

ThId th_subclass(ThWorld *w, const char *name, ThId base)
{
    return th_class(w,name,&base,1);
}

void th_init(ThWorld *w)
{
    /* type(type) = type, type(object) = type, base(type) = object. */
    *w = (ThWorld){.nt = 2};
    ThType *o = &w->types[TH_OBJECT], *t = &w->types[TH_TYPE];
    o->name = "Object";
    o->mro[0] = TH_OBJECT;
    o->n = 1;
    o->ancestors = o->defaults.types = bit(TH_OBJECT);
    t->name = "Type";
    t->mro[0] = TH_TYPE;
    t->mro[1] = TH_OBJECT;
    t->n = 2;
    t->ancestors = t->defaults.types = bit(TH_OBJECT) | bit(TH_TYPE);
    t->self.types = o->self.types = t->ancestors;

    th_subclass(w,"Int",TH_OBJECT);
    th_subclass(w,"Bool",TH_INT);
    th_subclass(w,"Str",TH_OBJECT);
    th_subclass(w,"Word",TH_STR);
    th_subclass(w,"Digits",TH_STR);
    th_subclass(w,"Date",TH_STR);
    th_subclass(w,"Sequence",TH_OBJECT);
    th_subclass(w,"Tuple",TH_SEQUENCE);
    th_subclass(w,"List",TH_SEQUENCE);
    th_subclass(w,"Set",TH_SEQUENCE);
    th_subclass(w,"Dict",TH_SEQUENCE);
    th_subclass(w,"Sentence",TH_TUPLE);
    th_subclass(w,"Decimal",TH_INT);
}

int th_bind(ThWorld *w, ThId type, const char *name, ThFn fn)
{
    if (!known(w,type) || !name || !*name || !fn) return 0;
    unsigned i = 0;
    for (; i < w->nm; ++i)
        if (w->methods[i].owner == type && equal(w->methods[i].name,name)) break;
    if (i == TH_METHODS) return 0;
    if (i == w->nm) ++w->nm;
    w->methods[i] = (ThMethod){name,type,fn};
    return 1;
}

ThFn th_method(const ThWorld *w, ThId type, const char *name, ThId after)
{
    if (!known(w,type) || !name) return NULL;
    const ThType *t = &w->types[type];
    for (unsigned i = 0; i < t->n; ++i) {
        if (after) {
            if (t->mro[i] == after) after = 0;
            continue;
        }
        for (unsigned j = 0; j < w->nm; ++j) {
            const ThMethod *m = &w->methods[j];
            if (m->owner == t->mro[i] && equal(m->name,name)) return m->fn;
        }
    }
    return NULL;
}

int th_call(const ThWorld *w, ThObj *x, const char *name, uint64_t arg, uint64_t *out)
{
    ThFn f = th_method(w,th_typeof(x),name,0);
    return f && out && f(w,x,arg,out);
}

/* Field identity is (declaring type, name, index). Shared bases always
 * use the same coordinates, even through a diamond. */
ThId th_slots(ThWorld *w, ThId owner, const char *name, ThKind kind, unsigned width, unsigned count)
{
    if (!known(w,owner) || !name || !*name || !width || width > 64 ||
        !count || count > TH_FIELDS - w->nf || width * count > 64u * TH_WORDS - w->used ||
        (unsigned)kind > TH_LEX || (kind == TH_WALSH && width != 8) ||
        (kind == TH_RING && width < 2) || (kind == TH_LEX && width != 60)) return 0;
    for (unsigned i = 1; i <= w->nf; ++i)
        if (w->fields[i].owner == owner && equal(w->fields[i].name,name)) return 0;
    ThId first = w->nf + 1;
    for (unsigned i = 0; i < count; ++i) {
        w->fields[++w->nf] = (ThField){name,(uint16_t)w->used,(uint8_t)owner,
                                       (uint8_t)i,(uint8_t)width,(uint8_t)kind};
        w->used += width;
    }
    return first;
}

ThId th_field(ThWorld *w, ThId owner, const char *name, ThKind kind, unsigned width)
{
    return th_slots(w,owner,name,kind,width,1);
}

ThId th_attr(const ThWorld *w, ThId type, const char *name, unsigned index)
{
    if (!known(w,type) || !name) return 0;
    const ThType *t = &w->types[type];
    for (unsigned i = 0; i < t->n; ++i)
        for (ThId k = 1; k <= w->nf; ++k) {
            const ThField *f = &w->fields[k];
            if (f->owner == t->mro[i] && f->index == index && equal(f->name,name)) return k;
        }
    return 0;
}

int th_distribute(ThWorld *w, const uint64_t keys[64])
{
    if (!w || w->nf || !keys) return 0;
    for (unsigned i = 0; i < 64; ++i)
        for (unsigned j = 0; j <= i; ++j)
            if (th_read(keys[i],keys[j]) != (i == j)) return 0;
    w->keys = keys;
    return 1;
}

/* Every field spans at most two words. */
static uint64_t read_bits(const ThWorld *w, const uint64_t *v, const ThField *f)
{
    unsigned i = f->offset / 64, s = f->offset % 64;
    if (w->keys) {
        uint64_t result = 0;
        for (unsigned j = 0; j < f->width; ++j) {
            unsigned p = f->offset + j;
            result |= (uint64_t)th_read(v[p/64],w->keys[p%64]) << j;
        }
        return result;
    }
    uint64_t a = v[i] >> s;
    if (f->width + s > 64) a |= v[i+1] << (64 - s);
    return a & th_mask(f->width);
}

static void write_bits(const ThWorld *w, uint64_t *v, const ThField *f, uint64_t a)
{
    unsigned i = f->offset / 64, s = f->offset % 64;
    if (w->keys) {
        for (unsigned j = 0; j < f->width; ++j) {
            unsigned p = f->offset + j;
            v[p/64] = th_write(v[p/64],w->keys[p%64],(unsigned)(a >> j));
        }
        return;
    }
    uint64_t m = th_mask(f->width);
    v[i] = th_put(v[i],m << s,a << s);
    if (f->width + s > 64)
        v[i+1] = th_put(v[i+1],m >> (64-s),a >> (64-s));
}

static uint64_t ring(unsigned n, unsigned value)
{
    uint64_t m = th_mask(n / 2);
    if (!value) return m;
    return ((m << value) | (m >> (n - value))) & th_mask(n);
}

static int encode(const ThField *f, uint64_t v, uint64_t *code)
{
    unsigned n = f->width;
    switch (f->kind) {
    case TH_WALSH:
        if (v > 7) return 0;
        v = th_walsh((unsigned)v);
        break;
    case TH_ORD:
        if (v > n) return 0;
        v = th_mask((unsigned)v);
        break;
    case TH_RING:
        if (v >= n) return 0;
        v = ring(n,(unsigned)v);
        break;
    case TH_LEX:
        if (!th_word_valid(v)) return 0;
        break;
    }
    if (v > th_mask(n)) return 0;
    *code = v;
    return 1;
}

static int decode(const ThField *f, uint64_t code, uint64_t *value)
{
    if (f->kind == TH_WALSH) {
        int v = th_unwalsh((uint8_t)code);
        if (v < 0) return 0;
        code = (unsigned)v;
    } else if (f->kind == TH_ORD) {
        if (code & (code + 1)) return 0;
        code = th_pop(code);
    } else if (f->kind == TH_RING) {
        unsigned i = 0;
        while (i < f->width && code != ring(f->width,i)) ++i;
        if (i == f->width) return 0;
        code = i;
    } else if (f->kind == TH_LEX && !th_word_valid(code)) return 0;
    *value = code;
    return 1;
}

static int fits64(const ThWorld *w, ThId k)
{
    return w && k && k <= w->nf && w->fields[k].offset + w->fields[k].width <= 64;
}

int th_set64(const ThWorld *w, uint64_t *x, ThId k, uint64_t value)
{
    uint64_t code;
    if (!x || !fits64(w,k) || !encode(&w->fields[k],value,&code)) return 0;
    write_bits(w,x,&w->fields[k],code);
    return 1;
}

int th_get64(const ThWorld *w, uint64_t x, ThId k, uint64_t *out)
{
    if (!out || !fits64(w,k)) return 0;
    const ThField *f = &w->fields[k];
    return decode(f,read_bits(w,&x,f),out);
}

static int allowed(const ThWorld *w, const ThObj *x, ThId k)
{
    return w && k && k <= w->nf && th_is(x,w->fields[k].owner);
}

int th_set(const ThWorld *w, ThObj *x, ThId k, uint64_t value)
{
    uint64_t a;
    if (!allowed(w,x,k) || !encode(&w->fields[k],value,&a)) return 0;
    write_bits(w,x->v,&w->fields[k],a);
    x->has |= bit(k);
    return 1;
}

int th_get(const ThWorld *w, const ThObj *x, ThId k, uint64_t *out)
{
    if (!out || !th_has(x,k) || !allowed(w,x,k)) return 0;
    const ThField *f = &w->fields[k];
    return decode(f,read_bits(w,x->v,f),out);
}

int th_set_int(const ThWorld *w, ThObj *x, ThId k, int64_t v)
{
    if (!allowed(w,x,k) || w->fields[k].kind != TH_SIGNED) return 0;
    uint64_t mask = th_mask(w->fields[k].width);
    int64_t max = (int64_t)(mask >> 1);
    return v >= -max-1 && v <= max && th_set(w,x,k,(uint64_t)v & mask);
}

int th_get_int(const ThWorld *w, const ThObj *x, ThId k, int64_t *out)
{
    uint64_t a;
    if (!out || !th_get(w,x,k,&a) || w->fields[k].kind != TH_SIGNED) return 0;
    uint64_t mask = th_mask(w->fields[k].width);
    *out = a > (mask >> 1) ? -1 - (int64_t)(mask ^ a) : (int64_t)a;
    return 1;
}

int th_del(const ThWorld *w, ThObj *x, ThId k)
{
    if (!allowed(w,x,k)) return 0;
    write_bits(w,x->v,&w->fields[k],0);
    x->has &= ~bit(k);
    return 1;
}

int th_assign(const ThWorld *w, ThObj *x, ThId k, const ThObj *src)
{
    if (!allowed(w,x,k) || !allowed(w,src,k) || !th_has(src,k)) return 0;
    write_bits(w,x->v,&w->fields[k],read_bits(w,src->v,&w->fields[k]));
    x->has |= bit(k);
    return 1;
}

int th_default(ThWorld *w, ThId t, ThId k, uint64_t value)
{
    return known(w,t) && th_set(w,&w->types[t].defaults,k,value);
}

ThObj th_new(const ThWorld *w, ThId id, uint64_t seed)
{
    ThObj x = {0};
    if (!known(w,id)) return x;
    const ThType *t = &w->types[id];
    x.types = t->ancestors;
    for (unsigned i = 0; i < TH_WORDS; ++i) x.v[i] = th_random(&seed);
    for (unsigned i = 0; i < t->n; ++i) {
        const ThObj *d = &w->types[t->mro[i]].defaults;
        uint64_t missing = d->has & ~x.has;
        for (ThId k = 1; missing; ++k, missing >>= 1)
            if (missing & 1) th_assign(w,&x,k,d);
    }
    return x;
}

int th_valid(const ThWorld *w, const ThObj *x)
{
    ThId t = th_typeof(x);
    if (!known(w,t) || w->types[t].ancestors != x->types ||
        (x->has & ~th_mask(w->nf))) return 0;
    uint64_t value, rest = x->has;
    for (ThId k = 1; rest; ++k, rest >>= 1)
        if ((rest & 1) && !th_get(w,x,k,&value)) return 0;
    return 1;
}

/* One vote for shared ancestry, then one per field in the union.
 * Unknown on both sides is ignored. Unknown on one side scores zero. */
static unsigned agreement(const ThField *f, uint64_t a, uint64_t b)
{
    if (a == b) return 1000;
    if (f->kind == TH_LEX)
        return 1000u * th_matches(a,b) / th_pop(th_columns(a | b));
    if (f->kind == TH_CAT || f->kind == TH_SIGNED || f->kind == TH_WALSH)
        return 0;
    unsigned span = f->kind == TH_RING ? f->width - f->width % 2 : f->width;
    return 1000u * (span - th_pop(a ^ b)) / span;
}

int th_sim(const ThWorld *w, const ThObj *a, const ThObj *b)
{
    if (!th_valid(w,a) || !th_valid(w,b)) return -1;
    uint64_t rest = a->has | b->has;
    unsigned total = 1 + th_pop(rest);
    unsigned points = 1000u * th_pop(a->types & b->types) / th_pop(a->types | b->types);
    rest = a->has & b->has;
    for (ThId k = 1; rest; ++k, rest >>= 1) {
        if (!(rest & 1)) continue;
        const ThField *f = &w->fields[k];
        points += agreement(f,read_bits(w,a->v,f),read_bits(w,b->v,f));
    }
    return (int)(points / total);
}

const ThObj *th_nearest(const ThWorld *w, const ThObj *query, const ThObj *rows, size_t n)
{
    const ThObj *best = NULL;
    int high = -1;
    if (!rows) return NULL;
    for (size_t i = 0; i < n; ++i) {
        int score = th_sim(w,query,&rows[i]);
        if (score > high) { best = rows+i; high = score; }
    }
    return best;
}

/* Little-endian, pointer-free snapshots. Both ends use the same schema. */
int th_save(const ThWorld *w, const ThObj *x, uint8_t *buf, size_t n)
{
    if (!buf || n < TH_BYTES || !th_valid(w,x)) return 0;
    for (unsigned i = 0; i < TH_WORDS+2; ++i) {
        uint64_t a = i == 0 ? x->types : i == 1 ? x->has : x->v[i-2];
        for (unsigned j = 0; j < 8; ++j)
            buf[8*i+j] = (uint8_t)(a >> (8*j));
    }
    return 1;
}

int th_load(const ThWorld *w, ThObj *x, const uint8_t *buf, size_t n)
{
    if (!x || !buf || n < TH_BYTES) return 0;
    ThObj y;
    for (unsigned i = 0; i < TH_WORDS+2; ++i) {
        uint64_t a = 0;
        for (unsigned j = 0; j < 8; ++j) a |= (uint64_t)buf[8*i+j] << (8*j);
        if (!i) y.types = a;
        else if (i == 1) y.has = a;
        else y.v[i-2] = a;
    }
    if (!th_valid(w,&y)) return 0;
    *x = y;
    return 1;
}
