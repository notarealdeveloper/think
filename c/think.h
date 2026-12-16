#ifndef THINK_H
#define THINK_H

#include <stddef.h>
#include "bits.h"

/* Use identical settings for every translation unit. */
#ifndef TH_WORDS
#define TH_WORDS 4
#endif
#ifndef TH_TYPES
#define TH_TYPES 32
#endif
#ifndef TH_FIELDS
#define TH_FIELDS 64
#endif
#ifndef TH_METHODS
#define TH_METHODS 16
#endif
#if TH_TYPES < 15 || TH_TYPES > 64 || TH_FIELDS < 1 || TH_FIELDS > 64 || TH_WORDS < 1 || TH_WORDS > 1023 || TH_METHODS < 1
#error "Invalid think configuration"
#endif

typedef unsigned ThId; /* Both types and fields start at 1. Zero signals failure. */
enum {
    TH_OBJECT = 1, TH_TYPE, TH_INT, TH_BOOL, TH_STR, TH_WORD, TH_DIGITS,
    TH_DATE, TH_SEQUENCE, TH_TUPLE, TH_LIST, TH_SET, TH_DICT, TH_SENTENCE, TH_DECIMAL
};

/* Value encodings. The width is a bit budget, not a vocabulary size. */
typedef enum {
    TH_BITS,     /* bitwise agreement */
    TH_CAT,      /* exact equality */
    TH_WALSH,    /* 0..7 in eight bits */
    TH_ORD,      /* 0..width in thermometer code */
    TH_RING,     /* 0..width-1 on a circle */
    TH_SIGNED,   /* two's complement, use th_set_int and th_get_int */
    TH_LEX       /* lowercase word in 60 bits */
} ThKind;

/* The entire instance is its embedding. Nothing here points to a dictionary. */
typedef struct {
    uint64_t types, has, v[TH_WORDS];
} ThObj;

typedef struct ThWorld ThWorld;
typedef int (*ThFn)(const ThWorld *, ThObj *, uint64_t, uint64_t *);

typedef struct {
    const char *name;
    uint8_t mro[TH_TYPES], n;
    uint64_t ancestors;
    ThObj self, defaults;
} ThType;

typedef struct {
    const char *name;
    uint16_t offset;
    uint8_t owner, index, width, kind;
} ThField;

typedef struct {
    const char *name;
    ThId owner;
    ThFn fn;
} ThMethod;

struct ThWorld {
    ThType types[TH_TYPES + 1];
    ThField fields[TH_FIELDS + 1];
    ThMethod methods[TH_METHODS];
    const uint64_t *keys; /* optional borrowed orthonormal basis */
    unsigned nt, nf, nm, used;
};

void th_init(ThWorld *w);
int th_distribute(ThWorld *w, const uint64_t keys[64]); /* before defining fields */
ThId th_class(ThWorld *w, const char *name, const ThId *bases, unsigned n);
ThId th_subclass(ThWorld *w, const char *name, ThId base);
ThId th_metaclass(ThWorld *w, const char *name, ThId meta, const ThId *bases, unsigned n);
ThId th_find(const ThWorld *w, const char *name);
ThId th_typeof(const ThObj *x);
int th_is(const ThObj *x, ThId type);
int th_issub(const ThWorld *w, ThId type, ThId base);
ThObj *th_class_object(ThWorld *w, ThId type);
int th_bind(ThWorld *w, ThId type, const char *name, ThFn fn);
ThFn th_method(const ThWorld *w, ThId type, const char *name, ThId after);
int th_call(const ThWorld *w, ThObj *x, const char *name, uint64_t arg, uint64_t *out);

/* Names are borrowed for the lifetime of the world. th_slots reserves
 * count consecutive keys. th_attr resolves a name and index in C3 order. */
ThId th_slots(ThWorld *w, ThId owner, const char *name, ThKind kind, unsigned width, unsigned count);
ThId th_field(ThWorld *w, ThId owner, const char *name, ThKind kind, unsigned width);
ThId th_attr(const ThWorld *w, ThId type, const char *name, unsigned index);
/* Dense first-word records. The caller knows the type and initializes all fields. */
int th_set64(const ThWorld *w, uint64_t *x, ThId key, uint64_t value);
int th_get64(const ThWorld *w, uint64_t x, ThId key, uint64_t *out);
int th_default(ThWorld *w, ThId type, ThId key, uint64_t value);
ThObj th_new(const ThWorld *w, ThId type, uint64_t seed);
int th_set(const ThWorld *w, ThObj *x, ThId key, uint64_t value);
int th_get(const ThWorld *w, const ThObj *x, ThId key, uint64_t *out);
int th_set_int(const ThWorld *w, ThObj *x, ThId key, int64_t value);
int th_get_int(const ThWorld *w, const ThObj *x, ThId key, int64_t *out);
int th_has(const ThObj *x, ThId key);
int th_del(const ThWorld *w, ThObj *x, ThId key);
int th_assign(const ThWorld *w, ThObj *x, ThId key, const ThObj *source);
int th_valid(const ThWorld *w, const ThObj *x);

/* Similarities are integers from 0 to 1000. -1 signals a bad input. */
int th_sim(const ThWorld *w, const ThObj *a, const ThObj *b);
const ThObj *th_nearest(const ThWorld *w, const ThObj *query, const ThObj *rows, size_t n);
#define TH_BYTES (8u * (TH_WORDS + 2u))
int th_save(const ThWorld *w, const ThObj *x, uint8_t *buf, size_t n);
int th_load(const ThWorld *w, ThObj *x, const uint8_t *buf, size_t n);

#endif
