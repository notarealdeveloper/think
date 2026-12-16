#ifndef THINK_VALUES_H
#define THINK_VALUES_H

#include "think.h"
#include "calendar.h"

/* One schema for dates, digit strings and signed decimal integers.
 * Digit[0] is the units place. Sign is 1 for negatives. Month and
 * Weekday start at zero in the embedding and at one in ThDate. */
typedef struct {
    ThId year, month, day, weekday, digit, sign, len;
} ThValues;

static inline int th_values(ThWorld *w, ThValues *s)
{
    if (!w || !s || w->used + 241 > 64u * TH_WORDS || w->nf + 25 > TH_FIELDS)
        return 0;
    unsigned nf = w->nf, used = w->used;
    ThValues t;
    t.year    = th_field(w, TH_DATE, "Year", TH_CAT, 14);
    t.month   = th_field(w, TH_DATE, "Month", TH_RING, 12);
    t.day     = th_field(w, TH_DATE, "Day", TH_ORD, 31);
    t.weekday = th_field(w, TH_DATE, "Weekday", TH_RING, 7);
    t.digit   = th_slots(w, TH_OBJECT, "Digit", TH_ORD, 9, 19);
    t.sign    = th_field(w, TH_DECIMAL, "Sign", TH_BITS, 1);
    t.len     = th_field(w, TH_OBJECT, "Len", TH_CAT, 5);
    if (!t.year || !t.month || !t.day || !t.weekday || !t.digit || !t.sign || !t.len) {
        w->nf = nf;
        w->used = used;
        return 0;
    }
    *s = t;
    return 1;
}

static inline int th_digits(const ThWorld *w, const ThValues *s,
                            const char *text, ThObj *out)
{
    if (!w || !s || !text || !*text || !out) return 0;
    unsigned n = 0;
    while (text[n]) {
        if (n == 19 || text[n] < '0' || text[n] > '9') return 0;
        ++n;
    }
    ThObj x = th_new(w, TH_DIGITS, 0);
    if (!th_set(w, &x, s->len, n)) return 0;
    for (unsigned i = 0; i < n; ++i)
        if (!th_set(w, &x, s->digit + i, (unsigned)(text[n-1-i] - '0'))) return 0;
    *out = x;
    return 1;
}

static inline int th_decimal(const ThWorld *w, const ThValues *s,
                             int64_t value, ThObj *out)
{
    if (!w || !s || !out) return 0;
    ThObj x = th_new(w, TH_DECIMAL, 0);
    if (!th_set(w, &x, s->sign, value < 0)) return 0;
    uint64_t mag = (uint64_t)value;
    if (value < 0) mag = 0 - mag; /* INT64_MIN has no signed magnitude. */
    unsigned n = 0;
    do {
        if (!th_set(w, &x, s->digit + n, mag % 10)) return 0;
        mag /= 10;
        ++n;
    } while (mag);
    if (!th_set(w, &x, s->len, n)) return 0;
    *out = x;
    return 1;
}

static inline int th_make_date(const ThWorld *w, const ThValues *s,
                               const char *text, ThObj *out)
{
    ThDate d;
    if (!w || !s || !out || !th_date(text, &d)) return 0;
    ThObj x = th_new(w, TH_DATE, 0);
    unsigned weekday = th_weekday(d);
    if (d.year) {
        if (!th_set(w, &x, s->year, d.year)) return 0;
        for (unsigned i = 0, y = d.year; i < 4; ++i, y /= 10)
            if (!th_set(w, &x, s->digit + i, y % 10)) return 0;
    }
    if (d.month && !th_set(w, &x, s->month, d.month - 1)) return 0;
    if (d.day && !th_set(w, &x, s->day, d.day)) return 0;
    if (weekday && !th_set(w, &x, s->weekday, weekday - 1)) return 0;
    *out = x;
    return 1;
}

/* Reject stale derived digits or weekday after low-level field edits. */
static inline int th_as_date(const ThWorld *w, const ThValues *s,
                             const ThObj *x, ThDate *out)
{
    if (!w || !s || !x || !out || !th_is(x, TH_DATE) || !th_valid(w, x)) return 0;
    ThDate d = { 0, 0, 0 };
    uint64_t v;
    if (th_get(w, x, s->year, &v)) {
        if (!v || v > 9999) return 0;
        d.year = (unsigned)v;
    }
    if (th_get(w, x, s->month, &v)) d.month = (unsigned)v + 1;
    if (th_get(w, x, s->day, &v)) {
        if (!v || v > th_cal_days(d.year, d.month)) return 0;
        d.day = (unsigned)v;
    }
    if (!d.year && !d.month) return 0;
    for (unsigned i = 0, y = d.year; i < 4; ++i, y /= 10) {
        int present = th_get(w, x, s->digit + i, &v);
        if (present != !!d.year || (present && v != y % 10)) return 0;
    }
    unsigned weekday = th_weekday(d);
    int present = th_get(w, x, s->weekday, &v);
    if (present != !!weekday || (present && v + 1 != weekday)) return 0;
    *out = d;
    return 1;
}

#endif
