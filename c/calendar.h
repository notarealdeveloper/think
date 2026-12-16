#ifndef THINK_CALENDAR_H
#define THINK_CALENDAR_H

#include <stddef.h>

/* Proleptic Gregorian calendar. Zero means the component is absent. */
typedef struct { unsigned year, month, day; } ThDate;

static inline unsigned th_year(unsigned yy)
{
    return yy < 30 ? 2000 + yy : yy < 100 ? 1900 + yy : yy;
}

static inline unsigned th_cal_days(unsigned y, unsigned m)
{
    static const unsigned char days[] = { 0,31,28,31,30,31,30,31,31,30,31,30,31 };
    /* February 29 is possible if the year is unknown. */
    if (m == 2 && y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)) return 29;
    return m <= 12 ? days[m] : 0;
}

/* Monday = 1, Sunday = 7. Return zero for an incomplete or invalid date. */
static inline unsigned th_weekday(ThDate d)
{
    static const unsigned char offset[] = { 0,0,3,2,5,0,3,5,1,4,6,2,4 };
    if (!d.year || d.year > 9999 || !d.day ||
        d.day > th_cal_days(d.year, d.month)) return 0;
    unsigned y = d.year - (d.month < 3);
    unsigned w = y + y/4 - y/100 + y/400 + offset[d.month] + d.day;
    return (w + 6) % 7 + 1;
}

static inline const char *th_cal_skip(const char *p)
{
    while (*p == ' ' || *p == '\t') ++p;
    return p;
}

/* Consume at most four digits. Any surplus will fail the delimiter check. */
static inline unsigned th_cal_number(const char **p, unsigned *out)
{
    unsigned n = 0;
    *out = 0;
    while (n < 4 && **p >= '0' && **p <= '9') {
        *out = 10 * (*out) + (unsigned)(**p - '0');
        ++(*p);
        ++n;
    }
    return n;
}

static inline unsigned th_cal_year(const char **p)
{
    unsigned y, n = th_cal_number(p, &y);
    return n == 2 ? th_year(y) : n == 4 ? y : 0;
}

static inline char th_cal_lower(char c)
{
    return c >= 'A' && c <= 'Z' ? (char)(c - 'A' + 'a') : c;
}

static inline unsigned th_cal_month(const char **p)
{
    static const char *const names[] = {
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december"
    };
    for (unsigned i = 0; i < 12; ++i) {
        unsigned n = 0;
        while (names[i][n] && names[i][n] == th_cal_lower((*p)[n])) ++n;
        if (n == 3 || !names[i][n]) {
            *p += n;
            return i + 1;
        }
    }
    return 0;
}

static inline int th_cal_english(const char *p, ThDate *d)
{
    d->month = th_cal_month(&p);
    if (!d->month) return 0;
    const char *next = th_cal_skip(p);
    if (!*next) return 1;
    if (p == next) return 0;
    p = next;
    unsigned value, digits = th_cal_number(&p, &value);
    if (digits == 4) {
        d->year = value;
        return value && !*th_cal_skip(p);
    }
    if (!value || digits > 2) return 0;
    d->day = value;
    char c = th_cal_lower(*p);
    if (c >= 'a' && c <= 'z') {
        static const char *const suffix[] = { "th", "st", "nd", "rd" };
        unsigned last = value % 10;
        const char *s = suffix[(value / 10 == 1 || last > 3) ? 0 : last];
        if (c != s[0] || th_cal_lower(p[1]) != s[1]) return 0;
        p += 2;
    }
    next = th_cal_skip(p);
    if (!*next) return 1;
    if (*next == ',') p = th_cal_skip(next + 1);
    else if (p == next) return 0;
    else p = next;
    d->year = th_cal_year(&p);
    return d->year && !*th_cal_skip(p);
}

/* Accept YY or YYYY, optionally followed by -MM or -MM-DD.
 * English full or three-letter month names accept an optional day and
 * year ("September 17th, 03", "Apr 11", "January 2003"). A lone
 * two-digit number after a month is a day. On failure leave out alone.
 */
static inline int th_date(const char *text, ThDate *out)
{
    if (!text || !out) return 0;
    ThDate d = { 0, 0, 0 };
    const char *p = th_cal_skip(text);
    if (*p >= '0' && *p <= '9') {
        d.year = th_cal_year(&p);
        if (!d.year) return 0;
        if (*p == '-') {
            ++p;
            if (th_cal_number(&p, &d.month) != 2 || !d.month) return 0;
            if (*p == '-') {
                ++p;
                if (th_cal_number(&p, &d.day) != 2 || !d.day) return 0;
            }
        }
        if (*th_cal_skip(p)) return 0;
    } else if (!th_cal_english(p, &d)) return 0;
    if (d.month > 12 || d.day > th_cal_days(d.year, d.month)) return 0;
    *out = d;
    return 1;
}

#endif
