#include "values.h"
#undef NDEBUG
#include <assert.h>

static void check_digits(const ThWorld *w, const ThValues *s, const ThObj *x,
                         const char *digits)
{
    uint64_t n, v;
    assert(th_valid(w, x) && th_get(w, x, s->len, &n) && n >= 1 && n <= 19);
    for (unsigned i = 0; i < n; ++i) {
        assert(th_get(w, x, s->digit + i, &v));
        assert(v == (unsigned)(digits[n-i-1] - '0'));
    }
    assert(digits[n] == 0);
    for (unsigned i = (unsigned)n; i < 19; ++i) assert(!th_has(x, s->digit + i));
}

int main(void)
{
    ThWorld w;
    ThValues s;
    ThObj a, b, c;
    ThDate d;
    uint64_t v;
    th_init(&w);
    assert(th_values(&w, &s) && w.used == 241 && w.nf == 25);
    assert(th_attr(&w, TH_DATE, "Digit", 3) == s.digit + 3);
    assert(th_attr(&w, TH_DIGITS, "Digit", 18) == s.digit + 18);
    assert(th_attr(&w, TH_DECIMAL, "Digit", 19) == 0);
    assert(th_digits(&w, &s, "42069", &a) && th_is(&a, TH_DIGITS));
    check_digits(&w, &s, &a, "42069");
    assert(th_digits(&w, &s, "0042", &a));
    assert(!th_digits(&w, &s, "", &a) && !th_digits(&w, &s, "1x3", &a));
    assert(!th_digits(&w, &s, "12345678901234567890", &a));
    check_digits(&w, &s, &a, "0042");
    assert(th_decimal(&w, &s, INT64_MIN, &a) && th_is(&a, TH_DECIMAL));
    check_digits(&w, &s, &a, "9223372036854775808");
    assert(th_get(&w, &a, s.sign, &v) && v == 1);
    assert(th_decimal(&w, &s, INT64_MAX, &a));
    check_digits(&w, &s, &a, "9223372036854775807");
    assert(th_get(&w, &a, s.sign, &v) && v == 0);
    assert(th_decimal(&w, &s, 0, &a));
    check_digits(&w, &s, &a, "0");
    assert(!th_as_date(&w, &s, &a, &d));

    assert(th_make_date(&w, &s, "2021-07-25", &a) && th_is(&a, TH_DATE));
    assert(th_get(&w, &a, s.year, &v) && v == 2021);
    assert(th_get(&w, &a, s.month, &v) && v == 6);
    assert(th_get(&w, &a, s.day, &v) && v == 25);
    assert(th_get(&w, &a, s.weekday, &v) && v == 6);
    assert(th_get(&w, &a, s.digit + 2, &v) && v == 0);
    assert(th_as_date(&w, &s, &a, &d) && d.year == 2021 && d.month == 7 && d.day == 25);
    assert(th_set(&w, &a, s.year, 2022) && !th_as_date(&w, &s, &a, &d));
    assert(th_make_date(&w, &s, "September 17th, 03", &a));
    assert(th_make_date(&w, &s, "2003-09-17", &b) && th_sim(&w, &a, &b) == 1000);
    assert(th_del(&w, &a, s.weekday) && !th_as_date(&w, &s, &a, &d));
    assert(th_make_date(&w, &s, "February 29th", &a));
    assert(!th_make_date(&w, &s, "1900-02-29", &a));
    assert(!th_has(&a, s.year) && !th_has(&a, s.weekday));
    assert(th_as_date(&w, &s, &a, &d) && !d.year && d.month == 2 && d.day == 29);
    assert(th_make_date(&w, &s, "January", &a));
    assert(th_make_date(&w, &s, "December", &b));
    assert(th_make_date(&w, &s, "July", &c));
    assert(th_sim(&w, &a, &b) > th_sim(&w, &a, &c));
    assert(th_make_date(&w, &s, "08", &a));
    assert(th_make_date(&w, &s, "2008", &b));
    assert(th_make_date(&w, &s, "1908", &c));
    assert(th_sim(&w, &a, &b) > th_sim(&w, &a, &c));
    return 0;
}
