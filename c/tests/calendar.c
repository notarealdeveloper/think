#include "calendar.h"

#define CHECK(p) do { if (!(p)) return __LINE__; } while (0)

int main(void)
{
    const struct { const char *text; unsigned y, m, d, w; } cases[] = {
        { "0001-01-01",       1, 1,  1, 1 },
        { "2021-07-25",    2021, 7, 25, 7 },
        { "00-02-29",      2000, 2, 29, 2 },
        { "1999-12-31",    1999,12, 31, 5 },
        { "September 17th, 03", 2003, 9, 17, 3 },
        { "APRIL 11th",       0, 4, 11, 0 },
        { "February 22nd",    0, 2, 22, 0 },
        { "  feb 29TH ",      0, 2, 29, 0 },
        { "Jan 1st 1970",  1970, 1,  1, 4 },
        { "dec 23rd,99",   1999,12, 23, 4 },
        { "May 2004",      2004, 5,  0, 0 },
        { "January",          0, 1,  0, 0 },
        { "2008-03",       2008, 3,  0, 0 },
        { "98",            1998, 0,  0, 0 },
        { "08",            2008, 0,  0, 0 }
    };
    const char *bad[] = {
        "", " ", "0000", "1", "123", "20000", "1999-0", "2024-01-3",
        "2000-00", "2000-13", "2000-04-31", "2000-05-00", "1900-02-29",
        "2100-02-29", "2025-12-31x", "2024-12-", "August 13rd", "Jan 12nd",
        "Jan 1s", "Jan 1st,", "Jan 1st2022", "Jan 1st, 0000", "April 31",
        "Feb 29, 23", "mar 2, 20234", "Apr 0", "Jan1", "Janu", "Januaryx"
    };
    CHECK(th_year(29) == 2029 && th_year(30) == 1930 && th_year(1998) == 1998);
    ThDate d;
    CHECK(!th_date(NULL, &d) && !th_date("2026", NULL));
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
        CHECK(th_date(cases[i].text, &d));
        CHECK(d.year == cases[i].y && d.month == cases[i].m && d.day == cases[i].d);
        CHECK(th_weekday(d) == cases[i].w);
    }
    for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
        CHECK(!th_date(bad[i], &d));
        CHECK(d.year == 2008 && !d.month && !d.day);
    }
    CHECK(!th_weekday((ThDate){ 2023, 2, 29 }));
    CHECK(!th_weekday((ThDate){ 2000, 13, 1 }));
    CHECK(!th_weekday((ThDate){ 2000, 0, 1 }));

    /* A complete 400-year Gregorian cycle begins on Monday. */
    unsigned w = 1;
    for (unsigned y = 1; y <= 400; ++y) {
        for (unsigned m = 1; m <= 12; ++m) {
            unsigned days = m == 2 ? 28 + (y % 4 == 0 && (y % 100 != 0 || y == 400))
                                   : 31 - (m == 4 || m == 6 || m == 9 || m == 11);
            for (unsigned day = 1; day <= days; ++day) {
                CHECK(th_weekday((ThDate){ y, m, day }) == w);
                w = w % 7 + 1;
            }
        }
    }
    CHECK(w == 1);
    return 0;
}
