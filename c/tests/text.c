#include "text.h"
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void words(void)
{
    uint64_t a, b, c, d;
    assert(th_word("jababa", &a) && th_word("jabaga", &b));
    assert(th_word("banana", &c) && th_word("zyzygy", &d));
    assert(th_matches(a,b) == 5 && th_matches(a,c) == 3 && th_matches(a,d) == 0);
    printf("jababa matches jabaga, banana, zyzygy in %u, %u, %u positions\n",
           th_matches(a,b), th_matches(a,c), th_matches(a,d));
    assert(th_set_letter(&a, 4, 'g') && a == b);
    for (unsigned i = 0; i < 6; ++i) assert(th_letter(c, i) == "banana"[i]);
    assert(th_matches(c,c) == 6 && th_matches(c, 0) == 0);
    assert(th_word("abcdefghijkl", &a));
    assert(!th_word_valid(a | (UINT64_C(1) << 60)));
    for (unsigned i = 0; i < 12; ++i) {
        for (unsigned code = 0; code < 32; ++code) {
            uint64_t packed = 0;
            for (unsigned p = 0; p < 5; ++p)
                packed |= (uint64_t)((code >> p) & 1u) << (i + 12 * p);
            assert(th_word_valid(packed) == (code <= 26));
        }
        for (char ch = 'a'; ch <= 'z'; ++ch) {
            b = a;
            assert(th_set_letter(&b, i, ch));
            assert(th_letter(b, i) == ch);
            assert(th_word_valid(b));
            assert(th_matches(a, b) == 11u + (th_letter(a,i) == ch));
            assert(th_set_letter(&b, i, 0) && !th_letter(b, i));
            assert(th_matches(b, b) == 11);
        }
    }
    b = a;
    assert(!th_word("abcdefghijklm", &a) && !th_word("Foo", &a));
    assert(!th_set_letter(&a, 0, '0') && !th_set_letter(&a, 12, 'a'));
    assert(a == b && th_letter(a, 12) == 0);
    assert(th_word("", &a) && a == 0);
}

static void sentences(void)
{
    uint64_t buf[10];
    ThText list[8];
    char out[64];
    size_t n;
    assert(th_sentence("This is a brain", buf, 4, list, 4, &n) && n == 4);
    assert(th_spell(list[0], out, sizeof out) && !strcmp(out, "This"));
    assert(th_spell(list[3], out, sizeof out) && !strcmp(out, "brain"));
    assert(th_text_get(list[3], 2) == 'a' && !th_text_get(list[3], 5));
    assert(th_text_set(list[3], 0, 't') && !th_text_set(list[3], 5, 's'));
    assert(th_spell(list[3], out, 6) && !strcmp(out, "train"));
    assert(!th_spell(list[3], out, 5));
    assert(!th_sentence("This is a brain", buf, 3, list, 4, &n) && !n);
    assert(!th_sentence("This is a brain", buf, 4, list, 3, &n) && !n);
    assert(th_sentence(" \t\n", NULL, 0, NULL, 0, &n) && !n);
    assert(th_sentence("\tIt's  supercalifragilisticexpialidocious,\n42!", buf, 10, list, 8, &n));
    assert(n == 5 && list[1].len == 34);
    assert(th_spell(list[0], out, sizeof out) && !strcmp(out, "It's"));
    assert(th_spell(list[1], out, sizeof out) && !strcmp(out, "supercalifragilisticexpialidocious"));
    assert(th_text_get(list[2],0) == ',' && th_text_get(list[4],0) == '!');
    assert(th_text_set(list[1], 33, 'x') && th_text_get(list[1],33) == 'x');
    assert(th_spell(list[3], out, 3) && !strcmp(out, "42"));
}

static void bytes(void)
{
    uint64_t seed = 23, p[8], q[8];
    char a[65], b[65], out[65];
    ThText x, y;
    assert(!th_text("123456789", p, 1, &x));
    assert(th_text_size(8) == 1 && th_text_size(9) == 2);
    for (size_t m = 0; m <= 64; ++m) {
        for (size_t n = 0; n <= 64; ++n) {
            size_t hits = 0;
            for (size_t i = 0; i < 64; ++i) {
                a[i] = (char)(1 + th_random(&seed) % 255);
                b[i] = i % 2 ? a[i] : (char)(1 + th_random(&seed) % 255);
                if (i < m && i < n && a[i] == b[i]) ++hits;
            }
            a[m] = b[n] = 0;
            assert(th_text(a, p, 8, &x) && th_text(b, q, 8, &y));
            assert(th_text_matches(x, y) == hits && th_text_matches(y, x) == hits);
            assert(th_spell(x, out, m + 1) && !memcmp(a, out, m+1));
        }
    }
}

int main(void)
{
    words();
    sentences();
    bytes();
    return 0;
}
