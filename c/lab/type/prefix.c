/* Content prefix -> one 64-bit token -> 13 signed integer scores.
 * The column order here is part of the interface to run.py. */
#include <stdint.h>
#include <string.h>
#include "think.h"

enum {
    PNG, PDF, DESKTOP, SVG, HTML, XML, TAG, CLOSING,          /*  0 */
    STYLE, HTTP, JSON, KV, COMMA, ROWS, CSVR, TAB,           /*  8 */
    INCLUDE, DEFINE, IFNDEF, IFDEF, STRUCT, TYPEDEF, ENDIF, EXTERN,
    IMPORT, FROM, DEF, PYTHON, SELF, DOC, DECORATOR, COLONNL,
    PACKAGE, USE, STRICT, WARNINGS, SUB, PERL, MY, ARROW,
    FUNCTION, VAR, LET, CONST, RETURN, RARROW, TRUE, PROTOTYPE,
    COLOR, BACKGROUND, BRACE, SEMI, CSS, RULE, AT, PIXEL,
    COMMENT, SLASHES, HASH, DOUBLE, EQ, DOLLAR, BRACKETS, PARENS
};
typedef struct { uint64_t strong, medium, weak, against; } Key;
#define F(b) (UINT64_C(1) << (b))
static const Key keys[] = {
    /* C headers */
    { F(INCLUDE)|F(DEFINE)|F(IFNDEF)|F(IFDEF)|F(ENDIF)|F(TYPEDEF)|F(STRUCT)|F(EXTERN),
      F(COMMENT)|F(HASH), F(SEMI)|F(SLASHES)|F(PARENS), F(DEF)|F(FUNCTION) },
    /* Python */
    { F(PYTHON)|F(IMPORT)|F(DEF)|F(DOC)|F(SELF), F(FROM)|F(DECORATOR)|F(COLONNL),
      F(HASH)|F(EQ)|F(RETURN)|F(PARENS), F(SEMI)|F(BRACE) },
    /* Perl modules */
    { F(PACKAGE)|F(STRICT)|F(WARNINGS)|F(PERL)|F(SUB)|F(MY),
      F(USE)|F(ARROW)|F(DOLLAR), F(SEMI)|F(HASH), F(FUNCTION) },
    /* JavaScript */
    { F(FUNCTION)|F(VAR)|F(LET)|F(RARROW)|F(PROTOTYPE), F(RETURN)|F(CONST)|F(TRUE)|F(SLASHES),
      F(BRACE)|F(SEMI)|F(EQ)|F(PARENS), F(INCLUDE)|F(PACKAGE)|F(JSON) },
    /* CSS */
    { F(COLOR)|F(BACKGROUND)|F(CSS)|F(PIXEL), F(RULE)|F(AT),
      F(BRACE)|F(SEMI)|F(COMMENT), F(TAG)|F(FUNCTION)|F(PARENS)|F(JSON) },
    /* JSON */
    { F(JSON)|F(KV), F(DOUBLE)|F(BRACE), F(COMMA)|F(BRACKETS), F(SEMI)|F(EQ)|F(DESKTOP) },
    /* CSV */
    { F(CSVR), F(ROWS)|F(COMMA), F(DOUBLE)|F(TAB), F(SEMI)|F(KV)|F(BRACE)|F(PARENS) },
    /* generic XML */
    { F(XML), F(TAG)|F(CLOSING), F(HTTP)|F(EQ), F(SVG)|F(HTML) },
    /* SVG */
    { F(SVG), F(TAG)|F(STYLE), F(HTTP), F(HTML) },
    /* HTML */
    { F(HTML), F(TAG)|F(CLOSING), F(HTTP), F(SVG) },
    /* Desktop files */
    { F(DESKTOP), F(BRACKETS)|F(EQ), 0, F(SEMI)|F(BRACE) },
    { F(PNG), 0, 0, 0 },
    { F(PDF), 0, 0, 0 }
};

int scores(uint64_t q, int *out)
{
    unsigned best = 0;
    int high = -100;
    for (unsigned i = 0; i < sizeof keys / sizeof *keys; ++i) {
        Key k = keys[i];
        int s = 12 * (int)th_pop(q & k.strong) + 3 * (int)th_pop(q & k.medium)
              + (int)th_pop(q & k.weak) - 8 * (int)th_pop(q & k.against);
        if (out) out[i] = s;
        if (s > high) { best = i; high = s; }
    }
    return (int)best;
}

static ThWorld w;
static ThId bit0;

int init_prefix(void)
{
    th_init(&w);
    bit0 = th_slots(&w,TH_OBJECT,"evidence",TH_BITS,1,64);
    return bit0 != 0;
}

static const char *patterns[64] = {
    NULL, NULL, "[Desktop Entry]", "<svg", "<html", "<?xml", "<", "</",
    "style=", "http", NULL, NULL, ",", NULL, NULL, "\t",
    "#include", "#define", "#ifndef", "#ifdef", "struct ", "typedef ", "#endif", "extern ",
    "import ", "from ", "def ", "python", "self.", "\"\"\"", "\n@", ":\n",
    "package ", "use ", "use strict", "use warnings", "sub ", "perl", "my $", "->",
    "function", "var ", "let ", "const ", "return ", "=>", "true", ".prototype",
    "color:", "background", "{", ";", "font-", "{\n", "@", "px",
    "/*", "//", "#", "\"", "=", "$", "[", "("
};

/* Test harness supplies pointers to NUL-terminated prefixes, one per file.
 * For text we only examine bytes before the first NUL. */
static uint64_t encode(const char *p)
{
    uint64_t x = 0;
    for (unsigned i = 0; i < 64; ++i)
        if (patterns[i] && strstr(p,patterns[i])) th_set64(&w,&x,bit0+i,1);
    if (!strncmp(p,"\x89PNG\r\n\032\n",8)) x |= F(PNG);
    if (!strncmp(p,"%PDF-",5)) x |= F(PDF);
    if (strstr(p,"<!DOCTYPE html") || strstr(p,"<HTML") || strstr(p,"<head>")) x |= F(HTML);
    if (strstr(p,"[Desktop Action") || strstr(p,"[Desktop Entry")) x |= F(DESKTOP);
    if (strstr(p,"'''") != NULL) x |= F(DOC);
    p += strspn(p," \t\r\n");
    if (*p == '{' || *p == '[') x |= F(JSON);
    unsigned commas = 0, lines = 0, previous = 0, equal = 0;
    for (; *p; ++p) {
        if (*p == '"' && p[1+strspn(p+1," \t")] == ':') x |= F(KV);
        if (*p == ',') ++commas;
        if (*p == '\n') {
            if (previous == commas && commas) ++equal;
            previous = commas;
            commas = 0;
            ++lines;
        }
    }
    if (lines > 1) x |= F(ROWS);
    if (equal >= 1 && 2*equal >= lines-1) x |= F(CSVR);
    return x;
}

void prefix_batch(size_t n, const char **input, uint64_t *out)
{
    for (size_t i = 0; i < n; ++i) out[i] = encode(input[i]);
}

void score_batch(size_t n, const uint64_t *input, int *out)
{
    for (size_t i = 0; i < n; ++i) out[i] = scores(input[i],NULL);
}

/* A one-pass fit. Each feature is 0 or 1. For each class, store the
 * empirical fraction of ones on a 0..256 scale, rounded down. */
typedef struct { uint16_t mean[13][64]; int32_t norm[13]; } Centroids;

int fit(Centroids *m, size_t n, const uint64_t *x, const int *y)
{
    if (n > UINT32_MAX / 256u) return 0;
    uint32_t sums[13][64] = {{0}}, counts[13] = {0};
    for (size_t i = 0; i < n; ++i) {
        if (y[i] < 0 || y[i] >= 13) return 0;
        ++counts[y[i]];
        for (unsigned j = 0; j < 64; ++j)
            sums[y[i]][j] += (x[i] >> j) & 1;
    }
    for (unsigned k = 0; k < 13; ++k) {
        if (!counts[k]) return 0;
        m->norm[k] = 0;
        for (unsigned j = 0; j < 64; ++j) {
            int32_t v = sums[k][j] * 256u / counts[k];
            m->mean[k][j] = (uint16_t)v;
            m->norm[k] += v * v;
        }
    }
    return 1;
}

/* Nearest squared distance, dropping the class-independent ||x||².
 * Optionally add a fixed prior, one mismatch worth four rule points. */
void predict(const Centroids *m, size_t n, const uint64_t *x, int *out, int prior)
{
    for (size_t i = 0; i < n; ++i) {
        int fixed[13] = {0};
        if (prior) scores(x[i],fixed);
        int32_t high = INT32_MIN;
        for (unsigned k = 0; k < 13; ++k) {
            int32_t dot = 0;
            for (unsigned j = 0; j < 64; ++j)
                dot += (int32_t)((x[i] >> j) & 1) * m->mean[k][j];
            int32_t s = 512 * dot - m->norm[k] + fixed[k] * 16384;
            if (s > high) { high = s; out[i] = (int)k; }
        }
    }
}
