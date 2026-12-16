#include <assert.h>
#include "prefix.c"

int main(void)
{
    const char *p[] = {
        "#ifndef H\n#define H\ntypedef struct box {};\n#endif",
        "from time import sleep\ndef foo():\n    return 42\n",
        "package Text; use strict; use warnings; my $x = 1;",
        "var foo = function() { return true; };",
        ".foo {\n background: blue; color: red; font-size: 16px; }",
        "{\"x\": 1, \"y\": 2}", "id,count\n1,3\n2,6\n",
        "<?xml version=\"1.0\"?><short/>", "<?xml version=\"1.0\"?><svg></svg>",
        "<!DOCTYPE html><html><head></head></html>",
        "[Desktop Entry]\nName=Test\n", "\x89PNG\r\n\032\n", "%PDF-1.3"
    };
    uint64_t tokens[13];
    int labels[13], pred[13];
    Centroids m;
    assert(init_prefix());
    prefix_batch(13,p,tokens);
    score_batch(13,tokens,labels);
    for (int i = 0; i < 13; ++i) assert(labels[i] == i);
    assert(!fit(&m,12,tokens,labels));
    assert(fit(&m,13,tokens,labels));
    for (int prior = 0; prior < 2; ++prior) {
        predict(&m,13,tokens,pred,prior);
        for (int i = 0; i < 13; ++i) assert(pred[i] == i);
    }
    return 0;
}
