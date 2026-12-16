/* One 64-bit record per sample. Eight categorical channels, eight levels.
 * Remember a labeled example by writing one word. No optimizer. */
#include <stdio.h>
#include "think.h"

static ThWorld w;
static ThId channel;

static int sample(const char *s, uint64_t *out)
{
    uint64_t row = 0;
    for (unsigned i = 0; i < 8; ++i)
        if (!s[i] || !th_set64(&w,&row,channel+i,(unsigned)(s[i]-'0'))) return 0;
    *out = row;
    return 1;
}

int main(void)
{
    th_init(&w);
    ThId type = th_subclass(&w,"Sample",TH_OBJECT);
    channel = th_slots(&w,type,"Channel",TH_WALSH,8,8);
    uint64_t memory[2], query, n;
    if (!channel || !sample("10370124",&memory[0]) ||
        !sample("61204371",&memory[1]) || !sample("10370121",&query)) return 1;
    for (unsigned i = 0; i < 2; ++i) {
        unsigned hits = 8 - th_pop(memory[i] ^ query) / 4;
        printf("Example %u matches %u of 8 channels\n",i,hits);
    }
    if (!th_get64(&w,query,channel+7,&n)) return 1;
    printf("Channel[7] was %u. Changing it to 4.\n",(unsigned)n);
    if (!th_set64(&w,&query,channel+7,4) || query != memory[0]) return 1;
    puts("Now the entire word equals example 0.");
    return 0;
}
