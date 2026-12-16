#include <stdio.h>
#include <inttypes.h>
#include "think.h"
#include "text.h"
#include "values.h"
#include "memory.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed %s\n", #x); return 1; } } while (0)

static int walk(const ThWorld *w, ThObj *x, uint64_t arg, uint64_t *out)
{
    (void)w; (void)x;
    *out = arg * 2;
    return 1;
}

static int fly(const ThWorld *w, ThObj *x, uint64_t arg, uint64_t *out)
{
    (void)w; (void)x;
    *out = arg * 10;
    return 1;
}

int main(void)
{
    static ThWorld w;
    uint64_t keys[64], n;
    th_init(&w);
    th_basis(keys,42);
    CHECK(th_distribute(&w,keys));

    ThId animal = th_subclass(&w,"Animal",TH_OBJECT);
    ThId walker = th_subclass(&w,"Walker",animal);
    ThId flyer  = th_subclass(&w,"Flyer",animal);
    ThId duck   = th_class(&w,"Duck",(ThId[]){walker,flyer},2);
    ThId goose  = th_class(&w,"Goose",(ThId[]){flyer,walker},2);
    ThId awake  = th_field(&w,animal,"Awake",TH_BITS,1);
    ThId color  = th_field(&w,animal,"Color",TH_WALSH,8);
    ThId age    = th_field(&w,animal,"Age",TH_ORD,32);
    CHECK(th_default(&w,animal,awake,1));
    CHECK(th_bind(&w,walker,"move",walk) && th_bind(&w,flyer,"move",fly));

    ThObj a = th_new(&w,duck,77), b = th_new(&w,goose,88);
    CHECK(th_is(&a,animal) && th_is(&a,flyer) && !th_is(&a,goose));
    CHECK(th_call(&w,&a,"move",3,&n));
    printf("Duck(Walker, Flyer) moves %" PRIu64 " units\n",n);
    CHECK(th_call(&w,&b,"move",3,&n));
    printf("Goose(Flyer, Walker) moves %" PRIu64 " units\n",n);

    CHECK(th_set(&w,&a,age,5) && th_set(&w,&a,color,3));
    uint64_t old = a.v[0];
    CHECK(th_set(&w,&a,awake,0));
    CHECK(th_get(&w,&a,age,&n) && n == 5);
    CHECK(th_get(&w,&a,color,&n) && n == 3);
    printf("Changed Awake, flipped %u physical bits, age and color survived\n",
           th_pop(old ^ a.v[0]));

    ThObj examples[] = {a,a};
    CHECK(th_set(&w,&examples[0],age,1) && th_set(&w,&examples[1],age,20));
    CHECK(th_nearest(&w,&a,examples,2) == examples);
    printf("Similarity to age 1 and age 20, out of 1000, is %d and %d\n",
           th_sim(&w,&a,&examples[0]), th_sim(&w,&a,&examples[1]));

    ThObj rows[2];
    ThMemory vocabulary = {rows,0,2};
    ThId friend = th_field(&w,animal,"Friend",TH_CAT,2);
    CHECK(th_link(&w,&a,friend,&vocabulary,animal,th_intern(&w,&vocabulary,&b)));
    CHECK(th_is(th_follow(&w,&a,friend,&vocabulary,animal),goose));

    uint64_t x,y,z,u;
    CHECK(th_word("jababa",&x) && th_word("jabaga",&y));
    CHECK(th_word("banana",&z) && th_word("zyzygy",&u));
    printf("jababa vs jabaga, banana, zyzygy -> %u, %u, %u\n",
           th_matches(x,y),th_matches(x,z),th_matches(x,u));

    /* A new schema can reuse the same storage. */
    th_init(&w);
    ThValues fields;
    ThDate date;
    CHECK(th_values(&w,&fields));
    CHECK(th_make_date(&w,&fields,"September 17th, 03",&a));
    CHECK(th_as_date(&w,&fields,&a,&date));
    CHECK(th_get(&w,&a,fields.digit + 3,&n));
    printf("September 17th, 03 -> %04u-%02u-%02u with Year.Digit[3] = %" PRIu64 "\n",
           date.year,date.month,date.day,n);
    printf("%zu bytes per object, %zu bytes per shared world\n",sizeof a,sizeof w);
    return 0;
}
