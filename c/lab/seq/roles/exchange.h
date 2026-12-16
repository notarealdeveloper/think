#ifndef ROLE_EXCHANGE_H
#define ROLE_EXCHANGE_H
#include <stdint.h>

uint32_t role_log(uint32_t n);
int exchange(int vocab, int k, int f, int passes, const int *off, const int *feat,
             const int *num, int *group);

#endif
