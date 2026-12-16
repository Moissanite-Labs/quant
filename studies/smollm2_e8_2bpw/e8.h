// SPDX-License-Identifier: Apache-2.0
#ifndef PCWSC_E8_H
#define PCWSC_E8_H
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef E8_SHELLS
enum { E8_SMALL = 2401, E8_LARGE = 26641, E8_ROOTS = 240 };
#else
enum { E8_SMALL = 3985, E8_LARGE = 31361, E8_ROOTS = 240 };
#endif
typedef struct {
    int8_t y[E8_LARGE][8];           // 2 * lattice point, ordered by group then lex
    uint16_t slots[65536];           // encoder only
} E8Book;

bool e8_init(E8Book *book);
int e8_index(const E8Book *book, const int8_t y[8]);
#endif
