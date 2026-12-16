// SPDX-License-Identifier: Apache-2.0
#include "e8.h"
#include <stdlib.h>
#include <string.h>

static unsigned slot(const int8_t v[8]) {
    uint32_t a = 0;
    for (int i = 0; i < 8; ++i) a = a*17u + (unsigned)(v[i]+8);
    return (a * UINT32_C(2654435769)) >> 16;
}

int e8_index(const E8Book *book, const int8_t y[8]) {
    for (unsigned i = slot(y); book->slots[i]; i = (i+1)&65535) {
        int id = book->slots[i]-1;
        if (!memcmp(y, book->y[id], 8)) return id;
    }
    return -1;
}

static bool shells(E8Book *book, int8_t v[8], int j, int rem, int sum, int max_abs, int *next) {
    if (j == 8) {
        if (rem || sum%4) return true;
        int peak = 0;
        for (int i = 0; i < 8; ++i) if (abs(v[i]) > peak) peak = abs(v[i]);
        if (max_abs > 0 && peak != max_abs) return true;
        if (max_abs < 0 && peak == -max_abs) return true;
        if (*next >= E8_LARGE) return false;
        unsigned i = slot(v);
        while (book->slots[i]) i = (i+1)&65535;
        memcpy(book->y[*next], v, 8);
        book->slots[i] = (uint16_t)++*next;
        return true;
    }
    for (int a = -8; a <= 8; ++a) {
        if (a*a > rem || (j && (a-v[0])%2)) continue;
        v[j] = (int8_t)a;
        if (!shells(book, v, j+1, rem-a*a, sum+a, max_abs, next)) return false;
    }
    return true;
}

bool e8_init(E8Book *book) {
    int8_t v[8];
    int size = 0;
    memset(book, 0, sizeof *book);
    // Each group is (squared norm, required peak or negative excluded peak).
    // Prefix both books with three high-peak orbits in otherwise unused codes.
    static const int groups[][2] = {
#ifdef E8_SHELLS
        {0,0}, {8,0}, {16,0}, {24,0}, {32,0}
#else
        {0,0}, {8,0}, {16,0}, {24,4}, {40,6}, {64,8},
        {24,-4}, {32,0}, {48,6}
#endif
    };
    for (size_t i = 0; i < sizeof groups/sizeof *groups; ++i) {
        if (!shells(book, v, 0, groups[i][0], 0, groups[i][1], &size)) return false;
        if ((i == 1 && size != 241) || (i == (E8_SMALL == 2401 ? 2u : 5u) && size != E8_SMALL)) return false;
    }
    return size == E8_LARGE;
}


E8Book book;
int init_book(void) {return e8_init(&book);}
void get_book(int8_t *dst) {memcpy(dst,book.y,sizeof(book.y));}
