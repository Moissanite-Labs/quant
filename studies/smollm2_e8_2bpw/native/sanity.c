// SPDX-License-Identifier: Apache-2.0
// Standalone ASan/UBSan harness. The caller supplies the 256 base vectors
// on stdin. Check all sign/rank pairs against a signed scalar reference
// without using the optimized bitplane construction.
#include "decode.c"
#include <stdio.h>

static int8_t base[256][8];
static uint8_t codes[D*M/4],scales[D*M/16];
static double actual[D];
static int8_t ticks[M];

static int exercise(int k,int group) {
    Matrix w={.rows=D,.cols=k,.bits=group,.data=codes,.scale=scales};
    int groups=k/group;
    for (int r=0;r<D;++r) {
        for (int j=0;j<k;j+=8) {
            unsigned id=(r*k+j)/8;
            uint8_t idx=id,signs=id>>8;
            int offset=((r/16)*(k/32)+j/32)*128+(r%16)*4+j/8%4;
            codes[offset]=idx;
            codes[offset+64]=(uint8_t)((signs&127)|(__builtin_parity(signs)<<7));
        }
        for (int j=0;j<groups;++j) {
            uint16_t scale=_cvtss_sh((1+((r+j)%32))*0x1p-3f,0);
            memcpy(scales+2*(((r/16)*groups+j)*16+r%16),&scale,2);
        }
    }
    for (int test=0;test<10;++test) {
        for (int j=0;j<k;++j)
            ticks[j]=(int8_t)(test<8 ? (j%8==test ? (j&8 ? -128 : 127) : 0)
                                     : test==8 ? (j*247)%256-128 : 0);
        int tile=k==D ? SHORT_TILE : LONG_TILE;
        for (int r=0;r<D;r+=tile) polar_tile(&w,ticks,actual+r,r,tile);
        for (int r=0;r<D;++r) {
            double sum=0;
            for (int j=0;j<k;++j) {
                uint16_t id=(r*k+j)/8;
                uint8_t flags=id>>8;
                int step=__builtin_parity(flags);
                flags^=step<<7;
                int v=base[id&255][j%8];
                int val=((flags&(1u<<(j%8))) ? -v : v)+2*step-1;
                double scale=(1+((r+j/group)%32))*0x1p-8;
                sum+=(val*ticks[j])*scale;
            }
            if (memcmp(&sum,&actual[r],sizeof sum)) return 0;
        }
    }
    return 1;
}

int main(void) {
    if (fread(base,1,sizeof base,stdin)!=sizeof base || fgetc(stdin)!=EOF) return 1;
    if (!masks((const int8_t *)base)) return 1;
    for (int g=32;g<=64;g*=2)
        if (!exercise(D,g) || !exercise(M,g)) return 1;
    puts("Codewords 65536, widths 576/1536, groups 32/64, 23040 dots, 0 mismatches");
    return 0;
}
