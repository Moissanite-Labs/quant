// SPDX-License-Identifier: Apache-2.0
// Sanitizer driver for both real widths and the public C entry points.
#include "e8.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern E8Book book;
int init_book(void);
void get_book(int8_t *);
int init_p(const int8_t [256][8]);
int encode(int, int, int, int, const float *, const float *, const float *, int,
           int8_t *, uint16_t *, const float *);
void normal(int, int, int, const float *, const float *, float *);
void transform(int, int, int, const float *, const float *, int, float *);

static void require(bool ok, const char *msg) {
    if (!ok) {
        fprintf(stderr, "Failed %s\n", msg);
        exit(EXIT_FAILURE);
    }
}

static void dictionaries(void) {
    static int8_t grid[E8_LARGE][8], t[256][8];
    require(init_book(), "initialization");
    get_book(&grid[0][0]);
    for (int i=0; i<E8_LARGE; i++)
        require(e8_index(&book, grid[i]) == i, "rank inverse");
    int n=0;
    for (int i=0; i<6561; i++) {
        int8_t a[8];
        int m=0, l=0, sum=0, q=i;
        for (int j=7; j>=0; j--, q/=3) {
            a[j]=2+4*(q%3);
            m+=(a[j]==6);
            l+=(a[j]==10);
            sum+=a[j];
        }
        if ((l==0 && (m<=4 || m==8)) || (l==1 && m<=1) || (l==2 && m==0)) {
            if (sum%8) a[7]=-a[7];
            require(n<256, "orbit count");
            memcpy(t[n++], a, sizeof a);
        }
    }
    int8_t saved=t[0][7];
    t[0][7]=127;
    require(!init_p(t), "bad magnitude");
    t[0][7]=saved;
    require(n==256 && init_p(t), "shifted table");
}

enum { M=16, K=1536, G=64, N=K/G };

static void exercise(int k) {
    static float w[M*K], x[M*K], tmp[M*K], sign[K], scales[M*N], trans[M*K];
    static float h[K*K], f[K*K], gram[N*N*M];
    static int8_t y[M*K];
    static uint16_t ids[M*K/8];
    int n=k/G;
    memset(h, 0, sizeof h);
    memset(f, 0, sizeof f);
    for (int j=0; j<k; j++) {
        sign[j]=(j%3==0 ? -1.f : 1.f);
        h[j*k+j]=1;
    }
    for (int i=0; i<M*k; i++) w[i]=(float)((i*127)%173-86)/64.f;
    for (int i=0; i<M*n; i++) scales[i]=0.25f;
    for (int b=64; b<=128; b*=2) {
        transform(M,k,b,w,sign,0,tmp);
        transform(M,k,b,tmp,sign,1,x);
        for (int i=0; i<M*k; i++) require(fabsf(w[i]-x[i])<1.e-5f, "inverse");
    }
    require(!encode(M-1,k,G,0,w,scales,NULL,8,y,ids,NULL), "bad rows");
    require(!encode(M,k,0,0,w,scales,NULL,8,y,ids,NULL), "bad group");
    require(!encode(M,k,G,0,w,scales,f,0,y,ids,NULL), "bad feedback block");
    for (int scalar=0; scalar<=1; scalar++) {
        require(encode(M,k,G,scalar,w,scales,NULL,8,y,ids,NULL), "nearest");
        require(encode(M,k,G,scalar,w,scales,f,64,y,ids,NULL), "64 feedback");
        require(encode(M,k,G,scalar,w,scales,f,8,y,ids,NULL), "8 feedback");
        for (int i=0; i<M*k; i++) y[i]=-y[i];
        require(encode(M,k,G,scalar,w,scales,f,8,y,ids,h), "conditional");
        for (int i=0; i<M; i++)
            for (int j=0; j<k; j++) trans[j*M+i]=y[i*k+j];
        normal(M,k,G,h,trans,gram);
        for (int a=0; a<n; a++) for (int b=0; b<n; b++) for (int i=0; i<M; i++) {
            int exact=0;
            if (a==b) for (int j=a*G; j<(a+1)*G; j++) {
                int value=y[i*k+j];
                exact+=value*value;
            }
            require(gram[(a*n+b)*M+i]==exact, "normal equations");
        }
    }
}

int main(void) {
    dictionaries();
    exercise(576);
    exercise(1536);
    puts("Passed rank inversion, rotations, nearest, feedback, revisit and group normal equations");
    return 0;
}
