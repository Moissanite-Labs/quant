#include <string.h>
static void rotate(int n,int block,const float *src,float *out,const float *s,int inverse) {
    if(!block) {memcpy(out,src,n*sizeof(float));return;}
    for(int off=0;off<n;off+=block) {
        int b=n-off<block?64:block;
        float *z=out+off;
        for(int j=0;j<b;j++) z[j]=inverse ? src[off+j]:src[off+j]*s[off+j];
        for(int d=1;d<b;d*=2)
            for(int i=0;i<b;i+=2*d)
                for(int j=i;j<i+d;j++) {
                    float x=z[j],y=z[j+d];
                    z[j]=x+y; z[j+d]=x-y;
                }
        float norm=b==64?0.125f:0.08838834764831845f;
        for(int j=0;j<b;j++) z[j]*=inverse?norm*s[off+j]:norm;
    }
}
void transform(int n,int k,int b,const float *x,const float *s,int inverse,float *out) {
    #pragma omp parallel for schedule(static)
    for(int t=0;t<n;t++)
        rotate(k,b,x+t*k,out+t*k,s,inverse);
}
