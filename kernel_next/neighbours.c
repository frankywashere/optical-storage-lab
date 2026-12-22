// Each lane is a separate output pixel. The order of the sums is unchanged.
#include <stdint.h>
#define W 1596
#define H 12
#define N (W*H)
#define P 16
#define S (N+P*2)
typedef double vec __attribute__((ext_vector_type(8)));
static inline vec load(const double *x){
    vec v;
    __builtin_memcpy(&v,x,sizeof(v));
    return v;
}
void predict(const double *restrict prob,const double *restrict err,
             const double *restrict taps, const int *restrict offsets,
             const int *restrict keep,const int *restrict start,
             const double *restrict base,double *restrict q,
             double *restrict update) {
    for(int i=0;i<N;++i) {
        if(!keep[i]) continue;
        double a=0,b=0,c=0,d=0,e=0;
        for(int k=0;k<8;k++) {
            double z=k-3.5, p=prob[i*8+k], u=err[i*8+k];
            a+=p*u;
            b+=p*z/2.3;
            c+=p*(z*z-5.25)/4.58;
            d+=p*u*z/2.3;
            e+=p*(u*u);
        }
        double *x=q+i+P;
        x[0]=a; x[S]=b; x[S*2]=c; x[S*3]=d; x[S*4]=e-a*a;
    }
    for(int r=0;r<H;r++) {
        for(int i=0;i<W;i+=8) {
            vec m=0, t=0, v=base[r];
            for(int l=start[r];l<start[r+1];l++){
                const double *a=taps+l*8;
                const double *x=q+P+r*W+i+offsets[l];
                vec q0=load(x), q1=load(x+S);
                m+=a[0]*q0;
                m+=a[1]*q1;
                m+=a[2]*load(x+S*2);
                m+=a[3]*load(x+S*3);
                t+=a[4]*q0+a[5]*q1;
                v+=a[7]*load(x+S*4)+a[6]*q1;
            }
            for(int j=0;j<8&&i+j<W;j++) {
                int n=(r*W+i+j)*8;
                double var=v[j]<0.25?0.25:(v[j]>1.25?1.25:v[j]);
                for(int k=0;k<8;k++) {
                    double z=(k-3.5)/2.3, u=err[n+k], w=u-m[j]-t[j]*z;
                    update[n+k]=0.5*(u*u-(w*w)/var);
                }
            }
        }
    }
}
