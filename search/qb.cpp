#include <bits/stdc++.h>
using namespace std;typedef float f;
struct R{uint64_t s;uint64_t n(){s^=s<<13;s^=s>>7;s^=s<<17;return s*0x2545F4914F6CDD1DULL;}double u(){return ((n()>>11)+.5)*0x1p-53;}};
// variables i in 0..D-1, value lv[q[i]]; energy g.d + .5 dHd ; returns end state
extern "C" double qa(int D,int Lv,const f*lv,const f*H,const f*g0,int*q,long steps,double T0,double T1,uint64_t seed){
 R r{seed*0x9E3779B97F4A7C15ULL+1};for(int i=0;i<9;i++)r.n();vector<f>g(g0,g0+D);double e=0;
 for(long s=0;s<steps;s++){double T=T0*pow(T1/T0,(double)s/steps);int i=r.n()%D;int n;if(Lv==2)n=1-q[i];else{n=q[i]+((r.n()>>40&1)?1:-1);if((r.n()>>40)%5==0)n=(r.n()>>20)%Lv;if(n<0||n>=Lv||n==q[i])continue;}
  f d=lv[n]-lv[q[i]];const f*h=H+(size_t)i*D;double de=d*g[i]+.5*d*d*h[i];if(de<0||r.u()<exp(-de/T)){e+=de;q[i]=n;for(int k=0;k<D;k++)g[k]+=d*h[k];}}
 return e;}
