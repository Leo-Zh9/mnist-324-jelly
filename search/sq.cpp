#include <bits/stdc++.h>
#include <immintrin.h>
using namespace std;typedef float f;static const int B=1024;
struct R{uint64_t s;uint64_t n(){s^=s<<13;s^=s>>7;s^=s<<17;return s*0x2545F4914F6CDD1DULL;}double u(){return ((n()>>11)+.5)*0x1p-53;}};
static inline __m512 ex(__m512 x){x=_mm512_max_ps(x,_mm512_set1_ps(-80));x=_mm512_min_ps(x,_mm512_set1_ps(60));__m512 z=_mm512_mul_ps(x,_mm512_set1_ps(1.44269504f)),n=_mm512_roundscale_ps(z,0),r=_mm512_fnmadd_ps(n,_mm512_set1_ps(.693147181f),x);__m512 p=_mm512_set1_ps(1/120.f);p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1/24.f));p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1/6.f));p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(.5f));p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1));p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1));return _mm512_scalef_ps(p,n);}
static inline __m512 lg(__m512 x){__m512 e=_mm512_getexp_ps(x),m=_mm512_getmant_ps(x,_MM_MANT_NORM_p75_1p5,_MM_MANT_SIGN_zero);e=_mm512_getexp_ps(_mm512_mul_ps(_mm512_div_ps(x,m),_mm512_set1_ps(1.01f)));__m512 t=_mm512_div_ps(_mm512_sub_ps(m,_mm512_set1_ps(1)),_mm512_add_ps(m,_mm512_set1_ps(1))),t2=_mm512_mul_ps(t,t);__m512 p=_mm512_set1_ps(2/7.f);p=_mm512_fmadd_ps(p,t2,_mm512_set1_ps(2/5.f));p=_mm512_fmadd_ps(p,t2,_mm512_set1_ps(2/3.f));p=_mm512_fmadd_ps(p,t2,_mm512_set1_ps(2));return _mm512_fmadd_ps(e,_mm512_set1_ps(.693147181f),_mm512_mul_ps(p,t));}
// X: D x N (feature major), y label, own[R], W R x D (+-1), fixed[R*D]. minimises mean loss: CE (ga=0) or (1-p^ga)/ga. returns best loss
extern "C" double sasq(int N,int D,int Rn,const f*X,const int*y,const int*own,const uint8_t*fx,int8_t*W,int8_t*best,double*Tp,double ga,double T0,double T1,double secs,uint64_t seed,double*st){
 int nb=N/B;N=nb*B;auto al=[&](size_t n){return (f*)aligned_alloc(64,n*4);};f*P=al((size_t)Rn*N),*S=al(10ull*N),*L=al(N),*nL=al(N);memset(P,0,(size_t)Rn*N*4);memset(S,0,40ull*N);
 for(int r=0;r<Rn;r++){f*p=P+(size_t)r*N;for(int j=0;j<D;j++){const f*x=X+(size_t)j*N;f w=W[r*D+j];for(int i=0;i<N;i++)p[i]+=w*x[i];}f*s=S+(size_t)own[r]*N;for(int i=0;i<N;i++)s[i]+=p[i]*p[i];}
 double T=Tp[0];f*Lk=al(10ull*N);  // Lk = T*(S_k - S_y) kept implicitly; store other-sum per class is costly: keep E_k=exp(T(S_k-S_y)) and total
 f*E=al(10ull*N),*Q=al(N);
 auto full=[&](double T){double c=0;for(int i=0;i<N;i++){f sy=S[(size_t)y[i]*N+i],q=0;for(int k=0;k<10;k++){f e=expf(min(60.,max(-80.,T*(S[(size_t)k*N+i]-sy))));E[(size_t)k*N+i]=e;q+=e;}Q[i]=q;double l=log((double)q);L[i]=ga==0?l:(1-exp(-ga*l))/ga;c+=L[i];}return c;};
 auto tune=[&](){double b=1e18,bt=T;for(double k:{.85,.93,1.,1.08,1.18}){double c=0;for(int i=0;i<N;i+=3){f sy=S[(size_t)y[i]*N+i];double q=0;for(int j=0;j<10;j++)q+=expf(min(60.,T*k*(S[(size_t)j*N+i]-sy)));double l=log(q);c+=l;}if(c<b){b=c;bt=T*k;}}T=bt;};
 if(Tp[1]>0)tune();double cur=full(T),be=cur;memcpy(best,W,Rn*D);double beT=T;R g{seed*0x9E3779B97F4A7C15ULL+1};for(int i=0;i<9;i++)g.n();auto t0=chrono::steady_clock::now();double Te=T0;long it=0,ac=0;double nt=.05;
 vector<__mmask16> my[10];for(int k=0;k<10;k++){my[k].resize(N/16);for(int i=0;i<N;i++)if(y[i]==k)my[k][i/16]|=1<<(i%16);}
 __m512 vga=_mm512_set1_ps(-ga),one=_mm512_set1_ps(1);
 for(;;it++){if(it%128==0){double t=chrono::duration<double>(chrono::steady_clock::now()-t0).count()/secs;if(t>=1)break;Te=T0*pow(T1/T0,t);if(t>nt&&Tp[1]>0){nt+=.05;tune();cur=full(T);if(1){be=cur;memcpy(best,W,Rn*D);beT=T;}}}
  int r=g.n()%Rn,j=g.n()%D;if(fx[r*D+j])continue;int k=own[r];const f*x=X+(size_t)j*N,*p=P+(size_t)r*N,*e=E+(size_t)k*N;f w=-2.f*W[r*D+j];__m512 vw=_mm512_set1_ps(w),vT=_mm512_set1_ps(T);double thr=-Te*log(g.u()),d=0,sq=0;int b=0,s0=g.n()%nb;bool rej=false;
  for(;b<nb;b++){int q=(s0+b)%nb;size_t o=(size_t)q*B;__m512 sd=_mm512_setzero_ps(),ss=sd;
   for(int i=0;i<B;i+=16){__m512 dx=_mm512_mul_ps(vw,_mm512_load_ps(x+o+i)),pp=_mm512_load_ps(p+o+i),ds=_mm512_mul_ps(dx,_mm512_add_ps(_mm512_add_ps(pp,pp),dx)),m=ex(_mm512_mul_ps(vT,ds)),ek=_mm512_load_ps(e+o+i),q0=_mm512_load_ps(Q+o+i);
    // k!=y: Q' = Q + ek*(m-1);  k==y: Q' = 1 + (Q-1)/m
    __m512 a=_mm512_fmadd_ps(ek,_mm512_sub_ps(m,one),q0),c=_mm512_add_ps(one,_mm512_div_ps(_mm512_sub_ps(q0,one),m));__m512 qn=_mm512_max_ps(one,_mm512_mask_blend_ps(my[k][(o+i)/16],a,c)),l=lg(qn);if(ga!=0)l=_mm512_div_ps(_mm512_sub_ps(one,ex(_mm512_mul_ps(vga,l))),_mm512_set1_ps(ga));_mm512_store_ps(nL+o+i,l);__m512 z=_mm512_sub_ps(l,_mm512_load_ps(L+o+i));sd=_mm512_add_ps(sd,z);ss=_mm512_fmadd_ps(z,z,ss);}
   d+=_mm512_reduce_add_ps(sd);sq+=_mm512_reduce_add_ps(ss);double cn=(b+1.)*B;if(b>=1&&d/cn-3.2*sqrt(sq)/cn>thr){rej=true;break;}}
  if(rej||d/N>thr)continue;ac++;W[r*D+j]=-W[r*D+j];f*pp=P+(size_t)r*N,*s=S+(size_t)k*N;swap(L,nL);cur+=d;
  for(int i=0;i<N;i++){f dx=w*x[i],ds=dx*(2*pp[i]+dx);pp[i]+=dx;s[i]+=ds;}
  // refresh E,Q
  for(int i=0;i<N;i+=16){__m512 vs=_mm512_load_ps(s+i);__mmask16 mk=my[k][i/16];if(mk!=0xffff){alignas(64) f sy[16];for(int t=0;t<16;t++)sy[t]=S[(size_t)y[i+t]*N+i+t];__m512 en=ex(_mm512_mul_ps(vT,_mm512_sub_ps(vs,_mm512_load_ps(sy)))),eo=_mm512_load_ps(E+(size_t)k*N+i);en=_mm512_mask_mov_ps(en,mk,eo);_mm512_store_ps(E+(size_t)k*N+i,en);_mm512_store_ps(Q+i,_mm512_add_ps(_mm512_load_ps(Q+i),_mm512_sub_ps(en,eo)));}
   if(mk)for(int t=0;t<16;t++)if(mk>>t&1){f sy=s[i+t],q=0;for(int c=0;c<10;c++){f v=expf(min(60.f,max(-80.f,(f)T*(S[(size_t)c*N+i+t]-sy))));E[(size_t)c*N+i+t]=v;q+=v;}Q[i+t]=q;}}
  if(ac%256==0)cur=full(T);
  if(cur<be-1e-3){be=cur;memcpy(best,W,Rn*D);beT=T;}}
 Tp[0]=beT;st[0]=it;st[1]=ac;for(f*q:{P,S,L,nL,Lk,E,Q})free(q);return be/N;}
