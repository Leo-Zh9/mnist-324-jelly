import sys,time,glob; from base import *
Q=ct.CDLL("./qb.so"); Q.qa.argtypes=[ct.c_int,ct.c_int,f1,f1,f1,i1,ct.c_long,ct.c_double,ct.c_double,ct.c_uint64]; Q.qa.restype=ct.c_double; LV=np.array([-1,1],np.float32)
class QT:
    def __init__(s,F,q,own,fx,t): s.sc=float(np.sqrt((F**2).mean())); s.F=(F/s.sc).astype(np.float32); s.q=q.astype(np.float32); s.own=own; s.fx=fx.astype(bool); s.t=t; s.nf=len(q); s.ga=0.; s.lock=0
    def S(s,P): return np.stack([(P[:,s.own==k]**2).sum(1) for k in range(10)],1)
    def ce(s,S): z=s.t*(S-S.max(1,keepdims=True)); return float((np.log(np.exp(z).sum(1))-(z*s.q).sum(1)).mean())
    def tune(s,S): c=[]; t0=s.t; r=[]; 
    def go(s,W,secs,rng,Ta0=3e-5,Ta1=1e-6,md=2,verbose=0,cb=None):
        W=W.astype(np.int8).copy(); P=s.F@W.T.astype(np.float32); S=s.S(P)
        b=[]; t0=s.t
        for m in((1,) if s.lock else (.8,.9,1,1.1,1.25)): s.t=t0*m; b.append((s.ce(S),s.t))
        cur,s.t=min(b); best=(cur,W.copy()); st=time.time(); it=acc=0; lam=3e-5; last=st
        while (u:=(time.time()-st)/secs)<1:
            Ta=Ta0*(Ta1/Ta0)**u; it+=1; D=rng.choice(10,int(rng.integers(1,md+1)),False); fs=np.flatnonzero(np.isin(s.own,D)); z=s.t*(S-S.max(1,keepdims=True)); p=np.exp(z); p/=p.sum(1,keepdims=True); hard=np.flatnonzero(abs(p-s.q).sum(1)>.02)
            n=len(fs); X=s.F[hard]; ph=p[hard]; fw=1; yh=s.q[hard]; N=s.nf; H=np.zeros((n,96,n,96),np.float32); g=np.zeros((n,96),np.float32)
            for a,f in enumerate(fs):
                d=s.own[f]; r=s.t*(ph[:,d]-yh[:,d])*fw; g[a]=(2*r*P[hard,f])@X/N
                for c in range(a,n):
                    e=s.own[fs[c]]; w=4*s.t*s.t*P[hard,f]*P[hard,fs[c]]*ph[:,d]*((d==e)-ph[:,e])*fw; w=w+(2*r if c==a else 0); m=X.T@(X*w[:,None].astype(np.float32))/N; H[a,:,c]=m; H[c,:,a]=m.T
            fr=np.flatnonzero(~s.fx[fs].ravel()); H=H.reshape(n*96,-1)[np.ix_(fr,fr)]; H=np.ascontiguousarray(H+np.eye(len(fr),dtype=np.float32)*lam*2**rng.uniform(-2,2)); g=np.ascontiguousarray(g.ravel()[fr]); q0=((W[fs].ravel()[fr]+1)//2).astype(np.int32); C=[]
            for k in range(14):
                q=q0.copy(); gg=g
                j=rng.choice(len(fr),int(rng.integers(0,4)),False); q[j]^=1; d=(q-q0)*2.; gg=np.ascontiguousarray(g+H@d.astype(np.float32),np.float32); e0=float(g@d+.5*d@H@d); T0=10**rng.uniform(-5.5,-3.8); e=Q.qa(len(fr),2,LV,H,gg,q,6000,T0,T0*.02,int(rng.integers(1<<40)))
                if (q!=q0).any(): C.append((e0+e,q.tobytes()))
            C=sorted(set(C))[:4]
            if not C: lam*=.7; continue
            R=[]
            for _,qb in C:
                q=np.frombuffer(qb,np.int32); w=W[fs].ravel().copy(); w[fr]=2*q-1; w=w.reshape(n,96).astype(np.int8); P2=s.F@w.T.astype(np.float32); S2=S.copy()
                for d in D: S2[:,d]=(P2[:,s.own[fs]==d]**2).sum(1)
                R.append((s.ce(S2),w,P2,S2))
            c,w,P2,S2=min(R,key=lambda r:r[0])
            if c-cur<-Ta*np.log(rng.random()): W[fs]=w; P[:,fs]=P2; S=S2; cur=c; acc+=1; lam=max(lam*.85,1e-7)
            else: lam=min(lam*1.15,3e-3)
            if cur<best[0]: best=(cur,W.copy())
            if verbose and time.time()-last>verbose: last=time.time(); print(f"  {time.time()-st:.0f}s it{it} acc{acc} lam{lam:.1e} cur {cur:.5f} best {best[0]:.5f} {cb(best[1]) if cb else ''}",flush=True)
        return best[1],best[0]
