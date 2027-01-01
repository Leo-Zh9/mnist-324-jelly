import sys,time,glob; from base import *
Q=ct.CDLL("./qb.so"); Q.qa.argtypes=[ct.c_int,ct.c_int,f1,f1,f1,i1,ct.c_long,ct.c_double,ct.c_double,ct.c_uint64]; Q.qa.restype=ct.c_double; LV=np.array([-1,1],np.float32)
class QS:
    def __init__(s,F,y,own,fx,t,wt=None): s.sc=float(np.sqrt((F**2).mean())); s.F=(F/s.sc).astype(np.float32); s.y=y; s.own=own; s.fx=fx.astype(bool); s.t=t; s.ar=np.arange(len(y)); s.ga=0.; s.lock=0
    def S(s,P): return np.stack([(P[:,s.own==k]**2).sum(1) for k in range(10)],1)
    def ce(s,S): z=s.t*(S-S.max(1,keepdims=True)); l=np.log(np.exp(z).sum(1))-z[s.ar,s.y]; return float((l if not s.ga else -np.expm1(-s.ga*l)/s.ga).mean())
    def tune(s,S): c=[]; t0=s.t; r=[]; 
    def go(s,W,secs,rng,Ta0=3e-5,Ta1=1e-6,md=2,verbose=0,cb=None):
        W=W.astype(np.int8).copy(); P=s.F@W.T.astype(np.float32); S=s.S(P)
        b=[]; t0=s.t
        for m in((1,) if s.lock else (.8,.9,1,1.1,1.25)): s.t=t0*m; b.append((s.ce(S),s.t))
        cur,s.t=min(b); best=(cur,W.copy()); st=time.time(); it=acc=0; lam=3e-5; last=st
        while (u:=(time.time()-st)/secs)<1:
            Ta=Ta0*(Ta1/Ta0)**u; it+=1; D=rng.choice(10,int(rng.integers(1,md+1)),False); fs=np.flatnonzero(np.isin(s.own,D)); z=s.t*(S-S.max(1,keepdims=True)); p=np.exp(z); p/=p.sum(1,keepdims=True); hard=np.flatnonzero(1-p[s.ar,s.y]>2e-3)
            n=len(fs); X=s.F[hard]; ph=p[hard]; fw=(p[hard,s.y[hard]]**s.ga).astype(np.float32); yh=s.y[hard]; N=len(s.y); H=np.zeros((n,96,n,96),np.float32); g=np.zeros((n,96),np.float32)
            for a,f in enumerate(fs):
                d=s.own[f]; r=s.t*(ph[:,d]-(yh==d))*fw; g[a]=(2*r*P[hard,f])@X/N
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
def setup(which,cut):
    w,_,_=unpack(open(R_+"mnist325.jelly","rb").read()); o0=np.array([9-i%10 for i in range(20)]); W=np.zeros((20,96),np.int8); own=np.arange(20)%10
    for d in range(10): a,b=w[o0==d]; W[d],W[10+d]=(a,b) if not(d==9 and which) else (b,a)
    fx=np.zeros((20,96),np.uint8); fx[:,95]=1
    if cut: W[19,95-cut:]=1; fx[19,95-cut:]=1
    return W,own,fx
R_=R
if __name__=="__main__":
    which,cut,secs,nv,seed,Ta=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]); W,own,fx=setup(which,cut); V=np.load("V.npy"); yv=np.tile(Y[50000:],7)
    def ev(W): e=scores(V,W,own).argmax(1)!=yv; return int(e[:10000].sum()),int(e[10000:].sum())
    F=np.array(np.load("A.npy",mmap_mode="r")[:50000*nv]); q=QS(F,np.tile(Y[:50000],nv),own,fx,.027); print("start",ev(W),flush=True); b,l=q.go(W,secs,np.random.default_rng(seed),Ta0=Ta,verbose=secs/5,cb=ev); print(sys.argv[1:],"loss %.5f"%l,"val",ev(b),flush=True); r=ev(b); np.save(f"q_{which}_{cut}_{r[0]}_{r[1]}_{seed}.npy",b)
