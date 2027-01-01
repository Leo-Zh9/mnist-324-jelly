import sys; from qs import *
wh,seed,ga,t,secs=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]); W,own,fx=setup(wh,12); full,_,_=setup(wh,0); fx[:]=1; fx[9,:95]=0; fx[19,:83]=0
B=np.load("B.npy",mmap_mode="r"); F=np.concatenate([B[i*60000:i*60000+50000] for i in range(7)]); y=np.tile(Y[:50000],7); V=np.load("V.npy"); yv=np.tile(Y[50000:],7)
lead=scores(V,full,own).argmax(1); 
def ev(W): p=scores(V,W,own).argmax(1); e=p!=yv; return int(e[:10000].sum()),int(e[10000:].sum()),"changed answers",int((p!=lead)[:10000].sum()),int((p!=lead)[10000:].sum())
class R9:       # only digit 9 is searched
    def __init__(s,r): s.r=r
    def choice(s,a,n=None,rep=True,*k): return np.array([9]) if isinstance(a,int) and a==10 and n is not None else s.r.choice(a,n,rep,*k)
    def __getattr__(s,k): return getattr(s.r,k)
q=QS(F,y,own,fx,t); q.ga=ga; q.lock=int(ga>0); b,l=q.go(W,secs,R9(np.random.default_rng(seed)),Ta0=1e-5,md=1); r=ev(b); print(sys.argv[1:],"start",ev(W)[:2],"-> loss %.5f"%l,r,"signs changed",int((b!=full).sum()),flush=True); np.save(f"n9_{r[0]}_{r[1]}_{r[3]}_{seed}.npy",b)
