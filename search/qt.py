import sys; from qs import *
src,cut,secs,nv,seed,Ta,full=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]),int(sys.argv[7]); W,own,fx=setup(int(src) if src in"01" else 0,cut)
if src not in "01": W=np.load(src)
B=np.load("B.npy",mmap_mode="r"); M=60000 if full else 50000; off=int(sys.argv[8]) if len(sys.argv)>8 else 0; vs=[0]+[1+(off+i)%11 for i in range(nv-1)]; F=np.concatenate([B[i*60000:i*60000+M] for i in vs]); V=np.load("V.npy"); yv=np.tile(Y[50000:],7)
def ev(W): e=scores(V,W,own).argmax(1)!=yv; return int(e[:10000].sum()),int(e[10000:].sum())
q=QS(F,np.tile(Y[:M],nv),own,fx,.027); q.ga=float(os.environ.get('GA','0')); q.lock=int('TT' in os.environ); q.t=float(os.environ.get('TT','.027')); b,l=q.go(W,secs,np.random.default_rng(seed),Ta0=Ta,verbose=secs/4,cb=ev); r=ev(b); print(os.environ.get('GA'),os.environ.get('TT'),sys.argv[1:],"loss %.5f"%l,"val",r,flush=True); np.save(f"{'f' if full else 't'}_{cut}_{int(l*1e6)}_{r[0]}_{r[1]}_{seed}.npy",b)
