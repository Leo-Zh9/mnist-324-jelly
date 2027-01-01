import sys; from base import *
which,cut,T0,ga,secs,nv,seed=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7])
w,_,_=unpack(open(R+"mnist325.jelly","rb").read()); o0=np.array([9-i%10 for i in range(20)]); W=np.zeros((20,96),np.int8); own=np.arange(20)%10
for d in range(10):
    a,b=w[o0==d]; W[d],W[10+d]=(a,b) if not(d==9 and which) else (b,a)
fx=np.zeros((20,96),np.uint8); fx[:,95]=1
if cut: W[19,95-cut:]=1; fx[19,95-cut:]=1
F=np.load("A.npy",mmap_mode="r")[:50000*nv]; q=SQ(np.array(F),np.tile(Y[:50000],nv),own,fx); V=np.load("V.npy"); yv=np.tile(Y[50000:],7)
def ev(W): e=scores(V,W,own).argmax(1)!=yv; return e[:10000].sum(),e[10000:].sum()
print(sys.argv[1:],"start",ev(W),flush=True); b,l,T,st=q.run(W,.3,T0,T0*.01,secs,seed,ga=ga); r=ev(b); print(sys.argv[1:],"loss %.5f T %.3f val clean %d aug %d changed %d props %d"%(l,T,r[0],r[1],(b!=W).sum(),st[0]),flush=True); np.save(f"r_{which}_{cut}_{r[0]}_{r[1]}_{seed}.npy",b)
