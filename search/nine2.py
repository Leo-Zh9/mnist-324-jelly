import sys; from qs import *
bs,pr,seed,ga,t,secs=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6]); w,_,_=unpack(open(R+f"mnist{bs}.jelly","rb").read()); o=np.array([9-i%10 for i in range(len(w))]); w5,_,_=unpack(open(R+"mnist325.jelly","rb").read()); o5=np.array([9-i%10 for i in range(20)]); own=np.arange(20)%10; W=np.zeros((20,96),np.int8)
for d in range(9): W[d],W[10+d]=w[o==d][:2]
n=w[o==9]; n=n if len(n)>2 else np.concatenate([n,n[:1]]); W[9],W[19]=[(n[0],n[1]),(n[1],n[0]),(n[0],n[2]),(n[2],n[0]),(n[1],n[2]),(n[2],n[1]),tuple(w5[o5==9]),tuple(w5[o5==9][::-1])][pr]; full=W.copy(); W[19,83:]=1; fx=np.ones((20,96),np.uint8); fx[9,:95]=0; fx[19,:83]=0
B=np.load("B.npy",mmap_mode="r"); F=np.concatenate([B[i*60000:i*60000+50000] for i in range(7)]); y=np.tile(Y[:50000],7); V=np.load("V.npy"); yv=np.tile(Y[50000:],7)
lead=scores(V,w,o).argmax(1); 
def ev(W): p=scores(V,W,own).argmax(1); e=p!=yv; return int(e[:10000].sum()),int(e[10000:].sum()),"changed answers",int((p!=lead)[:10000].sum()),int((p!=lead)[10000:].sum())
class R9:       # only digit 9 is searched
    def __init__(s,r): s.r=r
    def choice(s,a,n=None,rep=True,*k): return np.array([9]) if isinstance(a,int) and a==10 and n is not None else s.r.choice(a,n,rep,*k)
    def __getattr__(s,k): return getattr(s.r,k)
q=QS(F,y,own,fx,t); q.ga=ga; q.lock=int(ga>0); b,l=q.go(W,secs,R9(np.random.default_rng(seed)),Ta0=1e-5,md=1); r=ev(b); print(sys.argv[1:],"start",ev(W)[:2],"-> loss %.5f"%l,r,"signs changed",int((b!=full).sum()),flush=True); np.save(f"m9_{bs}_{pr}_{r[0]}_{r[1]}_{r[3]}_{seed}.npy",b)
