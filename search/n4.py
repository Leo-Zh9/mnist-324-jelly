import sys; from base import *; import qs,qd
pr,seed,mode,secs,cut=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],float(sys.argv[4]),int(sys.argv[5])
w,_,_=unpack(open(R+"mnist336.jelly","rb").read()); w=(w*w[:,95:96]).astype(np.int8); o=np.array([9-i%10 for i in range(len(w))]); own=np.arange(20)%10; W=np.zeros((20,96),np.int8)
for d in range(9): W[d],W[10+d]=w[o==d]
n=w[o==9]; m=np.load("m9_336_5_99_716_18_34.npy"); W[9],W[19]=[(n[1],n[2]),(n[2],n[1]),(m[9],m[19])][pr]; W[19,95-cut:]=1; fx=np.ones((20,96),np.uint8); fx[9,:95]=0; fx[19,:95-cut]=0; W[19]*=int(cut<95)
V=np.load("V.npy"); yv=np.tile(Y[50000:],7); lead=scores(V,w,o).argmax(1)
def ev(W): p=scores(V,W,own).argmax(1); e=p!=yv; return int(e[:10000].sum()),int(e[10000:].sum()),int((p!=lead)[:10000].sum()),int((p!=lead)[10000:].sum())
class R9:
    def __init__(s,r): s.r=r
    def choice(s,a,n=None,rep=True,*k): return np.array([9]) if isinstance(a,int) and a==10 and n is not None else s.r.choice(a,n,rep,*k)
    def __getattr__(s,k): return getattr(s.r,k)
nv=7
if mode[0]=="t":
    T=float(mode[1:]); F=np.array(np.load("Fcv.npy",mmap_mode="r")[:50000*9]); z=np.array(np.load("Qcv.npy",mmap_mode="r")[:50000*9])/T; z-=z.max(1,keepdims=True); q=np.exp(z); q/=q.sum(1,keepdims=True); Q_=qd.QT(F,q,own,fx,.027)
else: B=np.load("B.npy",mmap_mode="r"); F=np.concatenate([B[i*60000:i*60000+50000] for i in range(nv)]); Q_=qs.QS(F,np.tile(Y[:50000],nv),own,fx,.035); Q_.ga=float(mode[1:]); Q_.lock=1
b,l=Q_.go(W,secs,R9(np.random.default_rng(seed)),Ta0=1e-5,md=1); r=ev(b); print(sys.argv[1:],"loss %.5f"%l,r,flush=True); np.save(f"n{cut}_{r[0]}_{r[1]}_{r[2]}_{seed}.npy",b)
