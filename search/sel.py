import glob,sys; from base import *
F=np.vstack([feats(X)]+[feats(augment(X,9000+i,s)) for i,s in enumerate((.5,.5,1,1,1))]); y=np.tile(Y,6); sc=float(np.sqrt((F**2).mean())); own=np.arange(20)%10; o0=np.array([9-i%10 for i in range(20)])
def m(w,o):
    S=scores(F,w,o)/sc/sc; r=[]
    for t in(.022,.026,.03,.035): s=t*(S-S.max(1,keepdims=True)); l=np.log(np.exp(s).sum(1))-s[np.arange(len(y)),y]; r.append([l[a:b].mean() for a,b in((0,60000),(60000,180000),(180000,360000))])
    e=S.argmax(1)!=y; return " ".join("%.5f"%v for v in np.min(r,0)),"errors clean %d mild %d full %d"%(e[:60000].sum(),e[60000:180000].sum(),e[180000:].sum())
for n in("325","335","336"): w,_,_=unpack(open(R+f"mnist{n}.jelly","rb").read()); print("leader",n,*m(w,np.array([9-i%10 for i in range(len(w))])),flush=True)
for f in sys.argv[1:] or sorted(glob.glob("f_*.npy")): print(f,*m(np.load(f),own),flush=True)
