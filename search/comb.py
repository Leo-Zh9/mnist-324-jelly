import glob,itertools,sys; from qs import *
fs=sorted(set(glob.glob(R+"*.jelly")+glob.glob(R+"experiments/*.jelly")+glob.glob(R+"parent362/*.jelly")+glob.glob(R+"parent362/experiments/*.jelly"))); C={d:{} for d in range(10)}; n=0
for f in fs:
    b=open(f,"rb").read()
    try: w,rev,_=unpack(b)
    except Exception as e: print("skip",f,e); continue
    if 'x9' not in "".join(cp[i] for i in b): print("other step",f); continue
    n+=1; o=np.array([9-i%10 if rev else i%10 for i in range(len(w))]); w=(w*w[:,95:96]).astype(np.int8)
    for d in range(10):
        for a,b_ in itertools.combinations(np.flatnonzero(o==d),2): C[d][tuple(sorted((w[a].tobytes(),w[b_].tobytes())))]=f.split("/")[-1]
for f in glob.glob("t_*.npy")+glob.glob("q_*.npy"):
    w=np.load(f); 
    for d in range(10): C[d][tuple(sorted((w[d].tobytes(),w[10+d].tobytes())))]=f
print(n,"programs; pairs per digit",[len(C[d]) for d in range(10)],flush=True); K=[list(C[d]) for d in range(10)]
B=np.load("B.npy",mmap_mode="r"); F=np.concatenate([B[i*60000:i*60000+50000:1] for i in range(4)]); y=np.tile(Y[:50000],4); sc=float(np.sqrt((F**2).mean())); F/=sc; ar=np.arange(len(y)); COL=[]
for d in range(10):
    c=np.zeros((len(K[d]),len(y)),np.float32)
    for i,(a,b_) in enumerate(K[d]): c[i]=(F@np.frombuffer(a,np.int8).astype(np.float32))**2+(F@np.frombuffer(b_,np.int8).astype(np.float32))**2
    COL.append(c*.026)
def ce(E,sy): return float(np.log(E).mean()-sy.mean())
rng=np.random.default_rng(0); res={}
for st in range(8):
    ch=[int(rng.integers(len(K[d]))) for d in range(10)]; S=np.stack([COL[d][ch[d]] for d in range(10)],1); cur=9
    while 1:
        ch0=list(ch)
        for d in rng.permutation(10):
            rest=np.exp(np.delete(S,d,1)).sum(1); isd=y==d; syr=np.where(isd,0,S[ar,y]).sum(); v=[float(np.log(rest+np.exp(c)).sum()-syr-c[isd].sum())/len(y) for c in COL[d]]; i=int(np.argmin(v)); ch[d]=i; S[:,d]=COL[d][i]; cur=v[i]
        if ch==ch0: break
    res[tuple(ch)]=cur; print(st,"%.5f"%cur,flush=True)
V=np.load("V.npy"); yv=np.tile(Y[50000:],7); own=np.arange(20)%10
for k,(ch,c) in enumerate(sorted(res.items(),key=lambda r:r[1])[:3]):
    W=np.zeros((20,96),np.int8)
    for d in range(10): W[d],W[10+d]=[np.frombuffer(x,np.int8) for x in K[d][ch[d]]]
    a,b=W[9].copy(),W[19].copy()
    if (b[83:]<0).sum()>(a[83:]<0).sum(): W[9],W[19]=b,a
    e=scores(V,W,own).argmax(1)!=yv; print("best",k,"%.5f"%c,"val",e[:10000].sum(),e[10000:].sum(),[C[d][K[d][ch[d]]] for d in range(10)],"suffix minus signs",(W[19,83:]<0).sum()); np.save(f"comb{k}.npy",W)
