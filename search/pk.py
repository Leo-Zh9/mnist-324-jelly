import sys,itertools; from base import *
enc=lambda t:bytes(cp.index(c) for c in t.replace("\n","¶")); b=open(R+"mnist325.jelly","rb").read(); head=b[:b.index(cp.index("“"))+1]; tail=enc("’BḤ’s95¤²s⁵SM’")
W=np.load(sys.argv[1]).astype(int); assert (W[:,95]==1).all() and (W[19,83:]==1).all()
stop=95-next(i for i in range(94,-1,-1) if W[19,i]<0)-1; out=None
for cut in range(stop,11,-1):
    for m in range(512):
        w=W.copy()
        for d in range(9):
            if m>>d&1: w[[d,10+d]]=w[[10+d,d]]
        if w[0,0]<0: continue
        v=int("".join("1" if x>0 else "0" for x in w[:,:95].ravel()[:1900-cut]),2); D=[]
        while v: v,r=divmod(v-1,250); D.append(r)
        if 127 in D: continue
        f=head+bytes(D[::-1])+tail
        if out is None or len(f)<len(out[0]): out=(f,w,cut)
f,w,cut=out; print("suffix",cut,"FILE BYTES",len(f)); open(sys.argv[2],"wb").write(f); u=np.ones((20,96),int); s="".join(cp[i] for i in f); p=s.index("“"); e=s.index("’",p); v=0
for z in f[p+1:e]: v=250*v+z+1
bits=bin(v)[2:].ljust(1900,"1"); u[:,:95]=np.array([1 if c=="1" else -1 for c in bits]).reshape(20,95); assert (u==w).all(); print("decodes back to the same weights")
