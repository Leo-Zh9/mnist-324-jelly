import numpy as np,ctypes as ct,os
R="../up/t_mnist-325/"; cp=open(R+"reproduction/codepage.txt",encoding="utf-8").read(); L3=ct.CDLL("./feat3.so"); LA=ct.CDLL("./aug.so"); L3.dimf.restype=ct.c_int; vp=lambda a:a.ctypes.data_as(ct.c_void_p)
KEYS="up nv mode o0 dstep add div K sm jnorm pw vb hb ap".split()
def feats(x,**k):
    d=dict(up=1,nv=9,mode=3,o0=0.,dstep=0.,add=3,div=2,K=4,sm=0,jnorm=1,pw=1,vb=0,hb=0,ap=1); d.update(k); o=np.array([d[a] for a in KEYS],"d"); x=np.ascontiguousarray(x,"B").reshape(-1,784); f=np.empty((len(x),L3.dimf(vp(o))),"f"); L3.feats3(vp(x),ct.c_long(len(x)),vp(f),vp(o)); return f
def augment(x,seed,s=1.): x=np.ascontiguousarray(x,"B").reshape(-1,784); o=np.empty_like(x); LA.aug(vp(x),ct.c_long(len(x)),vp(o),seed,ct.c_float(s)); return o
def unpack(b):
    s="".join(cp[i] for i in b); p=s.index("“"); e=s.index("’",p); m=int(s[e+5:e+7]); v=0
    for z in b[p+1:e]: v=250*v+z+1
    bits=bin(v)[2:]; l=len(bits); k=(l+m-1)//m; w=np.ones((k,96),"f"); w[:,:m]=np.array([1 if a=="1" else -1 for a in bits.ljust(k*m,"1")],"f").reshape(k,m); return w,"Ṛ" in s[e:],k*m-l
def scores(f,w,own):
    h=(f@w.T.astype("f"))**2; return np.stack([h[:,own==k].sum(1) for k in range(10)],1)
X=np.fromfile("../lm/tr.raw",np.uint8).reshape(-1,784); Y=np.fromfile("../lm/tr.lab",np.uint8).astype(np.int32)
P1=ct.POINTER
L=ct.CDLL("./sq.so"); P=np.ctypeslib.ndpointer; f1=P(np.float32,flags="C");i1=P(np.int32,flags="C");b1=P(np.int8,flags="C");u1=P(np.uint8,flags="C");d1=P(np.float64,flags="C"); L.sasq.argtypes=[ct.c_int]*3+[f1,i1,i1,u1,b1,b1,d1]+[ct.c_double]*4+[ct.c_uint64,d1]; L.sasq.restype=ct.c_double
def aligned(T): b=np.empty(T.nbytes+64,np.uint8); o=-b.ctypes.data%64; a=b[o:o+T.nbytes].view(np.float32).reshape(T.shape); a[:]=T; return a
class SQ:
    def __init__(s,F,y,own,fx): p=np.random.default_rng(1).permutation(len(F)); p=p[:len(p)//1024*1024]; s.sc=float(np.sqrt((F**2).mean())); s.X=aligned((F[p]/s.sc).T); s.y=y[p].astype(np.int32); s.own=own.astype(np.int32); s.fx=fx.astype(np.uint8)
    def run(s,W,T,T0,T1,secs,seed,ga=0.,tune=1):
        W=np.ascontiguousarray(W,np.int8).copy(); b=W.copy(); t=np.array([T,tune],float); st=np.zeros(2); l=L.sasq(s.X.shape[1],s.X.shape[0],len(s.own),s.X,s.y,s.own,s.fx,W,b,t,ga,T0,T1,secs,seed,st); return b,l,t[0],st
