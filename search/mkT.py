import sys,torch,torch.nn as nn,torch.nn.functional as F,numpy as np; from base import *
M,tag,nets,nv=int(sys.argv[1]),sys.argv[2],sys.argv[3].split(","),int(sys.argv[4]); torch.set_num_threads(4)
def B(i,o,s=1): return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.BatchNorm2d(o),nn.ReLU())
N=[]
for f in nets: n=nn.Sequential(B(1,24),B(24,32,2),B(32,48),nn.Dropout2d(.05),B(48,64,2),B(64,64),nn.AdaptiveAvgPool2d(3),nn.Flatten(),nn.Dropout(.3),nn.Linear(576,10)); n.load_state_dict(torch.load(f)); n.eval(); N.append(n)
a=np.lib.format.open_memmap(f"F{tag}.npy","w+",np.float32,(nv*M,96)); q=np.lib.format.open_memmap(f"Q{tag}.npy","w+",np.float32,(nv*M,10))
for v in range(nv):
    x=X[:M] if v==0 else augment(X[:M],3000+v,[1.,.6,1.,1.5][v%4]); a[v*M:(v+1)*M]=feats(x)
    with torch.no_grad(): q[v*M:(v+1)*M]=torch.cat([sum(n(torch.from_numpy(x[i:i+2000].reshape(-1,1,28,28).astype(np.float32))/255) for n in N)/len(N) for i in range(0,M,2000)]).numpy()
