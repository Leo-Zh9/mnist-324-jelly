import sys,time,torch,torch.nn as nn,torch.nn.functional as F,numpy as np; from base import X,Y,augment
M=int(sys.argv[1]); seed=int(sys.argv[2]); T=float(sys.argv[3]); out=sys.argv[4]; torch.manual_seed(seed); torch.set_num_threads(2)
def B(i,o,s=1): return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.BatchNorm2d(o),nn.ReLU())
net=nn.Sequential(B(1,24),B(24,32,2),B(32,48),nn.Dropout2d(.05),B(48,64,2),B(64,64),nn.AdaptiveAvgPool2d(3),nn.Flatten(),nn.Dropout(.3),nn.Linear(576,10)); o=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=.02); t0=time.time(); y=torch.from_numpy(Y[:M].astype(np.int64)); ep=0; rng=np.random.default_rng(seed)
def lg(x): 
    net.eval(); 
    with torch.no_grad(): r=torch.cat([net(torch.from_numpy(x[i:i+2000].reshape(-1,1,28,28).astype(np.float32))/255) for i in range(0,len(x),2000)])
    net.train(); return r
while (u:=(time.time()-t0)/T)<1:
    x=augment(X[:M],int(rng.integers(1e6)),float(rng.choice([1.,1.6]))); p=torch.randperm(M)
    for i in range(0,M-127,128):
        u=min(1,(time.time()-t0)/T)
        if u>=1: break
        for g in o.param_groups: g["lr"]=3e-3*min(1,u/.05)*(1-u)**1.0+1e-6
        j=p[i:i+128]; l=F.cross_entropy(net(torch.from_numpy(x[j.numpy()].reshape(-1,1,28,28).astype(np.float32))/255),y[j],label_smoothing=.02); o.zero_grad(); l.backward(); o.step()
    ep+=1
if M<60000: print(out,"epochs",ep,"held-out right",int((lg(X[50000:]).argmax(1).numpy()==Y[50000:]).sum()),"of 10000",flush=True)
torch.save(net.state_dict(),out)
