"""A material-conditioned linear operator in a 2-level Haar basis.
Radius-two neighborhoods, parent-child couplings and dense coarse block.
"""
import torch as t
from torch import nn
import numpy as np
def haar(m):
    x=np.eye(m*m).reshape(m,m,-1)
    blocks=[]
    labels=[]
    for level in range(2):
        a,b,c,d=x[::2,::2],x[::2,1::2],x[1::2,::2],x[1::2,1::2]
        for y in (a-b+c-d,a+b-c-d,a-b-c+d):
            blocks.append(y/2)
            labels.extend([(level,i,j) for i,j in np.ndindex(y.shape[:2])])
        x=(a+b+c+d)/2
    labels.extend([(2,i,j) for i,j in np.ndindex(x.shape[:2])])
    w=np.vstack([z.reshape(-1,m*m) for z in blocks+[x]])
    l,i,j=np.array(labels).T
    scale=2**np.minimum(l,1)
    dx=np.abs(np.subtract.outer((i+.5)*scale,(i+.5)*scale))
    dy=np.abs(np.subtract.outer((j+.5)*scale,(j+.5)*scale))
    nearby=np.maximum(dx,dy)<=np.maximum.outer(scale,scale)*2
    # Within-band neighbors or a common spatial parent.
    mask=((l[:,None]==l)&nearby)|((l[:,None]==2)&(l==2))|((l[:,None]!=l)&(np.maximum(dx,dy)<1))
    return w,np.where(mask)
class Model(nn.Module):
    def __init__(self,m):
        super().__init__()
        w,(i,j)=haar(m)
        self.register_buffer('w',t.tensor(w,dtype=t.float32))
        self.register_buffer('i',t.tensor(i))
        self.register_buffer('j',t.tensor(j))
        self.net=nn.Sequential(nn.Linear(m*m,64),nn.SiLU(),nn.Linear(64,len(i)))
    def build(self,c):
        return self.net(t.log(c.flatten(1)))/1000
    def apply(self,z,b):
        y=(self.w@b)[:,self.j]*z[:,:,None]
        v=t.zeros_like(b).index_add_(1,self.i,y)
        return self.w.T@v
    def forward(self,c,b): return self.apply(self.build(c),b)
