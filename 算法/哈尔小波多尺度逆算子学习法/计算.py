"""百例版独立推断。输入 CPU 双精度方阵和原矩阵类别序号 0 至 3，先还原权重。"""
from pathlib import Path
import torch as t
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
def get(f,n):
    p=ROOT/'百例/统一测试'/f'{f}_{n}.pt'
    z=ROOT.parents[1]/'历史实验/百例/统一测试/共用快照基'/p.name
    read=lambda q:t.load(q,map_location='cpu',weights_only=True)
    mu,sd,base=read(z)
    return mu,sd,base,read(p)

def features(a):
    n=a.shape[-1]
    # 32 bins for each of diagonal, first superdiagonal and row sums.
    h=t.stack([a.diagonal(dim1=-2,dim2=-1),F.pad(a.diagonal(1,-2,-1),(0,1)),a.sum(-1)],-2)
    return h.unflatten(-1,(32,n//32)).mean(-1).flatten(-2)

def mlp(x,w,sine=False):
    for i in range(0,len(w),2):
        x=F.linear(x,w[i],w[i+1])
        if i<len(w)-2:x=t.sin(.25*x) if sine else t.tanh(x)
    return x

def haar_unpack(z,state):
    low,blocks=state
    a=t.einsum('i,ijk->jk',z,low)
    for i,j,b in blocks:
        m=len(a)
        v=a.new_zeros((3,m,m))
        v[:,i,j]=t.einsum('i,ijk->jk',z,b)
        l,h,d=v.unbind()
        y=a.new_empty((2*m,2*m))
        y[::2,::2]=(a+l+h+d)*.5
        y[::2,1::2]=(a+l-h-d)*.5
        y[1::2,::2]=(a-l+h-d)*.5
        y[1::2,1::2]=(a-l-h+d)*.5
        a=y
    return a
@t.no_grad()
def predict(a,f):
    n=len(a)
    mu,sd,base,w=get(f,n)
    x=(features(a)-mu)/sd
    z=t.cat([x.new_ones(1),mlp(x,w[0])])
    return haar_unpack(z,w[1])
