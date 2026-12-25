"""历史四类矩阵的展开推断，输入双精度 PyTorch 方阵。"""
from pathlib import Path
import numpy as np
import torch as t
from scipy import optimize as opt
def train_layers(f):
    # Learn scaling and relaxation on an independent log-uniform spectral training set.
    low=[1.e-4,.01,1.e-8,1.e-5][f]
    layers=[16,10,30,20][f]
    rng=np.random.default_rng([880,11,f])
    x=np.r_[low,1.,np.exp(rng.uniform(np.log(low),0,2048))]
    def loss(w):
        y=w[0]*x
        parts=[]
        for i in range(layers):
            y=y+w[1+min(4,5*i//layers)]*y*(1-y)
            if i in (0,layers//2):parts.extend(.0003*(y-1))
        return np.r_[y-1,parts]
    return opt.least_squares(loss,[1.1,1.1,1.1,1.1,1.05,1.0],
            bounds=([.8,.95,.95,.95,.95,.95],[1.7,1.55,1.55,1.55,1.4,1.1]),max_nfev=70).x,layers

def unroll(a,I,f,w,L):
    if f==0: y=w[0]*a.T
    elif f==1:y=w[0]*I
    else:y=I*(w[0]/a.abs().sum(1).amax())
    for j in range(L):
        h=float(w[1+min(4,5*j//L)])
        y=y@t.addmm(I,a,y,beta=1+h,alpha=-h)
    return y
def predict(a,f):
    with np.load(Path(__file__).resolve().parent/'百例/统一测试/展开网络参数.npz') as w:
        return unroll(a,t.eye(len(a),device=a.device,dtype=a.dtype),f,w['weights'][f],int(w['layers'][f]))
