"""FP15-like input token and sign/mantissa/exponent output. Fixed-length greedy decoding."""
import numpy as np
import torch as t
from torch import nn
def encode(x,src):
    y=np.abs(x.reshape(len(x),-1))
    e=np.floor(np.log10(np.maximum(y,1.e-30))).astype(int)-2
    m=np.rint(y/10.**e).astype(int)
    e[m==1000]+=1
    m[m==1000]=100
    e=np.clip(e,-12,12)
    sign=(x.reshape(y.shape)<0).astype(int)
    if src: return ((e+12)*2000+m+1000*sign).astype('int64')
    return np.stack([sign,m+2,e+1014],axis=2).reshape(len(x),-1).astype('int64')
def decode(a):
    s,m,e=a.reshape(len(a),-1,3).transpose(2,0,1)
    return ((1-2*s)*(m-2)*10.**(e-1014)).reshape(-1,5,5)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        d=96
        self.src=nn.Embedding(50000,d)
        self.out=nn.Embedding(1028,d)
        self.pos=nn.Parameter(.1*t.randn(1,75,d))
        self.tr=nn.Transformer(d_model=d,nhead=4,num_encoder_layers=2,num_decoder_layers=1,
                               dim_feedforward=192,batch_first=True,dropout=.0)
        self.head=nn.Linear(d,1027)
        self.register_buffer('mask',t.triu(t.ones(75,75,dtype=t.bool),diagonal=1))
    def forward(self,a,y=None):
        z=self.tr.encoder(self.src(a)+self.pos[:,:25])
        u=t.full((len(a),1),1027,dtype=t.long,device=a.device)
        if y is not None:
            h=self.out(t.cat([u,y[:,:-1]],1))+self.pos
            return self.head(self.tr.decoder(h,z,tgt_mask=self.mask))
        for j in range(75):
            v=self.out(u)+self.pos[:,:j+1]
            logits=self.head(self.tr.decoder(v,z,tgt_mask=self.mask[:j+1,:j+1])[:,-1])
            lo,hi=[(0,2),(102,1002),(1002,1027)][j%3]
            u=t.cat([u,lo+logits[:,lo:hi].argmax(1,True)],1)
        return u[:,1:]
