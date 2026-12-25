"""Encode A once, decode columns independently. Nonlinear in b."""
from torch import nn,cat
class Model(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.enc=nn.Sequential(nn.Flatten(1),nn.Linear(n*n,256),nn.SiLU(),nn.Linear(256,128))
        self.dec=nn.Sequential(nn.Linear(128+n,256),nn.SiLU(),nn.Linear(256,n))
    def build(self,a): return self.enc(a)
    def apply(self,z,b):
        return self.dec(cat((z[:,None].expand(-1,b.size(-1),-1),b.mT),dim=2)).mT
    def forward(self,a,b): return self.apply(self.build(a),b)
