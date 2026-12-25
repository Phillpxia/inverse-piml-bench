"""Real-parameter 2-D Fourier Neural Operator. Coefficients, source, coordinates and mask."""
from torch import nn
import torch as t
class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.k=nn.Parameter(t.randn(2,d,d,4,4,2)/d)
        self.local=nn.Conv2d(d,d,1)
    def forward(self,u):
        z=t.fft.rfft2(u)
        y=t.zeros_like(z)
        for i,s in enumerate([slice(0,4),slice(-4,None)]):
            y[:,:,s,:4]=t.einsum('bixy,ioxy->boxy',z[:,:,s,:4],t.view_as_complex(self.k[i]))
        return nn.functional.gelu(self.local(u)+t.fft.irfft2(y,s=u.shape[-2:]))
class Model(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(5,16,1),Block(16),Block(16),Block(16),nn.Conv2d(16,1,1))
    def forward(self,c,b):
        m=c.shape[1]
        n,_,r=b.shape
        grid=t.arange(m,device=c.device,dtype=c.dtype)
        x,y=t.meshgrid(grid,grid,indexing='ij')
        mask=((x==0)|(x==m-1)|(y==0)|(y==m-1)).to(x)
        maps=t.stack([t.log(c),x.expand_as(c)/m,y.expand_as(c)/m,mask.expand_as(c)],1)
        z=t.cat([maps.repeat_interleave(r,0),b.mT.reshape(n*r,1,m,m)],1)
        return self.net(z).reshape(n,r,m*m).mT/100.
