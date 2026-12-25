"""Small U-Net on a 22x22 extended block. Outputs a cropped 11x11 nodal basis."""
import torch as t
from torch import nn
from torch.nn import functional as F
def block(u,v):
    return nn.Sequential(nn.Conv2d(u,v,3,padding=1),nn.SiLU(),nn.Conv2d(v,v,3,padding=1),nn.SiLU())
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(1,24)
        self.b=block(24,48)
        self.c=block(48,64)
        self.u=block(112,48)
        self.v=block(72,24)
        self.out=nn.Conv2d(24,16,1)
    def forward(self,e):
        a=self.a(e.reshape(-1,1,22,22)-.5)
        b=self.b(F.avg_pool2d(a,2))
        c=self.c(F.avg_pool2d(b,2))
        up=lambda x,n:F.interpolate(x,size=(n,n),mode='bilinear',align_corners=False)
        u=self.u(t.cat([b,up(c,11)],1))
        v=self.v(t.cat([a,up(u,22)],1))
        y=up(self.out(v),23)[:,:,6:17,6:17]
        return y.permute(0,2,3,1).reshape(len(e),242,8)
