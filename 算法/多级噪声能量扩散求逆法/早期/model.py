"""Time-conditioned energy. Noise-gradient supervision plus a contrastive loss."""
import torch as t
from torch import nn
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(801,512),nn.SiLU(),nn.Linear(512,256),nn.SiLU(),nn.Linear(256,1))
    def energy(self,a,x,s):
        return self.net(t.cat((a/15,x,s),1))+.25*x.square().sum(1,True)
    def grad(self,a,x,s,train):
        x=x.detach().requires_grad_()
        return t.autograd.grad(self.energy(a,x,s).sum(),x,create_graph=train)[0]
    def loss(self,a,target,idx,replay):
        s=t.randint(1,11,(len(a),1),device=a.device)/10.
        eps=t.randn_like(target)*s
        g=self.grad(a,target+eps,s,True)
        pos=self.energy(a,target,s)
        neg=self.energy(a,target+eps,s)
        return (g-eps).square().mean()+.01*nn.functional.softplus(pos-neg).mean()
    def forward(self,a,x):
        for j in range(10,0,-1):
            s=t.full_like(x[:,:1],j/10.)
            for _ in range(4): x=x-.5*self.grad(a,x,s,False)
        return x,40
