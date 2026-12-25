"""Five-step replay variant, supervised through the last energy gradient."""
import torch as t
from torch import nn
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(800,512),nn.SiLU(),nn.Linear(512,256),nn.SiLU(),nn.Linear(256,1))
    def step(self,a,x,train=False):
        x=x.detach().requires_grad_()
        energy=self.net(t.cat((a/15,x),1)).sum()+.25*x.square().sum()
        return x-t.autograd.grad(energy,x,create_graph=train)[0]
    def forward(self,a,x):
        for i in range(5): x=self.step(a,x,self.training and i==4)
        return x,5
    def loss(self,a,target,idx,replay):
        x=t.where(t.rand_like(target[:,:1])<.9,replay[idx],t.rand_like(target))
        y,_=self(a,x)
        replay[idx]=y.detach()
        return (y-target).square().mean()
