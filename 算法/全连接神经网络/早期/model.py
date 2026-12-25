import torch.nn as nn
class Model(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(1),nn.Linear(n*n,8*n*n),nn.ReLU(),nn.Linear(8*n*n,n*n))
    def forward(self,a): return self.net(a).view_as(a)
