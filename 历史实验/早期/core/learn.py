from common import *
import torch as torch
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
dev='cuda' if torch.cuda.is_available() else 'cpu'
def tensor(a): return torch.as_tensor(a,dtype=torch.float32,device=dev)
def sync():
    if dev=='cuda': torch.cuda.synchronize()
def save_reload(method,name,model,**kw):
    f=ROOT/method/(name+'.pt')
    sync()
    torch.save(dict(state=model.state_dict(),**kw),f)
    d=torch.load(f,map_location='cpu',weights_only=True)
    model.cpu().double().eval()
    model.load_state_dict(d.pop('state'))
    return model,d
def fit(model,loss,n,epochs=8,batch=128,lr=.001):
    model.to(dev).train()
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-5)
    for i in range(epochs):
        for idx in torch.randperm(n,device=dev).split(batch):
            optim.zero_grad(set_to_none=True)
            y=loss(idx)
            y.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
    sync()
    if not torch.isfinite(y): raise ArithmeticError('nonfinite training loss')
    return y.item()
def lossrel(x,y):
    return (((x-y)**2).sum((1,2))/(y**2).sum((1,2))).mean()
