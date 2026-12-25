"""尺寸适配自 Ji, Wu, Xi. 前向函数复用作者的两层 BaseModel。"""
import sys,os,torch as t,numpy as np,time,csv,math,gc
from pathlib import Path
from torch import nn
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from 算例 import Mesh,F,S,width,sizes,cachefiles
from 全连接神经网络.作者原版.fc16 import BaseModel
# Same two linear maps and ReLU as BaseModel. Replace the fixed reshape
# (-1,256) with (-1,d) to support an arbitrary input dimension.
class MLP(BaseModel):
    def __init__(self,d,h,o):
        nn.Module.__init__(self)
        self.fc1=nn.Linear(d,h)
        self.fc3=nn.Linear(h,o)
    def forward(self,x):
        return self.fc3(t.nn.functional.relu(self.fc1(x.view(-1,self.fc1.in_features))))
def name(k,n):
    return HERE/(F[k]+'_'+str(n)+'.pt')
def data(path,k,n):
    if k==4:
        a,b=[path/f'os_{n}_{z}.npy' for z in ['x','y']]
    else:
        z=cachefiles(path,0 if k<2 else 2,n)
        a,b=(z[2*k],z[2*k+1]) if k<2 else (z[0],z[k-1])
    x,y=[np.load(p,mmap_mode='r') for p in [a,b]]
    if k==2:x=x[:,:len(Mesh(n).ia)]
    return x,y
def setup():
    t.set_num_threads(4)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
def fit(path,k,n):
    setup()
    start=time.perf_counter()
    a,b=data(path,k,n)
    d,o=a.shape[1],b.shape[1]
    j=S.index(n)
    seed=651004+100*n+k
    t.manual_seed(seed)
    ng,nv=sizes(k,n) if k<4 else ([16384,8192,2048,1024][j],[1024,512,128,64][j])
    assert len(a)==len(b)==ng+nv
    h=width(k,n) if k<4 else [1024,2048,2048,2048][j]
    bs=min(128, max(8,2**int(math.log2(45000000/max(d,o)))))
    print('training',F[k],n,'nTrain/Val',ng,nv,'d/h/o',d,h,o,'batch',bs,flush=True)
    def resident(a):
        if a.size<500_000_000:
            return t.tensor(np.asarray(a),device='cuda',dtype=t.float32)
        return a
    x,y=resident(a),resident(b)
    def get(x,i):
        if isinstance(x,t.Tensor):return x[i]
        return t.from_numpy(np.array(x[i],copy=True,order='C')).to('cuda')
    # Training-only centering. For rotationally invariant data, use zero or
    # the mean trace/n on the diagonal, with no use of test eigenvalues.
    def stats(arr,dim):
        m=t.zeros(dim,device='cuda',dtype=t.float64)
        s=0.
        for i in range(0,ng,bs):
            z=get(arr,slice(i,min(ng,i+bs)))
            m+=z.sum(0,dtype=t.float64)
            s+=z.square().sum(dtype=t.float64)
        m/=ng
        if k==0:m.zero_()
        if k==1:
            tr=m.view(n,n).diag().mean()
            m.zero_();m.view(n,n).diagonal().fill_(tr)
        scale=((s/ng-m.square().sum())/dim).sqrt().item()
        assert scale>0
        return m.float(),scale
    mx,sx=stats(x,d);my,sy=stats(y,o)
    model=MLP(d,h,o).cuda()
    # Adam with layerwise rates, cosine restart, and MSE in scaled coordinates.
    lr1=min(1.e-3,.014/math.sqrt(d))
    lr2=min(.01,.038/math.sqrt(h))
    opt=t.optim.Adam([{'params':model.fc1.parameters(),'lr':lr1},{'params':model.fc3.parameters(),'lr':lr2}],weight_decay=1e-7,fused=True)
    sched=t.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,3,2,eta_min=1.e-6)
    epochs=21 if k<2 else 45
    @t.no_grad()
    def val():
        err=0.
        for i in range(ng,ng+nv,bs):
            sl=slice(i,min(ng+nv,i+bs))
            gt=get(y,sl)
            pr=model((get(x,sl)-mx)/sx)*sy+my
            err+=((pr-gt).norm(dim=1)/gt.norm(dim=1)).sum()
        return float(err/nv)
    before=val();best=float('inf');curve=[]
    rng=np.random.default_rng(seed+83)
    for epoch in range(1,epochs+1):
        model.train()
        trainloss=0.
        for ids in np.array_split(rng.permutation(ng),ng//bs):
            inp=(get(x,ids)-mx)/sx
            target=(get(y,ids)-my)/sy
            opt.zero_grad(set_to_none=True)
            loss=t.nn.functional.mse_loss(model(inp),target)
            loss.backward();opt.step()
            trainloss+=loss.detach()*len(ids)
        sched.step()
        model.eval();score=val()
        curve.append([epoch,float(trainloss/ng),score])
        assert math.isfinite(score)
        if score<best:
            best=score;at=epoch
            state={a:b.detach().cpu() for a,b in model.state_dict().items()}
        if epoch in (1,3,9,21,45):
            print('epoch',epoch,'best',at,round(best,6),round(time.perf_counter()-start,2),flush=True)
        if epoch-at>=9 and epoch>=12:break
    assert best<before and curve[-1][1]<curve[0][1],(before,best,curve)
    path=name(k,n)
    t.save(dict(state=state,mx=mx.cpu(),sx=sx,my=my.cpu(),sy=sy,dims=[d,h,o],seed=seed,kind=k,n=n,train=ng,val=nv,best=at,before=before,curve=curve),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    print('done',k,n,round(time.perf_counter()-start,1),'validation',at,before,best,flush=True)
def load(k,n,device='cuda'):
    meta=t.load(name(k,n),weights_only=True,map_location='cpu',mmap=True)
    assert meta['kind']==k and meta['n']==n
    with t.device('meta'):net=MLP(*meta['dims'])
    net.load_state_dict(meta['state'],strict=True,assign=True)
    net=net.to(device=device,dtype=t.float64).eval()
    mx,my=[meta[key].to(device=device,dtype=t.float64) for key in ('mx','my')]
    def predict(z):return net((z-mx)/meta['sx'])*meta['sy']+my
    return meta,predict
if __name__=='__main__':
    for n in S:
        for k in (range(5) if len(sys.argv)==2 else list(map(int,sys.argv[2:]))):
            if name(k,n).exists():continue
            fit(Path(sys.argv[1]),k,n)
            gc.collect();t.cuda.empty_cache()
