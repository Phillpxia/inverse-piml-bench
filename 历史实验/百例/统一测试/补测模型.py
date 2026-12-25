"""四类整逆对照。拟合中只用训练矩阵，在线只读 A 和冻结参数。"""
from 统一整逆测试 import *
from torch import nn
from torch.nn import functional as F
methods=['正弦神经网络共享基展开法','本征正交分解核岭回归法','哈尔小波多尺度逆算子学习法','傅里叶频域乘子学习法','层次低秩逆矩阵网络法','神经网络降阶基与伽辽金投影法','本征正交分解与局部自适应基法']
def loc(idx,f,n):
    q=P/(methods[idx] if idx>=0 else '共用快照基')
    q.mkdir(exist_ok=True)
    return q/f'{f}_{n}.pt'
def features(a):
    n=a.shape[-1]
    # 32 bins for each of diagonal, first superdiagonal and row sums.
    h=t.stack([a.diagonal(dim1=-2,dim2=-1),F.pad(a.diagonal(1,-2,-1),(0,1)),a.sum(-1)],-2)
    return h.unflatten(-1,(32,n//32)).mean(-1).flatten(-2)
def mlp(x,w,sine=False):
    for i in range(0,len(w),2):
        x=F.linear(x,w[i],w[i+1])
        if i<len(w)-2:x=t.sin(.25*x) if sine else t.tanh(x)
    return x
def fitmlp(x,y,steps=450):
    # Neural coefficients. Two 50-unit hidden layers.
    net=nn.ModuleList([nn.Linear(x.shape[1],50),nn.Linear(50,50),nn.Linear(50,y.shape[1])]).double().cuda()
    w=list(net.parameters())
    scale=y.square().mean().sqrt().clamp_min(1.e-16)
    with t.enable_grad():
        opt=t.optim.Adam(net.parameters(),lr=.008)
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            z=mlp(x,w)
            loss=(z-y/scale).square().mean()
            loss.backward();opt.step()
    w=[v.detach() for v in w]
    return w[:-2]+[w[-2]*scale,w[-1]*scale]
def pod(y,k):
    val,v=t.linalg.eigh(y@y.T)
    u=v[:,-k:].flip(1)
    return (u.T@y)/val[-k:].flip(0).clamp_min(1.e-28).sqrt()[:,None]
def dwt(x):
    s=(x[...,::2,:]+x[...,1::2,:])*(.5**.5)
    d=(x[...,::2,:]-x[...,1::2,:])*(.5**.5)
    return [(z[...,::2]+z[...,1::2])*(.5**.5) for z in (s,d)]+[(z[...,::2]-z[...,1::2])*(.5**.5) for z in (s,d)]
def haar_pack(x):
    # Nonstandard form with three detail bands per scale.
    parts=[]
    while x.shape[-1]>8:
        x,l,h,d=dwt(x)
        m=len(x[0])
        ix=t.arange(m,device=x.device)
        i,j=t.where((ix[:,None]-ix).abs()<=2)
        parts.append((i,j,t.stack([l[:,i,j],h[:,i,j],d[:,i,j]],1).contiguous()))
    return x.contiguous(),parts[::-1]
def haar_unpack(z,state):
    low,blocks=state
    a=t.einsum('i,ijk->jk',z,low)
    for i,j,b in blocks:
        m=len(a)
        v=a.new_zeros((3,m,m))
        v[:,i,j]=t.einsum('i,ijk->jk',z,b)
        l,h,d=v.unbind()
        y=a.new_empty((2*m,2*m))
        y[::2,::2]=(a+l+h+d)*.5
        y[::2,1::2]=(a+l-h-d)*.5
        y[1::2,::2]=(a-l+h-d)*.5
        y[1::2,1::2]=(a-l-h+d)*.5
        a=y
    return a
def hpack(base):
    # Binary partition. Per direction retain independent singular factors.
    n=base.shape[-1];m=n//2;h=[]
    while m>=16:
        k=n//(2*m)
        nodes=base.view(len(base),k,2*m,k,2*m).diagonal(dim1=1,dim2=3).movedim(-1,1)
        off=t.stack([nodes[:,:,:m,m:],nodes[:,:,m:,:m]],2)
        # Deterministic randomized range finder with one power iteration.
        l=min(12,m);trial=t.randn(*off.shape[:-1],l,device=base.device)
        q=t.linalg.qr(off@trial,mode='reduced').Q
        q=t.linalg.qr(off@(off.mT@q),mode='reduced').Q
        u,s,v=t.linalg.svd(q.mT@off,full_matrices=False)
        h.append(((q@u[...,:8])*s[...,:8].unsqueeze(-2),v[...,:8,:].contiguous()))
        m//=2
    block=2*m
    diag=base.view(len(base),n//block,block,n//block,block).diagonal(dim1=1,dim2=3).movedim(-1,1)
    return diag.contiguous(),h
def hunpack(z,state):
    d,blocks=state
    leaf=t.einsum('i,ijkl->jkl',z,d)
    n=len(leaf)*leaf.shape[1]
    out=z.new_empty((n,n))
    for l,r in blocks:
        m=r.shape[-1];k=n//(2*m)
        node=out.view(k,2*m,k,2*m).diagonal(dim1=0,dim2=2).movedim(-1,0)
        # Learned scalar coordinates weight low rank factors.
        off=t.einsum('i,ijklm->jklm',z,l@r)
        node[:,:m,m:]=off[:,0];node[:,m:,:m]=off[:,1]
    out.view(len(leaf),leaf.shape[1],len(leaf),leaf.shape[1]).diagonal(dim1=0,dim2=2).movedim(-1,0).copy_(leaf)
    return out
def learned_subspaces(g,x):
    # Cluster in input feature space and use snapshots of four fixed loads per matrix.
    n=len(g[0]);q=min(n//4,24)
    b=t.randn(n,4,device='cuda')
    sol=g@b
    centers=x[[0,10,20,30]]
    for _ in range(12):
        lab=t.cdist(x,centers).argmin(1)
        centers=t.stack([x[lab==j].mean(0) if (lab==j).any() else centers[j] for j in range(4)])
    def basis(s):
        Y=s.movedim(1,0).reshape(n,-1)
        # Complete a small cluster with global training modes only.
        if Y.shape[1]<q:Y=t.cat([Y,.001*sol.movedim(1,0).reshape(n,-1)],1)
        return t.linalg.svd(Y,full_matrices=False).U[:,:q].contiguous()
    glob=basis(sol)
    mats=[]
    for j in range(4):
        v=basis(sol[lab==j])
        u,_,vt=t.linalg.svd(v.T@glob)
        mats.append(v@u@vt)
    return t.stack(mats),centers,fitmlp(x,F.one_hot(lab,4).double())
def save(j,state,f,n):
    # Avoid implicit storage of views into the training set.
    def freeze(x):
        if isinstance(x,t.Tensor):return x.detach().cpu().contiguous().clone()
        if isinstance(x,(tuple,list)):return [freeze(k) for k in x]
        return x
    p=loc(j,f,n)
    t.save(freeze(state),p.with_suffix('.tmp'))
    p.with_suffix('.tmp').replace(p)
def train(f,n,cache):
    t.manual_seed(18003+10*n+f)
    data=np.load(cache/f'{f}_{n}.npy',mmap_mode='c')
    a=arr(data[:,0]);g=arr(data[:40,1])
    p=features(a);mu=p[:40].mean(0);sd=p[:40].std(0)
    sd=t.where(sd<1.e-10,t.ones_like(sd),sd)
    p=(p-mu)/sd
    x=p[:40]
    # Raw snapshots projected onto ten orthonormal modes.
    avg=g.mean(0);U=pod((g-avg).flatten(1),10)
    c=(g.flatten(1)-avg.flatten())@U.T
    base=t.cat([avg[None],U.view(10,n,n)])
    save(-1,[mu,sd,base],f,n)
    # Unlabeled collocation points are distinct from the 40 labeled cases.
    B=t.randn(n,6,device='cuda')/n**.5
    ax=a[40:]
    residual=ax@(avg@B)-B
    M=ax[:,None]@(U.view(10,n,n)@B)[None]
    # The probe residual uses a distinct matrix for each collocation point.
    def fit_sine():
        net=nn.ModuleList([nn.Linear(x.shape[1],50),nn.Linear(50,50),nn.Linear(50,10)]).double().cuda()
        w=list(net.parameters());scale=c.square().mean().sqrt()
        with t.enable_grad():
            op=t.optim.Adam(w,lr=.008)
            for _ in range(700):
                op.zero_grad(set_to_none=True)
                v=mlp(p,w,True)*scale
                pred=t.einsum('bi,bink->bnk',v[40:],M)
                loss=((v[:40]-c)/scale).square().mean()+.1*((residual+pred)**2).sum()/48
                loss.backward();op.step()
        w=[v.detach() for v in w]
        return w[:-2]+[w[-2]*scale,w[-1]*scale]
    save(0,fit_sine(),f,n)
    K=t.exp(-.5*t.cdist(x,x).square()/x.shape[1])
    save(1,[x,t.linalg.solve(K+.001*t.eye(40,device='cuda'),c)],f,n)
    w=fitmlp(x,c[:,:3])
    save(2,[w,haar_pack(base[:4])],f,n)
    diag=t.fft.ifft(t.fft.fft(g,dim=1),dim=2).diagonal(dim1=1,dim2=2).real[:,:n//2+1].contiguous()
    # Positive multiplier is fitted only on symmetric positive matrices.
    if f:
        assert (diag>0).all()
        save(3,fitmlp(x,diag.log()),f,n)
    save(4,[w,hpack(base[:4].contiguous())],f,n)
    V,C,net=learned_subspaces(g,x)
    save(5,[V,net],f,n);save(6,[V,C],f,n)
def load(f,n):
    read=lambda j:t.load(loc(j,f,n),map_location='cuda',weights_only=True)
    mu,sd,base=read(-1)
    obj={j:read(j) for j in range(7) if f or j!=3}
    ids=t.arange(n,device='cuda');sh=(ids[:,None]-ids)%n
    def infer(j,a):
        x=(features(a)-mu)/sd
        w=obj[j]
        if j==0 or j==1:
            if j==0:z=mlp(x,w,True)
            else:
                X,W=w
                z=t.exp(-.5*((X-x)**2).mean(1))@W
            return base[0]+(z@base[1:].flatten(1)).view(n,n)
        if j in (2,4):
            z=t.cat([x.new_ones(1),mlp(x,w[0])])
            return (haar_unpack if j==2 else hunpack)(z,w[1])
        if j==3:
            h=mlp(x,w).exp()
            return t.fft.irfft(h,n=n)[sh]
        V,C=w
        if j==5:
            mix=mlp(x,C).softmax(0)
            v=t.einsum('i,ijk->jk',mix,V)
        else:v=V.index_select(0,((C-x)**2).sum(1).argmin().view(1))[0]
        return v@t.linalg.solve(v.T@a@v,v.T)
    return {methods[j]:lambda a,j=j:infer(j,a) for j in obj}
if __name__=='__main__':
    with threadpool_limits(limits=6,user_api='blas'):
        for n in (32,128,512,2048):
            for f in (3,2,1,0):
                if loc(6,f,n).exists():continue
                st=now();train(f,n,Path(sys.argv[1]));sync()
                print(f,n,round(now()-st,1),flush=True)
