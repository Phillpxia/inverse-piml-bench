"""Run from this self-contained directory.
All algorithms consume the same resident double precision A. No test arrays saved.
"""
from pathlib import Path
import os,sys,csv,time
import numpy as np
import scipy.optimize as opt
from threadpoolctl import threadpool_limits
import torch as t
P=Path(__file__).resolve().parent
R=P
sys.path.insert(0,str(R/'core'))
from fem import Grid
from 全连接神经网络直接求逆法.model import Model as FC
from 矩阵条件编码逐列解码法.model import Model as Decoder
from 置换等变矩阵乘积网络求逆法.model import Model as Equiv
from 切比雪夫矩阵多项式学习法.model import apply as original
t.set_grad_enabled(False)
t.set_num_threads(6)
t.set_default_dtype(t.float64)
t.backends.cuda.matmul.allow_tf32=False
sync=t.cuda.synchronize
arr=lambda a:t.as_tensor(a,device='cuda',dtype=t.float64)
now=time.perf_counter
families=['一般随机矩阵','随机对称正定矩阵','一维杆件有限元矩阵','二维非均质材料有限元矩阵']
def sample(f,n,i,g):
    rng=np.random.default_rng([20261224,3901,n,i,int(f>=2)*f])
    if f<=1:
        def orth():
            q,r=np.linalg.qr(rng.normal(size=(n,n)))
            return q*np.sign(np.diag(r))
        u=orth()
        v=orth() if f==0 else u
        s=np.geomspace(1.,.01,n)
        return arr((u*s)@v.T),arr((v/s)@u.T)
    if f==2:
        k=rng.uniform(1,10,n+1)
        a=np.diag(k[1:]+k[:-1])-np.diag(k[1:-1],1)-np.diag(k[1:-1],-1)
    else:
        k=rng.uniform(1,10,g.ne)
        a=g.assemble(k)[g.ii][:,g.ii].toarray()
    return arr(a),arr(np.linalg.inv(a))
def train_layers(f):
    # Learn scaling and relaxation on an independent log-uniform spectral training set.
    low=[1.e-4,.01,1.e-8,1.e-5][f]
    layers=[16,10,30,20][f]
    rng=np.random.default_rng([880,11,f])
    x=np.r_[low,1.,np.exp(rng.uniform(np.log(low),0,2048))]
    def loss(w):
        y=w[0]*x
        parts=[]
        for i in range(layers):
            y=y+w[1+min(4,5*i//layers)]*y*(1-y)
            if i in (0,layers//2):parts.extend(.0003*(y-1))
        return np.r_[y-1,parts]
    return opt.least_squares(loss,[1.1,1.1,1.1,1.1,1.05,1.0],
            bounds=([.8,.95,.95,.95,.95,.95],[1.7,1.55,1.55,1.55,1.4,1.1]),max_nfev=70).x,layers
def unroll(a,I,f,w,L):
    if f==0: y=w[0]*a.T
    elif f==1:y=w[0]*I
    else:y=I*(w[0]/a.abs().sum(1).amax())
    for j in range(L):
        h=float(w[1+min(4,5*j//L)])
        y=y@t.addmm(I,a,y,beta=1+h,alpha=-h)
    return y
def rod(a,w):
    mid=-a.diagonal(1)
    c=t.cat(((a[0,0]-mid[0]).view(1),mid,(a[-1,-1]-mid[-1]).view(1)))
    d=c.reciprocal() if w is None else (w[0]+w[1]*c.log()).exp()
    u=d.cumsum(0)[:-1]
    v=d.flip(0).cumsum(0).flip(0)[1:]/d.sum()
    upper=t.outer(u,v)
    return upper.triu()+upper.T.tril(-1)
def fold(c):
    # T_(16q+r)=2 T_(16q) T_r - T_(16q-r). Exact polynomial regrouping.
    c=c.copy()
    b=np.zeros((9,16))
    for i in range(128,-1,-1):
        j,r=divmod(i,16)
        if j and r:
            b[j,r]+=2*c[i]
            c[16*j-r]-=c[i]
        else:b[j,r]+=c[i]
    return arr(b)
def poly(a,I,coef):
    s=a.abs().sum(1).amax()
    x=2*a/s-I
    ts=[I,x]
    for i in range(2,17):
        if i%2==0:ts.append(t.addmm(I,ts[i//2],ts[i//2],beta=-1,alpha=2))
        else:ts.append(t.addmm(x,ts[i//2],ts[i//2+1],beta=-1,alpha=2))
    b=(coef@t.stack(ts[:16]).flatten(1)).view(9,*a.shape)
    v=ts[16]
    u1=b[8];u2=b[7]+2*(v@u1)
    for i in range(6,0,-1):
        u1,u2=u2,t.addmm(b[i]-u1,v,u2,alpha=2)
    return t.addmm(b[0]-u1,v,u2)/s
def eq(a,I,m):
    if len(a)<=512:return m(a[None])[0]
    n=len(a)
    s=a.abs().sum(1).amax()
    z=a/s
    x=m.net[0](t.stack((I,z,z.T,I*z),-1))
    for layer in list(m.net)[1:-1]:
        l,r=layer.pairs(x).permute(2,0,1).chunk(2,0)
        z=(l@r).permute(1,2,0)
        col=x.mean(0,True).expand_as(x)
        row=x.mean(1,True).expand_as(x)
        out=t.empty_like(x)
        for j in range(0,n,128):
            h=slice(j,j+128)
            out[h]=x[h]+layer.update(t.cat((x[h],x.transpose(0,1)[h],col[h],row[h],z[h]),2))
        x=out
    return m.net[-1](x).squeeze(-1)/s
def loaded(model,path):
    model.load_state_dict(t.load(path,map_location='cpu',weights_only=True)['state'])
    return model.double().cuda().eval()
def score(x,a,g,I):
    norm=t.linalg.vector_norm
    return [float(v) for v in (norm(x-g)/norm(g),norm(a@x-I)/(len(a)**.5),norm(x@a-I)/(len(a)**.5))]
def bench(fn,times):
    ts=[]
    for j in range(times):
        sync();st=now();y=fn();sync();ts.append((now()-st)*1000)
    return y,float(np.mean(ts))
def run():
    eqnet=loaded(Equiv(16),R/'置换等变矩阵乘积网络求逆法/n16_11.pt')
    mlp=loaded(FC(32),R/'全连接神经网络直接求逆法/F5x5_11.pt')
    dec=loaded(Decoder(32),R/'矩阵条件编码逐列解码法/F5x5_11.pt')
    wc=np.load(R/'切比雪夫矩阵多项式学习法/weights.npz')['128']
    coef=fold(wc)
    wr=arr(np.load(R/'半可分逆矩阵增量学习法/weights.npz')['w'])
    dest=P/'牛顿舒尔茨展开网络求逆法/展开网络参数.npz'
    if not dest.exists():
        W=[train_layers(f) for f in range(4)]
        np.savez(dest,weights=np.stack([r[0] for r in W]),layers=[r[1] for r in W])
    with np.load(dest) as data:weights,depths=data['weights'],data['layers']
    print('learned',weights,depths)
    for n in (32,128,512,2048):
        I=t.eye(n,device='cuda')
        for f in (3,0,1,2):
            t.cuda.empty_cache()
            path=P/'重新计时'/f'{families[f]}_{n}.csv'
            path.parent.mkdir(exist_ok=True)
            offset=0
            if path.exists():
                with path.open(encoding='utf-8-sig') as src:
                    old=list(csv.DictReader(src))
                if old: offset=int(old[-1]['样本序号'])
            if offset>=100:continue
            print('start',f,n,offset)
            g=Grid(*([int((n/2)**.5)+1]*2)) if f==3 else None
            stamp=now()
            with path.open('a',encoding='utf-8-sig',newline='') as dest:
                csvout=csv.writer(dest)
                if not offset:csvout.writerow(['类别','阶数','样本序号','方法名称','平均时间毫秒','相对误差','左残差','右残差','通过','重复次数'])
                for i in range(offset,100):
                    a,ref=sample(f,n,i,g)
                    algs={'带主元上下三角分解法':lambda:t.linalg.inv(a),
                        '置换等变矩阵乘积网络求逆法':lambda:eq(a,I,eqnet),
                        '牛顿舒尔茨展开网络求逆法':lambda:unroll(a,I,f,weights[f],int(depths[f]))}
                    if f!=0:
                        algs['平方根分解求逆法']=lambda:t.cholesky_inverse(t.linalg.cholesky(a))
                        algs['切比雪夫矩阵多项式学习法']=lambda:poly(a,I,coef)
                    if f==2:
                        algs['半可分逆矩阵增量学习法']=lambda:rod(a,wr)
                        algs['解析前后缀累加法']=lambda:rod(a,None)
                    if n==32:
                        algs['全连接神经网络直接求逆法']=lambda:mlp(a[None])[0]
                        algs['矩阵条件编码逐列解码法']=lambda:dec(a[None],I[None])[0]
                    if i==offset:
                        for fn in algs.values():fn()
                        sync()
                        if n==32 and f!=0:
                            v=arr(original(a.cpu().numpy(),np.eye(n),wc))
                            assert float(t.linalg.norm(poly(a,I,coef)-v)/t.linalg.norm(v))<1e-8
                        if n==512:assert t.allclose(eq(a,I,eqnet),eqnet(a[None])[0],atol=1e-8)
                    batch=[]
                    for key in np.random.default_rng(93+i).permutation(list(algs)):
                        reps={32:5,128:3,512:2,2048:1}[n]
                        y,ms=bench(algs[key],reps)
                        errors=score(y,a,ref,I)
                        if not np.isfinite(errors).all(): raise ArithmeticError((n,i,key,errors))
                        batch.append([families[f],n,i+1,key,ms,*errors,int(max(errors)<=.01),reps])
                        del y
                    csvout.writerows(batch);dest.flush()
                    if i==offset or (i+1)%25==0:print(n,f,i+1,round(now()-stamp,1),[(r[3][:2],round(r[4],2),float('%.2g'%r[5])) for r in batch])
if __name__=='__main__':
    with threadpool_limits(limits=6,user_api='blas'):run()
