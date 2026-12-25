"""Independent CPU and direct-form checks. Use the same root as 统一整逆测试.py."""
import 统一整逆测试 as b
from 统一整逆测试 import *
from 半可分逆矩阵增量学习法.model import build,emit_rows
def independent(m,E):
    # Plane stress with explicit B and constitutive matrices on [-1,1]^2.
    nu=.3
    D=np.array([[1.,nu,0],[nu,1,0],[0,0,(1-nu)/2]])/(1-nu*nu)
    xy=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    K=np.zeros((8,8))
    for r,s in xy/np.sqrt(3.):
        dx=xy[:,0]*(1+s*xy[:,1])*m/2
        dy=xy[:,1]*(1+r*xy[:,0])*m/2
        B=np.zeros((3,8))
        B[0,::2]=B[2,1::2]=dx
        B[1,1::2]=B[2,::2]=dy
        K+=B.T@D@B/(4*m*m)
    free=np.arange((m+1)**2).reshape(m+1,m+1)[1:-1,1:-1].ravel()
    idx=np.stack([2*free,2*free+1],1).ravel()
    glob=np.zeros((2*(m+1)**2,)*2)
    for e,value in enumerate(E):
        y,x=divmod(e,m)
        n=x+y*(m+1)
        ids=np.array([n,n+1,n+m+2,n+m+1])
        dofs=np.stack([ids*2,ids*2+1],1).ravel()
        glob[np.ix_(dofs,dofs)]+=value*K
    return glob[np.ix_(idx,idx)]
def verify():
    t.set_grad_enabled(False)
    W=np.load(P/'牛顿舒尔茨展开网络求逆法/展开网络参数.npz')
    eqn=loaded(Equiv(16),R/'置换等变矩阵乘积网络求逆法/n16_11.pt')
    mlp=loaded(FC(32),R/'全连接神经网络直接求逆法/F5x5_11.pt')
    dec=loaded(Decoder(32),R/'矩阵条件编码逐列解码法/F5x5_11.pt')
    wc=np.load(R/'切比雪夫矩阵多项式学习法/weights.npz')['128']
    coef=fold(wc)
    wr=np.load(R/'半可分逆矩阵增量学习法/weights.npz')['w']
    records=[]
    def check(desc,x,y,tol=1.e-10):
        err=float(np.linalg.norm(x-y)/np.linalg.norm(y))
        print(n,f,desc,err,flush=True)
        assert np.isfinite(err) and err<=tol,(n,f,desc,err,tol)
        records.append([families[f],n,desc,err,tol])
    for n in (32,128,512,2048):
        m=int(np.sqrt(n/2))+1
        I=t.eye(n,device='cuda')
        for f in range(4):
            # Separate validation draw, outside the 100 timed outputs.
            a,g=sample(f,n,201,Grid(m,m) if f==3 else None)
            A=a.cpu().numpy()
            if n==32:
                y=dec(a[None],I[None])[0]
                z=dec.build(a[None])
                cols=t.cat([dec.apply(z,I[None,:,j:j+1])[0] for j in range(n)],1)
                check('矩阵条件编码批量与逐列解码',y.cpu().numpy(),cols.cpu().numpy(),1e-12)
            eye=np.eye(n)
            check('参考逆右乘',A@g.cpu().numpy(),eye,1e-7)
            check('参考逆左乘',g.cpu().numpy()@A,eye,1e-7)
            rng=np.random.default_rng([20261224,3901,n,201,int(f>=2)*f])
            if f==3:
                check('独立平面应力组装',A,independent(m,rng.uniform(1,10,m*m)),1e-13)
                if n==32:
                    l1,l2=mlp.net[1],mlp.net[3]
                    y=np.maximum(0,l1.weight.cpu().numpy()@A.ravel()+l1.bias.cpu().numpy())
                    r=l2.weight.cpu().numpy()@y+l2.bias.cpu().numpy()
                    check('全连接逐层直接计算',mlp(a[None])[0].cpu().numpy(),r.reshape(n,n))
            if f==2:
                c=rng.uniform(1.,10.,n+1)
                for w,desc in [(None,'解析前后缀'),(wr,'半可分增量')]:
                    check(desc+'与原函数',rod(a,None if w is None else arr(w)).cpu().numpy(),emit_rows(build(c,w),0,n),1e-12)
            if f!=0:
                probe=np.random.default_rng(119).normal(size=(n,6))
                check('分块多项式与原递推作用于六个探针',poly(a,I,coef).cpu().numpy()@probe,original(A,probe,wc),1e-8)
            if n==2048:
                y=eq(a,I,eqn).cpu().numpy()
                t.cuda.empty_cache()
                direct=eqn(a[None])[0].cpu().numpy()
                check('分块等变网络与原整层',y,direct,1.e-10)
                t.cuda.empty_cache()
            if n in (32,128,512,2048):
                w,L=W['weights'][f],int(W['layers'][f])
                y=unroll(a,I,f,w,L).cpu().numpy()
                if f==0:
                    u,s,v=np.linalg.svd(A,full_matrices=False)
                    d=w[0]*s
                else:
                    s,u=np.linalg.eigh(A);v=u.T
                    d=np.ones_like(s)*w[0]/(1 if f==1 else np.linalg.norm(A,np.inf))
                for j in range(L):
                    d+=w[1+min(4,j*5//L)]*d*(1-s*d)
                check('展开网络与独立谱逐点迭代',y,(v.T*d)@u.T,1.e-7)
    with (P/'独立核验复测.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        h=csv.writer(fp);h.writerow(['类别','阶数','独立核验','相对差','允许上限']);h.writerows(records)
if __name__=='__main__':
    with threadpool_limits(limits=6,user_api='blas'):verify()
