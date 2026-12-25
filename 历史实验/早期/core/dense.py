"""Paired small dense benchmarks. Fit on a D1/D2/D3 mixture, evaluate by stratum."""
from learn import *
from G1_MLP.model import Model as MLP
from G5_Equivariant.model import Model as Eq
from X3_Conditional.model import Model as Decoder
from G6_Chebyshev import model as poly
models={'G1_MLP':MLP,'G5_Equivariant':Eq,'X3_Conditional':Decoder}
def orth(r,n,count):
    q,t=np.linalg.qr(r.standard_normal((count,n,n)))
    return q*np.sign(np.diagonal(t,axis1=1,axis2=2))[:,None,:]
def generate(n,num,s,kind=0,k=0):
    r=seed(n,s,k)
    left=orth(r,n,num)
    right=orth(r,n,num)
    cond=np.full(num,k) if k else 10**r.uniform(0,3,num)
    vals=cond[:,None]**(-np.linspace(0,1,n))
    mix=r.integers(1,4,num) if not kind else np.full(num,kind)
    vals[mix==2,1::2]*=-1.
    right[mix!=3]=left[mix!=3]
    a=(left*vals[:,None,:])@right.transpose(0,2,1)
    g=(right/vals[:,None,:])@left.transpose(0,2,1)
    return a,g
def train(n,sd,key):
    torch.manual_seed(sd)
    name=f'n{n}_{sd}'
    model=models[key](n)
    path=ROOT/key/(name+'.pt')
    if path.exists():
        saved=torch.load(path,weights_only=True,map_location='cpu')
        model.load_state_dict(saved['state'])
        return model.double().eval(),saved['seconds']
    t=now()
    N=20000
    a,g=map(tensor,generate(n,N,1))
    b=tensor(seed(n,17).normal(size=(N,n,8)))
    def loss(i):
        if key=='X3_Conditional': return lossrel(model(a[i],b[i]),g[i]@b[i])
        return lossrel(model(a[i]),g[i])
    cost=fit(model,loss,N,epochs=10)
    seconds=now()-t
    print('trained',key,n,sd,cost,seconds)
    m,meta=save_reload(key,name,model,n=n,seed=sd,count=N,epochs=10,seconds=seconds)
    return m,seconds
def testcases(n):
    for kind in (1,2,3):
        for k in (1,10,100,1000,10000,1000000,100000000):
            if kind==1 and k==1: continue
            a,g=generate(n,20,101,kind,k)
            for i in range(len(a)):
                yield a[i],g[i],dict(family=f'D{kind}',n=n,split='ID' if k<=1000 else 'OOD',kappa=k,sample_id=i)
def localrows(rows,key,tag,a,g,p,t,off,sd=11,**kw):
    rows.append(dict(method=key,task='G-full',kind=tag,model_seed=sd,t_offline_s=off,t_total_s=t,**kw,**gm(p,a,g)))
@torch.no_grad()
def evaluate(n,key,m,sd,off,train_n):
    rows=[]
    for a,g,meta in testcases(n):
        a1=torch.from_numpy(a[None])
        def predict(a1=a1): return m(a1)[0].numpy()
        rng=seed(n,meta['kappa'],meta['sample_id'],180)
        b=rng.normal(size=(n,min(n,16)))
        if key!='X3_Conditional':
            p,t=bench(predict,3)
            checks={}
            if not meta['sample_id']:
                z=rng.permutation(n)
                checks['perm_error']=rel(predict(a1[:,z][:,:,z]),p[z][:,z])
                for c in (1e-3,1e3): checks['scale_'+str(c)]=rel(c*predict(a1*c),p)
            localrows(rows,key,'prediction',a,g,p,t,off,sd,train_n=train_n,**meta,**checks)
            apply=lambda rhs:p@rhs
        else:
            z,t=bench(lambda:m.build(a1),3)
            apply=lambda rhs:m.apply(z,torch.from_numpy(rhs[None]))[0].numpy()
        for r in (1,4,8,16):
            if r>n: continue
            rhs=b[:,:r].copy()
            pred,ta=bench(lambda:apply(rhs),3)
            checks={}
            if r==8:
                rhs2=b[:,-8:]
                checks['add_error']=rel(apply(rhs+rhs2),pred+apply(rhs2))
                checks['zero_norm']=norm(apply(np.zeros_like(rhs)))
                checks['mix_error']=rel(apply(rhs[:,::-1].copy()),pred[:,::-1])
                checks['via_I']=rel(apply(np.eye(n))@rhs,pred)
            rows.append(dict(method=key,kind='X3' if key.startswith('X') else 'X1',task='X',model_seed=sd,train_n=train_n,r=r,t_offline_s=off,t_build_s=t,t_apply_s=ta,t_total_s=t+ta,**meta,**xm(pred,a@pred,rhs,g@rhs),**checks))
    return rows
def traditional(n):
    rows=[]
    for a,g,meta in testcases(n):
        rng=seed(n,meta['kappa'],meta['sample_id'],180)
        b=rng.normal(size=(n,min(n,16)))
        p,t=bench(lambda:np.linalg.inv(a))
        localrows(rows,'Direct','inv',a,g,p,t,0,None,**meta)
        chol=meta['family']=='D1'
        method=la.cho_factor if chol else la.lu_factor
        solve=la.cho_solve if chol else la.lu_solve
        fac,tb=bench(lambda:method(a,check_finite=False))
        for r in (1,4,8,16):
            if r>n: continue
            rhs=b[:,:r].copy()
            x,ta=bench(lambda:solve(fac,rhs,check_finite=False))
            rows.append(dict(method='Direct',kind='Cholesky' if chol else 'LU',task='X',r=r,t_offline_s=0,t_build_s=tb,t_apply_s=ta,t_total_s=tb+ta,**meta,**xm(x,a@x,rhs,g@rhs)))
    return rows
def cheby():
    start=now()
    a,g=generate(16,512,1,1)
    b=seed(55).normal(size=(512,16,4))
    w=poly.fit(a,b,g@b)
    off=now()-start
    key='G6_Chebyshev'
    w=store(key,'weights',**w)
    rows=[]
    for n in (16,20,32,64):
        for a,g,meta in testcases(n):
            if meta['family']!='D1':continue
            b=seed(n,meta['kappa'],meta['sample_id'],180).normal(size=(n,16))
            for d in w:
                fn=lambda:poly.apply(a,np.eye(n),w[d])
                p,t=bench(fn,1,0)
                localrows(rows,key,'d'+d,a,g,p,t,off,None,train_n=16,**meta)
                if n>20: continue
                for r in (1,4,8,16):
                    rhs=b[:,:r].copy()
                    x,t=bench(lambda:poly.apply(a,rhs,w[d]),1,0)
                    rows.append(dict(method=key,kind='X2_d'+d,task='X',train_n=16,r=r,t_offline_s=off,t_total_s=t,**meta,**xm(x,a@x,rhs,g@rhs)))
    metrics(key,'dense',rows)
if __name__=='__main__':
    print(dev)
    for n in (16,20):
        for key in models:
            for sd in (11,29,47):
                m,off=train(n,sd,key)
                rows=evaluate(n,key,m,sd,off,n)
                if n==16 and key.startswith('G5') and sd==11:
                    for u in (2,3,5,8,32,64): rows.extend(evaluate(u,key,m,sd,off,n))
                metrics(key,f'n{n}_{sd}',rows)
    cheby()
    rows=[]
    for n in (2,3,5,8,16,20,32,64): rows.extend(traditional(n))
    metrics('core','direct',rows)
