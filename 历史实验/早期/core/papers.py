"""Reduced-budget, explicitly adapted experiments for 02/03 and 07."""
from learn import *
from G1_MLP.model import Model
from G2_Transformer import model as seq
def d5():
    key='G1_MLP'
    torch.manual_seed(11)
    t=now()
    r=seed(9)
    a0=r.integers(-2,3,(16,16)).astype(float)
    g0=np.linalg.inv(a0)
    def draw(n,i,eta,center):
        v=seed(6,i).normal(size=(n,16,16))
        return center+v*(eta/norm(np.linalg.inv(center)@v,ord=2,axis=(1,2)))[:,None,None]
    a=draw(20000,0,.01,a0)
    y=tensor(np.linalg.inv(a))
    v=tensor(a-a0)
    model=Model(16)
    fit(model,lambda i:(model(v[i])-y[i]).square().mean(),len(a),epochs=40)
    off=now()-t
    model,_=save_reload(key,'D5',model,seconds=off,center=torch.from_numpy(a0))
    rows=[]
    with torch.no_grad():
        for j,eta in enumerate([.001,.01,.1,.5,.9,1.1,.01]):
            center=a0 if j<6 else r.integers(-2,3,(16,16))
            for i,a in enumerate(draw(128,j+1,eta,center)):
                g=np.linalg.inv(a)
                fun={'ML':lambda:model(torch.from_numpy((a-a0)[None]))[0].numpy(),'constant':lambda:g0.copy(),
                     'Taylor1':lambda:g0-g0@(a-a0)@g0,'LU':lambda:np.linalg.inv(a)}
                for kind,fn in fun.items():
                    x,t=bench(fn)
                    rows.append(record(key,'G-full','D5',16,'same' if j<6 else 'new_center',i,eta=eta,kind=kind,kappa=np.linalg.cond(a),t_total_s=t,t_offline_s=off if kind=='ML' else None,**gm(x,a,g)))
    metrics(key,'D5',rows)
def token():
    key='G2_Transformer'
    torch.manual_seed(11)
    t=now()
    a=seed(52).uniform(-10,10,(20000,5,5))
    x,y=[torch.tensor(z,device=dev) for z in (seq.encode(a,True),seq.encode(np.linalg.inv(a),False))]
    m=seq.Model()
    def loss(i):return torch.nn.functional.cross_entropy(m(x[i],y[i]).flatten(0,1),y[i].flatten())
    fit(m,loss,len(a),epochs=8,lr=.0006)
    off=now()-t
    m,_=save_reload(key,'weights',m,seconds=off)
    rows=[]
    with torch.no_grad():
        for i,a in enumerate(seed(53).uniform(-10,10,(100,5,5))):
            g=np.linalg.inv(a)
            fn=lambda:seq.decode(m(torch.from_numpy(seq.encode(a[None],True))).numpy())[0]
            pred,t=bench(fn,1,int(i==0))
            for name,p in [('ML',pred),('quantized_truth',seq.decode(seq.encode(g[None],False))[0]),('LU',g)]:
                rows.append(record(key,'G-full','D4_uniform',5,'ID',i,kind=name,kappa=np.linalg.cond(a),
                  steps=75 if name=='ML' else None,t_total_s=t if name=='ML' else None,t_offline_s=off if name=='ML' else None,
                  product_L1=np.abs(p@a-np.eye(5)).sum()/5,relative_L1=np.abs(p-g).sum()/np.abs(g).sum(),**gm(p,a,g)))
    metrics(key,'results',rows)
if __name__=='__main__': d5();token()
