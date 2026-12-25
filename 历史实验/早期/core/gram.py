"""D4 Gram, harder diagonal shift, and symmetric-indefinite text variant."""
from learn import *
from M1_IREM.model import Model as M1
from M2_IRED.model import Model as M2
from M3_DCA.model import Model as M3
from G1_MLP.model import Model as MLP
from G5_Equivariant.model import Model as Eq
def data(count,split):
    m=seed(623,split).uniform(-1,1,(count,20,20))
    mt=m.transpose(0,2,1)
    a=(m+mt if split==3 else 2*m@mt)+(.1 if split==2 else .5)*np.eye(20)
    return a,np.linalg.inv(a)
def run(key,cls):
    sd=11
    torch.manual_seed(sd)
    t=now()
    N=20000
    a,g=map(tensor,data(N,0))
    multi=key.startswith('M')
    model=cls() if multi else cls(20)
    replay=torch.rand_like(g.flatten(1))
    def loss(i):
        if multi:return model.loss(a[i].flatten(1),g[i].flatten(1),i,replay)
        return (model(a[i])-g[i]).square().mean()
    val=fit(model,loss,N,epochs=10,lr=.0003)
    print(key,val)
    off=now()-t
    model,_=save_reload(key,'gram',model,seconds=off,seed=sd,count=N)
    rows=[]
    for s in [1,2,3]:
        matrices,targets=data(128,s)
        for i,(a,g) in enumerate(zip(matrices,targets)):
            def fn():
                v=torch.from_numpy(a[None])
                if multi:
                    initial=torch.randn_like if cls==M2 else torch.rand_like
                    y,steps=model(v.flatten(1),initial(v.flatten(1)))
                    return y.detach().numpy().reshape(20,20),steps
                with torch.no_grad(): return model(v)[0].numpy(),1
            # Single stochastic trajectory, no selection on test score.
            if i==0: fn()
            start=now()
            y,j=fn()
            rows.append(record(key,'G-multi' if multi else 'G-full','D4',20,['train','ID','hard','text'][s],i,kind='Gram' if s!=3 else 'text',model_seed=sd,t_total_s=now()-start,t_offline_s=off,steps=j,kappa=np.linalg.cond(a),**gm(y,a,g)))
    metrics(key,'gram',rows)
if __name__=='__main__':
    for k,c in [('M1_IREM',M1),('M2_IRED',M2),('M3_DCA',M3),('G1_MLP',MLP),('G5_Equivariant',Eq)]: run(k,c)
