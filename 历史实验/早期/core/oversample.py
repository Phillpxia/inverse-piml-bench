"""H3 adaptation. Score on the cropped block against the same oversampled reference."""
from learn import *
from H3_Oversampling.model import Model
from fem import *
def run():
    key='H3_Oversampling'
    ext=Grid(22,22)
    core=Grid(10,10)
    crop=np.arange(23*23*2).reshape(23,23,2)[6:17,6:17].ravel()
    anchors=np.arange(242).reshape(11,11,2)[[0,0,10,10],[0,10,10,0]].ravel()
    nominal=ext.full(ext.H0)[crop]
    def exact(e):
        a,_,b,_=ext.parts(ext.assemble(e))
        return ext.full(splu(a,permc_spec='MMD_AT_PLUS_A').solve(b))[crop]
    def normalize(p): return np.linalg.solve(p[anchors].T,p.T).T
    torch.manual_seed(11)
    t=now()
    e=seed(529,0).uniform(1e-6,1,(1024,484))
    y=tensor(np.stack([exact(rho)-nominal for rho in e]))
    e=tensor(e)
    net=Model()
    Q=tensor(ext.Q)
    fit(net,lambda i:torch.nn.functional.smooth_l1_loss(net(e[i])@Q,y[i],beta=.01),1024,epochs=65,batch=32,lr=.001)
    off=now()-t
    net,_=save_reload(key,'weights',net,seconds=off,samples=1024)
    rows=[]
    with torch.no_grad():
        for i,e in enumerate(seed(529,1).uniform(1e-6,1,(64,484))):
            k=core.assemble(e.reshape(22,22)[6:16,6:16].ravel())
            p,tref=bench(lambda:exact(e),3)
            true=normalize(p)
            ref=true.T@(k@true)
            fn=lambda:nominal+net(torch.from_numpy(e[None]))[0].numpy()@ext.Q
            pred,t0=bench(fn,5)
            for kind,v,ts in [('ML',pred,t0),('exact',p,tref),('nominal',nominal,0)]:
                z,tn=bench(lambda:normalize(v),5)
                rows.append(record(key,'H-oversampled','F2_OS',882,'ID',i,kind=kind,r=8,
                   t_offline_s=off if kind=='ML' else 0,t_total_s=ts+tn,t_norm_s=tn,
                   anchor_cond=np.linalg.cond(v[anchors]),ePhi=rel(z,true),eK=rel(z.T@(k@z),ref),
                   raw_MAE=np.abs(v-p).mean(),corner_error=norm(z[anchors]-np.eye(8))))
    metrics(key,'oversampling',rows)
if __name__=='__main__': run()
