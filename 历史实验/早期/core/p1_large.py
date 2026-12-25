"""One adapted 08 family at n=1024, rank 8, 40 training and 100 disjoint test parameters.
Physical loss uses the low-rank input directly for multiplication, not inversion.
"""
from parametric import *
def run():
    torch.manual_seed(11)
    n=1024
    tag='P1_large'
    f=family(n,3)
    p=np.linspace(0,1,40)
    t=now()
    train=np.stack([np.linalg.inv(form(f(h))).ravel() for h in p])
    td=now()-t
    t=now()
    w=kr.fit(p,train,False,1-1.e-9)
    off4=td+now()-t
    w=store(G4,tag,**w)
    t=now()
    y=tensor(train)
    del train
    mean=y.mean(0)
    z=y-mean
    eig,u=torch.linalg.eigh(z@z.T)
    d=16
    m=neu.Model(n*n,d).to(dev)
    with torch.no_grad():
        m.basis.copy_(u[:,-d:].T@z/len(p)**.5)
        m.mu.copy_(mean)
    scale=z.square().sum()/len(p)
    del z
    q=np.linspace(.001,.999,48)
    u,v=[tensor(np.stack(cols)) for cols in zip(*(f(h) for h in q))]
    p,q=tensor(p),tensor(q)
    eye=torch.eye(n,device=dev)
    opt=torch.optim.Adam([dict(params=m.phi.parameters(),lr=.003),dict(params=[m.mu,m.basis],lr=1.e-5)])
    steps=1200
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    for j in range(steps):
        idx=torch.randint(len(p),(6,),device=dev)
        ix=torch.randint(len(q),(6,),device=dev)
        opt.zero_grad(set_to_none=True)
        sup=(m(p[idx])-y[idx]).square().sum()/6
        pred=m(q[ix]).reshape(-1,n,n)
        r=pred+u[ix]@(v[ix].mT@pred)-eye
        err=r.square().sum((1,2))
        loss=(sup+err.mean()+err.max())/scale
        loss.backward()
        opt.step()
        sched.step()
    sync()
    off3=td+now()-t
    m,_=save_reload(G3,tag,m,seed=11,seconds=off3,period=False,d=d,width=n*n)
    print('trained',loss.item(),off3,off4)
    cases={G3:[],G4:[],'core':[]}
    with torch.no_grad():
        for i,h in enumerate(seed(303).uniform(0,1,100)):
            a=form(f(h))
            g,tl=bench(lambda:np.linalg.inv(form(f(h))),1,0)
            for key,kind,fn,off in [(G3,'sine',lambda:m(torch.tensor([h],dtype=torch.float64))[0].numpy(),off3),
                                      (G4,'PODtight',lambda:kr.predict(w,h),off4),
                                      ('core','Woodbury',lambda:wood(f(h)),0.),
                                      ('core','LU',None,0.)]:
                x,tm=bench(fn,3) if fn else (g,tl)
                score=gm(x.reshape(n,n),a,g)
                cases[key].append(record(key,'G-full','P1_40',n,'ID',i,p=h,kind=kind,t_offline_s=off,t_total_s=tm,
                                       residual_squared=score['rAG']**2,**score))
    for k in cases:metrics(k,tag,cases[k])
if __name__=='__main__':run()
