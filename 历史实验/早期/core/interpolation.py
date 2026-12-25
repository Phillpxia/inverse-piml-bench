"""Independent audit of the parameter-only route. Matched POD/training budget.
The spline and trigonometric controls use only training projections."""
from parametric import *
from scipy.interpolate import CubicSpline
from math import ceil
def audit(n):
    key='G4_POD_Kernel'
    fixed=n==100000
    shape=(250,400)
    tag='S4' if fixed else 'P1'
    orig=ROOT/key/f'{tag}_{n}_PODtight.npz'
    kw=dict(np.load(orig))
    p,mu,V=kw['p'],kw['mean'],kw['basis']
    fn=family(n) if not fixed else None
    b=np.ones(n)
    t=now()
    train=np.stack([solve(adr(q,shape),b) if fixed else np.linalg.inv(form(fn(q))).ravel() for q in p])
    z=train-train.mean(0)
    ev,u=np.linalg.eigh(z@z.T)
    check=(u[:,-len(V):].T@z)/np.sqrt(ev[-len(V):,None])
    assert rel(check.T@(check@z[0]),V.T@(V@z[0]))<1.e-6
    Y=z@V.T
    base=now()-t
    t=now()
    K=kr.kernel(p,p,fixed)
    coeff=np.linalg.solve(K+np.eye(len(p))*1.e-11,Y)
    assert rel(coeff,kw['coef'])<1.e-4
    tk=now()-t
    t=now()
    spline=CubicSpline(np.r_[p,1.],np.vstack([Y,Y[0]]),bc_type='periodic') if fixed else CubicSpline(p,Y)
    tc=now()-t
    routes={'kernel':(lambda q:kr.predict(kw,q),base+tk),
            'spline':(lambda q:mu+spline(q)@V,base+tc)}
    if fixed:
        t=now()
        w=np.fft.fft(Y,axis=0)/len(p)
        f=2j*np.pi*np.fft.fftfreq(len(p),1/len(p))
        routes['trig']=(lambda q:mu+(np.exp(f*q)@w).real@V,base+now()-t)
    else:
        routes['Woodbury']=(lambda q:wood(fn(q)).ravel(),0.)
        routes['LU']=(lambda q:np.linalg.inv(form(fn(q))).ravel(),0.)
    store(key,f'{tag}_{n}_controls',projected=Y)
    rng=seed(532,n)
    tests={'ID':(np.arange(200)+.19)/200} if fixed else dict(ID=np.r_[rng.uniform(.001,.399,50),rng.uniform(.601,.999,50)],gap=rng.uniform(.4,.6,32))
    rows=[]
    for split,params in tests.items():
        for i,q in enumerate(params):
            if fixed:
                y,ts=bench(lambda:solve(adr(q,shape),b),1,0)
                a=adr(q,shape)
                rows.append(record(key,'X-fixed',tag,n,split,i,kind='LU',t_total_s=ts,t_offline_s=0,p=q,**xm(y,a@y,b,y)))
            else:
                a=form(fn(q))
                y=np.linalg.inv(a)
            for kind in rng.permutation(list(routes)):
                fun,off=routes[kind]
                x,t=bench(lambda:fun(q),7 if fixed else 15,2)
                err=xm(x,a@x,b,y) if fixed else gm(x.reshape(n,n),a,y)
                rows.append(record(key,'X-fixed' if fixed else 'G-full',tag,n,split,i,kind=kind,t_total_s=t,
                                 t_offline_s=off,p=q,**err))
    metrics(key,'audit_'+str(n),rows)
if __name__=='__main__':
    for n in (64,128,256,100000):audit(n)
