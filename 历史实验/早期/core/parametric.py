"""Paired P1 and fixed-source S4 tests. Test parameters never used for basis selection."""
from learn import *
from G4_POD_Kernel import model as kr
from G3_NeuMatC import model as neu
from scipy import sparse as sp
from scipy.sparse.linalg import splu
G3,G4='G3_NeuMatC','G4_POD_Kernel'
def family(n,s=1):
    rng=seed(n,4,s)
    sh=(n,8)
    def draw():
        return (rng.normal(size=sh)/np.sqrt(n)/np.arange(1,9),
                rng.uniform(.5,1.5,sh)*2*np.pi,rng.uniform(0,2*np.pi,sh))
    (u,f,h),(v,g,k)=draw(),draw()
    return lambda p:(u*np.sin(f*p+h),v*np.cos(g*p+k))
def form(uv):
    u,v=uv
    return np.eye(len(u))+u@v.T
def wood(uv):
    u,v=uv
    return np.eye(len(u))-u@np.linalg.solve(np.eye(u.shape[1])+v.T@u,v.T)
def adr(p,shape):
    def one(n,v):
        h=1/(n+1)
        return sp.diags([-1/h**2-v/(2*h),2/h**2,-1/h**2+v/(2*h)],[-1,0,1],shape=(n,n),format='csc')
    nx,ny=shape
    return sp.kronsum(one(ny,50*np.sin(2*np.pi*p)),one(nx,50*np.cos(2*np.pi*p)),format='csc')+sp.eye(nx*ny,format='csc')
def solve(a,b):
    return splu(a,permc_spec='MMD_AT_PLUS_A').solve(b)
def run(n,shape=None):
    fixed=bool(shape)
    fam='S4' if fixed else 'P1'
    task='X-fixed' if fixed else 'G-full'
    tag=f'{fam}_{n}'
    t=now()
    if fixed:
        p=np.arange(64)/64.
        b=np.ones(n)
        y=np.stack([solve(adr(h,shape),b) for h in p])
        tests={'ID':(np.arange(200)+.19)/200}
    else:
        f=family(n)
        p=np.r_[np.linspace(0,.399,64),np.linspace(.601,1,64)]
        y=np.stack([np.linalg.inv(form(f(h))).ravel() for h in p])
        rng=seed(n,83)
        tests=dict(ID=np.r_[rng.uniform(.001,.399,50),rng.uniform(.601,.999,50)],
                   gap=rng.uniform(.4,.6,32),extra=rng.uniform(1.05,1.25,32),new_family=rng.uniform(0,1,32))
    data=now()-t
    print(tag,'labels',data)
    kernels={}
    for kind,cut in [('POD99.99',.9999),('PODtight',1-1e-12)]:
        t=now()
        w=kr.fit(p,y,fixed,cut)
        kernels[kind]=store(G4,tag+'_'+kind,**w),now()-t+data
    nets={}
    for sd in (11,29,47):
        t=now()
        torch.manual_seed(sd)
        aux=None
        if not fixed:
            q=np.r_[np.linspace(.002,.398,32),np.linspace(.602,.998,32)]
            aux=tensor(q),tensor(np.stack([form(f(h)) for h in q]))
        m=neu.fit(tensor(y),tensor(p),aux,steps=1500)
        sync()
        off=now()-t+data
        m,_=save_reload(G3,tag+'_'+str(sd),m,seconds=off,seed=sd,width=y.shape[1],d=m.basis.size(0),period=fixed)
        nets[sd]=m,off
    rows={G3:[],G4:[],'core':[]}
    with torch.no_grad():
        for split,params in tests.items():
            if not fixed: f=family(n,2 if split=='new_family' else 1)
            for i,h in enumerate(params):
                common=dict(p=h,samples_train=len(p),t_labels_s=data)
                def log(key,kind,x,time,off,sd=None,**kw):
                    if fixed: err=xm(x,a@x,b,g)
                    else: err=gm(x.reshape(n,n),a,g)
                    rows[key].append(record(key,task,fam,n,split,i,kind=kind,model_seed=sd,t_total_s=time,t_offline_s=off,**common,**err,**kw))
                if fixed:
                    a,build=bench(lambda:adr(h,shape),1,0)
                    g,ts=bench(lambda:solve(a,b),1,0)
                    log('core','sparse_LU',g,ts+build,0,t_assembly_s=build,r=1)
                else:
                    a=form(f(h))
                    g,tg=bench(lambda:np.linalg.inv(form(f(h))),3)
                    log('core','LU',g,tg,0)
                    x,tb=bench(lambda:wood(f(h)),3)
                    log('core','Woodbury',x,tb,0)
                for sd,(m,off) in nets.items():
                    x,tm=bench(lambda:m(torch.tensor([h],dtype=torch.float64))[0].numpy(),5)
                    log(G3,'sine',x,tm,off,sd)
                for kind,(kw,off) in kernels.items():
                    x,tm=bench(lambda:kr.predict(kw,h),5)
                    delta=g.ravel()-kw['mean']
                    basis=kw['basis']
                    log(G4,kind,x,tm,off,rank=len(basis),projection=norm(delta-delta@basis.T@basis)/norm(g))
            print(tag,split)
        for key in rows: metrics(key,tag,rows[key])
if __name__=='__main__':
    if 'sparse' in sys.argv: run(100000,(250,400))
    else:
        for n in (64,128,256):run(n)
