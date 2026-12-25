"""Run from any working directory. Training labels and row buffers stay in RAM."""
from common import *
from G8_Rod import model as rod
from G9_Fourier import model as wave
from numba import njit,prange,set_num_threads
set_num_threads(8)
grids=[(32,32),(64,64),(100,100),(125,200),(200,250),(250,400)]
names=['G8_Rod','G9_Fourier']
def case(k,n,i,split):
    rng=seed(70,k,n,i,split)
    if k:
        return (10**rng.uniform(-2,0) if split!=2 else 1e-4,*10**rng.uniform(-1,1,2))
    x=np.linspace(0,1,n+1)
    z=sum(rng.normal()*np.sin(2*np.pi*j*x+rng.uniform(0,6.28)) for j in range(1,5))
    c=10**((z-z.min())/np.ptp(z)*2-1)
    if split==2:
        j=rng.integers(0,n-4)
        c[j:j+4]=1e-5
    return c
def train(k):
    t=now()
    rng=seed(23,k)
    cases=[]
    for i in range(64):
        p=case(k,1024,i,0)
        b=rng.normal(size=(1024,4))
        x=wave.apply(wave.build(p,(32,32),None),b) if k else la.solve_banded((1,1),rod.band(p),b)
        cases.append((p,b,x))
    w=wave.fit(cases,(32,32)) if k else rod.fit(cases)
    print(names[k],w)
    return store(names[k],'weights',w=w,t_offline_s=now()-t)
@njit(parallel=True)
def rod_rows(u,v,lo,a):
    for t in prange(a.shape[0]):
        i=t+lo
        for j in range(i): a[t,j]=u[j]*v[i]
        for j in range(i,u.size): a[t,j]=u[i]*v[j]
@njit(parallel=True)
def wave_rows(col,lo,a):
    nx,ny=col.shape
    for t in prange(a.shape[0]):
        x=(lo+t)//ny
        y=(lo+t)%ny
        for j in range(nx):
            m=(j-x+nx)%nx
            for l in range(y): a[t,j*ny+l]=col[m,l-y+ny]
            for l in range(y,ny): a[t,j*ny+l]=col[m,l-y]
@njit(parallel=True)
def reduce_all(a):
    s=0.
    sq=0.
    for i in prange(a.shape[0]):
        x=0.
        y=0.
        for j in range(a.shape[1]):
            z=a[i,j]
            x+=z
            y+=z*z
        s+=x
        sq+=y
    return s,sq
@njit(parallel=True)
def verify_rod(a,lo,c,ut,vt,u,v):
    # Direct difference and both stencil residuals. Rebuild halo rows from factors.
    e=0.
    d=0.
    l=0.
    r=0.
    n=u.size
    for t in prange(a.shape[0]):
        i=t+lo
        for j in range(n):
            x=a[t,j]
            ref=ut[min(i,j)]*vt[max(i,j)]
            e+=(x-ref)**2
            d+=ref*ref
            y=(c[i]+c[i+1])*x
            if i: y-=c[i]*u[min(i-1,j)]*v[max(i-1,j)]
            if i+1<n: y-=c[i+1]*u[min(i+1,j)]*v[max(i+1,j)]
            z=(c[j]+c[j+1])*x
            if j: z-=c[j]*a[t,j-1]
            if j+1<n: z-=c[j+1]*a[t,j+1]
            l+=(y-(i==j))**2
            r+=(z-(i==j))**2
    return e,d,l,r
def stream(k,fit):
    model=wave if k else rod
    n=100000
    p=case(k,n,0,1)
    build=lambda w: wave.build(p,grids[-1],w) if k else rod.build(p,w)
    ref=build(None)
    small=(6,8)
    sp=case(k,48,0,1)
    st=wave.build(sp,small,fit['w']) if k else rod.build(sp,fit['w'])
    a=np.empty((48,48))
    if k: wave_rows(np.fft.ifft2(st).real,0,a)
    else:
        rod_rows(*st,0,a)
        verify_rod(a,0,sp,*st,*st)
    assert rel(a,model.emit_rows(st,0,48))<1e-12
    assert rel(a,model.apply(st,np.eye(48)))<1e-12
    assert rel((wave.mul(sp,small,a) if k else rod.mul(sp,a)),np.eye(48))<1e-9
    reduce_all(a)
    buf=np.empty((128,n))
    blocks=[]
    totals=[]
    for rep in range(4):
        for key in (['ML','analytic'] if rep%2==0 else ['analytic','ML']):
            check=rep==0
            start=now()
            s=build(fit['w'] if key=='ML' else None)
            if k: col=np.fft.ifft2(s).real
            setup=now()-start
            count=0
            gen=use=0.
            ab=np.zeros(4)
            for lo in range(0,n,128):
                hi=min(n,lo+128)
                a=buf[:hi-lo]
                t=now()
                if k: wave_rows(col,lo,a)
                else: rod_rows(*s,lo,a)
                g=now()-t
                t=now()
                su,sq=reduce_all(a)
                h=now()-t
                assert np.isfinite(sq) and count==lo*n
                count+=a.size
                gen+=g
                use+=h
                blocks.append(dict(rep=rep,kind=key,lo=lo,hi_exclusive=hi,count=a.size,sum64=su,sum_sq64=sq,finite=True,t_generate_s=g,t_consume_s=h))
                if check and not k: ab+=verify_rod(a,lo,p,*ref,*s)
            wall=now()-start
            assert count==10**10
            errors={}
            if check:
                if k:
                    res=rel(s/ref,np.ones_like(s))
                    errors=dict(eG=rel(s,ref),rAG=res,rGA=res)
                else:
                    e,d,l,r=ab
                    errors=dict(eG=np.sqrt(e/d),rAG=np.sqrt(l/n),rGA=np.sqrt(r/n))
            totals.append(dict(kind=key,rep=rep,mode='verify' if check else 'stream-consumed',sample_id=0,n=n,count=count,bytes_emitted=count*8,setup_s=setup,t_generate_s=gen,t_consume_s=use,wall_s=wall,**errors))
            print(names[k],totals[-1])
    metrics(names[k],'blocks',blocks)
    metrics(names[k],'stream',totals)
def sweep(k,fit):
    rows=[]
    for shape in grids:
        n=int(np.prod(shape))
        for i in range(24):
            split=1 if i<20 else 2
            p=case(k,n,i,split)
            b=seed(98,n,i).normal(size=(n,24))
            setup=lambda w: wave.build(p,shape,w) if k else rod.build(p,w)
            model=wave if k else rod
            exact=setup(None)
            for r in [1,8,24]:
                rhs=b[:,:r].copy()
                true=wave.apply(exact,rhs) if k else la.solve_banded((1,1),rod.band(p),rhs)
                for kind in (['ML','analytic'] if i%2 else ['analytic','ML'])+([] if k else ['banded']):
                    common=dict(r=r,kind=kind,t_offline_s=float(fit['t_offline_s']) if kind=='ML' else 0.)
                    if kind=='banded':
                        s,tb=bench(lambda:rod.band(p),3)
                        fn=lambda:la.solve_banded((1,1),s,rhs)
                    else:
                        s,tb=bench(lambda:setup(fit['w'] if kind=='ML' else None),3)
                        fn=lambda:model.apply(s,rhs)
                    x,ta=bench(fn,3)
                    ax=wave.mul(p,shape,x) if k else rod.mul(p,x)
                    rows.append(record(names[k],'X','S2' if k else 'S1',n,'ID' if split==1 else 'OOD',i,t_build_s=tb,t_apply_s=ta,t_total_s=tb+ta,**common,**xm(x,ax,rhs,true)))
        print(names[k],n)
    metrics(names[k],'results',rows)
if __name__=='__main__':
    fits=[train(k) for k in range(2)]
    for k,w in enumerate(fits): stream(k,w)
    for k,w in enumerate(fits): sweep(k,w)
