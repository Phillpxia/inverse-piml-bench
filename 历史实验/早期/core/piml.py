"""FEM experiments on identical independent material fields. No model refinement."""
from learn import *
from fem import *
from H1_Supervised.model import Model as H1
from H2_Energy.model import Model as H2,potential
from G1_MLP.model import Model as G1
from X3_Conditional.model import Model as X3
H='H1_Supervised'
J='H2_Energy'
G='G1_MLP'
X='X3_Conditional'
def dataset(g,N,labels):
    # Linearity of K in element stiffness. Form the assembly maps once.
    st=now()
    blocks=[g.parts(g.assemble(e)) for e in np.eye(g.ne)]
    A=np.stack([a.toarray() for a,_,_,_ in blocks])
    B=np.stack([b for _,_,b,_ in blocks])
    E=np.stack([sample(g,i,0) for i in range(N)])
    a=(E@A.reshape(g.ne,-1)).reshape(N,g.n,g.n)
    b=(E@B.reshape(g.ne,-1)).reshape(N,g.n,g.nc)
    data=now()-st
    t=now()
    y=(np.linalg.inv(a) if labels==G else np.linalg.solve(a,b)) if labels!=J else None
    return (tensor(E),tensor(a),tensor(b),None if y is None else tensor(y)),data,(now()-t if labels!=J else 0.)
def build(g,method,sd,tag):
    torch.manual_seed(sd)
    model=({H:H1,J:H2}[method](g) if method in (H,J) else {G:G1,X:X3}[method](g.n))
    path=ROOT/method/(tag+'.pt')
    if path.exists():
        d=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(d['state'])
        return model.double().eval(),d
    N=4096 if g.n<=32 else 2048
    h0,q=tensor(g.H0),tensor(g.Q)
    (e,a,b,y),td,tl=dataset(g,N,method)
    def loss(i):
        if method==G: return lossrel(model(a[i]),y[i])
        if method==X: return lossrel(model(a[i],b[i]),y[i])
        h=h0+model(e[i])@q
        if method==H:return lossrel(h,y[i])
        return potential(h,a[i],b[i])
    t=now()
    val=fit(model,loss,N,epochs=60,batch=128,lr=.002)
    print(tag,method,val)
    return save_reload(method,tag,model,seconds=now()-t+td+tl,data_s=td,label_s=tl,seed=sd,samples=N)
@torch.no_grad()
def local(g,models,tag):
    rows={key:[] for key in [*models,'core']}
    for split,emin,label in [(1,.01,'ID'),(2,1e-4,'soft4'),(2,1e-6,'soft6'),(3,.01,'binary'),(4,.01,'uniform')]:
        for i in range(1 if split==4 else 32):
            E=sample(g,i,split,emin)
            def assemble():
                a,_,b,f=g.parts(g.assemble(E))
                return a.toarray(),b,f
            (a,b,f),ts=bench(assemble,3)
            h,td=bench(lambda:np.linalg.solve(a,b),5)
            def log(key,mode,p,t,meta):
                _,tk=bench(lambda:stiffness(p,a,b,f),3)
                rows[key].append(record(key,'H','F2' if g.d==2 else 'F3',g.n,label,i,kind=mode,r=g.nc,
                  contrast=E.max()/E.min(),model_seed=meta.get('seed'),t_offline_s=meta.get('seconds',0),
                  label_s=meta.get('label_s'),t_assembly_s=ts,t_predict_s=t,t_condense_s=tk,
                  t_total_s=ts+t+tk,**scores(g,p,a,b,f,h)))
            log('core','solve',h,td,{})
            log('core','bilinear',g.H0.copy(),bench(lambda:g.H0.copy())[1],{})
            for key,(m,meta) in models.items():
                if key in [H,J]:
                    fn=lambda:m(torch.from_numpy(E[None]))[0].numpy()
                    for mode,z in [('raw',None),('rigid',g.Q),('affine',g.Qa)]:
                        p,t=bench(lambda:g.H0+(fn() if z is None else fn()@z),3)
                        log(key,mode,p,t,meta)
                else:
                    def fn():
                        ta=torch.from_numpy(a[None])
                        if key==G: return m(ta)[0].numpy()@b
                        return m(ta,torch.from_numpy(b[None]))[0].numpy()
                    p,t=bench(fn,3)
                    log(key,'inverse_B' if key==G else 'conditional',p,t,meta)
    for k,v in rows.items():metrics(k,tag,v)
def boundary(grid,moment):
    f=np.zeros(grid.nd)
    right=np.where(grid.xy[:,0]==1)[0]
    if moment:
        y=grid.xy[right,1]-.5
        f[2*right]=y/(y@y)
    else:
        f[2*right+1]=-1/(len(right)-1)
        f[2*right[[0,-1]]+1]*=.5
    return f
def clamped(k,f,g):
    free=np.repeat(g.xy[:,0]!=0,2)
    u=np.zeros_like(f)
    u[free]=sp.linalg.spsolve(k[free][:,free].tocsc(),f[free])
    return u
@torch.no_grad()
def beam(models,sd):
    rows=[]
    g=Grid(10,10)
    for nx,ny in [(8,2),(16,4)]:
        c=Grid(nx,ny,size=[4,1])
        fg=Grid(nx*10,ny*10,size=[4,1])
        xx,yy=nodes((nx,ny)).T
        offsets=10*xx+10*yy*(nx*10+1)
        pix=((10*xx+10*yy*(nx*10))[:,None]+nodes((10,10))@np.array([1,10*nx])).astype(int)
        assert np.array_equal(np.sort(pix.ravel()),np.arange(fg.ne))
        ndofs=(offsets[:,None]+nodes((11,11))@np.array([1,10*nx+1]))
        ndofs=(ndofs[:,:,None]*2+np.arange(2)).reshape(c.ne,-1)
        for case in ['random','moment','jump','uniform']:
            E=sample(fg,81,1)
            if case=='jump':
                E=np.where(nodes(fg.shape)[:,0]<(nx*5+4),1.,.01)
            if case=='uniform': E[:]=1
            f=boundary(fg,case=='moment')
            fc=boundary(c,case=='moment')
            t=now()
            K=fg.assemble(E)
            a=clamped(K,f,fg)
            base=now()-t
            ue=a[fg.ed]
            eng=E*np.sum((ue@fg.ke)*ue,1)
            for key in ['exact',H,J]:
                start=now()
                kr=[]
                prolong=[]
                for rho in E[pix]:
                    kl=g.assemble(rho)
                    if key=='exact':
                        aa,_,bb,_=g.parts(kl)
                        z=np.linalg.solve(aa.toarray(),bb)
                    else:
                        z=g.H0+models[key][0](torch.from_numpy(rho[None]))[0].numpy()@g.Q
                    p=g.full(z)
                    kr.append(p.T@(kl@p))
                    prolong.append(p)
                t1=now()
                ix=np.repeat(c.ed,8,1).ravel()
                iy=np.tile(c.ed,(1,8)).ravel()
                Kc=sp.coo_matrix((np.array(kr).ravel(),(ix,iy)),shape=(c.nd,c.nd)).tocsr()
                t2=now()
                q=clamped(Kc,fc,c)
                t3=now()
                y=np.einsum('bij,bj->bi',np.array(prolong),q[c.ed])
                u=np.zeros(fg.nd)
                u[ndofs]=y
                t4=now()
                if key=='exact': ref=u.copy()
                ue=u[fg.ed]
                imp=Kc@q-fc
                fixed=np.repeat(c.xy[:,0]==0,2)
                rows.append(dict(method=key,seed=sd,coarse=f'{nx}x{ny}',case=case,
                     eU_total=rel(u,a),eU_reduced=rel(ref,a),eU_learning=rel(u,ref),
                     compliance=f@u,compliance_ref=f@a,compliance_B=f@ref,
                     eC_total=abs(f@(u-a))/(f@a),eC_learning=abs(f@(u-ref))/(f@ref),
                     tip_uy=u[-1],tip_ref=a[-1],energy_error=rel(E*np.sum((ue@fg.ke)*ue,1),eng),
                     jump=np.max(np.abs(u[ndofs]-y)),free_imbalance=norm(imp[~fixed]),
                     t_local_s=t1-start,t_assembly_s=t2-t1,t_solve_s=t3-t2,t_recover_s=t4-t3,t_total_s=t4-start,t_fine_s=base))
    metrics('core','beam_'+str(sd),rows)
if __name__=='__main__':
    for shape in [(5,5),(10,10),(5,5,5)]:
        g=Grid(*shape)
        for sd in (11,29,47):
            tag='F'+'x'.join(map(str,shape))+'_'+str(sd)
            models={k:build(g,k,sd,tag) for k in ([H,J,G,X] if g.n==32 else [H,J])}
            local(g,models,tag)
            if g.n==162: beam(models,sd)
