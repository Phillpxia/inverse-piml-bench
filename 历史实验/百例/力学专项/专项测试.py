from 模型 import *
from scipy import linalg as la
def run(cache,out):
    t.set_grad_enabled(False);t.set_num_threads(4)
    cuda=lambda x:t.as_tensor(x,device='cuda',dtype=t.float64)
    norm=t.linalg.vector_norm
    sync=t.cuda.synchronize
    for m in (5,9,17,33):
        if (out/f'力学{m}.csv').exists():continue
        st=time.perf_counter()
        g=Grid(m,m);n=g.n
        net=[]
        for j in range(4):
            v=Model(g,j)
            v.load_state_dict(t.load(path(j,m),weights_only=True,map_location='cpu')['state'],strict=True)
            net.append(v.double().cuda().eval())
        maps=symmaps(g)
        p=np.load(U/methods[-1]/f'{n}.npz')
        j,V=p['ids'],p['V'];W=np.eye(n)[:,np.setdiff1d(np.arange(n),j)]
        u=np.zeros((n,V.shape[1]));u[j]=V
        reduced=cuda(np.column_stack([W,u]))
        assert np.allclose(V.T@V,np.eye(len(j)//2))
        data=np.load(cache/f'm{m}.npz')
        E,EP,H,K,Z,B=[cuda(data[k][-100:]) for k in ('E','pad','H','K','Z','B')]
        arows=[];irows=[]
        I=t.eye(n,dtype=t.float64,device='cuda')
        def projection(rhs):
            h=reduced.T@a@reduced
            return reduced@t.linalg.solve(h,reduced.T if rhs is None else reduced.T@rhs)
        def timed(fn):
            vals=[]
            for k in range(reps):
                sync();start=time.perf_counter()
                y=fn()
                sync();vals.append(1e3*(time.perf_counter()-start))
            return y,float(np.mean(vals))
        reps={32:5,128:3,512:2,2048:1}[n]
        for i in range(100):
            e,ep=draw(m,i,False)
            assert np.array_equal(e,E[i].cpu().numpy())
            spA,_,b,f=g.parts(g.assemble(e))
            a=cuda(spA.toarray())
            ref=cuda(np.linalg.inv(spA.toarray()))
            assert float(norm(a@H[i]-B[i])/norm(B[i]))<1e-10
            assert float(norm(cuda(f)-B[i].T@H[i]-K[i])/norm(K[i]))<1e-10
            def optical():return equiv(E[i],net[0],maps)
            fun=[lambda:net[0](E[i:i+1])[0],lambda:net[1](E[i:i+1])[0],lambda:net[2](E[i:i+1])[0],lambda:net[3](EP[i:i+1])[0],optical,lambda:projection(B[i]),lambda:projection(None)]
            if i==0:
                for fn in fun:fn()
                true=optical()
                for l in range(8):
                    idx,ii,bb,sign=[p[l] for p in maps]
                    z=equiv(E[i][idx],net[0],maps)
                    raw=z[ii][:,bb]*sign.repeat(len(ii)//2)[:,None]*sign.repeat(4)[None,:]
                    assert float(norm(true-raw)/norm(true))<1.e-12
                sync()
            for k in np.random.default_rng(441+i).permutation(7):
                y,ms=timed(fun[k])
                if k==6:
                    err=[float(norm(y-ref)/norm(ref)),float(norm(a@y-I)/n**.5),float(norm(y@a-I)/n**.5)]
                    assert min(err[1:])+1e-10>=np.sqrt((n-reduced.size(1))/n)
                    assert float(norm(y@B[i]-projection(B[i]))/norm(H[i]))<1.e-9
                    irows.append(['二维非均质材料有限元矩阵',n,i+1,methods[-1],ms,*err,int(max(err)<=.01),reps])
                else:
                    target=K[i] if k==2 else Z[i] if k==3 else H[i]
                    kind='凝聚刚度' if k==2 else '超采样基' if k==3 else '内部形函数'
                    rel=float(norm(y-target)/norm(target))
                    assert np.isfinite(rel)
                    if k==2:
                        assert float(norm(y-y.T)/norm(y))<1e-7
                        assert float(norm(y@cuda(g.rc))/norm(y))<2.e-6
                        extra=rel
                    elif k==3:
                        assert float(norm(y[net[3].corn]-cuda(np.eye(8))))<1.e-10
                        z=y.cpu().numpy()
                        gt=target.cpu().numpy()
                        loc=g.assemble(e)
                        c0=gt.T@(loc@gt)
                        extra=np.linalg.norm(z.T@(loc@z)-c0)/np.linalg.norm(c0)
                    else:
                        assert float(norm(y@cuda(g.rc)-cuda(g.ri))/norm(cuda(g.ri)))<2.e-6
                        ty=y.T@B[i]
                        extra=float(norm(cuda(f)-ty-ty.T+y.T@(a@y)-K[i])/norm(K[i]))
                    arows.append([methods[k],kind,n,i+1,ms,rel,extra,int(rel<=.01),reps])
        for prefix,head,rows in [('界面',['类别','阶数','样本序号','方法名称','平均时间毫秒','相对误差','左残差','右残差','通过','重复次数'],irows),('力学',['方法名称','输出类型','阶数','样本序号','平均时间毫秒','相对误差','对应刚度误差','目标误差不超过百分之一','重复次数'],arows)]:
            with (out/f'{prefix}{m}.csv').open('w',encoding='utf-8-sig',newline='') as h:
                w=csv.writer(h);w.writerow(head);w.writerows(rows)
        print('measured',m,time.perf_counter()-st,flush=True)
if __name__=='__main__':
    out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=6,user_api='blas'):run(Path(sys.argv[1]),out)
