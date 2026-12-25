"""[45] Affine completeness check, not a second fit."""
from 模型 import *
from fem import rigid
def check(cache):
    t.set_num_threads(1)
    rows=[]
    with t.no_grad():
        for m in (5,9,17,33):
            g=Grid(m,m)
            net=Model(g,0);net.load_state_dict(t.load(path(0,m),weights_only=True,map_location='cpu')['state'])
            net.double().eval()
            # Apply the full affine projection in float64 to preserve precision.
            c=rigid(np.array([[0,0],[1,0],[1,1],[0,1]]),True)
            target=rigid(g.xy[g.ii[::2]//2],True)
            d=np.load(cache/f'm{m}.npz')
            E=d['E'][-100:];H=d['H'][-100:]
            A,_,B,_=g.parts(g.assemble(np.ones(m*m)))
            assert np.linalg.norm(splu(A).solve(B)@c-target)/np.linalg.norm(target)<1.e-10
            z=net.net(t.from_numpy(E/E.mean(1,keepdims=True)-1)).numpy().reshape(100,g.n,8)
            for i in range(100):
                r=g.H0+.02*z[i]@g.Q;aff=g.H0+.02*z[i]@g.Qa
                rel=lambda a,b:np.linalg.norm(a-b)/np.linalg.norm(b)
                result=[m,g.n,i+1,rel(r,H[i]),rel(aff,H[i]),rel(r@g.rc,g.ri),rel(aff@c,target)]
                assert max(result[-2:])<1.e-12
                rows.append(result)
    with (P/'完备性核验.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['单边单元数','阶数','序号','刚体投影误差','仿射投影误差','刚体约束残差','仿射约束残差']);w.writerows(rows)
    print('max residuals',np.max(rows,0)[-2:]);print('mean errors',np.mean(rows,0)[3:5])
if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):check(Path(sys.argv[1]))
