"""[07] Appendix E.1 published decimal coefficients, no fitting."""
from pathlib import Path
import time,csv
import numpy as np
P=Path(__file__).resolve().parent
w1=np.array([[0,0,0,0],[.095628,.29369,.053154,-.44647],[0,0,0,0],[1.536,-1.2078,-.75969,.63958],[-.36153,-.047281,.46443,-.32432],[.35525,-.1896,-.61029,.13732],[-1.2802,1.0202,.66826,-.56571],[-.65787,.48745,.29334,-.22843]])
b1=np.array([0,.79882,0,-.24201,1.0407,1.2244,.19913,.099282])
w2=np.array([[0,-.075081,0,-1.165,.58385,-.50147,1.1485,.66387],
[0,-.82578,0,.92669,.17431,.48691,-1.0013,-.34407],
[0,-.4919,0,.53894,-.80408,1.0796,-.63829,-.1414],
[0,1.0662,0,-.45637,.37282,-.65138,.54483,.10231]])
b2=np.array([-.23847,.12373,.055120,-.56574])
def pred(a):
    return (w2@np.maximum(w1@a.ravel()+b1,0)+b2).reshape(2,2)
def test():
    center=np.array([[2.,2.],[2.,3.]])
    rng=np.random.default_rng(26307)
    # Verify the printed affine coefficients in Eq. (28) against Eq. (26).
    idx=[1,4,5,6,7]
    slope=w2[:,idx]@w1[idx]
    ref=np.array([[-2.3034,1.5408,1.5354,-1.026],[1.5392,-1.5324,-1.0302,1.0241],[1.5373,-1.0313,-1.5265,1.022],[-1.029,1.0248,1.0215,-1.018]])
    print('eq28 slope',abs(slope-ref).max(),'at center',pred(center))
    assert abs(slope-ref).max()<.0003
    # Inference from the activation-region frequencies in Appendix E.2.1.
    # Published coefficients alone do not explicitly specify this scaling.
    rngv=np.random.default_rng(87)
    for scale in [1.,100.]:
        hits=np.zeros(2)
        for _ in range(100):
            h=rngv.uniform(-.01,.01,(10000,4))*scale@w1.T+b1
            hits[0]+=((h[:,[1,4,5,6,7]]>0).all(1)&(h[:,3]<0)).sum()
            hits[1]+=((h[:,[1,3,4,5]]>0).all(1)&(h[:,[6,7]]<0).all(1)).sum()
        print('region validation',scale,hits/1e6)
    g0=np.linalg.inv(center)
    def local(a):return g0+pred(100*(a-center))*.01
    local(center);data=[]
    for i in range(100):
        a=center+rng.uniform(-.01,.01,(2,2))
        g=np.linalg.inv(a)
        tic=time.perf_counter()
        for _ in range(100):y=local(a)
        ms=(time.perf_counter()-tic)*10
        z=np.array([max(sum(row[j]*100*(a-center).ravel()[j] for j in range(4))+bias,0.) for row,bias in zip(w1,b1)])
        assert np.allclose(y.ravel(),g0.ravel()+.01*(b2+(w2*z[None]).sum(1)),rtol=0,atol=5e-15)
        e=np.linalg.norm(g-y)/np.linalg.norm(g);l=np.linalg.norm(a@y-np.eye(2))/np.sqrt(2);r=np.linalg.norm(y@a-np.eye(2))/np.sqrt(2)
        data.append([i+1,ms,e,l,r,abs(g-y).mean(),int(max(e,l,r)<=.01),abs(g-g0-pred(a-center)).mean(),abs(g-pred(a)).mean()])
    with (P/'二阶百例.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cw=csv.writer(f);cw.writerow(['序号','毫秒','相对误差','左残差','右残差','平均绝对误差','通过','未缩放增量绝对误差','原矩阵直接输入绝对误差']);cw.writerows(data)
    print('mean',np.mean(data,axis=0))
if __name__=='__main__':test()
