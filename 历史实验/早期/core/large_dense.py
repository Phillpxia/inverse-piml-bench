"""One paired spectrum per size, exploratory CPU scaling. Numerical controls only."""
from dense import *
def run():
    w=np.load(ROOT/'G6_Chebyshev'/'weights.npz')['128']
    rows=[]
    for n in (128,256,512,1024,2048,4096):
        b=seed(100,n).normal(size=(n,8))
        for k in (1,2,3):
            a,g=(v[0] for v in generate(n,1,517,k,100))
            meta=dict(n=n,kappa=100,family='D'+str(k),sample_id=0,split='single')
            p,t=bench(lambda:np.linalg.inv(a),1,0)
            rows.append(dict(method='Direct',kind='LU',task='G-full',t_total_s=t,**meta,**gm(p,a,g)))
            for r in (1,8):
                rhs=b[:,:r].copy()
                y,ts=bench(lambda:la.solve(a,rhs,assume_a=['pos','sym','gen'][k-1]),1,0)
                rows.append(dict(method='Direct',kind=['Cholesky','LDL','LU'][k-1],task='X',r=r,t_total_s=ts,**meta,**xm(y,a@y,rhs,g@rhs)))
                if k==1:
                    x,tp=bench(lambda:poly.apply(a,rhs,w),1,0)
                    rows.append(dict(method='G6_Chebyshev',kind='X2_d128',task='X',r=r,t_total_s=tp,**meta,**xm(x,a@x,rhs,g@rhs)))
            del a,g,p
        metrics('core','medium',rows)
if __name__=='__main__':run()
