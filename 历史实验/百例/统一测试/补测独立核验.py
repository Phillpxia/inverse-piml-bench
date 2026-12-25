"""Independent small-problem checks, using data not used in training, validation or timing."""
from 补测模型 import *
def checks():
    rows=[]
    for f in (0,1,2,3):
        n=32
        fun=load(f,n)
        a,_=sample(f,n,229,Grid(5,5) if f==3 else None)
        A=a.cpu().numpy()
        read=lambda j:t.load(loc(j,f,n),weights_only=True,map_location='cpu')
        mu,sd,C=read(-1)
        x=(np.r_[A.diagonal(),A.diagonal(1),0,A.sum(1)]-mu.numpy())/sd.numpy()
        def nn_eval(w,act=np.tanh):
            h=x
            for i in range(0,len(w),2):
                h=w[i].numpy().dot(h)+w[i+1].numpy()
                if i+2<len(w):h=act(h)
            return h
        def compare(j,y):
            diff=np.linalg.norm(y-fun[methods[j]](a).cpu().numpy())/np.linalg.norm(y)
            assert diff<1.e-8,(f,j,diff)
            rows.append([families[f],methods[j],diff,1e-8])
        c=C.numpy()
        compare(0,c[0]+np.einsum('i,ijk->jk',nn_eval(read(0),lambda z:np.sin(z*.25)),c[1:]))
        xx,weights=read(1)
        k=np.exp(-.5*((xx.numpy()-x)**2).mean(1))
        compare(1,c[0]+np.einsum('i,ijk->jk',k@weights.numpy(),c[1:]))
        w,_=read(2);mix=np.r_[1,nn_eval(w)]
        O=np.einsum('i,ijk->jk',mix,c[:4])
        def haar(z):
            m=len(z)
            if m==8:return z.copy()
            Q=np.kron(np.array([[1,1],[1,-1]])/np.sqrt(2),np.eye(m//2))[:,np.r_[np.arange(m//2),np.arange(m//2)+m//2].reshape(2,-1).T.ravel()]
            Z=Q@z@Q.T
            l=m//2;mask=abs(np.arange(l)[:,None]-np.arange(l))<=2
            low=haar(Z[:l,:l]);Z*=np.tile(mask,(2,2));Z[:l,:l]=low
            return Q.T@Z@Q
        compare(2,haar(O))
        if f:
            h=np.exp(nn_eval(read(3)));h=np.r_[h,h[-2:0:-1]]
            q=np.fft.fft(np.eye(n))/np.sqrt(n)
            compare(3,(q.conj().T@np.diag(h)@q).real)
        w,(leaf,blocks)=read(4)
        Y=np.zeros_like(O)
        for i in range(2):Y[16*i:16*i+16,16*i:16*i+16]=O[16*i:16*i+16,16*i:16*i+16]
        for d in range(2):
            sl=slice(d*16,(d+1)*16),slice((1-d)*16,(2-d)*16)
            left,right=blocks[0]
            Y[sl]=sum(mix[j]*(left[j,0,d].numpy()@right[j,0,d].numpy()) for j in range(4))
        compare(4,Y)
        for j in [5,6]:
            v,prm=read(j)
            if j==5:
                u=np.exp(nn_eval(prm));V=np.einsum('i,ijk->jk',u/u.sum(),v.numpy())
            else:V=v.numpy()[np.linalg.norm(prm.numpy()-x,axis=1).argmin()]
            Q=np.linalg.qr(V)[0]
            compare(j,Q@np.linalg.inv(Q.T@A@Q)@Q.T)
    with (P/'补测独立核验.csv').open('w',encoding='utf-8-sig',newline='') as h:
        cw=csv.writer(h);cw.writerow(['类别','方法','相对差','容差']);cw.writerows(rows)
    print('checks',len(rows),'max',max(row[2] for row in rows))
if __name__=='__main__':checks()
