"""独立应变张量装配与整域位移检查。只使用额外校核材料，不供训练或测试。"""
import sys
from pathlib import Path
import numpy as np,scipy.sparse as sp,csv
from scipy.sparse.linalg import splu
from itertools import product
from 算例 import S,P,Mesh
from 超采样 import Extended
def unit():
    nu=.3;mu=1./(2+2*nu);lam=nu/(1.-nu**2)
    c=np.array([[0,0],[1,0],[1,1],[0,1]])
    K=np.zeros((8,8))
    for pos in product([.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)],repeat=2):
        d=np.where(c,np.asarray(pos),1-np.asarray(pos))
        grad=d[:,::-1]*(2*c-1)
        t=np.einsum('ai,jk->ajki',grad,np.eye(2)).reshape(8,2,2)
        e=(t+t.transpose(0,2,1))*.5
        tr=np.trace(e,axis1=1,axis2=2)
        K+=(lam*np.outer(tr,tr)+2*mu*(e.reshape(8,-1)@e.reshape(8,-1).T))*.25
    return K
def separate(m,e):
    ij=[];data=[]
    U=unit()
    for y in range(m):
        for x in range(m):
            row=[]
            for a,b in [(0,0),(1,0),(1,1),(0,1)]:
                pos=(m+1)*(y+b)+x+a
                row.extend([pos*2,pos*2+1])
            ij.append(row);data.append(U*e[y*m+x])
    ind=np.array(ij)
    return sp.coo_matrix((np.ravel(data),(np.repeat(ind,8,axis=1).ravel(),np.tile(ind,(1,8)).ravel()))).tocsr()
def rel(u,v):return np.linalg.norm(u-v)/np.linalg.norm(v)
def check(n):
    g=Mesh(n);ex=Extended(n)
    e=np.random.default_rng(511+n).uniform(1,10,g.m**2)
    A,B=g.assemble(e)
    K=separate(g.m,e)
    da=sp.linalg.norm(K[g.ii][:,g.ii]-A)/sp.linalg.norm(A)
    db=rel(K[g.ii][:,g.bi].toarray(),B)
    # Positive product X has the opposite sign to the free response.
    X=splu(A).solve(B)
    xy=np.indices((g.m+1,g.m+1))[::-1].reshape(2,-1).T/g.m
    R=np.column_stack([np.tile(np.eye(2),(len(xy),1)),np.stack([-xy[:,1],xy[:,0]],axis=1).ravel()])
    ds=rel(-X@R[g.bi],R[g.ii])
    a,b=ex.system(np.ones(ex.M**2))
    z=splu(a).solve(-(b@ex.L))[ex.idx]
    f=ex.normalize(z)
    # Homogeneous patch test for three independent constant-strain modes.
    x,y=xy.T
    affine=np.stack([np.stack([x,0*y],axis=1),np.stack([0*x,y],axis=1),np.stack([y,x],axis=1)],axis=2).reshape(-1,3)
    dp=rel(f@affine[ex.corners],affine)
    # Independent oversampling solve using all DOFs, imposed boundary rows.
    mat=ex.materials(2001,False)
    a,b=ex.system(mat)
    z=splu(a).solve(-(b@ex.L))[ex.idx]
    g0=ex.grid
    ext=separate(ex.M,mat)
    free=np.ones(g0.nd);free[g0.bi]=0
    constrained=(sp.diags(free)@ext+sp.diags(1-free)).tocsc()
    rhs=np.zeros((g0.nd,8));rhs[g0.bi]=ex.L
    v=splu(constrained).solve(rhs).reshape(ex.M+1,ex.M+1,2,8)
    crop=v[ex.pad:-ex.pad,ex.pad:-ex.pad].reshape(-1,8)
    dg=rel(ex.normalize(z),crop@np.linalg.inv(crop[ex.corners]))
    assert max(da,db,ds,dp,dg)<1.e-10
    return [n,da,db,ds,dp,dg]
if __name__=='__main__':
    rows=[check(n) for n in S]
    print(rows)
    with (Path(sys.argv[1])/'力学核验.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['阶数','内部块独立装配相对差','耦合块独立装配相对差','正号乘积取负后刚体相对差','均质仿射相对差','超采样整域独立求解相对差']);w.writerows(rows)
