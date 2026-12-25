"""使用监督式内部形函数预测法的网络权重。maps 由 symmaps 生成。"""
import torch as t
import numpy as np
def symmaps(g):
    """Signed permutation of displacement components for each symmetry of a square."""
    coord=g.xy[g.ii[::2]//2]
    coarse=np.array([[0,0],[1,0],[1,1],[0,1]])
    m=g.shape[0];cells=(np.indices((m,m))[::-1].reshape(2,-1).T+.5)/m
    out=[]
    def idx(points,Q):
        # forward map old point -> new point
        lookup={tuple(np.rint(2*m*x).astype(int)):j for j,x in enumerate(points)}
        return np.array([lookup[tuple(np.rint(2*m*x).astype(int))] for x in ((points-.5)@Q.T+.5)])
    for a in range(4):
        for flip in [1,-1]:
            Q=np.linalg.matrix_power(np.array([[0,-1],[1,0]]),a)@np.diag([1,flip])
            perm=abs(Q).argmax(0)
            dofs=lambda x:(idx(x,Q)[:,None]*2+perm).ravel()
            out.append([np.argsort(idx(cells,Q)),dofs(coord),dofs(coarse),Q.sum(0)])
    return [t.as_tensor(np.stack(v),device='cpu') for v in zip(*out)]

def equiv(e,net,maps):
    # F_eq(e)=mean_g D_i(g)^T F(g e) D_b(g).
    cell,ii,bb,sign=maps
    y=net(e[cell])
    y=y.gather(1,ii[:,:,None].expand_as(y)).gather(2,bb[:,None,:].expand_as(y))
    return (y*sign.repeat(1,y.size(1)//2)[:,:,None]*sign.repeat(1,4)[:,None,:]).mean(0)
