"""Fixed operator recovery by coloring a multilevel spatial graph.
Unresolved long-range interactions alias into the recovered blocks.
"""
import numpy as np
from scipy.sparse import csr_matrix
from G7_Haar.model import haar
def fit(m,solve):
    w,(i,j)=haar(m)
    n=m*m
    g=csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n))
    conflict=(g.T@g).tocsr()
    colors=np.full(n,-1)
    for col in np.argsort(-np.diff(conflict.indptr)):
        used=set(colors[conflict[col].indices])
        colors[col]=next(x for x in range(n) if x not in used)
    z=np.eye(colors.max()+1)[colors]
    assert (g@z).max()==1
    y=w@solve(w.T@z)
    return dict(i=i,j=j,val=y[i,colors[j]],m=m,queries=z.shape[1])
def build(kw):
    w=haar(int(kw['m']))[0]
    return w,csr_matrix((kw['val'],(kw['i'],kw['j'])),shape=w.shape)
def apply(s,b):
    w,g=s
    return w.T@(g@(w@b))
