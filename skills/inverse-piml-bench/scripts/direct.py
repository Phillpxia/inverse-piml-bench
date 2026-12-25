"""同一算例的直接基准，含每例的数值分解。"""
import numpy as np
from scipy.linalg import cholesky, cho_solve, inv
from scipy.sparse.linalg import splu
def direct(k,a,b=None,patch=None):
    if k==0:return inv(a,check_finite=False)
    if k==1:
        L=cholesky(a,lower=True,check_finite=False)
        return cho_solve((L,True),np.eye(len(a)),check_finite=False)
    factor=splu(a.tocsc(),permc_spec='MMD_AT_PLUS_A')
    if k==2:return factor.solve(np.eye(a.shape[0]))
    if k==3:return factor.solve(b)
    modes=factor.solve(-(b@patch.L))
    return patch.normalize(modes[patch.idx])
