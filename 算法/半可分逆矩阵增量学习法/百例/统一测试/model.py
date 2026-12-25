"""Positive local increment network, trained only from random load responses.
The exact scan is the independent reference when weights are omitted.
"""
import numpy as np
from scipy.optimize import least_squares
def build(c,w):
    d=1/c if w is None else np.exp(w[0]+w[1]*np.log(c))
    u=np.cumsum(d)
    return u[:-1],np.cumsum(d[::-1])[::-1][1:]/u[-1]
def apply(state,b):
    u,v=(z[:,None] for z in state)
    x=v*np.cumsum(u*b,axis=0)
    x[:-1]+=u[:-1]*np.cumsum((v*b)[:0:-1],axis=0)[::-1]
    return x
def fit(cases):
    def objective(w):
        return np.concatenate([((apply(build(c,w),b)-x)/np.linalg.norm(x)).ravel()
                               for c,b,x in cases])
    return least_squares(objective,[.2,-.35],gtol=1e-13,ftol=1e-14,xtol=1e-14).x
def emit_rows(state,lo,hi):
    u,v=state
    i,j=np.ogrid[lo:hi,:len(u)]
    return u[np.minimum(i,j)]*v[np.maximum(i,j)]
def band(c):
    a=np.zeros((3,len(c)-1))
    a[1]=c[1:]+c[:-1]
    a[0,1:]=a[2,:-1]=-c[1:-1]
    return a
def mul(c,x):
    y=(c[:-1]+c[1:])[:,None]*x
    y[:-1]-=c[1:-1,None]*x[1:]
    y[1:]-=c[1:-1,None]*x[:-1]
    return y
