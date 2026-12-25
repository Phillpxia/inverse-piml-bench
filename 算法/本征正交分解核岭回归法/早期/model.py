"""Matérn-5/2 regression in training POD coordinates. No labels needed online."""
import numpy as np
def kernel(p,q,period):
    h=np.abs(np.subtract.outer(np.atleast_1d(p),q))
    if period: h=np.abs(np.sin(np.pi*h))/np.pi
    r=np.sqrt(5)*h/.14
    return (1+r+r*r/3)*np.exp(-r)
def fit(p,y,period=False,keep=.9999):
    mu=y.mean(0)
    z=y-mu
    e,u=np.linalg.eigh(z@z.T)
    e,u=e[::-1].clip(0),u[:,::-1]
    d=min((e>e[0]*1e-14).sum(),1+np.searchsorted(np.cumsum(e),keep*e.sum()))
    basis=(u[:,:d].T@z)/np.sqrt(e[:d,None])
    coef=np.linalg.solve(kernel(p,p,period)+1e-11*np.eye(len(p)),z@basis.T)
    return dict(p=p,period=period,mean=mu,basis=basis,coef=coef,discard=1-e[:d].sum()/e.sum())
def predict(w,p):
    return w['mean']+(kernel(p,w['p'],w['period'])@w['coef']@w['basis'])[0]
