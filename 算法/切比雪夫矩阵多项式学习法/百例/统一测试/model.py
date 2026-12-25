"""Least-squares polynomial on probes. No true spectral information online."""
import numpy as np
def terms(a,b,d):
    s=np.max(np.sum(np.abs(a),axis=-1),axis=-1,keepdims=True)[...,None]
    x=b/s
    yield x
    if d:
        y=2*(a@x)/s-x
        yield y
        for _ in range(2,d+1):
            x,y=y,4*(a@y)/s-2*y-x
            yield y
def fit(a,b,x,d=128):
    scale=np.linalg.norm(x,axis=(1,2),keepdims=True)
    design=np.stack([(z/scale).ravel() for z in terms(a,b,d)],axis=1)
    # Fit nested orders from the same probe observations.
    return {str(j):np.linalg.lstsq(design[:,:j+1],(x/scale).ravel(),rcond=1e-11)[0] for j in (8,32,d)}
def apply(a,b,w):
    out=np.zeros_like(b)
    for c,t in zip(w,terms(a,b,len(w)-1)): out+=c*t
    return out
