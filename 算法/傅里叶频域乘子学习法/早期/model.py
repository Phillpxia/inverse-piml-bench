"""Learn a positive even multiplier using a log hidden unit and exponential readout.
The spectral features are separate stencil terms. No inverse or reference spectrum
is supplied to the learnt unit. Fit uses randomly excited frequency responses.
"""
import numpy as np
from scipy.optimize import least_squares
def features(p,shape):
    mu,a,b=p
    nx,ny=shape
    x,y=(np.sin(np.pi*np.fft.fftfreq(n))**2 for n in shape)
    return mu,a*x[:,None],b*y[None,:]
def build(p,shape,w):
    mu,x,y=features(p,shape)
    if w is None: return 1/(mu+4*x+4*y)
    return np.exp(w[0]+w[1]*np.log(mu+np.exp(w[2])*x+np.exp(w[3])*y))
def apply(s,b):
    z=np.fft.fft2(b.reshape(*s.shape,-1),axes=(0,1))
    return np.fft.ifft2(z*s[:,:,None],axes=(0,1)).real.reshape(b.shape)
def fit(cases,shape):
    # Parseval action loss, evaluated in frequency space.
    data=[]
    for p,b,x in cases:
        mu,u,v=features(p,shape)
        tr=lambda f: np.fft.fft2(f.reshape(*shape,-1),axes=(0,1))
        z,t=tr(b),tr(x)
        data.append((mu,u,v,z,t,np.linalg.norm(t)))
    def fun(w):
        out=[]
        for mu,u,v,z,t,d in data:
            g=np.exp(w[0]+w[1]*np.log(mu+np.exp(w[2])*u+np.exp(w[3])*v))
            out.append(((g[:,:,None]*z-t)/d).ravel().view(float))
        return np.concatenate(out)
    return least_squares(fun,[.15,-.25,.2,.4],gtol=1e-13,ftol=1e-14,xtol=1e-14).x
def emit_rows(state,lo,hi):
    nx,ny=state.shape
    i,j=np.ogrid[lo:hi,:state.size]
    return np.fft.ifft2(state).real[(j//ny-i//ny)%nx,(j%ny-i%ny)%ny]
def mul(p,shape,x):
    u=x.reshape(*shape,-1)
    y=p[0]*u
    for i,c in enumerate(p[1:]): y+=c*(2*u-np.roll(u,1,i)-np.roll(u,-1,i))
    return y.reshape(x.shape)
