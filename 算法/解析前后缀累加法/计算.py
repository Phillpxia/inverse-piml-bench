import torch as t
def rod(a,w):
    mid=-a.diagonal(1)
    c=t.cat(((a[0,0]-mid[0]).view(1),mid,(a[-1,-1]-mid[-1]).view(1)))
    d=c.reciprocal() if w is None else (w[0]+w[1]*c.log()).exp()
    u=d.cumsum(0)[:-1]
    v=d.flip(0).cumsum(0).flip(0)[1:]/d.sum()
    upper=t.outer(u,v)
    return upper.triu()+upper.T.tril(-1)
def predict(a):
    return rod(a,None)
