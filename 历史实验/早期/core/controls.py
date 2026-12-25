"""Independent traditional algorithms on D5. No learned initializations."""
from papers import *
def newton(a,eye):
    x=a.T/(norm(a,1)*norm(a,np.inf))
    steps=[]
    for j in range(80):
        x=x@(2*eye-a@x)
        steps.append(norm(eye-a@x)/4)
        if steps[-1]<1.e-12 or (j>2 and steps[-1]>=steps[-2]):break
    return x,steps
def run():
    a0=seed(9).integers(-2,3,(16,16)).astype(float)
    g0=np.linalg.inv(a0)
    rows=[]
    eye=np.eye(16)
    for j,eta in enumerate([.001,.01,.1,.5,.9,1.1]):
        v=seed(6,j+1).normal(size=(128,16,16))
        for i,a in enumerate(a0+v*(eta/norm(g0@v,ord=2,axis=(1,2)))[:,None,None]):
            g=np.linalg.inv(a)
            def add(kind,x,t,**kw):
                rows.append(record('Direct','G-full','D5',16,'same',i,eta=eta,kind=kind,t_total_s=t,**gm(x,a,g),**kw))
            (x,hist),t=bench(lambda:newton(a,eye),3)
            add('Newton-Schulz',x,t,steps=len(hist),trajectory=' '.join(map(str,hist)))
            if eta>=1:continue
            for order in [1,2,4,8]:
                def series():
                    z=-g0@(a-a0)
                    y=g0
                    for _ in range(order): y=g0+z@y
                    return y
                x,t=bench(series,3)
                add('Neumann'+str(order),x,t)
    metrics('core','D5_controls',rows)
if __name__=='__main__':run()
