"""Fixed S3: each method is given the same discrete solution oracle."""
from fields import *
from G10a_Probing import model as probe
from G10b_Green.model import Model
def run():
    m=16
    _,a=system(m,415,1)
    key='G10a_Probing'
    lu,tb=bench(lambda:splu(a))
    t=now()
    kw=store(key,'weights',**probe.fit(m,lu.solve))
    off=now()-t+tb
    s,setup=bench(lambda:probe.build(kw))
    cases={key:(lambda b:probe.apply(s,b),off,setup,int(kw['queries']))}
    key='G10b_Green'
    torch.manual_seed(11)
    t=now()
    xy=np.array(list(np.ndindex(m,m)),float)/(m-1)
    x=tensor(xy)
    rhs=seed(771).normal(size=(m*m,128))
    y=tensor(lu.solve(rhs));rhs=tensor(rhs)
    net=Model()
    fit(net,lambda i:((net(x)@rhs-y).square().sum()/y.square().sum()),1,epochs=1800,batch=1,lr=.004)
    off=now()-t+tb
    net,_=save_reload(key,'weights',net,seconds=off)
    with torch.no_grad(): g,setup=bench(lambda:net(torch.from_numpy(xy)).numpy())
    cases[key]=(lambda b:g@b,off,setup,128)
    cases['core']=(lu.solve,0,tb,0)
    for key,(fn,off,setup,count) in cases.items():
        rows=[]
        for i in range(32):
            big=seed(782,i).normal(size=(m*m,128))
            for r in [1,4,8,16,24,32,64,128]:
                b=big[:,:r].copy()
                h,ta=bench(lambda:fn(b),7)
                rows.append(record(key,'X','S3_fixed',m*m,'fixed-A',i,r=r,kind='fixed',queries=count,t_offline_s=off,t_build_s=setup,t_apply_s=ta,t_total_s=ta+setup,**xm(h,a@h,b,lu.solve(b))))
        metrics(key,'fixed',rows)
if __name__=='__main__':run()
