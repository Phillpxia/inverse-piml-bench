"""核验原作者 2 阶公开显示权重、原验证集以及 16 阶网络实现。"""
from 网络 import *
from 作者原版.fc16 import BaseModel as M16
from 作者原版.fc2 import BaseModel as M2
from zipfile import ZipFile
from io import BytesIO
@t.no_grad()
def test(zipname):
    setup()
    t.manual_seed(214558)
    t.set_default_dtype(t.float64)
    src=HERE/'作者原版'
    with ZipFile(zipname) as z:
        assert z.comment==b'1151152f056b2b22ebd2ee56508eedbce778687b'
        zdata=z.read(next(k for k in z.namelist() if k.endswith('/matrix_2_dataset/val_set.npy')))
    a=np.load(BytesIO(zdata))
    x=t.from_numpy(a[...,0].copy());y=t.from_numpy(a[...,1].copy())
    assert len(x)==10000 and t.allclose(t.linalg.inv(.01*x+t.tensor([[2.,2.],[2.,3.]])),y,atol=1e-13,rtol=1e-13)
    net=M2()
    with np.load(src/'二阶公开显示参数.npz') as w:
        net.load_state_dict({k:t.from_numpy(w[v]) for k,v in zip(net.state_dict(),['w1','b1','w2','b2'])},strict=True)
    actual=net(x)
    out=.01*actual.reshape_as(y)+t.tensor([[1.5,-1.],[-1.,1.]])
    err=float((out-y).abs().mean())
    data=[]
    for v,s in [(net,x),(M16(),t.randn(100,16,16))]:
        m=MLP(v.fc1.in_features,v.fc1.out_features,v.fc3.out_features)
        m.load_state_dict(v.state_dict(),strict=True)
        y0=v(s)
        diff=float((m(s)-y0).abs().max())
        w1,b1,w2,b2=[p.cpu().numpy() for p in v.parameters()]
        ref=np.maximum(s.numpy().reshape(len(s),-1)@w1.T+b1,0)@w2.T+b2
        delta=np.max(abs(y0.numpy()-ref))
        assert diff==0. and delta<1.e-12
        data.append([s.size(1),len(s),diff,delta,err if s.size(1)==2 else ''])
    print(data)
    assert err<9e-5
    with (src/'作者网络核验.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cw=csv.writer(f);cw.writerow(['阶数','样本数','相同参数下原版与适配版最大绝对差','原版与独立矩阵运算最大绝对差','原验证集平均绝对误差']);cw.writerows(data)
if __name__=='__main__':test(sys.argv[1])
