"""离线临时缓存。仅存放与测试样本不同的训练矩阵。"""
from 统一整逆测试 import *
def gen(dest):
    dest.mkdir(exist_ok=True,parents=True)
    for n in (32,128,512,2048):
        for f in (3,2,1,0):
            file=dest/f'{f}_{n}.npy'
            if file.exists():continue
            start=now()
            g=Grid(*([int((n/2)**.5)+1]*2)) if f==3 else None
            buf=np.lib.format.open_memmap(file.with_suffix('.tmp'),mode='w+',dtype='float64',shape=(48,2,n,n))
            for i in range(48):
                a,x=sample(f,n,301+i,g)
                buf[i,0]=a.cpu().numpy();buf[i,1]=x.cpu().numpy() if i<40 else 0
            del buf
            file.with_suffix('.tmp').replace(file)
            print('generated',f,n,round(now()-start,1),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=6,user_api='blas'):gen(Path(sys.argv[1]))
