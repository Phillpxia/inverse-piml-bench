from 补测模型 import *
def runextra(out):
    out.mkdir(parents=True,exist_ok=True)
    for n in (32,128,512,2048):
        I=t.eye(n,device='cuda')
        for f in (3,2,1,0):
            path=out/f'{families[f]}_{n}.csv'
            algs=load(f,n)
            algs['补测计时对照']=lambda a:t.linalg.inv(a)
            offset=0
            if path.exists():
                with path.open(encoding='utf-8-sig') as h:old=list(csv.DictReader(h))
                if old:
                    assert len(old)==len(algs)*int(old[-1]['样本序号'])
                    offset=int(old[-1]['样本序号'])
            if offset>=100:continue
            stamp=now();g=Grid(*([int((n/2)**.5)+1]*2)) if f==3 else None
            with path.open('a',encoding='utf-8-sig',newline='') as dest:
                csvout=csv.writer(dest)
                if not offset:csvout.writerow(['类别','阶数','样本序号','方法名称','平均时间毫秒','相对误差','左残差','右残差','通过','重复次数'])
                for i in range(offset,100):
                    a,ref=sample(f,n,i,g)
                    if i==offset:
                        for fn in algs.values():fn(a)
                        sync()
                    batch=[]
                    for key in np.random.default_rng(93+i).permutation(list(algs)):
                        reps={32:5,128:3,512:2,2048:1}[n]
                        y,ms=bench(lambda:algs[key](a),reps)
                        errors=score(y,a,ref,I)
                        if not np.isfinite(errors).all():raise ArithmeticError((n,i,key,errors))
                        if key in methods[-2:]:
                            assert min(errors[1:])+1.e-10>=np.sqrt(1-min(n//4,24)/n)
                        batch.append([families[f],n,i+1,key,ms,*errors,int(max(errors)<=.01),reps])
                        del y
                    csvout.writerows(batch);dest.flush()
                    if (i+1)%25==0:print('inverse',n,f,i+1,round(now()-stamp,1),flush=True)
            del algs
if __name__=='__main__':
    with threadpool_limits(limits=6,user_api='blas'):runextra(Path(sys.argv[1]) if len(sys.argv)>1 else P/'补测计时')
