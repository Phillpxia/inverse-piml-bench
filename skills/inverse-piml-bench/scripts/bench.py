"""逐方法配对测试。试算与正式测试分开，正式每组固定一百例。"""
from pathlib import Path
import argparse, contextlib, csv, hashlib, importlib.util, json, math, platform, shutil, sys
import time, warnings
from types import MappingProxyType
HERE=Path(__file__).resolve().parent
ASSET=HERE.parent/'assets'
CATEGORIES=['随机矩阵','对称正定矩阵','对称正定稀疏矩阵','PIML学习对象','超采样形函数']
ORDERS=[32,128,512,2048]
BASE=['传统直接法','全连接神经网络']
def insist(condition,why):
    if not condition:raise ValueError(why)
def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(path,cols,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(rows)
def folder(root,name):
    insist(name.strip()==name and name not in ('','.','..') and not any(c in name for c in '/\\:*?"<>|\n\r\t') and len(name)<70,'使用单一算法全名')
    loc=(root/'算法'/name).resolve()
    insist(loc.parent==(root/'算法').resolve(),'目录指向项目外')
    return loc
def bootstrap(root):
    for j,m in enumerate(BASE):
        sub=folder(root,m);sub.mkdir(parents=True,exist_ok=True)
        for key,ext in [('方法','json'),('逐例结果','csv')]:
            dst=sub/(key+'.'+ext);src=ASSET/f'base{j}.{ext}'
            if not dst.exists():shutil.copyfile(src,dst)
            else:insist(digest(dst)==digest(src),'已有不同基准，须分开建立实验批次 '+str(dst))
    print('基准就绪',root)
def spec(sub):
    info=read(sub/'方法.json')
    insist(info['name']==sub.name,'文件夹与方法名称不一致')
    for k in ('idea','formula','ref','url','origin','scope'):
        insist(isinstance(info.get(k),str) and info[k].strip(),k)
    insist(info['url'].startswith('https://') and not any(c in info['url'] for c in '{}\\\n '),'文献链接格式')
    ids=[]
    for key,vals in info['groups'].items():
        insist(key in list('01234') and vals and set(vals)<=set(ORDERS) and len(vals)==len(set(vals)),'场景编号或阶数有误')
        ids.extend((int(key),n) for n in vals)
    insist(ids,'没有适用组')
    if len(ids)<20:insist(info.get('reason','').strip(),'未覆盖组需写 reason')
    return info,sorted(ids,key=lambda g:(g[1],g[0]))
def fingerprint(sub):
    paths=[sub/'方法.json',sub/'适配.py',*sorted(sub.rglob('*.py'))]
    for f in read(sub/'方法.json').get('weights',[]):
        loc=(sub/f).resolve()
        insist(sub in loc.parents and loc.is_file(),'权重不存在或越界 '+f);paths.append(loc)
    paths+=[HERE/n for n in ('bench.py','cases.py','算例.py','超采样.py','direct.py')]
    return hashlib.sha256(''.join(digest(p) for p in paths).encode()).hexdigest()
def input_for(k,n,i,mesh,patch):
    import cases as x
    if k<2:
        a,ref=x.dense(k,n,i);b=None;d={'a':a}
    elif k<4:
        a,b,_=x.blocks(mesh,i)
        ref,_=x.reference(k,a,b,patch)
        d={'a':a} if k==2 else {'a':a,'b':b}
    else:
        e=patch.materials(i,True)
        a,b=patch.system(e)
        ref,_=x.reference(k,a,b,patch)
        d={'e':e.reshape(patch.M,patch.M),'a':a,'b':b,'L':patch.L,'idx':patch.idx,'corners':patch.corners}
    for v in d.values():
        if x.sp.issparse(v):
            for buf in [v.indices,v.indptr,v.data]:buf.flags.writeable=False
        else:v.flags.writeable=False
    return a,b,ref,MappingProxyType(d)
def group(k,n,count,mod,sub,out):
    import cases as x
    from direct import direct
    np=x.np
    patch=x.Extended(n) if k==4 else None
    mesh=x.Mesh(n) if k==2 or k==3 else None
    guess=mod.prepare(k,n,sub)
    reps=[5,3,2,1][ORDERS.index(n)]
    values=[[],[]]
    def call(inp,shape):
        z=guess(inp)
        insist(isinstance(z,np.ndarray) and z.shape==shape and z.dtype==np.float64,'需要完整双精度 CPU 数组')
        return z
    # Additional sample never used for timing, selection or fitting.
    _,_,ref,inp=input_for(k,n,600,mesh,patch)
    y=call(inp,ref.shape)
    check=mod.verify(k,n,inp,y.copy())
    insist(isinstance(check,dict) and check.get('passed') is True and check.get('test') and math.isfinite(float(check['difference'])) and 0<=check['difference']<=check['tolerance']<1,'独立核验未通过')
    for i in range(count):
        # Reserve a separate stream for preflight, before the 100 formal inputs.
        a,b,ref,inp=input_for(k,n,700+i if count==2 else i,mesh,patch)
        methods=[lambda:direct(k,a,b,patch),lambda:call(inp,ref.shape)]
        if i==0:
            for fn in methods:
                for _ in range(4):fn()
        pair=[None,None]
        for j in ((0,1) if i%2==0 else (1,0)):pair[j]=x.measured(methods[j],reps)
        for j,(y,ms) in enumerate(pair):
            insist(np.isfinite(y).all() and ms>0,'非有限输出或用时异常，保留诊断并停止入表')
            metrics=x.score(k,y,ref,a,b,patch)
            if j==0:insist(metrics[0]<1.e-9 and (k>=3 or metrics[-1]==1),'基准未通过独立核验')
            values[j].append([x.F[k],n,i+1,*ref.shape,ms,*metrics,reps])
    for j,label in enumerate(('基准','候选')):table(out/f'{k}-{n}-{label}.csv',x.COLS,values[j])
    dump(out/f'{k}-{n}.json',check)
    print('完成',x.F[k],n,count,flush=True)
def measure(root,method,trial):
    import cases as x
    import scipy,threadpoolctl
    sub=folder(root,method)
    insist(method not in BASE,'基准与首轮数据保留，变体另设名称')
    cfg,ids=spec(sub)
    if not trial:
        insist((sub/'README.md').is_file(),'补齐方法、权重和文献说明')
        insist(not (sub/'完成.json').exists(),'已有正式记录。重测应另用工作副本保存旧结果。')
        insist(not any((sub/p).exists() for p in ('逐例结果.csv','同批基准.csv')),'已有逐例数据，先确认历史来源，避免覆盖')
    mark=fingerprint(sub)
    tmp=root/'.运行'/method/(('试算-' if trial else '正式-')+mark[:16]+'-'+x.backend())
    tmp.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(sub));sys.path.insert(1,str(root/'算法'))
    adapter=importlib.util.spec_from_file_location('candidate_method',sub/'适配.py')
    mod=importlib.util.module_from_spec(adapter);sys.modules[adapter.name]=mod;adapter.loader.exec_module(mod)
    if x.t is not None:x.t.set_num_threads(6)
    files=[]
    env={'平台':platform.platform(),'处理器':platform.processor(),'Python':platform.python_version(),'NumPy':x.np.__version__,'SciPy':scipy.__version__,'PyTorch':str(x.t.__version__) if x.t else None,'参考生成':x.backend(),'计时':'CPU FP64，最多六线程'}
    if (tmp/'环境.json').exists():insist(read(tmp/'环境.json')==env,'请在相同环境继续')
    dump(tmp/'环境.json',env)
    with threadpoolctl.threadpool_limits(limits=6), (x.t.inference_mode() if x.t else contextlib.nullcontext()):
        for k,n in ids:
            if trial and n!=min(cfg['groups'][str(k)]):continue
            done=tmp/f'{k}-{n}.json'
            if not done.exists():group(k,n,2 if trial else 100,mod,sub,tmp)
            files.append(done)
    if trial:
        print('仅试算，不入报告',tmp);return
    insist(mark==fingerprint(sub),'执行期间代码或权重发生变化')
    for tag,outfile in [('候选','逐例结果.csv'),('基准','同批基准.csv')]:
        rows=[]
        for f in files:
            with (tmp/f'{f.stem}-{tag}.csv').open(encoding='utf-8-sig') as h:
                head,*z=csv.reader(h)
                insist(head==x.COLS and len(z)==100,'缺少逐例数据');rows.extend(z)
        table(sub/outfile,x.COLS,rows)
    dump(sub/'完成.json',{'版本':mark,'元数据':digest(sub/'方法.json'),'环境':env,'核验':{p.stem:read(p) for p in files},'结果':digest(sub/'逐例结果.csv'),'基准':digest(sub/'同批基准.csv')})
    from report import summarize
    summarize(root)
    # Remove only this run's own completed temporary result shards.
    for p in files:
        for suffix in ('.json','-候选.csv','-基准.csv'):(tmp/(p.stem+suffix)).unlink()
    (tmp/'环境.json').unlink();tmp.rmdir()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['init','trial','run','report'])
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--method')
    args=ap.parse_args()
    root=args.root.resolve()
    if args.action=='init':bootstrap(root);return
    insist(all((folder(root,m)/'方法.json').is_file() for m in BASE),'请先 init')
    if args.action=='report':
        from report import summarize
        summarize(root);return
    insist(args.method,'请指定 --method')
    measure(root,args.method,args.action=='trial')
if __name__=='__main__':main()
