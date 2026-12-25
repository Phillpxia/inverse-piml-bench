"""按方法或全部下载 GitHub Release 分卷，并逐块和逐文件核验。Python 3.11+。"""
from pathlib import Path,PurePosixPath
from tempfile import TemporaryDirectory
import argparse,json,hashlib,zipfile,subprocess,os,shutil
P=Path(__file__).resolve().parents[1]
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def contained(parent,name):
    require('\\' not in name and ':' not in name and '..' not in PurePosixPath(name).parts,name)
    p=(parent/name).resolve()
    require(parent in p.parents,name)
    return p
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method',help='算法目录全名，省略则还原全部')
    ap.add_argument('--source',type=Path,help='已有分卷目录，缺少的分卷通过 gh 下载')
    ap.add_argument('--dest',type=Path,default=P)
    ap.add_argument('--list',action='store_true')
    args=ap.parse_args()
    spec=json.loads((P/'权重清单.json').read_text(encoding='utf8'))
    require(spec['repo']=='Phillpxia/inverse-piml-bench' and spec['version']=='weights-v1','清单来源不符')
    selected=set(spec['files'])
    if args.method:
        folder=P/'算法'/args.method
        require(folder.is_dir() and folder.resolve().parent==P/'算法',args.method)
        prefixes=['算法/'+args.method+'/']
        if args.method=='力学对称等变网络法':prefixes+=['算法/监督式内部形函数预测法/百例/']
        if args.method in ['正弦神经网络共享基展开法','本征正交分解核岭回归法','哈尔小波多尺度逆算子学习法','傅里叶频域乘子学习法','层次低秩逆矩阵网络法','神经网络降阶基与伽辽金投影法','本征正交分解与局部自适应基法']:
            prefixes+=['历史实验/百例/统一测试/共用快照基/']
        selected={k for k in selected if k.startswith(tuple(prefixes))}
    dest=args.dest.resolve()
    if args.list:
        jobs=[a for a in spec['archives'] if any(e[0] in selected for e in a['entries'])]
        print(len(selected),'份文件，',len(jobs),'个分卷，合计',sum(a['bytes'] for a in jobs),'字节')
        for a in jobs:print(a['asset'])
        return
    dest.mkdir(parents=True,exist_ok=True)
    jobs=set()
    for k in selected:
        path=contained(dest,k)
        if path.exists():require(sha(path)==spec['files'][k]['sha256'],'保留了内容不同的已有文件 '+k)
        else:jobs.add(k)
    with TemporaryDirectory(dir=dest,prefix='.restore-') as work:
        tmp=Path(work).resolve()
        for a in spec['archives']:
            wanted=[e for e in a['entries'] if e[0] in jobs]
            if not wanted:continue
            part=a['asset']
            require(Path(part).name==part and part.startswith('weights-') and part.endswith('.zip'),part)
            zpath=args.source/part if args.source else tmp/part
            if not zpath.exists():
                zpath=tmp/part
                subprocess.run(['gh','release','download',spec['version'],'--repo',spec['repo'],'--pattern',part,'--dir',str(tmp)],check=True)
            require(zpath.stat().st_size==a['bytes'] and sha(zpath)==a['sha256'],part)
            with zipfile.ZipFile(zpath) as z:
                for k,member,offset,size,digest in wanted:
                    dst=contained(tmp,k)
                    dst.parent.mkdir(exist_ok=True,parents=True)
                    require(z.getinfo(member).file_size==size and size<=64*1024**2,k)
                    data=z.read(member)
                    require(hashlib.sha256(data).hexdigest()==digest,k)
                    with dst.open('ab') as f:
                        require(f.tell()==offset,k)
                        f.write(data)
                    meta=spec['files'][k]
                    if dst.stat().st_size==meta['size']:
                        require(sha(dst)==meta['sha256'],k)
                        p=contained(dest,k);p.parent.mkdir(exist_ok=True,parents=True)
                        require(not p.exists(),k)
                        dst.rename(p);jobs.remove(k)
            if zpath.parent==tmp:zpath.unlink()
        require(not jobs,'清单不完整')
    print('已核验',len(selected),'份权重及参数')
if __name__=='__main__':main()
