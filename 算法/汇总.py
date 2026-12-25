"""从本轮逐例记录生成均值、门槛计数和报告中全部性能数据。无参数时只读取已归档的两份逐例数据。"""
import sys,csv,math,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
labels=['传统直接法','全连接神经网络']
cats=['随机矩阵','对称正定矩阵','对称正定稀疏矩阵','PIML学习对象','超采样形函数']
sizes=[32,128,512,2048]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.reader(h))
def save(p,head,data):
    with p.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h);w.writerow(head);w.writerows(data)
def group(path):
    entries={m:[] for m in labels}
    experiments=[];corners=[]
    for k,c in enumerate(cats):
        for n in sizes:
            head,*data=read(path/f'{n}_{k}.csv')
            assert len(data)==200
            for row in data:
                assert row[1]==c and int(row[2])==n
                entries[row[0]].append(row[1:])
            experiments.extend(read(path/f'{n}_{k}_核验.csv'))
            if k==4:corners.extend(read(path/f'{n}_角点.csv'))
    assert len(corners)==400 and len(experiments)==20
    for m,rows in entries.items():save(P/m/'逐例结果.csv',head[1:],rows)
    save(P/labels[1]/'训练与前向核验.csv',['类别','阶数','输入维数','隐层宽度','输出维数','训练数','验证数','完成轮数','入选轮数','初始验证误差','最小验证误差','独立前向相对差'],experiments)
    save(P/'传统直接法'/'超采样参考解复核.csv',['中心阶数','序号','角点子矩阵条件数','刚体相对误差','归一化角点相对误差'],corners)
def fmt(v,err=False):
    if err:v*=100
    if v<.001:
        a,b=('%.2e'%v).split('e')
        return '$'+a+'\\!\\times\\!10^{'+str(int(b))+'}$'
    return ('%.*f'%(max(0,3-int(math.floor(math.log10(v)))),v))
def build():
    tables={}
    summary=[]
    for m in labels:
        head,*rows=read(P/m/'逐例结果.csv')
        assert len(rows)==2000
        raw=[dict(zip(head,row)) for row in rows]
        for cat in ['总体',*cats]:
            nums=[]
            for n in sizes:
                subset=[r for r in raw if int(r['阶数'])==n and (cat=='总体' or r['类别']==cat)]
                if cat!='总体':
                    assert sorted(int(r['序号']) for r in subset)==list(range(1,101))
                    k=cats.index(cat);msh=round((n/2)**.5)+1
                    shape=(n,n) if k<3 else ((n,8*msh) if k==3 else (2*(msh+1)**2,8))
                    for r in subset:
                        assert (int(r['输出行数']),int(r['输出列数']))==shape
                        assert int(r['单例计时次数'])==[5,3,2,1][sizes.index(n)]
                        assert (float(r['相对误差'])<=.01)==bool(int(r['相对误差不超过百分之一']))
                        if k<3:
                            assert int(r['整逆准入'])==int(max(float(r[t]) for t in ['相对误差','左残差','右残差'])<=.01)
                else:assert len(subset)==500
                def values(key):return [float(r[key]) for r in subset if r[key]!='']
                def avg(key):
                    v=values(key)
                    return statistics.fmean(v) if len(v)==len(subset) else ''
                tm=avg('平均时间毫秒');e=avg('相对误差')
                assert all(math.isfinite(v) and v>0 for v in values('平均时间毫秒'))
                assert all(math.isfinite(v) and v>=0 for v in values('相对误差'))
                ok=int(sum(values('相对误差不超过百分之一')))
                both=int(sum(values('整逆准入'))) if cat in cats[:3] else ''
                summary.append([cat,m,n,len(subset),tm,e,100*e,ok,avg('左残差'),avg('右残差'),both,avg('方程相对残差'),avg('角点单位阵相对差')])
                nums.extend([fmt(tm),fmt(e,True)])
            tables[cat,m]=nums
    order=lambda r:(['总体',*cats].index(r[0]),sizes.index(r[2]),labels.index(r[1]))
    save(P/'分组统计.csv',['范围','方法','阶数','样本数','平均时间毫秒','平均相对误差','平均相对误差百分数','相对误差不超过百分之一例数','平均左残差','平均右残差','整逆三项同时通过例数','平均方程相对残差','平均角点单位阵相对差'],sorted(summary,key=order))
    with (P/'报告源文件'/'数据.tex').open('w',encoding='utf8') as f:
        count=sum(1 for r in summary if r[1]==labels[1] and r[0]!='总体' and (r[10] if r[10]!='' else r[7])>=95)
        small=next(r[7] for r in summary if r[0]==cats[3] and r[1]==labels[1] and r[2]==32)
        f.write('\\newcommand{\\passcount}{'+str(count)+'}\n')
        f.write('\\newcommand{\\smallpass}{'+str(small)+'}\n')
        for i,c in enumerate(['总体',*cats]):
            for j,m in enumerate(labels):
                key='row'+chr(65+i)+chr(65+j)
                f.write('\\newcommand{\\'+key+'}{'+m+' & '+' & '.join(tables[c,m])+' \\\\}\n')
if __name__=='__main__':
    if len(sys.argv)>1:group(Path(sys.argv[1]))
    build()
