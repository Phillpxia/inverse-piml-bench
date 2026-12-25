"""汇总完整百例组。历史试验、试跑和未完成分组不得自动进入正式报告。"""
from pathlib import Path
from bench import BASE,ORDERS,CATEGORIES,ASSET,spec,read,digest,insist,table
from statistics import fmean
from datetime import datetime
from tempfile import TemporaryDirectory
import csv,math,re,shutil,subprocess,os,html
def tex(text):
    d={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','#':r'\#','_':r'\_','$':r'\$','{':r'\{','}':r'\}','^':r'\textasciicircum{}','~':r'\textasciitilde{}'}
    return ''.join(d.get(c,c) for c in str(text))
def equation(s):
    allowed='hat widehat widetilde mathrm mathcal mathbf mathbb operatorname frac dfrac sqrt left right lVert rVert vert Vert top theta phi Phi psi Psi sigma Sigma alpha beta pi gamma eta lambda delta min max log exp diag sum prod sin cos tanh times cdot otimes odot in le ge approx to mapsto infty ell tilde bar partial nabla text quad qquad real circ mathsf boldsymbol mathit'.split()
    insist(set(re.findall(r'\\([A-Za-z]+)',s))<=set(allowed) and not any(c in s for c in '$&%#\r\n') and s.count('{')==s.count('}') and '^^' not in s,'公式需使用简洁数学命令，避免引入排版或文件操作')
    return s
def collect(p,ids):
    groups={}
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            k=CATEGORIES.index(r['类别']);n=int(r['阶数']);i=int(r['序号'])
            insist((k,n) in ids and 1<=i<=100,'未声明的工况或序号异常')
            j=ORDERS.index(n);m=[5,9,17,33][j]
            shape=(n,n) if k<3 else ((n,8*m) if k==3 else (2*(m+1)**2,8))
            insist((int(r['输出行数']),int(r['输出列数']))==shape,'目标维数不符')
            insist(int(r['单例计时次数'])==[5,3,2,1][j],'计时次数有变')
            tm,e=float(r['平均时间毫秒']),float(r['相对误差'])
            insist(tm>0 and e>=0 and math.isfinite(tm+e),'非有限或非法数据')
            insist(int(r['相对误差不超过百分之一'])==int(e<=.01),'误差判定不符')
            keys=(['左残差','右残差'] if k<3 else ['方程相对残差' if k==3 else '角点单位阵相对差'])
            checks=[float(r[x]) for x in keys]
            insist(all(math.isfinite(t) and t>=0 for t in checks),'残差异常')
            ok=e<=.01 and (k>=3 or max(checks)<=.01)
            if k<3:insist(int(r['整逆准入'])==int(ok),'残差判定不符')
            g=groups.setdefault((k,n),{})
            insist(i not in g,'重复测量序号')
            g[i]=(tm,e,int(ok))
    insist(set(groups)==set(ids) and all(len(g)==100 for g in groups.values()),'声明的组必须实测100例')
    return {key:(fmean(q[0] for q in g.values()),fmean(q[1] for q in g.values()),sum(q[2] for q in g.values())) for key,g in groups.items()}
def display(x,mathmode=False):
    if x is None:return '—'
    s=f'{x:.4g}'
    if 'e' in s and mathmode:
        a,b=s.split('e');return '$'+a+r'\!\times\!10^{'+str(int(b))+'}$'
    return s
def summarize(root):
    raw={};baseline={};cfg={};totals={}
    folders=[root/'算法'/m for m in BASE]
    folders+=sorted([d.parent for d in (root/'算法').glob('*/完成.json') if d.parent.name not in BASE],key=lambda d:(d.stat().st_mtime_ns,d.name))
    for d in folders:
        m=d.name
        info,ids=spec(d)
        if m in BASE:
            j=BASE.index(m)
            for src,dst in [('csv','逐例结果.csv'),('json','方法.json')]:
                insist(digest(ASSET/f'base{j}.{src}')==digest(d/dst),'首轮基准已变化')
        else:
            meta=read(d/'完成.json')
            insist(digest(d/'逐例结果.csv')==meta['结果'] and digest(d/'同批基准.csv')==meta['基准'],'正式数据有变')
            insist(digest(d/'方法.json')==meta['元数据'],'方法配置已变')
            insist(set(meta['核验'])=={f'{k}-{n}' for k,n in ids},'核验缺失')
            for c in meta['核验'].values():
                insist(c['passed'] is True and c['test'] and 0<=c['difference']<=c['tolerance']<1,'未完成独立核验')
            paired=collect(d/'同批基准.csv',ids)
            insist(all(t[2]==100 and t[1]<1.e-9 for t in paired.values()),'对照未通过')
            baseline[m]=paired
        cfg[m]=info
        raw[m]=collect(d/'逐例结果.csv',ids)
        totals[m]=sum(v[2]>=95 for v in raw[m].values())
    order=list(cfg)
    def get(m,k,n):
        if k==-1:
            items=[raw[m].get((j,n)) for j in range(5)]
            if None in items:return None
            return (fmean(t[0] for t in items),fmean(t[1] for t in items),sum(t[2] for t in items))
        return raw[m].get((k,n))
    rows=[];mat={}
    for k,scope in enumerate(['总体',*CATEGORIES],-1):
        for m in order:
            cells=[]
            for n in ORDERS:
                t=get(m,k,n)
                if t is None:
                    cells.extend((None,None));rows.append([scope,m,n,'','','','','未覆盖','','']);continue
                ok=t[2]>=95 if k!=-1 else all(raw[m][j,n][2]>=95 for j in range(5))
                ref=baseline.get(m,raw[BASE[0]])
                tm=ref[k,n][0] if k!=-1 else fmean(ref[j,n][0] for j in range(5))
                cells.extend((t[0],100*t[1]))
                rows.append([scope,m,n,100 if k!=-1 else 500,t[0],t[1],t[2],'达标' if ok else '未达标',tm,tm/t[0] if ok else ''])
            mat[k,m]=cells
    dest=root/'报告';dest.mkdir(exist_ok=True)
    stem=datetime.now().strftime('逐项汇总-%Y%m%d-%H%M%S-%f')
    with TemporaryDirectory(dir=dest,prefix='.build-') as tmp:
        tmp=Path(tmp)
        table(tmp/'分组统计.csv',['范围','方法','阶数','例次','平均时间毫秒','平均相对误差','通过数','状态','同批直接法毫秒','达标加速比'],rows)
        table(tmp/'方法说明.csv',['方法名称','原理','公式','来源','文献链接','适用性','未覆盖原因','达标组','实测组'],[[m,c['idea'],c['formula'],c['origin'],c['url'],c['scope'],c.get('reason',''),totals[m],len(raw[m])] for m,c in cfg.items()])
        create(tmp,order,cfg,raw,totals,mat)
        (tmp/'复算完成.txt').write_text('\n'.join(f'{m}  {digest(root/"算法"/m/"逐例结果.csv")}' for m in order),encoding='utf8')
        target=dest/stem
        tmp.rename(target)
    print('报告',target)
def create(out,order,cfg,raw,totals,mat):
    shutil.copyfile(ASSET/'mechanics-report.sty',out/'mechanics-report.sty')
    head=(ASSET/'表头.tex').read_text(encoding='utf8')
    inp=(ASSET/'对象.tex').read_text(encoding='utf8')
    doc=[r'\documentclass[11pt,a4paper]{article}',r'\usepackage{mechanics-report}',r'\begin{document}',r'\ReportTitle[矩阵求逆与有限元学习]{矩阵求逆与有限元学习对象的计算表现}{Matrix Inversion and Finite Element Learning Targets}',r'\section{方法介绍}']
    md=['# 矩阵求逆与有限元学习对象','## 方法介绍']
    for i,m in enumerate(order):
        c=cfg[m];formula=equation(c['formula']);link=c['url']
        if i and i%5==0:doc.append(r'\clearpage')
        doc.append(r'\noindent\begin{minipage}{\linewidth}\subsection*{'+tex(m)+r'}\noindent '+tex(c['idea'])+r'\par\centerline{$'+formula+r'$}\Note{\href{'+link.replace('%',r'\%').replace('#',r'\#')+'}{'+tex(c['ref'])+r'}。\enspace '+tex(c['origin']+'。'+c['scope']+'。'+c.get('reason',''))+r'}\end{minipage}\par')
        md.extend([f"### {m}",c['idea'],'$$\n'+formula+'\n$$',f"[{c['ref']}]({link}) · {c['origin']} · {c['scope']} · {totals[m]}/{len(raw[m])} 组达标。"+c.get('reason','')])
    if len(order)>3:doc.append(r'\clearpage')
    else:doc.append(r'\vspace{12bp}')
    doc.append(inp)
    note='每档每类 100 例，时间为毫秒，平均误差为逐例相对弗罗贝尼乌斯范数误差的百分数。每组至少 95 例误差不超过 1% 才达标。前三类同时要求左右残差均不超过 1%。缺测保留空位，同阶五类齐全才计算等权总体均值。'
    note2='传统直接法行保留首轮时间。后续方法各自配对重测，跨设备、跨批次用时仅供参考。各批次基准和精度通过数见统计表。'
    doc.extend([r'\Note{'+tex(note)+'}',r'\Note{'+tex(note2)+'}',r'\clearpage\section{总体表现}'])
    md.extend(['## 统计口径',note,note2,'第三类为四节点四边形单元内部刚度的完整逆。第四类为正号的 $K_{ii}^{-1}K_{ib}$，保留全部边界列。第五类为 $\\Phi(C\\Phi)^{-1}$，其中 $\\Phi=-R(K^{os}_{II})^{-1}K^{os}_{IB}L$。'])
    for k,title in enumerate(['总体',*CATEGORIES],-1):
        if k==0:doc.append(r'\section{分类表现}')
        en=['Overall','General random matrices','Positive definite matrices','Sparse finite element matrices','Full boundary coupling','Oversampled shape functions'][k+1]
        md.extend(['## '+title,'|方法名称|'+'|'.join(str(n)+' 阶 '+t for n in ORDERS for t in ['平均时间','平均误差'])+'|\n|---|'+'---:|'*8+'\n'+'\n'.join('|'+m+'|'+'|'.join(display(v) for v in mat[k,m])+'|' for m in order)])
        for start in range(0,len(order),9):
            block=[r'\noindent\begin{minipage}{\linewidth}\TabCap{'+tex(title)+('（续）' if start else '')+'}{'+en+'}',head]
            for m in order[start:start+9]:
                block.append(tex(m)+' & '+' & '.join(display(x,True) for x in mat[k,m])+r' \\')
            block.extend([r'\bottomrule\end{tabular*}\par}',r'\end{minipage}\par\vspace{9bp}'])
            doc+=block
    doc.append(r'\end{document}')
    (out/'main.tex').write_text('\n'.join(doc),encoding='utf8')
    (out/'报告.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')
    # Prefer local cached packages. Always retain data and editable sources on a TeX failure.
    if shutil.which('tectonic'):cmds=[['tectonic','-C','--keep-logs','main.tex']]
    elif shutil.which('xelatex'):cmds=[['xelatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode','main.tex']]*2
    else:cmds=[]
    if not cmds:print('缺少排版程序，已生成 Markdown 和 LaTeX');return
    for cmd in cmds:
        pr=subprocess.run(cmd,cwd=out,capture_output=True)
        if pr.returncode:
            print('请检查本机 TeX 缓存，复编 main.tex',pr.stderr[-400:].decode(errors='replace'));return
    log=(out/'main.log').read_text(encoding='utf8',errors='replace')
    if any(s in log for s in ['Overfull','Missing character','undefined references']):
        print('有排版警告，请修复后交付');return
    for ext in ('aux','log','out','xdv'):(out/f'main.{ext}').unlink(missing_ok=True)
