"""核对逐例记录，生成百例分组表和六组综合名次。"""
from pathlib import Path
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
families=['一般随机矩阵','随机对称正定矩阵','一维杆件有限元矩阵','二维非均质材料有限元矩阵']
sizes=[32,128,512,2048]
lu,ns,eq,ch,po,rs,ro,mlp=names=['带主元上下三角分解法','牛顿舒尔茨展开网络求逆法','置换等变矩阵乘积网络求逆法','平方根分解求逆法','切比雪夫矩阵多项式学习法','解析前后缀累加法','半可分逆矩阵增量学习法','全连接神经网络直接求逆法']
dec='矩阵条件编码逐列解码法'
names.append(dec)
new=['正弦神经网络共享基展开法','本征正交分解核岭回归法','哈尔小波多尺度逆算子学习法','傅里叶频域乘子学习法','层次低秩逆矩阵网络法','神经网络降阶基与伽辽金投影法','本征正交分解与局部自适应基法','界面特征模态与空间富集法']
names.extend(new)
scopes={'总体':[1/6,1/6,1/3,1/3],'随机矩阵':[.5,.5,0,0],**{f:w for f,w in zip(families,np.eye(4))}}
def analyse():
    import sys
    fresh='--fresh' in sys.argv
    files=[P/'重新计时'/f'{f}_{n}.csv' for f in families for n in sizes] if fresh else [P/m/'逐例结果.csv' for m in names]
    if fresh:
        files.extend(P/'补测计时'/f'{f}_{n}.csv' for f in families for n in sizes)
        files.extend(P/'补测计时'/f'界面{m}.csv' for m in [5,9,17,33])
    dest=P/'重新计时' if fresh else P
    data=pd.concat([pd.read_csv(path,float_precision='round_trip') for path in files],ignore_index=True)
    data=data[data.方法名称!='补测计时对照']
    assert len(data)==20000 and np.isfinite(data.select_dtypes('number')).all().all() and (data.平均时间毫秒>0).all()
    assert ((data[['相对误差','左残差','右残差']].max(axis=1)<=.01)==data.通过).all()
    rows=[]; raw={}
    for f,F in enumerate(families):
        for n,r in zip(sizes,[5,3,2,1]):
            case=data[(data.类别==F)&(data.阶数==n)]
            assert (case.重复次数==r).all()
            methods=[lu,ns,eq]+([ch,po] if f else [])+([rs,ro] if f==2 else [])+([mlp,dec] if n==32 else [])
            methods.extend(m for j,m in enumerate(new) if (j!=3 or f>0) and (j!=7 or f==3))
            assert set(methods)==set(case.方法名称)
            ref=case[case.方法名称==lu].平均时间毫秒.mean()
            for method in methods:
                g=case[case.方法名称==method]
                assert sorted(g.样本序号.tolist())==list(range(1,101))
                tm,err,ok=g.平均时间毫秒.mean(),g.相对误差.mean(),int(g.通过.sum())
                raw[method,f,n]=tm,err,ok,ref/tm
                rows.append([F,n,method,len(g),tm,err,ok,'通过' if ok>=95 else '未通过',ref/tm if ok>=95 else None,
                             g.左残差.mean(),g.右残差.mean(),g.相对误差.max(),g.左残差.max(),g.右残差.max(),r])
    grouped=pd.DataFrame(rows,columns=['矩阵类别','阶数','方法名称','样本数','平均时间毫秒','平均相对误差','通过数','准入','相对基准加速比','平均左残差','平均右残差','最大相对误差','最大左残差','最大右残差','单例计时次数'])
    grouped['场景名次']=grouped.groupby(['矩阵类别','阶数'])['相对基准加速比'].rank(ascending=False,method='min').astype('Int64')
    grouped.to_csv(dest/'百例分组统计.csv',index=False,encoding='utf-8-sig')
    return None,raw
