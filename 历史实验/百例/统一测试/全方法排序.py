from 统计排名 import *
reasons={
 ch:'仅适用对称正定矩阵，本类没有正定保证。',
 po:'所用系数按正定谱区间训练，一般矩阵不满足该条件。',
 rs:'仅适用两端固定的一维杆件三对角刚度矩阵。',
 ro:'仅适用两端固定的一维杆件，需逐单元刚度。',
 '数字序列自回归变换器求逆法':'作者原权重限定为五阶，另测 100 例，52 例通过三项检查。',
 '正弦神经网络共享基展开法':'原有系数网络只接受特定参数族，未取得本类配套基。',
 '本征正交分解核岭回归法':'原有快照基与核系数对应另一参数族。',
 '哈尔小波多尺度逆算子学习法':'既有参数对应标量扩散网格，与本类离散算子不同。',
 '傅里叶频域乘子学习法':'既有权重用于周期边界下的频域乘子。',
 '多尺度图着色探测恢复法':'针对固定算子，未计入每个新矩阵的全部探测成本。',
 '有理激活格林函数学习法':'既有格林核仅对训练时的固定矩阵有效。',
 '能量梯度迭代求逆法':'核对了作者代码，未取得四档权重。旧模型仅支持二十阶。',
 '多级噪声能量扩散求逆法':'未取得对应权重。旧二十阶模型简化了噪声计划。',
 '凸差能量迭代求逆法':'作者算例为二十阶，未取得四档对应权重。',
 '傅里叶神经算子解场预测法':'已有网络预测标量场响应，输入网格与本类不同。',
 '分支主干深度算子网络法':'已有分支只接收原网格材料场及指定载荷。',
 '监督式内部形函数预测法':'输出内部形函数，列数由粗节点自由度决定。',
 '最小势能形函数学习法':'势能训练输出形函数，未覆盖全部单位载荷。',
 '超采样编解码网络基函数预测法':'输出超采样后截取的基函数。',
 '神经网络降阶基与伽辽金投影法':'已有依据为降阶投影，截断秩不足以满足本次残差线。',
 '凝聚刚度矩阵直接学习法':'输出边界凝聚刚度，无法单独确定内部逆。',
 '层次低秩逆矩阵网络法':'可表示满秩逆，尚未取得本场景经核验的实现与权重。',
 '界面特征模态与空间富集法':'输出界面近似空间，不直接输出完整逆。',
 '力学对称等变网络法':'已核对力学等变原理，未取得对应的整逆模型。',
 '本征正交分解与局部自适应基法':'局部低维基不能满足本次完整逆的残差线。'}
reasons.update({'正弦神经网络共享基展开法': '根据逆快照重新训练。', '本征正交分解核岭回归法': '重新计算快照基和核回归系数。', '哈尔小波多尺度逆算子学习法': '重新训练非标准小波域近似。', '傅里叶频域乘子学习法': '正频域乘子限定在对称正定场景。', '层次低秩逆矩阵网络法': '各层近似已计入完整逆输出。', '神经网络降阶基与伽辽金投影法': '采用降阶子空间投影。', '本征正交分解与局部自适应基法': '采用局部基投影。', '界面特征模态与空间富集法': '本次只为二维有限元构造界面，整逆和形函数分别计分。', '监督式内部形函数预测法': '另测二维内部形函数，见力学专项。', '最小势能形函数学习法': '另测二维内部形函数，见力学专项。', '超采样编解码网络基函数预测法': '另测超采样基与对应刚度，见力学专项。', '力学对称等变网络法': '另测正方形对称群下的形函数，见力学专项。', '凝聚刚度矩阵直接学习法': '另测投影到粗节点的凝聚刚度，见力学专项。'})
allmethods=names+[m for m in reasons if m not in names]
assert len(set(allmethods))==30
def full():
    _,raw=analyse()
    out=[]
    for label,weights in scopes.items():
        group=[]; dim=[i for i,w in enumerate(weights) if w>0]
        for m in allmethods:
            num=ok=0;vals=[];spd=0.;incl=set()
            for n in sizes:
                idx=[i for i in dim if (m,i,n) in raw]
                if not idx:vals.extend([None,None]);continue
                incl.update(idx)
                W=sum(weights[i] for i in idx)
                num+=len(idx)
                ok+=sum(raw[m,i,n][2]>=95 for i in idx)
                spd+=sum(weights[i]*np.log(raw[m,i,n][3]) for i in idx)/W
                vals.extend(sum(weights[i]*raw[m,i,n][j] for i in idx)/W for j in (0,1))
            cls=0 if num==ok==len(dim)*4 else 1 if num and ok==num else 2 if num else 3
            speed=np.exp(spd/4) if cls==0 else None
            status=['入围','专项','未过','未测'][cls]
            note=reasons[m] if not num else '、'.join(families[i] for i in sorted(incl))
            if num and m in [mlp,dec]:note+='，仅32阶'
            group.append([label,m,status,num,ok,speed,note,*vals])
        group.sort(key=lambda x: (['入围','专项','未过','未测'].index(x[2]),-(x[5] or 0),-x[4],-x[3]))
        for pos,row in enumerate(group,1):
            if row[2]=='入围':row[2]=str(pos)
            out.append(row)
    df=pd.DataFrame(out,columns=['范围','方法名称','名次或状态','实测组数','达标组数','综合加速比','实测范围或未测原因']+[f'{n}阶{k}' for n in sizes for k in ['平均时间毫秒','平均相对误差']])
    dest=P/'重新计时' if '--fresh' in __import__('sys').argv else P
    df.to_csv(dest/'分类名次.csv',encoding='utf-8-sig',index=False)
    return out
if __name__=='__main__':full()
