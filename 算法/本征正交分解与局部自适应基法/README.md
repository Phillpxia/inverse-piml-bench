# 本征正交分解与局部自适应基法

历史实验，未纳入本轮。按输入特征选择局部快照子空间。计算.py 中的 predict(a, f) 复用历史实验中的共用快照基。旧编号 0 至 3 依次表示一般随机、随机正定、杆件、二维有限元。引用文献用于说明相关理论或实现背景。

## 方法

按矩阵特征聚类，对各簇解快照提取主模态，在线按参数选择局部基。

$$
V_c=\operatorname{SVD}_r(Y_c)_{\rm left},\qquad \hat X=V_{c(p)}q
$$

## 代码

- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [56 · D. Amsallem, M. J. Zahr, C. Farhat. Nonlinear model order reduction based on local reduced-order bases. International Journal for Numerical Methods in Engineering, 92, 2012.](https://doi.org/10.1002/nme.4371)
- [59 · Nonlinear Model Reduction for CFD Problems Using Local Reduced Order Bases](https://mjzahr.github.io/content/papers/washabaugh2012nonlinear.pdf)
第 56 项为期刊论文，第 59 项为另列的相关会议论文。

## 测试与复核

- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
