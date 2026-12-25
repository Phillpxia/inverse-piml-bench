# 层次低秩逆矩阵网络法

历史实验，未纳入本轮。近场稠密、远场层次低秩，预测组合系数。计算.py 中的 predict(a, f) 复用历史实验中的共用快照基。旧编号 0 至 3 依次表示一般随机、随机正定、杆件、二维有限元。引用文献用于说明相关理论或实现背景。

## 方法

分层表示逆矩阵，近场保留稠密块，远场学习低秩因子。

$$
\hat G_{IJ}=U_{IJ}(p)V_{IJ}(p)^\top,\quad \operatorname{rank}(\hat G_{IJ})\le r_{IJ}
$$

## 代码

- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [13 · Sparse Recovery of Elliptic Solvers from Matrix-Vector Products](https://arxiv.org/abs/2110.05351)
- [51 · Y. Fan et al. A multiscale neural network based on hierarchical matrices. Multiscale Modeling & Simulation, 17(4), 2019.](https://doi.org/10.1137/18M1203602)

## 测试与复核

- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
