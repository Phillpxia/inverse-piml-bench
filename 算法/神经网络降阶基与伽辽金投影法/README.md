# 神经网络降阶基与伽辽金投影法

历史实验，未纳入本轮。神经网络混合四个局部基，投影全部单位载荷。计算.py 中的 predict(a, f) 复用历史实验中的共用快照基。旧编号 0 至 3 依次表示一般随机、随机正定、杆件、二维有限元。引用文献用于说明相关理论或实现背景。

## 方法

由参数预测解空间基 $V$，在子空间内求解并重构。

$$
V=V_\theta(p),\qquad \hat X=V(V^\top A V)^{-1}V^\top B
$$

## 代码

- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [50 · X. Zhang, L. Jiang. Convolutional neural network based reduced order modeling for multiscale problems. Journal of Computational Physics, 524, 113710, 2025.](https://doi.org/10.1016/j.jcp.2024.113710)

## 测试与复核

- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
