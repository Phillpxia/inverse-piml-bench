# 牛顿舒尔茨展开网络求逆法

历史实验，未纳入本轮。经典迭代加分组松弛，按类别独立离线拟合。已核验谱迭代，不代表某篇论文原权重。引用文献用于说明相关理论或实现背景。

## 方法

学习初值尺度与分层松弛参数。取 $\alpha_j=1$ 即经典迭代。

$$
G_{j+1}=G_j\big[(1+\alpha_j)I-\alpha_j A G_j\big]
$$

## 代码

- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [54 · G. Schulz. Iterative Berechnung der reziproken Matrix. Zeitschrift für Angewandte Mathematik und Mechanik, 13, 57–59, 1933.](https://doi.org/10.1002/zamm.19330130111)
- [55 · V. Monga, Y. Li, Y. C. Eldar. Algorithm unrolling: Interpretable, efficient deep learning for signal and image processing. IEEE Signal Processing Magazine, 38(2), 2021.](https://doi.org/10.1109/MSP.2020.3016905)

## 测试与复核

- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
