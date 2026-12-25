# 切比雪夫矩阵多项式学习法

历史实验，未纳入本轮。共享128次拟合系数，适用三种正定矩阵，独立核验分块递推。

## 方法

用探针拟合多项式系数，在缩放后的正定矩阵上递推。

$$
\hat X=s^{-1}\sum_{j=0}^{d}c_jT_j(2A/s-I)B,\quad s=\|A\|_\infty
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)
- [百例/统一测试/model.py](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [11 · Complexity bounds on neural networks for the solution of structured linear systems of equations](https://arxiv.org/abs/2603.19043)

## 测试与复核

- [早期/dense.csv](%E6%97%A9%E6%9C%9F/dense.csv)
- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
