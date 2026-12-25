# 有理激活格林函数学习法

历史实验，未纳入本轮。固定算子格林核不可直接用于本批新矩阵。 早期实现及结果在下方。固定算子测试的代价和每次输入一个新矩阵的代价分开处理。

## 方法

用有理激活网络学习固定矩阵的离散格林核。

$$
\hat x_i=\sum_j g_\theta(x_i,x_j,\|x_i-x_j\|)\,b_j
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [15 · Data-driven discovery of Green’s functions with human-understandable deep learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC8940897/)

## 测试与复核

- [早期/fixed.csv](%E6%97%A9%E6%9C%9F/fixed.csv)
