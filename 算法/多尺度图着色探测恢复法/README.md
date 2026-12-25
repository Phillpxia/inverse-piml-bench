# 多尺度图着色探测恢复法

历史实验，未纳入本轮。固定算子，需对每个新矩阵另计求解器查询与恢复代价。 早期实现及结果在下方。固定算子测试的代价和每次输入一个新矩阵的代价分开处理。

## 方法

固定矩阵，对小波基着色并分组探测，恢复稀疏块。

$$
Y=WA^{-1}W^\top Z,\quad \hat S_{ij}=Y_{i,\mathrm{color}(j)}\ \text{（保留项）}
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [13 · Sparse Recovery of Elliptic Solvers from Matrix-Vector Products](https://arxiv.org/abs/2110.05351)

## 测试与复核

- [早期/fixed.csv](%E6%97%A9%E6%9C%9F/fixed.csv)
