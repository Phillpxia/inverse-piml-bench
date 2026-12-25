# 最小势能形函数学习法

历史实验，未纳入本轮。已按每档100例测试内部形函数。具体公式和与论文的差异见报告。

## 方法

由材料分支和坐标主干预测形函数，以内部势能训练。

$$
\min_\theta\operatorname{tr}(\tfrac12\hat H^\top K_{ii}\hat H-\hat H^\top B),\quad B=-K_{ib}L
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [43 · A mechanics-based data-free Problem Independent Machine Learning (PIML) model for large-scale structural analysis and design optimization](https://doi.org/10.1016/j.jmps.2024.105893)
- [45 · Convergence and error analysis of problem-independent machine learning (PIML) with linear completeness](https://arxiv.org/abs/2611.32293)

## 测试与复核

- [早期/F10x10_11.csv](%E6%97%A9%E6%9C%9F/F10x10_11.csv)
- [早期/F10x10_29.csv](%E6%97%A9%E6%9C%9F/F10x10_29.csv)
- [早期/F10x10_47.csv](%E6%97%A9%E6%9C%9F/F10x10_47.csv)
- [早期/F5x5_11.csv](%E6%97%A9%E6%9C%9F/F5x5_11.csv)
- [早期/F5x5_29.csv](%E6%97%A9%E6%9C%9F/F5x5_29.csv)
- [早期/F5x5_47.csv](%E6%97%A9%E6%9C%9F/F5x5_47.csv)
- [早期/F5x5x5_11.csv](%E6%97%A9%E6%9C%9F/F5x5x5_11.csv)
- [早期/F5x5x5_29.csv](%E6%97%A9%E6%9C%9F/F5x5x5_29.csv)
- [早期/F5x5x5_47.csv](%E6%97%A9%E6%9C%9F/F5x5x5_47.csv)
- [百例/力学专项/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E5%8A%9B%E5%AD%A6%E4%B8%93%E9%A1%B9/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
