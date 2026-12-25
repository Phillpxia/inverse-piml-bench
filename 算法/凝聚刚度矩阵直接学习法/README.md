# 凝聚刚度矩阵直接学习法

历史实验，未纳入本轮。已按每档100例测试凝聚刚度。具体公式和与论文的差异见报告。

## 方法

以静力凝聚得到的边界刚度为监督目标，直接预测低阶矩阵。

$$
\hat K_c=F_\theta(p),\qquad K_c=K_{bb}-K_{bi}K_{ii}^{-1}K_{ib}
$$

## 代码

- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [42 · A Problem-Independent Machine Learning (PIML) enhanced substructure-based approach for large-scale structural analysis and topology optimization of linear elastic structures](https://doi.org/10.1016/j.eml.2023.102041)
- [45 · Convergence and error analysis of problem-independent machine learning (PIML) with linear completeness](https://arxiv.org/abs/2611.32293)

## 测试与复核

- [百例/力学专项/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E5%8A%9B%E5%AD%A6%E4%B8%93%E9%A1%B9/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
