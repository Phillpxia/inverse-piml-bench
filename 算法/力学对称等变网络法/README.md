# 力学对称等变网络法

历史实验，未纳入本轮。已按每档100例测试内部形函数。具体公式和与论文的差异见报告。 对称变换与监督式内部形函数预测法共用权重。引用文献用于说明相关理论或实现背景。

## 方法

在对称变换下约束形函数的变换律，用群平均构造等变输出。

$$
\hat H(gp)=D_i(g)\,\hat H(p)\,D_b(g)^{-1}
$$

## 代码

- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [45 · Convergence and error analysis of problem-independent machine learning (PIML) with linear completeness](https://arxiv.org/abs/2611.32293)
- [53 · R. Patel, C. Safta, R. E. Jones. Equivariant graph convolutional neural networks for the representation of homogenized anisotropic microstructural mechanical response. Computer Methods in Applied Mechanics and Engineering, 432, 117334, 2024.](https://doi.org/10.1016/j.cma.2024.117334)

## 测试与复核

- [百例/力学专项/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E5%8A%9B%E5%AD%A6%E4%B8%93%E9%A1%B9/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
