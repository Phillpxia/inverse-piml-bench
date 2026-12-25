# 界面特征模态与空间富集法

历史实验，未纳入本轮。传递特征模态加刚体迹，另测内部形函数。

## 方法

取传递算子 $T$ 的主导左奇异向量，以刚体迹富集界面空间。

$$
TT^*\psi_j=\lambda_j\psi_j,\qquad V_\Gamma=[\psi_1,\ldots,\psi_r,W]
$$

## 代码

- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [52 · K. Smetana, A. T. Patera. Optimal local approximation spaces for component-based static condensation procedures. SIAM Journal on Scientific Computing, 38(5), 2016.](https://doi.org/10.1137/15M1009603)

## 测试与复核

- [百例/力学专项/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E5%8A%9B%E5%AD%A6%E4%B8%93%E9%A1%B9/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
