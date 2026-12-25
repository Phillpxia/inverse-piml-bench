# 平方根分解求逆法

历史实验，未纳入本轮。仅用于历史对照。新报告按任务调用统一的传统直接法。引用文献用于说明相关理论或实现背景。

## 方法

对称正定矩阵先作平方根分解，再进行两次三角求解。

$$
A=LL^\top,\quad G=L^{-\top}L^{-1}
$$

## 代码

- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [57 · LU, QR and Cholesky Factorizations using Vector Capabilities of GPUs](https://www.netlib.org/lapack/lawnspdf/lawn202.pdf)

## 测试与复核

- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
