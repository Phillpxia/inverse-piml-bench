# 解析前后缀累加法

历史实验，未纳入本轮。仅用于历史对照。新报告按任务调用统一的传统直接法。引用文献用于说明相关理论或实现背景。

## 方法

只适用于两端固定的一维杆链。对单元柔度取双向累加，按行列恢复逆矩阵。

$$
d_k=1/k_k,\quad G_{ij}=\frac{(\sum_{a=1}^{\min(i,j)}d_a)(\sum_{b=\max(i,j)+1}^{n+1}d_b)}{\sum_{a=1}^{n+1}d_a}
$$

## 代码

- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [58 · On the Eigenvalues of Some Tridiagonal Matrices](https://www.mat.uc.pt/preprints/ps/p0516.pdf)

## 测试与复核

- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
