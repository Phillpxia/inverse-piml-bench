# 传统直接法

逐项五类，共 2000 例次。两种方法共用相同的逐例输入，当前报告按五类和四档分别统计。引用文献用于说明相关理论或实现背景。

## 方法

当前基准。稠密矩阵作直接分解，有限元矩阵作稀疏分解。第四类一次求解全部边界列，第五类按郭等的定义截取扩展域解并作角点归一化。

$$
AX=B,\quad X=A^{-1}B
$$

## 代码

- [求解.py](%E6%B1%82%E8%A7%A3.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [44 · PIML-OFEM: A New Large-Scale Structural Analysis Method Based on Problem-Independent Machine Learning and Overlapping Finite Element Technique](https://arxiv.org/abs/2607.22019)
- [57 · LU, QR and Cholesky Factorizations using Vector Capabilities of GPUs](https://www.netlib.org/lapack/lawnspdf/lawn202.pdf)

## 测试与复核

- [超采样参考解复核.csv](%E8%B6%85%E9%87%87%E6%A0%B7%E5%8F%82%E8%80%83%E8%A7%A3%E5%A4%8D%E6%A0%B8.csv)
- [逐例结果.csv](%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
