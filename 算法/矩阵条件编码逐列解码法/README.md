# 矩阵条件编码逐列解码法

历史实验，未纳入本轮。原32阶权重，以单位矩阵为全部右端，核对整批与逐列解码。四类均未达标。

## 方法

矩阵只编码一次，各载荷列共用同一个非线性解码器。

$$
q=E_\theta(A),\qquad \hat x_j=D_\theta(q,b_j)
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)
- [百例/统一测试/model.py](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [16 · Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators](https://www.nature.com/articles/s42256-021-00302-5)

## 测试与复核

- [早期/F5x5_11.csv](%E6%97%A9%E6%9C%9F/F5x5_11.csv)
- [早期/F5x5_29.csv](%E6%97%A9%E6%9C%9F/F5x5_29.csv)
- [早期/F5x5_47.csv](%E6%97%A9%E6%9C%9F/F5x5_47.csv)
- [早期/n16_11.csv](%E6%97%A9%E6%9C%9F/n16_11.csv)
- [早期/n16_29.csv](%E6%97%A9%E6%9C%9F/n16_29.csv)
- [早期/n16_47.csv](%E6%97%A9%E6%9C%9F/n16_47.csv)
- [早期/n20_11.csv](%E6%97%A9%E6%9C%9F/n20_11.csv)
- [早期/n20_29.csv](%E6%97%A9%E6%9C%9F/n20_29.csv)
- [早期/n20_47.csv](%E6%97%A9%E6%9C%9F/n20_47.csv)
- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
