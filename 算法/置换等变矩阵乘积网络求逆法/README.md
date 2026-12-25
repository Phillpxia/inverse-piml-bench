# 置换等变矩阵乘积网络求逆法

历史实验，未纳入本轮。16阶训练参数，四种矩阵均作跨阶外推。另校验2048阶分块等价性。

## 方法

组合矩阵通道乘积、转置及行列均值，共享逐元更新。

$$
F_\theta(PAP^\top)=P F_\theta(A)P^\top,\quad P\ \text{为置换矩阵}
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)
- [百例/统一测试/model.py](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [10 · A theoretical analysis on the resolution of parametric PDEs via Neural Networks designed with Strassen algorithm](https://arxiv.org/abs/2501.06539)

## 测试与复核

- [早期/gram.csv](%E6%97%A9%E6%9C%9F/gram.csv)
- [早期/n16_11.csv](%E6%97%A9%E6%9C%9F/n16_11.csv)
- [早期/n16_29.csv](%E6%97%A9%E6%9C%9F/n16_29.csv)
- [早期/n16_47.csv](%E6%97%A9%E6%9C%9F/n16_47.csv)
- [早期/n20_11.csv](%E6%97%A9%E6%9C%9F/n20_11.csv)
- [早期/n20_29.csv](%E6%97%A9%E6%9C%9F/n20_29.csv)
- [早期/n20_47.csv](%E6%97%A9%E6%9C%9F/n20_47.csv)
- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
