# 正弦神经网络共享基展开法

历史实验，未纳入本轮。固定十维快照空间及配点探针残差。计算.py 中的 predict(a, f) 复用历史实验中的共用快照基。旧编号 0 至 3 依次表示一般随机、随机正定、杆件、二维有限元。

## 方法

从参数预测共享基的系数。补测采用中心化的逆快照。

$$
\hat G(p)=\bar G+\sum_j\phi_j(p) C_j,\qquad \hat x(p)=\sum_j\phi_j(p)y_j
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)
- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [08 · NeuMatC: A General Neural Framework for Fast Parametric Matrix Operation](https://arxiv.org/abs/2511.22934)

## 测试与复核

- [早期/P1_128.csv](%E6%97%A9%E6%9C%9F/P1_128.csv)
- [早期/P1_256.csv](%E6%97%A9%E6%9C%9F/P1_256.csv)
- [早期/P1_64.csv](%E6%97%A9%E6%9C%9F/P1_64.csv)
- [早期/P1_large.csv](%E6%97%A9%E6%9C%9F/P1_large.csv)
- [早期/S4_100000.csv](%E6%97%A9%E6%9C%9F/S4_100000.csv)
- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
