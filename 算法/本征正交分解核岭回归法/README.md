# 本征正交分解核岭回归法

历史实验，未纳入本轮。高斯核与十维中心化快照基。计算.py 中的 predict(a, f) 复用历史实验中的共用快照基。旧编号 0 至 3 依次表示一般随机、随机正定、杆件、二维有限元。

## 方法

对训练快照作本征正交分解，用核岭回归预测基系数。

$$
\hat y(p)=\bar y+V Z^\top(K+\lambda I)^{-1}k(p)
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)
- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [08 · NeuMatC: A General Neural Framework for Fast Parametric Matrix Operation](https://arxiv.org/abs/2511.22934)
- [18 · Kernel Methods are Competitive for Operator Learning](https://arxiv.org/abs/2304.13202)

## 测试与复核

- [早期/audit_100000.csv](%E6%97%A9%E6%9C%9F/audit_100000.csv)
- [早期/audit_128.csv](%E6%97%A9%E6%9C%9F/audit_128.csv)
- [早期/audit_256.csv](%E6%97%A9%E6%9C%9F/audit_256.csv)
- [早期/audit_64.csv](%E6%97%A9%E6%9C%9F/audit_64.csv)
- [早期/P1_128.csv](%E6%97%A9%E6%9C%9F/P1_128.csv)
- [早期/P1_256.csv](%E6%97%A9%E6%9C%9F/P1_256.csv)
- [早期/P1_64.csv](%E6%97%A9%E6%9C%9F/P1_64.csv)
- [早期/P1_large.csv](%E6%97%A9%E6%9C%9F/P1_large.csv)
- [早期/S4_100000.csv](%E6%97%A9%E6%9C%9F/S4_100000.csv)
- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
