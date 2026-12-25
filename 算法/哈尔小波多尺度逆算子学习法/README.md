# 哈尔小波多尺度逆算子学习法

历史实验，未纳入本轮。非标准哈尔变换和三条细节带。计算.py 中的 predict(a, f) 复用历史实验中的共用快照基。旧编号 0 至 3 依次表示一般随机、随机正定、杆件、二维有限元。

## 方法

由矩阵特征预测小波域稀疏耦合，再逆变换到物理空间。

$$
\hat X=W^\top S_\theta(c)WB,\quad W^\top W=I
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)
- [计算.py](%E8%AE%A1%E7%AE%97.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [14 · Meta-learning pseudo-differential operators with deep neural networks](https://web.stanford.edu/~lexing/meta.pdf)

## 测试与复核

- [早期/S3.csv](%E6%97%A9%E6%9C%9F/S3.csv)
- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
