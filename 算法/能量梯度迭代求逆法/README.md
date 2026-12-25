# 能量梯度迭代求逆法

历史实验，未纳入本轮。作者数据生成式已核对，未取得四档对应的作者权重。旧模型为20阶缩减版。

## 方法

学习标量能量，复用历史状态，原实验推断执行五步负梯度。

$$
G_{k+1}=G_k-\nabla_G E_\theta(A,G_k)
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [04 · Learning Iterative Reasoning through Energy Minimization](https://proceedings.mlr.press/v162/du22d/du22d.pdf)
- [作者代码](https://github.com/yilundu/irem_code_release)

## 测试与复核

- [早期/gram.csv](%E6%97%A9%E6%9C%9F/gram.csv)
