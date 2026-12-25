# 凸差能量迭代求逆法

历史实验，未纳入本轮。作者入口为20阶，仓库中的检查点目录没有可用于四档的参数。未沿用旧缩减模型。

## 方法

以正二次项减去凸折线项，利用激活集合显式更新。

$$
z_{k+1}=\rho^{-1}\{\xi+W^\top[\alpha\odot\mathbf 1_{Wz_k+b>0}]\},\quad \rho>0
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [06 · A Difference-of-Convex Functions Approach to Energy-Based Iterative Reasoning](https://proceedings.neurips.cc/paper_files/paper/2025/file/2842e92ac08a1e05aad9a90ff5255751-Paper-Conference.pdf)
- [作者代码](https://github.com/DanielTschernutter/DCAReasoner)

## 测试与复核

- [早期/gram.csv](%E6%97%A9%E6%9C%9F/gram.csv)
