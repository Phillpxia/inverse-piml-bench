# 多级噪声能量扩散求逆法

历史实验，未纳入本轮。作者数据生成式已核对，未取得四档对应的作者权重。旧模型的噪声计划有改动。

## 方法

以加噪目标训练条件能量，按十级噪声共更新四十步。

$$
G_{k+1}=G_k-\tfrac12\nabla_G E_\theta(A,G_k,\sigma_k)
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [05 · Learning Iterative Reasoning through Energy Diffusion](https://energy-based-model.github.io/ired/ired.pdf)
- [作者代码](https://github.com/yilundu/ired_code_release)

## 测试与复核

- [早期/gram.csv](%E6%97%A9%E6%9C%9F/gram.csv)
