# 数字序列自回归变换器求逆法

历史实验，未纳入本轮。原始检查点只支持5阶。单列100例，保留无效解码。 作者版的 LICENSE 与源码保存在五阶原版。

## 方法

将矩阵元素编码为数字词元，自回归预测符号、尾数和指数。

$$
P(y\mid A)=\prod_t P_\theta(y_t\mid A,y_{<t})
$$

## 代码

- [五阶原版/五阶原版核对.py](%E4%BA%94%E9%98%B6%E5%8E%9F%E7%89%88/%E4%BA%94%E9%98%B6%E5%8E%9F%E7%89%88%E6%A0%B8%E5%AF%B9.py)
- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [02 · Linear algebra with transformers](https://arxiv.org/abs/2112.01898)
- [03 · What is my math transformer doing? – Three results on interpretability and generalization](https://arxiv.org/abs/2211.00170)
- [LAWT 原始仓库](https://github.com/facebookresearch/LAWT/tree/50bba0451c605b7112f914e827961300ad10b170) · [原作者权重](https://dl.fbaipublicfiles.com/LAWT/inverse.tar.gz) · [许可](五阶原版/LICENSE)

## 测试与复核

- [五阶原版/五阶原版百例.csv](%E4%BA%94%E9%98%B6%E5%8E%9F%E7%89%88/%E4%BA%94%E9%98%B6%E5%8E%9F%E7%89%88%E7%99%BE%E4%BE%8B.csv)
- [早期/results.csv](%E6%97%A9%E6%9C%9F/results.csv)
