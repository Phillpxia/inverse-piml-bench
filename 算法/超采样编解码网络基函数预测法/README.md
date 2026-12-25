# 超采样编解码网络基函数预测法

历史实验，未纳入本轮。已按每档100例测试超采样基。具体公式和与论文的差异见报告。

## 方法

在扩展材料块预测局部基，截取中心区域后作角点归一化。

$$
\hat\Phi=\Phi T^{-1},\qquad T=\Phi[\text{角点自由度},:]
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [44 · PIML-OFEM: A New Large-Scale Structural Analysis Method Based on Problem-Independent Machine Learning and Overlapping Finite Element Technique](https://arxiv.org/abs/2607.22019)

## 测试与复核

- [早期/oversampling.csv](%E6%97%A9%E6%9C%9F/oversampling.csv)
- [百例/力学专项/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E5%8A%9B%E5%AD%A6%E4%B8%93%E9%A1%B9/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
