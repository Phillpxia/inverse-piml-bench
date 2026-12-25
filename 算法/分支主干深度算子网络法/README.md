# 分支主干深度算子网络法

历史实验，未纳入本轮。既有模型输出指定载荷解场，未核验单位基全列。

## 方法

分支编码材料和载荷，主干编码查询点，内积给出解值。

$$
\hat x(\xi)=\sum_j b_{\theta j}(c,b)\,t_{\theta j}(\xi)
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [16 · Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators](https://www.nature.com/articles/s42256-021-00302-5)

## 测试与复核

- [早期/S3.csv](%E6%97%A9%E6%9C%9F/S3.csv)
