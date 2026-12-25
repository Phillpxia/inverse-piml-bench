# 傅里叶神经算子解场预测法

历史实验，未纳入本轮。既有解场模型对应不同网格与边界。

## 方法

局部卷积与截断频域卷积并行，逐层更新空间响应。

$$
v_{\ell+1}=\sigma\{W_\ell v_\ell+\mathcal F^{-1}[R_\ell\mathcal F(v_\ell)]\}
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [17 · Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895)

## 测试与复核

- [早期/S3.csv](%E6%97%A9%E6%9C%9F/S3.csv)
