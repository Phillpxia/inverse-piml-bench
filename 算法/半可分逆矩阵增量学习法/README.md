# 半可分逆矩阵增量学习法

历史实验，未纳入本轮。1024阶训练，四档杆件测试。另与解析增量同结构比较。

## 方法

学习杆单元的正增量，以双向累加构造半可分因子。

$$
d_i=\exp(\theta_0+\theta_1\log c_i),\quad \hat G_{ij}=u_{\min(i,j)}v_{\max(i,j)}
$$

## 代码

- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)
- [百例/统一测试/model.py](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/model.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [11 · Complexity bounds on neural networks for the solution of structured linear systems of equations](https://arxiv.org/abs/2603.19043)
- [58 · On the Eigenvalues of Some Tridiagonal Matrices](https://www.mat.uc.pt/preprints/ps/p0516.pdf)

## 测试与复核

- [早期/blocks.csv](%E6%97%A9%E6%9C%9F/blocks.csv)
- [早期/results.csv](%E6%97%A9%E6%9C%9F/results.csv)
- [早期/stream.csv](%E6%97%A9%E6%9C%9F/stream.csv)
- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
