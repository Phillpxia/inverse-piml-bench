# 全连接神经网络

逐项五类，共 2000 例次。两种方法共用相同的逐例输入，当前报告按五类和四档分别统计。 四档均按本项目任务重新训练。二阶和十六阶源码核验见作者原版目录。

## 方法

将矩阵输入展平，训练两层全连接网络。稀疏输入保留结构位置。第四类直接预测正号的全边界乘积，第五类由扩展材料场直接预测八列归一化形函数。

$$
\widehat y=W_2\max(0,W_1x+b_1)+b_2
$$

## 代码

- [二阶局部逆复核/附录网络.py](%E4%BA%8C%E9%98%B6%E5%B1%80%E9%83%A8%E9%80%86%E5%A4%8D%E6%A0%B8/%E9%99%84%E5%BD%95%E7%BD%91%E7%BB%9C.py)
- [原版复核.py](%E5%8E%9F%E7%89%88%E5%A4%8D%E6%A0%B8.py)
- [早期/model.py](%E6%97%A9%E6%9C%9F/model.py)
- [百例/统一测试/model.py](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/model.py)
- [网络.py](%E7%BD%91%E7%BB%9C.py)

按本仓库[使用说明](../../README.md)运行。早期与百例版按原路径复原后运行，可保留跨方法依赖及原有的相对导入。模型文件见[权重清单](../../权重清单.json)。

## 论文与来源

- [07 · Rethinking Neural-based Matrix Inversion: Why can’t, and Where can](https://arxiv.org/abs/2506.00642)
- [44 · PIML-OFEM: A New Large-Scale Structural Analysis Method Based on Problem-Independent Machine Learning and Overlapping Finite Element Technique](https://arxiv.org/abs/2607.22019)
- [作者源码与固定版本](https://github.com/yizhidamiaomiao/Neural-based-General-Matrix-Inversion-Why-can-t-and-Where-can/tree/1151152f056b2b22ebd2ee56508eedbce778687b)

## 测试与复核

- [二阶局部逆复核/二阶百例.csv](%E4%BA%8C%E9%98%B6%E5%B1%80%E9%83%A8%E9%80%86%E5%A4%8D%E6%A0%B8/%E4%BA%8C%E9%98%B6%E7%99%BE%E4%BE%8B.csv)
- [作者原版/作者网络核验.csv](%E4%BD%9C%E8%80%85%E5%8E%9F%E7%89%88/%E4%BD%9C%E8%80%85%E7%BD%91%E7%BB%9C%E6%A0%B8%E9%AA%8C.csv)
- [早期/D5.csv](%E6%97%A9%E6%9C%9F/D5.csv)
- [早期/F5x5_11.csv](%E6%97%A9%E6%9C%9F/F5x5_11.csv)
- [早期/F5x5_29.csv](%E6%97%A9%E6%9C%9F/F5x5_29.csv)
- [早期/F5x5_47.csv](%E6%97%A9%E6%9C%9F/F5x5_47.csv)
- [早期/gram.csv](%E6%97%A9%E6%9C%9F/gram.csv)
- [早期/n16_11.csv](%E6%97%A9%E6%9C%9F/n16_11.csv)
- [早期/n16_29.csv](%E6%97%A9%E6%9C%9F/n16_29.csv)
- [早期/n16_47.csv](%E6%97%A9%E6%9C%9F/n16_47.csv)
- [早期/n20_11.csv](%E6%97%A9%E6%9C%9F/n20_11.csv)
- [早期/n20_29.csv](%E6%97%A9%E6%9C%9F/n20_29.csv)
- [早期/n20_47.csv](%E6%97%A9%E6%9C%9F/n20_47.csv)
- [百例/统一测试/逐例结果.csv](%E7%99%BE%E4%BE%8B/%E7%BB%9F%E4%B8%80%E6%B5%8B%E8%AF%95/%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
- [训练与前向核验.csv](%E8%AE%AD%E7%BB%83%E4%B8%8E%E5%89%8D%E5%90%91%E6%A0%B8%E9%AA%8C.csv)
- [逐例结果.csv](%E9%80%90%E4%BE%8B%E7%BB%93%E6%9E%9C.csv)
