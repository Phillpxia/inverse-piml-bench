# 接入新算法

在算法子目录中准备以下文件。每个变体用独立中文名称，避免覆盖既有结果。沿用旧方法目录时只新增本轮的文件。训练、适配和验收应能在项目内按说明复现。

- `方法.json` 填写技术来源、公式、实际范围和冻结权重的相对路径。groups 的键为字符串 0 至 4，值为适用的阶数列表。未覆盖全部 20 组时写 reason。
- `适配.py` 及模型代码。检查第三方代码来源及调用行为后再执行。
- `README.md` 说明实现原理、输入输出、来源、训练验证、命令、权重和改编项。附 `论文.md`，注明作者、题目、版本、DOI 或公开链接。本机有全文可按权限归档。
- `逐例结果.csv`、`同批基准.csv` 和 `完成.json` 由 run 写入。中断按方法代码、配置、声明权重和参考生成环境续算。更新旧方法用新名称或独立副本。

## 示例元数据

```json
{
  "name": "对角近似法",
  "idea": "保留主对角并对其逐项取倒数。",
  "formula": "D=\\operatorname{diag}(A),\\quad G=D^{-1}",
  "ref": "Netlib, Templates for the Solution of Linear Systems",
  "url": "https://www.netlib.org/templates/templates.pdf",
  "origin": "独立实现",
  "scope": "对称正定矩阵",
  "groups": {"1":[32,128,512,2048],"2":[32,128,512,2048]},
  "reason": "本例只验证正定矩阵的对角近似",
  "weights": []
}
```

公式写成单行 LaTeX 数学内容，省略美元符号。用简明的数学命令。不要把外部论文中的排版指令直接复制到公式字段。

## 函数约定

`prepare(k,n,folder)` 在计时外严格装载对应权重，返回可调用对象。该对象接收只读字典，输出二维 NumPy float64 数组。在线变换、解码、完整输出及必要后处理均在此函数返回的对象内部执行。不能缓存或复用上一次求解结果。基于 PyTorch 时须在 CPU 推断并关闭梯度。输入不含参考解。

|编号|字典字段|
|---|---|
|0、1|a 为稠密方阵|
|2|a 为内部刚度的 CSR 数组|
|3|a 为内部刚度的 CSR 数组，b 为原始耦合块|
|4|e 为扩展域二维材料场，a、b 为扩展域稀疏内部与耦合块，L 为外边界插值，idx 为目标节点自由度，corners 为目标角点行号|

`verify(k,n,data,out)` 只在额外独立样本上调用。给出与另一实现、解析算例或不变量的差值及容差。不要用输出与自身的比较，也不要用近似精度代替实现核验。每一组必须包含实际检查。

```python
import numpy as np

def prepare(k, n, folder):
    def predict(data):
        return np.diag(1.0 / data["a"].diagonal())
    return predict

def verify(k, n, data, out):
    d = data["a"].diagonal()
    delta = float(np.linalg.norm(d[:, None] * out - np.eye(n)) / np.sqrt(n))
    return {"test": "对角矩阵乘积恒等式", "difference": delta,
            "tolerance": 1e-12, "passed": delta < 1e-12}
```

先对适用每类的最小阶数试算两例。完成后逐组跑满 100 例。非有限值、错误形状、错误样本数或核验失败必须排查，禁止删除失败样本凑足百例。低精度但实现正确的结果应照实纳入。
