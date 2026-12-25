"""从归档或新计时的逐例记录复算六种力学方法的分组均值。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
if len(sys.argv) > 1:
    dest = Path(sys.argv[1])
    files = [dest / f'力学{m}.csv' for m in [5, 9, 17, 33]]
else:
    dest = H
    files = sorted(H.glob('*/逐例结果.csv'))
z = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
assert len(z) == 2400 and z.方法名称.nunique() == 6
assert (z.平均时间毫秒 > 0).all() and np.isfinite(z.select_dtypes('number')).all().all()
assert ((z.相对误差 <= .01) == z.目标误差不超过百分之一).all()
for _, method in z.groupby('方法名称'):
    assert set(method.阶数) == {32, 128, 512, 2048}
    assert method.输出类型.nunique() == 1
    for _, g in method.groupby('阶数'):
        assert sorted(g.样本序号) == list(range(1, 101))
summ = z.groupby(['输出类型', '方法名称', '阶数']).agg(
    样本数=('样本序号', 'size'), 平均时间毫秒=('平均时间毫秒', 'mean'),
    平均相对误差=('相对误差', 'mean'), 目标误差达标数=('目标误差不超过百分之一', 'sum'),
    平均对应刚度误差=('对应刚度误差', 'mean')).reset_index()
summ.to_csv(dest/'力学专项分组统计.csv', encoding='utf-8-sig', index=False)
