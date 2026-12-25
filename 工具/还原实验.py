"""还原历史脚本的原始相对导入和文件名，不改算法目录。"""
from pathlib import Path
import csv,shutil,argparse
base=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['早期','百例','逐项'])
    ap.add_argument('dest',type=Path,help='新目录')
    ap.add_argument('--code-only',action='store_true',help='只还原代码文献和统计，跳过外置权重')
    args=ap.parse_args()
    out=args.dest.resolve()
    if out.exists():raise FileExistsError(out)
    jobs=[]
    with (base/'历史实验/原路径.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['批次']!=args.stage or (args.code_only and int(row['需还原权重'])):continue
            src=(base/row['库内路径']).resolve();dst=(out/row['原路径']).resolve()
            if base not in src.parents or out not in dst.parents:raise ValueError(row)
            if not src.is_file():raise FileNotFoundError('先运行还原权重.py 或选用 --code-only。缺少 '+str(src))
            jobs.append((src,dst))
    out.mkdir(parents=True)
    for src,dst in jobs:
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    print(len(jobs),'个文件已还原到',out)
if __name__=='__main__':main()
