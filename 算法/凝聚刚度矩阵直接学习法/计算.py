"""百例版凝聚刚度网络。使用归档模型类，固定任务序号为 2。"""
import sys
from pathlib import Path
import torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'历史实验/百例/力学专项'))
from 模型 import Model,Grid
def load(m):
    model=Model(Grid(m,m),2)
    d=torch.load(D/'百例/力学专项'/f'{m}.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(d['state'],strict=True)
    return model.double().eval()
