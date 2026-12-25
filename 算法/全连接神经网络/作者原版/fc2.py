# MIT © yizhidamiaomiao 2024. Unmodified BaseModel from:
# matrix_2_dataset/layer_2_dataset2_small.ipynb @ 1151152f056b2b22ebd2ee56508eedbce778687b
import torch.nn as nn
import torch.nn.functional as F
class BaseModel(nn.Module):
    def __init__(self):
        super(BaseModel, self).__init__()
        self.fc1 = nn.Linear(4,8)
        self.fc3 = nn.Linear(8, 4)
        
    def forward(self, x):
        x = x.view(-1, 4)   # reshape Variable
        x = F.relu(self.fc1(x))
#         x = F.dropout(x, 0.1)
        x = self.fc3(x)
        return x
