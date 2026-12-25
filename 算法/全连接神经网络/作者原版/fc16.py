# MIT © yizhidamiaomiao 2024. Unmodified BaseModel from:
# matrix_16/layer_2_dataset.ipynb @ 1151152f056b2b22ebd2ee56508eedbce778687b
import torch.nn as nn
import torch.nn.functional as F
class BaseModel(nn.Module):
    def __init__(self):
        super(BaseModel, self).__init__()
        self.fc1 = nn.Linear(256,2048)
        self.fc3 = nn.Linear(2048, 256)
        
    def forward(self, x):
        x = x.view(-1, 256)   # reshape Variable
        x = F.relu(self.fc1(x))
#         x = F.dropout(x, 0.1)
        x = self.fc3(x)
        return x
