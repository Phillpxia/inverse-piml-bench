import torch
def predict(a):
    return torch.cholesky_inverse(torch.linalg.cholesky(a))
