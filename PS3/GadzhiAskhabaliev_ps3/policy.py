import torch, torch.nn as nn
import numpy as np

def expert_policy(state):
    # cart gains flipped vs handout; pole gains unchanged
    K = np.array([2.0, 2.0, 12.0, 3.0])
    torque = np.dot(K, state)
    a = 0
    if torque>0:
        a = 1
    return a


class Net_IL(nn.Module):
    def __init__(self, input_dim=4, out_dim=1, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features = input_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features = hidden_dim, out_features= out_dim)
        )

    def forward(self, x):
        return self.net(x)
