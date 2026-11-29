import torch
from torch import nn, Tensor


class FeedForward(nn.Module):
    def __init__(self, h_d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(h_d, 4 * h_d), nn.GELU(), nn.Linear(4 * h_d, h_d)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
