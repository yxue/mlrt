import torch
from torch import nn, Tensor
from torch.nn import functional as F


class Trainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer):
        self.model = model
        self.optimizer = optimizer

    def train_step(self, x: Tensor, y: Tensor) -> float:
        self.model.train()
        self.optimizer.zero_grad()

        # x (B, T)
        # q (B, T, vocab_size)
        # p (B, T)
        q = F.log_softmax(self.model(x), dim=-1)
        log_probs = torch.gather(q, -1, y.unsqueeze(-1))
        loss = -log_probs.mean()

        loss.backward()
        self.optimizer.step()

        return loss.item()
