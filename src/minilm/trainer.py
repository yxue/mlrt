import torch
from torch import nn, Tensor
from torch.nn import functional as F


class Trainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, device):
        self.model = model
        self.optimizer = optimizer
        self.device = device

    def train_step(self, x: Tensor, y: Tensor) -> float:
        x = x.to(self.device)
        y = y.to(self.device)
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

    def evaluate(self, loader) -> float:
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode():
                loss = 0.0
                total_tokens = 0.0
                for x, y in loader:
                    x = x.to(self.device)
                    y = y.to(self.device)
                    q = F.log_softmax(self.model(x), dim=-1)
                    log_probs = torch.gather(q, -1, y.unsqueeze(-1))
                    loss += -log_probs.sum().item()
                    total_tokens += y.numel()
        finally:
            self.model.train(was_training)
        return loss / total_tokens
