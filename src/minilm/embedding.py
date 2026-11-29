from torch import nn, Tensor
import torch


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, h_d: int):
        super().__init__()
        self.table = nn.Embedding(vocab_size, h_d)

    def forward(self, token_id: Tensor) -> Tensor:
        return self.table(token_id)


class PositionEmbedding(nn.Module):
    def __init__(self, max_length: int, h_d: int):
        super().__init__()
        self.table = nn.Embedding(max_length, h_d)
        self.max_length = max_length

    def forward(self, x: Tensor) -> Tensor:
        _, T, _ = x.shape
        if T > self.max_length:
            raise ValueError("exceed max length")
        positions = torch.arange(T, device=x.device)
        return x + self.table(positions)
