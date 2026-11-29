import torch
from torch import nn, Tensor


class Attention(nn.Module):
    def __init__(self, h_d: int) -> None:
        super().__init__()
        self.wq = nn.Linear(h_d, h_d)
        self.wk = nn.Linear(h_d, h_d)
        self.wv = nn.Linear(h_d, h_d)
        self.h_d = h_d

    def forward(self, x: Tensor) -> Tensor:
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)
        score = torch.softmax(q @ k.transpose(-1, -2) / self.h_d**0.5, dim=-1)
        return score @ v


class CausalAttention(nn.Module):
    def __init__(self, h_d: int):
        super().__init__()
        self.wq = nn.Linear(h_d, h_d)
        self.wk = nn.Linear(h_d, h_d)
        self.wv = nn.Linear(h_d, h_d)
        self.h_d = h_d

    def forward(self, x: Tensor) -> Tensor:
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)
        _, T, _ = q.shape
        # score (B, T, T)
        score = q @ k.transpose(-1, -2) / self.h_d**0.5
        mask = torch.triu(
            torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1
        )

        score = torch.softmax(torch.masked_fill(score, mask, -torch.inf), dim=-1)
        return score @ v


class MultiHeadCausalAttention(nn.Module):
    def __init__(self, h_d: int, heads: int):
        super().__init__()
        self.wq = nn.Linear(h_d, h_d)
        self.wk = nn.Linear(h_d, h_d)
        self.wv = nn.Linear(h_d, h_d)
        self.wo = nn.Linear(h_d, h_d)
        self.heads = heads
        self.h_d = h_d
        self.d = h_d // self.heads

    def forward(self, x: Tensor) -> Tensor:
        B, T, _ = x.shape
        # q (B, T, n_heads, d)
        q = self.wq(x).view(B, T, self.heads, self.d)
        k = self.wk(x).view(B, T, self.heads, self.d)
        v = self.wv(x).view(B, T, self.heads, self.d)

        # q@k^T (B, n_heads, T, T)
        score = (
            q.transpose(-2, -3) @ k.transpose(-2, -3).transpose(-1, -2) / self.d**0.5
        )
        mask = torch.triu(
            torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1
        )
        # (B, n_heads, T, T) @ (B, n_heads,T, d)
        attn = torch.softmax(
            torch.masked_fill(score, mask, -torch.inf), dim=-1
        ) @ v.transpose(-2, -3)
        out = attn.transpose(-2, -3).reshape(B, T, self.heads * self.d)
        return self.wo(out)
