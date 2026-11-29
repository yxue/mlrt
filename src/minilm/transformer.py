import torch
from . import attn, ffn
from torch import nn, Tensor


class TransformerBlock(nn.Module):
    def __init__(self, h_d: int, heads: int):
        super().__init__()
        self.attn = attn.MultiHeadCausalAttention(h_d, heads)
        self.ffn = ffn.FeedForward(h_d)
        self.ln1 = nn.LayerNorm(h_d)
        self.ln2 = nn.LayerNorm(h_d)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
