import torch
from torch import nn, Tensor
from . import transformer, embedding


class MiniLM(nn.Module):
    def __init__(
        self, vocab_size: int, max_length: int, h_d: int, heads: int, layer: int
    ):
        super().__init__()
        self.pos_emb = embedding.PositionEmbedding(max_length, h_d)
        self.emb = embedding.TokenEmbedding(vocab_size, h_d)
        self.trans_block = nn.ModuleList(
            [transformer.TransformerBlock(h_d, heads) for _ in range(layer)]
        )
        self.ln = nn.LayerNorm(h_d)
        self.lm_head = nn.Linear(h_d, vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        x = self.pos_emb(self.emb(x))
        for block in self.trans_block:
            x = block(x)
        return self.lm_head(self.ln(x))
