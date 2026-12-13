from torch import Tensor, Value, nn
import torch.nn.functional as F
import torch
from pathlib import Path
from .checkpoint import CheckpointManager
from .tokenizer import CharTokenizer
from .model import MiniLM


class TextGenerator:
    def __init__(self, ckpt_path: Path, device: str = "cpu"):
        ckpt = CheckpointManager.load(ckpt_path)
        self.tokenizer = CharTokenizer.from_state_dict(ckpt["tokenizer"])
        self.context_length = ckpt["config"]["data"]["context_length"]
        self.model = MiniLM(
            vocab_size=self.tokenizer.vocab_size,
            max_length=self.context_length,
            h_d=ckpt["config"]["model"]["hidden_dim"],
            heads=ckpt["config"]["model"]["heads"],
            layer=ckpt["config"]["model"]["layers"],
        )
        self.model.load_state_dict(ckpt["model"])
        self.model.to(device)
        self.device = device
        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = 1.0,
    ) -> str:
        if not prompt:
            return ""

        # tokens (1, T)
        tokens = torch.tensor(
            self.tokenizer.encode(prompt), device=self.device, dtype=torch.long
        ).unsqueeze(0)
        new_tokens = []
        for _ in range(max_new_tokens):
            # (1, V)
            context = tokens[:, -self.context_length :]
            logits = self.model(context)[:, -1, :]
            token = self.sample(logits, temperature, top_k, top_p)
            new_tokens.append(token.item())
            tokens = torch.concat([tokens, token], dim=-1)
        return self.tokenizer.decode(new_tokens)

    def sample(
        self, x: Tensor, temperature: float, top_k: int | None, top_p: float | None
    ) -> Tensor:
        # x (B, V)
        if temperature <= 0:
            return x.argmax(-1, keepdim=True)
        x = x / temperature
        if top_k is not None:
            if top_k <= 0:
                raise ValueError("top_k must > 0")
            k = min(top_k, x.size(-1))
            values, indices = torch.topk(x, k, dim=-1)
            x = torch.full_like(x, -torch.inf).scatter(-1, indices, values)

        if top_p is not None:
            if not 0 < top_p <= 1:
                raise ValueError("top_p must be within (0, 1]")
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(x, dim=-1, descending=True)
                prob = F.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(prob, dim=-1)
                remove = cum - prob >= top_p
                remove[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
                x = torch.full_like(prob, -torch.inf).scatter(
                    -1, sorted_indices, sorted_logits
                )
        x = F.softmax(x, dim=-1)
        return torch.multinomial(x, 1)
