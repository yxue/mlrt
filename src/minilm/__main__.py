"""运行现有数据流程：PYTHONPATH=src .venv/bin/python -m minilm"""
from pathlib import Path
import torch
from .data import make_batch
from .tokenizer import CharTokenizer


def main():
    path = Path(__file__).resolve().parents[2] / "data" / "toy_zh.txt"
    text = path.read_text(encoding="utf-8")
    training_text = text[:int(len(text) * 0.8)]
    tokenizer = CharTokenizer(training_text)
    ids = torch.tensor(tokenizer.encode(training_text), dtype=torch.long)
    x, y = make_batch(ids, 2, 8, torch.Generator().manual_seed(42))
    print("vocabulary:", tokenizer.vocab_size, "batch:", tuple(x.shape))
    for inputs, targets in zip(x, y):
        print("输入:", repr(tokenizer.decode(inputs.tolist())))
        print("目标:", repr(tokenizer.decode(targets.tolist())))


if __name__ == "__main__":
    main()
