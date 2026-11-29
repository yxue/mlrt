"""训练入口：PYTHONPATH=src .venv/bin/python -m minilm.train。"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import NextTokenDataset
from .model import MiniLM
from .tokenizer import CharTokenizer
from .trainer import Trainer


def main():
    parser = argparse.ArgumentParser(
        description="Train a small character language model on CPU"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data/toy_zh.txt",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fixed-batch", action="store_true", help="Reuse one batch to debug learning"
    )
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.context_length) <= 0:
        parser.error("steps, batch-size and context-length must be positive")
    if not 0 < args.lr < float("inf"):
        parser.error("lr must be finite and positive")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    text = args.data.read_text(encoding="utf-8")
    training_text = text[: int(len(text) * 0.8)]
    if len(training_text) <= args.context_length:
        parser.error(
            "The first 80% of the text must contain at least context-length + 1 characters"
        )
    tokenizer = CharTokenizer(training_text)
    dataset = NextTokenDataset(tokenizer.encode(training_text), args.context_length)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    model = MiniLM(tokenizer.vocab_size, args.context_length, h_d=32, heads=4, layer=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    trainer = Trainer(model, optimizer)
    batches = iter(loader)
    fixed_batch = next(batches) if args.fixed_batch else None
    print(
        f"vocab={tokenizer.vocab_size}, samples={len(dataset)}, fixed_batch={args.fixed_batch}"
    )
    for step in range(1, args.steps + 1):
        if fixed_batch is not None:
            x, y = fixed_batch
        else:
            try:
                x, y = next(batches)
            except StopIteration:
                batches = iter(loader)
                x, y = next(batches)
        loss = trainer.train_step(x, y)
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(f"step {step:3d} | train loss {loss:.4f}")


if __name__ == "__main__":
    main()
