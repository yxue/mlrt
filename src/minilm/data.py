import bisect
from collections import OrderedDict
import json
import random

import torch
from pathlib import Path
from . import tokenizer as tok
from .corpus import records_for, read_document
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler, Subset


class DataLoaderFactory:
    def __init__(
        self,
        corpus_path: Path,
        tokenizer: tok.CharTokenizer,
        context_length: int,
        batch_size: int,
    ):
        self.path = corpus_path
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.batch_size = batch_size

    def train(
        self, *, max_chars: int = 0, num_samples: int | None = None, seed: int = 42
    ) -> DataLoader:
        """Sample training windows with replacement; max_chars=0 uses all training text.

        num_samples counts windows, not batches. For N full training steps,
        pass num_samples=N * batch_size. The supplied tokenizer is never rebuilt.
        """
        for name, value, minimum in (
            ("context_length", self.context_length, 1),
            ("batch_size", self.batch_size, 1),
            ("max_chars", max_chars, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if num_samples is not None and (
            type(num_samples) is not int or num_samples <= 0
        ):
            raise ValueError("num_samples must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an integer in [0, 2**64)")

        corpus_path = Path(self.path)
        if corpus_path.is_dir() and json.loads((corpus_path / "manifest.json").read_text()).get("format") == "indexed-txt-v1":
            dataset = IndexedTextDataset(corpus_path, self.tokenizer, self.context_length, "train", max_chars)
            sampler = RandomSampler(dataset, replacement=True,
                num_samples=num_samples if num_samples is not None else len(dataset),
                generator=torch.Generator().manual_seed(seed))
            return DataLoader(dataset, batch_size=self.batch_size, sampler=sampler)
        if corpus_path.is_dir():
            manifest = json.loads(
                (corpus_path / "manifest.json").read_text(encoding="utf-8")
            )
            paths = [
                corpus_path / record["file"]
                for record in manifest["documents"]
                if record["split"] == "train"
            ]
        else:
            paths = [corpus_path]

        datasets = []
        remaining = max_chars
        for path in paths:
            text = path.read_text(encoding="utf-8")
            if not corpus_path.is_dir():
                # Match the existing single-file training split.
                text = text[: int(len(text) * 0.8)]
            if max_chars:
                text = text[:remaining]
            if len(text) <= self.context_length:
                continue
            datasets.append(
                NextTokenDataset(self.tokenizer.encode(text), self.context_length)
            )
            if max_chars:
                remaining -= len(text)
                if remaining <= self.context_length:
                    break
        if not datasets:
            raise ValueError(
                "No training document has context_length + 1 characters within the limit"
            )

        # Keep book boundaries: never join the end of one book to the next.
        dataset = ConcatDataset(datasets)
        sampler = RandomSampler(
            dataset,
            replacement=True,
            num_samples=num_samples if num_samples is not None else len(dataset),
            generator=torch.Generator().manual_seed(seed),
        )
        return DataLoader(dataset, batch_size=self.batch_size, sampler=sampler)

    def eval(
        self, *, max_chars: int = 0, num_samples: int | None = 1024, seed: int = 42
    ) -> DataLoader:
        """Return a fixed validation subset in sequential order.

        num_samples limits windows (not batches); None evaluates all windows.
        max_chars=0 reads all validation text before selecting the subset.
        For a single file, use its 80%-90% segment, leaving the last 10% for test.
        """
        for name, value, minimum in (
            ("context_length", self.context_length, 1),
            ("batch_size", self.batch_size, 1),
            ("max_chars", max_chars, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if num_samples is not None and (
            type(num_samples) is not int or num_samples <= 0
        ):
            raise ValueError("num_samples must be a positive integer or None")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an integer in [0, 2**64)")

        corpus_path = Path(self.path)
        if corpus_path.is_dir() and json.loads((corpus_path / "manifest.json").read_text()).get("format") == "indexed-txt-v1":
            dataset = IndexedTextDataset(corpus_path, self.tokenizer, self.context_length, "val", max_chars)
            if num_samples is not None and num_samples < len(dataset):
                indices = sorted(random.Random(seed).sample(range(len(dataset)), num_samples))
                dataset = Subset(dataset, indices)
            return DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                generator=torch.Generator().manual_seed(seed))
        if corpus_path.is_dir():
            manifest = json.loads(
                (corpus_path / "manifest.json").read_text(encoding="utf-8")
            )
            paths = [
                corpus_path / record["file"]
                for record in manifest["documents"]
                if record["split"] == "val"
            ]
        else:
            paths = [corpus_path]

        datasets = []
        remaining = max_chars
        for path in paths:
            text = path.read_text(encoding="utf-8")
            if not corpus_path.is_dir():
                text = text[int(len(text) * 0.8) : int(len(text) * 0.9)]
            if max_chars:
                text = text[:remaining]
            if len(text) <= self.context_length:
                continue
            datasets.append(
                NextTokenDataset(self.tokenizer.encode(text), self.context_length)
            )
            if max_chars:
                remaining -= len(text)
                if remaining <= self.context_length:
                    break
        if not datasets:
            raise ValueError(
                "No validation document has context_length + 1 characters within the limit"
            )

        dataset = ConcatDataset(datasets)
        if num_samples is not None and num_samples < len(dataset):
            # A local RNG leaves training randomness untouched. No repeated indices.
            indices = sorted(
                random.Random(seed).sample(range(len(dataset)), num_samples)
            )
            dataset = Subset(dataset, indices)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            generator=torch.Generator().manual_seed(seed),
        )


class NextTokenDataset(torch.utils.data.Dataset):
    def __init__(self, token_ids: list[int], context_length: int) -> None:
        super().__init__()
        self.token_ids = token_ids
        self.context_length = context_length
        self.len = len(token_ids) - context_length
        if context_length <= 0:
            raise ValueError("context_length must be > 0")
        if len(token_ids) < context_length + 1:
            raise ValueError(f"must be at least {context_length + 1} tokens")

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        if index >= self.len or index < 0:
            raise IndexError(f"index {index} out of range")
        return torch.tensor(
            self.token_ids[index : index + self.context_length], dtype=torch.long
        ), torch.tensor(
            self.token_ids[index + 1 : index + self.context_length + 1],
            dtype=torch.long,
        )


class IndexedTextDataset(torch.utils.data.Dataset):
    """Sample windows inside documents; cache only a bounded amount of token IDs."""
    def __init__(self, root, tokenizer, context_length, split, max_chars=0):
        self.root, self.tokenizer, self.context_length = root, tokenizer, context_length
        self.records, self.ends = [], []
        remaining, total = max_chars, 0
        for record in records_for(root, split):
            size = min(record['characters'], remaining) if max_chars else record['characters']
            if size <= context_length:
                continue
            self.records.append((record, size))
            total += size - context_length
            self.ends.append(total)
            if max_chars:
                remaining -= size
                if remaining <= context_length:
                    break
        if not total:
            raise ValueError(f'No usable {split} windows')
        self.cache = OrderedDict()
        self.cached_tokens = 0

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        doc = bisect.bisect_right(self.ends, index)
        offset = index - (self.ends[doc-1] if doc else 0)
        if doc not in self.cache:
            record, size = self.records[doc]
            ids = torch.tensor(self.tokenizer.encode(read_document(self.root, record)[:size]), dtype=torch.long)
            self.cache[doc] = ids
            self.cached_tokens += ids.numel()
            while len(self.cache) > 1 and (len(self.cache) > 32 or self.cached_tokens > 1_000_000):
                _, old = self.cache.popitem(last=False)
                self.cached_tokens -= old.numel()
        ids = self.cache[doc]
        self.cache.move_to_end(doc)
        end = offset + self.context_length
        return ids[offset:end], ids[offset+1:end+1]
