"""按位置提供 next-token 输入与目标窗口。"""

import torch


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
