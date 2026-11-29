"""字符与 ID 的转换；不负责张量和 batch。"""


class CharTokenizer:
    def __init__(self, training_text: str):
        self._characters = ["<unk>"] + sorted(set(training_text))
        self._ids = {char: index for index, char in enumerate(self._characters)}

    @property
    def vocab_size(self) -> int:
        return len(self._characters)

    def encode(self, text: str) -> list[int]:
        return [self._ids.get(char, 0) for char in text]

    def decode(self, ids: list[int]) -> str:
        if any(index < 0 or index >= self.vocab_size for index in ids):
            raise ValueError("token ID 超出词表范围")
        return "".join(self._characters[index] for index in ids)
