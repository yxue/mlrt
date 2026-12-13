"""Read individual UTF-8 documents, including byte-indexed TXT shards."""
import json
from pathlib import Path


def records_for(path, split):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    return [r for r in manifest['documents'] if r['split'] == split]


def read_document(root, record):
    path = Path(root) / record['file']
    if 'offset' not in record:
        return path.read_text(encoding='utf-8')
    with path.open('rb') as stream:
        stream.seek(record['offset'])
        raw = stream.read(record['bytes'])
    if len(raw) != record['bytes']:
        raise ValueError(f'Truncated document in {path}')
    return raw.decode('utf-8')


def iter_texts(path, split, max_chars=0, context_length=1):
    path = Path(path)
    if path.is_dir():
        records = records_for(path, split)
        texts = (read_document(path, r) for r in records)
    else:
        text = path.read_text(encoding='utf-8')
        text = text[:int(len(text)*.8)] if split == 'train' else text[int(len(text)*.8):int(len(text)*.9)]
        texts = iter([text])
    remaining = max_chars
    for text in texts:
        if max_chars:
            text = text[:remaining]
        if len(text) <= context_length:
            continue
        yield text
        if max_chars:
            remaining -= len(text)
            if remaining <= context_length:
                break
