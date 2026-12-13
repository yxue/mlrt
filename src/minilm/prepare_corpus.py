"""Convert local TXT books to a deduplicated UTF-8 corpus with book-level splits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re


def decode_text(raw):
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return raw.decode('utf-16'), 'utf-16'
    for encoding in ('utf-8-sig', 'gb18030'):
        try:
            return raw.decode(encoding), encoding
        except UnicodeError:
            pass
    raise ValueError('Cannot decode strictly as UTF-8, UTF-16 BOM, or GB18030')


def prepare(source, output, seed=42):
    if output.exists():
        raise ValueError(f'Output already exists: {output}')
    paths = sorted(p for p in source.rglob('*') if p.is_file())
    records, skipped, seen = [], [], {}
    # Decode before creating output so reruns cannot accidentally ingest generated files.
    for path in paths:
        relative = str(path.relative_to(source))
        if path.suffix.lower() != '.txt':
            continue
        raw = path.read_bytes()
        try:
            text, encoding = decode_text(raw)
            text = text.replace('\r\n', '\n').replace('\r', '\n').replace('\ufeff', '')
            text = ''.join(c for c in text if c in '\n\t' or ord(c) >= 32)
            text = '\n'.join(line.rstrip() for line in text.splitlines()).strip() + '\n'
            fingerprint = hashlib.sha256(re.sub(r'\s+', '', text).encode()).hexdigest()
            if not text.strip():
                raise ValueError('Empty text')
            if fingerprint in seen:
                skipped.append({'source': relative, 'reason': 'duplicate ignoring whitespace', 'duplicate_of': seen[fingerprint]})
                continue
            seen[fingerprint] = relative
            records.append({'source': relative, 'encoding': encoding, 'characters': len(text),
                            'source_sha256': hashlib.sha256(raw).hexdigest(),
                            'sha256': hashlib.sha256(text.encode()).hexdigest(), '_text': text})
        except (ValueError, UnicodeError) as exc:
            skipped.append({'source': relative, 'reason': str(exc)})
    if len(records) < 3:
        raise ValueError('At least three distinct readable TXT documents are required')
    random.Random(seed).shuffle(records)
    n_val = max(1, len(records) // 10)
    n_test = max(1, len(records) // 10)
    n_train = len(records) - n_val - n_test
    output.mkdir(parents=True)
    for index, record in enumerate(records):
        split = 'train' if index < n_train else 'val' if index < n_train+n_val else 'test'
        record['split'] = split
        record['file'] = f'{split}/{record["sha256"]}.txt'
        target = output / record['file']
        target.parent.mkdir(exist_ok=True)
        target.write_text(record.pop('_text'), encoding='utf-8')
    report = {'source': str(source.resolve()), 'seed': seed,
              'deduplication': 'whole-document equality after removing whitespace; no near-duplicate detection',
              'formats': dict(Counter(p.suffix.lower() for p in paths)),
              'documents': records, 'skipped_txt': skipped}
    (output / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('books:', dict(Counter(r['split'] for r in records)))
    print('characters:', sum(r['characters'] for r in records), 'skipped TXT:', len(skipped))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.source.is_dir():
        parser.error('source must be a directory')
    prepare(args.source, args.out)


if __name__ == '__main__':
    main()
