"""Index TXT documents without copying text; stable 98/1/1 hash split."""
import hashlib,json,collections
from pathlib import Path
from minilm.checkpoint import CheckpointManager
from minilm.tokenizer import CharTokenizer
root=Path(__file__).resolve().parents[1]
base=root/'data/fineweb-edu-v2-1gb/txt'
old=root/'data/literature'
heldout=set()
for r in json.loads((old/'manifest.json').read_text())['documents']:
    if r['split'] in ('val','test'):
        heldout.add(hashlib.sha256(''.join((old/r['file']).read_text().split()).encode()).hexdigest())
checkpoint=root/'runs/minilm-100m-low-lr-20261205-133828-e58c6572/checkpoints/best.pt'
state=CheckpointManager.load(checkpoint)
tokenizer=CharTokenizer.from_state_dict(state['tokenizer']);del state
known=set(tokenizer.state_dict()['characters'])
records=[];stats=collections.defaultdict(collections.Counter);seen=set();excluded=0
handles={}
try:
    for line in (base/'boundaries.jsonl').open():
        r=json.loads(line)
        if r['sha256'] in heldout or r['sha256'] in seen:
            excluded+=1;continue
        seen.add(r['sha256'])
        if r['file'] not in handles:handles[r['file']]=(base/r['file']).open('rb')
        f=handles[r['file']];f.seek(r['offset']);text=f.read(r['bytes']).decode('utf-8')
        assert hashlib.sha256(''.join(text.split()).encode()).hexdigest()==r['sha256']
        # Salt the split independently of the sampling seed.
        bucket=int(hashlib.sha256(('split-v1:'+r['sha256']).encode()).hexdigest()[:16],16)%100
        split='train' if bucket<98 else ('val' if bucket==98 else 'test')
        r.update(split=split,characters=len(text));records.append(r)
        s=stats[split];s['documents']+=1;s['characters']+=len(text);s['text_bytes']+=r['bytes']
        counts=collections.Counter(text);s['unknown_characters']+=sum(n for char,n in counts.items() if char not in known)
finally:
    for f in handles.values():f.close()
manifest={'format':'indexed-txt-v1','split_method':'sha256(split-v1:normalized_document_hash) modulo 100; 98/1/1','excluded_exact_duplicates':excluded,'documents':records}
tmp=base/'manifest.json.tmp';tmp.write_text(json.dumps(manifest,ensure_ascii=False));tmp.replace(base/'manifest.json')
report={'tokenizer_checkpoint':str(checkpoint),'splits':dict(stats),'excluded_exact_duplicates':excluded,'limitation':'Exact-document dedup only; no near-duplicate or paragraph-level leakage guarantee.'}
(base/'training-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
