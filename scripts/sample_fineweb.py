"""Bounded remote Parquet sampling. Requires pyarrow, fsspec, aiohttp.
Run with SSL_CERT_FILE=/etc/ssl/cert.pem on this Mac.
Writes JSONL documents, not a concatenation across document boundaries.
"""
import concurrent.futures, hashlib, json, random, shutil, threading, time
from pathlib import Path
import fsspec
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/fineweb-edu-v2-1gb'
REV='7e42b3de2c11c50510b28ebc3377fd6554c2009b'
SEED=20261205
TARGET=1_000_000_000
lock=threading.Lock();seen=set();stats=[]
def acceptable(text):
 visible=sum(not c.isspace() for c in text)
 chinese=sum('\u4e00'<=c<='\u9fff' for c in text)
 return len(text)>=256 and '\ufffd' not in text and '\x00' not in text and chinese>=0.4*max(visible,1)
def worker(shard):
 rng=random.Random(SEED+shard);kept=chars=count=duplicates=0;sources={};groups=[]
 url=f'https://huggingface.co/datasets/opencsg/chinese-fineweb-edu-v2/resolve/{REV}/data/{shard:05d}.parquet'
 dest=OUT/f'train-{shard:05d}.jsonl'
 if dest.exists():
  temporary=dest.with_suffix('.tmp')
  with dest.open() as original, temporary.open('w',encoding='utf-8') as cleaned:
   for line in original:
    row=json.loads(line);text=row['text']
    if not acceptable(text):continue
    digest=row['sha256']
    with lock:
     if digest in seen:continue
     seen.add(digest)
    cleaned.write(line);kept+=len(text.encode());chars+=len(text);count+=1
    sources[row['source']]=sources.get(row['source'],0)+1
    groups.append(row['row_group'])
  temporary.replace(dest)
 groups=sorted(set(groups))
 with fsspec.open(url,'rb',block_size=1024*1024,cache_type='blockcache',cache_options={'maxblocks':8}) as remote, dest.open('a',encoding='utf-8') as output:
  parquet=pq.ParquetFile(remote);indices=list(range(parquet.num_row_groups));rng.shuffle(indices)
  for group in indices:
   if kept>=TARGET//32:break
   if group in groups:continue
   if shutil.disk_usage(OUT).free<2_000_000_000:raise RuntimeError('Less than 2GB disk space remains')
   rows=parquet.read_row_group(group,columns=['text','source','score']).to_pylist();rng.shuffle(rows);groups.append(group)
   for row in rows:
    text=row['text'].strip()
    if not acceptable(text):continue
    digest=hashlib.sha256(''.join(text.split()).encode()).hexdigest()
    with lock:
     if digest in seen:duplicates+=1;continue
     seen.add(digest)
    size=len(text.encode());output.write(json.dumps({'text':text,'source':row['source'],'score':row['score'],'sha256':digest,'shard':shard,'row_group':group},ensure_ascii=False)+'\n')
    kept+=size;chars+=len(text);count+=1;sources[row['source']]=sources.get(row['source'],0)+1
    if kept>=TARGET//32:break
   if kept>=TARGET//32:break
 result=dict(shard=shard,text_bytes=kept,characters=chars,documents=count,duplicates=duplicates,sources=sources,row_groups=groups,file=dest.name)
 with lock:stats.append(result);print(json.dumps({'finished_shards':len(stats),'text_MB':round(sum(s['text_bytes'] for s in stats)/1e6,1),'shard':shard}),flush=True)
 return result
if __name__=='__main__':
 OUT.mkdir(parents=True,exist_ok=True)
 shards=random.Random(SEED).sample(range(625),32)
 (OUT/'sampling-plan.json').write_text(json.dumps(dict(repository='opencsg/chinese-fineweb-edu-v2',revision=REV,seed=SEED,shards=shards,target_text_bytes=TARGET,filters='length>=256 chars; at least 40% nonwhitespace characters are CJK U+4E00-U+9FFF; no replacement character or NUL; whitespace-normalized exact dedup',note='Equal text-byte quotas per selected shard; not globally uniform document sampling.'),indent=2))
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(worker,shards))
 manifest={'revision':REV,'text_bytes':sum(s['text_bytes'] for s in results),'characters':sum(s['characters'] for s in results),'documents':sum(s['documents'] for s in results),'files':results}
 (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
 print('COMPLETE',json.dumps({k:v for k,v in manifest.items() if k!='files'}),flush=True)
