"""Conservative, auditable TXT cleaning. Validation/test text is unchanged.
Usage: PYTHONPATH=src .venv/bin/python scripts/clean_fineweb.py
"""
import argparse, collections, hashlib, json, re, shutil
from pathlib import Path

NAV = re.compile(r'^(?:返回首页|返回顶部|回到顶部|网站地图|设为首页|加入收藏|打印本页|关闭窗口|点击展开全文|展开阅读全文|点击查看全文|(?:上一篇|下一篇)[：:].{1,100})[。！! ]*$')
SPACES = re.compile(r'[ \t\u00a0\u3000]{10,}')

def normalized_hash(text):
    return hashlib.sha256(''.join(text.split()).encode()).hexdigest()

def clean(text):
    counts=collections.Counter()
    text=text.replace('\r\n','\n').replace('\r','\n')
    text,n=re.subn(r'[\u200b\ufeff]', '',text);counts['invisible_characters_removed']+=n
    text,n=SPACES.subn(' ',text);counts['long_whitespace_runs_normalized']+=n
    kept=[];seen=set()
    for line in text.split('\n'):
        stripped=line.strip()
        if len(stripped)<=120 and NAV.fullmatch(stripped):
            counts['navigation_lines_removed']+=1;continue
        # Deduplicate substantial full lines/paragraphs only; preserve repeated
        # short headings, dialogue and fragments within sentences.
        key=''.join(stripped.split())
        if len(key)>=40:
            digest=hashlib.sha256(key.encode()).digest()
            if digest in seen:
                counts['duplicate_paragraphs_removed']+=1;continue
            seen.add(digest)
        kept.append(line.rstrip())
    text='\n'.join(kept)
    text,n=re.subn(r'\n[ \t]*\n(?:[ \t]*\n)+','\n\n',text);counts['excess_blank_runs_normalized']+=n
    return text.strip(), counts

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1]/'data/fineweb-edu-v2-1gb/txt');args=parser.parse_args()
    source=args.source;out=source.parent/'clean-v1'
    if out.exists():raise SystemExit('Output exists; do not overwrite an audited dataset')
    if shutil.disk_usage(source).free<2_000_000_000:raise SystemExit('Need at least 2GB free for output and headroom')
    manifest=json.loads((source/'manifest.json').read_text());records=manifest['documents']
    out.mkdir();handles={};writers={};result=[];stats=collections.Counter();examples=[];seen=set();heldout=set();heldout_clean=set()
    def read(r):
        if r['file'] not in handles:handles[r['file']]=(source/r['file']).open('rb')
        f=handles[r['file']];f.seek(r['offset']);raw=f.read(r['bytes'])
        if len(raw)!=r['bytes']:raise ValueError('Truncated source document')
        return raw.decode('utf-8')
    try:
        for r in records:
            if r['split']!='train':
                text=read(r);heldout.add(normalized_hash(text));heldout_clean.add(normalized_hash(clean(text)[0]))
        for i,r in enumerate(records):
            if r['split']!='train':
                result.append({**r,'file':'../txt/'+r['file']});continue
            original=read(r);text,counts=clean(original)
            stats.update(counts);stats['input_documents']+=1;stats['input_characters']+=len(original)
            digest=normalized_hash(text);reason=None
            if len(text)<=256:reason='too_short_after_cleaning'
            elif digest in heldout or digest in heldout_clean:reason='heldout_exact_match'
            elif digest in seen:reason='duplicate_cleaned_document'
            if reason:
                stats['dropped_'+reason]+=1
            else:
                seen.add(digest)
                if r['file'] not in writers:writers[r['file']]=(out/r['file']).open('xb')
                f=writers[r['file']];offset=f.tell();raw=text.encode();f.write(raw+b'\n\n')
                result.append({**r,'offset':offset,'bytes':len(raw),'characters':len(text),'sha256':digest,'original_sha256':r['sha256']})
                stats['output_documents']+=1;stats['output_characters']+=len(text);stats['output_text_bytes']+=len(raw)
            if text!=original or reason:
                stats['changed_or_dropped_documents']+=1
                # Record first difference, not merely document prefixes.
                k=next((j for j,(a,b) in enumerate(zip(original,text)) if a!=b),min(len(original),len(text)))
                if len(examples)<30:
                    examples.append({'source_file':r['file'],'source_offset':r['offset'],'counts':dict(counts),'drop_reason':reason,'before':original[max(0,k-80):k+350],'after':text[max(0,k-80):k+350]})
            if stats['input_documents']%25000==0:print('processed',stats['input_documents'],flush=True)
    finally:
        for f in [*handles.values(),*writers.values()]:f.close()
    (out/'manifest.json').write_text(json.dumps({'format':'indexed-txt-v1','source_manifest_sha256':hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),'documents':result},ensure_ascii=False))
    report={'rules':'Normalize >=10 horizontal spaces; remove zero-width/BOM; remove exact navigation lines; dedup >=40-char paragraphs within documents; dedup cleaned full documents; exclude exact heldout matches; retain >256 chars.', 'validation_and_test':'Original text and original splits retained by relative references; do not move this folder alone.', 'limitations':'No semantic filtering, factual checking, near-duplicate detection, or general HTML stripping. Repeated phrases inside sentences are preserved.', 'stats':dict(stats),'examples':examples}
    (out/'cleaning-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(dict(stats),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
