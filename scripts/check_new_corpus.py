"""CPU integration checks; temporary data/checkpoints are removed afterwards."""
import json, tempfile, subprocess, sys
from pathlib import Path
import torch,yaml
from minilm.data import IndexedTextDataset
from minilm.tokenizer import CharTokenizer

def run(config,*args,ok=True):
    r=subprocess.run([sys.executable,'-m','minilm.train','--config',str(config),*map(str,args)],capture_output=True,text=True)
    assert (r.returncode==0)==ok, r.stdout+r.stderr
    return r

def load(p):return torch.load(p,map_location='cpu',weights_only=True)
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp);corpus=p/'corpus';corpus.mkdir();records=[];offset=0
    texts=['甲乙丙丁戊己庚辛'*3,'天地玄黄宇宙洪荒'*3,'日月盈昃辰宿列张'*3]
    with (corpus/'part.txt').open('wb') as f:
        for text,split in zip(texts,['train','train','val']):
            b=text.encode();f.write(b+b'\n\n');records.append(dict(file='part.txt',offset=offset,bytes=len(b),characters=len(text),split=split));offset+=len(b)+2
    (corpus/'manifest.json').write_text(json.dumps(dict(format='indexed-txt-v1',documents=records)))
    tok=CharTokenizer(''.join(texts));d=IndexedTextDataset(corpus,tok,8,'train')
    expected=[]
    for text in texts[:2]:
        ids=tok.encode(text)
        expected.extend([(ids[i:i+8],ids[i+1:i+9]) for i in range(len(ids)-8)])
    assert len(d)==len(expected)
    for i,(x,y) in enumerate(expected):
        a,b=d[i];assert a.tolist()==x and b.tolist()==y
    config=yaml.safe_load(Path('configs/minilm-100m-fineweb.yaml').read_text());config['data'].update(path=str(corpus),context_length=8);config['model'].update(hidden_dim=16,heads=2,layers=1);config['training'].update(batch_size=2,steps=2);config['evaluation'].update(interval=1,num_samples=2);config['logging'].update(log_dir=str(p/'runs'),interval=1);config['checkpoint']['interval']=1
    f=p/'config.yaml';f.write_text(yaml.safe_dump(config));run(f)
    orig=next((p/'runs').glob('*/checkpoints/last.pt'));orig_state=load(orig)
    run(f,'--resume',orig,'--steps',4);resumed=load(orig)
    run(f,'--steps',4)
    continuous=next(x for x in (p/'runs').glob('*/checkpoints/last.pt') if x!=orig)
    assert all(torch.equal(v,load(continuous)['model'][k]) for k,v in resumed['model'].items())
    # Change corpus: resume must reject it, init-from must accept it.
    with (corpus/'part.txt').open('r+b') as stream:stream.write('新'.encode())
    run(f,'--resume',orig,'--steps',5,ok=False)
    before=orig.read_bytes();existing=set((p/'runs').glob('*'))
    run(f,'--init-from',orig,'--steps',1)
    new=next(x for x in (p/'runs').glob('*') if x not in existing)
    state=load(new/'checkpoints/last.pt');best=load(new/'checkpoints/best.pt')
    assert state['step']==1 and state['tokenizer']==orig_state['tokenizer']
    assert all(int(v['step'])==1 for v in state['optimizer']['state'].values())
    assert best['optimizer'] is None and best['weights_only']
    assert orig.read_bytes()==before
    run(f,'--resume',new/'checkpoints/best.pt','--steps',3,ok=False)
    run(f,'--resume',new/'checkpoints/last.pt','--steps',2)
    print('PASS: all document windows/targets; exact CPU resume; changed-data rejection; init-from frozen vocab/fresh Adam/new directory; weights-only best; full last resume; original preserved')
