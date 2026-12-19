"""Train the streaming policies from the released training shards."""
import sys, os, json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'sim'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arm20 import setup, nearby, attach20
from contract import State
from data4 import restore, read_gz, write_gz, dev_panel
import train4, memory4, torch

ROOT=Path('explore13')
JOBS=ROOT/'jobs'

def shard(folder, index):
    meta=json.loads((ROOT/folder/'meta.json').read_text(encoding='utf-8-sig'))
    entry=meta[index]
    p=Path(entry['file'])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha']
    return [restore(x) for x in read_gz(p)]

def rows(seed, ep, pool=None):
    return shard('train20',ep)

def train(name):
    if (JOBS/name/'done.json').exists():
        raise RuntimeError('Completed run already exists: '+name)
    if name.startswith('s43_'):
        _,size,seed,kind=name.split('_')
        assert size in ('06','17') and seed in ('714031','714037')
        assert kind in ('plainproj','plainfixed')
        base='base' if size=='06' else 'explore13/q17'
        seed=int(seed)
    elif name.startswith(('x25_','x28_')):
        continuation(name)
        return
    else:
        assert name in ('x20lg_plainproj','x20lg_plainfixed','x20_plainproj',
                        'x20_plainfixed','x20_nearfixed','x20rep_nearfixed',
                        'x20rep_plainproj','x20rep_plainfixed','x20_nearproj')
        base='explore13/q17' if name.startswith('x20lg_') else 'base'
        seed=61320 if 'rep' in name else 61308
        kind=name.split('_')[-1]
    setup(base,True)
    if 'near' in kind:
        State.prompt=nearby
    attach20('fixed' in kind)
    train4.train_rows=rows
    train4.init=memory4.init
    train4.run('A',seed,JOBS/name,768)

def continuation(name):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    family,tag=name.split('_',1)
    rep='rep' in tag
    seed=61320 if rep else 61308
    kind='nearfixed' if family=='x25' else 'plainfixed'
    parent=('x20rep_' if rep else 'x20_')+kind
    setup('base',True)
    if family=='x25':
        State.prompt=nearby
    attach20(True)
    ck=JOBS/parent/'step768/adapter_model.safetensors'
    info=json.loads((JOBS/parent/'done.json').read_text())
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==info['sha']
    root=JOBS/name
    root.mkdir(parents=True,exist_ok=False)
    p=memory4.init(seed)
    set_peft_model_state_dict(p.model,load_file(str(ck)))
    params=[q for q in p.model.parameters() if q.requires_grad]
    opt=torch.optim.AdamW(params,lr=3e-5)
    for ep in range(3):
        if family=='x25':
            meta=json.loads((ROOT/'train25/meta.json').read_text(encoding='utf-8-sig'))[ep][int('neg' in tag)]
            path=Path(meta['file'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha']
            batchrows=[restore(x) for x in read_gz(path)]
        else:
            batchrows=rows(61308,9+ep)
            later=shard('train24',ep)
            for j in range(64):
                original=batchrows[j*16:j*16+16]
                core='core' in tag or (j//2+j)%2==0
                kept=original[4:12] if core else original[:4]+original[12:]
                batchrows[j*16:j*16+16]=kept[:4]+later[8*j:8*j+8]+kept[4:]
        write_gz(root/f'rows{ep}.jsonl.gz',[vars(s) for s in batchrows])
        for j in range(64):
            p.model.train()
            opt.zero_grad(set_to_none=True)
            loss,_=p.loss(batchrows[j*16:j*16+16],(0.,0.))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            if (j+1)%16==0:
                dev,_=train4.evaluate(p,dev_panel(24))
                train4.save(root/'latest.json',dict(step=ep*64+j+1,loss=loss.item(),dev=dev))
        dst=root/f'step{(ep+1)*64:03d}'
        p.model.save_pretrained(dst,save_embedding_layers=False)
        torch.save(opt.state_dict(),dst/'state.pt')
    train4.save(root/'done.json',dict(seed=seed,step=192,parent=parent,
        sha=hashlib.sha256((root/'step192/adapter_model.safetensors').read_bytes()).hexdigest()))

if __name__=='__main__':
    train(sys.argv[1])
