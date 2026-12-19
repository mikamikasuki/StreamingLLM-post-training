from data4 import *
import random,os,sys,time,inspect
from pathlib import Path
from policy import Policy,init
from episode10 import Oracle,controller
from text12 import Text
import torch
X=Path('explore13')
D=X/'scan30'
DEFAULT=Policy.act
RAW=State.prompt
def ident(name):
    h=X/'jobs'/name
    ck=h/('step768' if name.startswith('x20') else 'step192')
    digest=hashlib.sha256((ck/'adapter_model.safetensors').read_bytes()).hexdigest()
    if name.startswith('x'):assert digest==json.loads((h/'done.json').read_text())['sha']
    return dict(ck=str(ck),weights=digest,config=hashlib.sha256((ck/'adapter_config.json').read_bytes()).hexdigest())
def load_policy(name):
    from arm20 import attach20,compact_prompt,nearby


    Policy.act=DEFAULT
    State.prompt=RAW

    if name.startswith(('x20','x25','x28')):
        State.prompt=nearby if ('near' in name or name.startswith('x25')) else compact_prompt
        attach20('proj' not in name)

    p=init(0,Path(ident(name)['ck']))
    for i in range(5):
        pred=p.act([prepared('dev',i,probe=True)])[0]
        assert not pred['forced']
    torch.cuda.synchronize()
    return p
def codec():
    from transformers import AutoTokenizer
    class Empty:
        def get_base_model(self):return self
    return Policy(Empty(),AutoTokenizer.from_pretrained('base',local_files_only=True))
def profile(card):
    # The unmodified model is run only on existing logical calibration prefixes.
    from arm20 import attach20
    import arm20 as two20
    name='x20_nearfixed'
    p=load_policy(name)
    src=inspect.getsource(attach20)
    ticks=[]
    ns=dict(vars(two20),mark=lambda:ticks.append(time.perf_counter_ns()))
    lines=[]
    for line in src.splitlines():
        lines.append(line)
        if line.strip().startswith(('first=forward','second=forward','y=op.masked_fill','args=dict(zip(need')):
            lines.append(line[:len(line)-len(line.lstrip())]+'mark()')
    assert sum(i.strip()=='mark()' for i in lines)==4
    exec('\n'.join(lines),ns)
    ns['attach20'](True)
    traces=read_gz(X/'profile_inputs.jsonl.gz')
    assert len(traces)==64
    sample=[]
    for record in traces:
        for step,(d,op,arg) in enumerate(record['trace']):
            s=restore(d)
            if op==0 and s.n%3!=0:continue
            sample.append((record['world'],step,s))
    random.Random(30071+card).shuffle(sample)
    results=[]
    for i,j,s in sample:
        ticks.clear()
        begin=time.perf_counter_ns()
        p.tokenize(s.prompt())
        q=p.act([s])[0]
        end=time.perf_counter_ns()
        assert len(ticks)==3+int(address(q['op'],s))
        ticks[-1]=end
        ms=[(b-a)/1e6 for a,b in zip([begin]+ticks,ticks)]
        results.append(dict(world=i,step=j,card=card,op=q['op'],pending=bool(s.pending),ms=ms))
    assert {0,3,4,5,6}<=set(r['op'] for r in results)
    return results
class Match:
    def __init__(self,base,profiles,world):
        self.commands,self.tokenize=base.commands,base.tokenize
        self.base=base
        self.profiles=profiles
        self.rng=random.Random(300013+world)
    def act(self,rows):
        s,=rows
        t=time.perf_counter()
        if isinstance(self.base,Oracle):
            op,arg=s.label()
            pred=dict(op=op,arg=arg,legal=s.legal(),forced=False,baseline='OM')
        else:
            pred=self.base.act(rows)[0]
            pred['baseline']+='M'
        n=3+int(address(pred['op'],s))
        key=(pred['op'],bool(s.pending),n)
        fallback=key not in self.profiles
        pool=self.profiles[n if fallback else key]
        rec=self.rng.choice(pool)
        elapsed=0.
        for d in rec['ms']:
            elapsed+=d
            time.sleep(max(0,elapsed/1000-(time.perf_counter()-t)))
        pred.update(injected_target_ms=elapsed,token_ms=rec['ms'],profile_id=[rec['card'],rec['world'],rec['step']],fallback=fallback)
        return [pred]
def pool_for(records):
    from collections import defaultdict
    p=defaultdict(list)
    for r in records:
        n=len(r['ms'])
        p[n].append(r)
        p[r['op'],r['pending'],n].append(r)
    assert 3 in p and 4 in p
    return dict(p)
def baseline(name,c,pool,i):
    if name in ('L','W'):
        from rules33 import Simple
        return Simple(name,c)
    mode=name[0]
    delays=[] if name.endswith('M') else [25.]
    p=Text(c,delays or [0.],i) if mode=='P' else controller(mode,c,delays,i)
    return Match(p,pool,i) if name.endswith('M') else p
