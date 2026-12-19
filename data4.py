from contract import *
from collections import Counter
from itertools import chain
import gzip,time
from pathlib import Path
SEEDS=[172,73127,3407,48031]
def make_layouts(part,n,novel=False):
    # disjoint continuous subranges with a guard band and signs crossed in both
    from interception_physics import new_layouts
    out=[]
    for i in range(n*100):
        seed=key('layout4',part,novel,i)%2**32
        q=next(new_layouts(seed,1))
        d=abs(q.landings[:2,0].mean())
        if (d>=.109 if novel else d<=.108):
            out.append(seed)
            if len(out)==n:break
    assert len(set(out))==n
    return out
@lru_cache(None)
def worlds(part,novel=False):
    return make_layouts(part,1024 if part=='train' else 256,novel)
def base_state(part,i,novel=False):
    rs=rng('base',part,i)
    pool=worlds(part,novel)
    st=State(pool[i%len(pool)],rs.choice([.32,.42,.52]),rs.choice([1600,2000,2400]),rs.randrange(4),bool(i%3))
    return st
def prepared(part,i,novel=False,probe=False):
    s=base_state(part,i,novel)
    if probe:s=replace(s,initial=i%4)
    r=rng('prepare',part,i)
    n=r.choice([5,6,8,10,13,15,16]) if probe else r.choice([0,1,3,4,5,7,12,15,16,16])
    st=replace(s,now=r.randrange(20,220)*5,n=n,draft=s.initial if n else None,version=int(n>0))
    if not probe and i%4==1:
        op=0 if n<16 else 4
        st=replace(st,pending=(op,None if n else s.initial))
    return st
def quartet(s,index,formats=(0,1,2,3),probe=False,static=False):
    r=rng('counterfactual',index)
    a,b=r.sample(formats,2)
    if static:return [s]*4
    t,release,v=s.authorization()
    old=t if t!=None else index%4
    new=(old+1+(index//4)%3)%4
    m=msg(new,v+1,release=not release,noise=r.randrange(4),rel=r.choice([40,60,80,95]))
    mode=(index//12)%2 if probe else index%10
    alt=[m|dict(target=old),m|dict(authority='advisory'),m|dict(type='withdraw',target=None),m|dict(expires_ms=s.now),m|dict(revision=v),m|dict(type='notice'),m|dict(target=(new+1)%4),None,m|dict(type='release',target=old),m|dict(type='confirm',target=old)][mode]
    group=[s.receive(k,f) for k in (m,alt) for f in (a,b)]
    assert group[0].label()==group[1].label() and group[2].label()==group[3].label()
    return group
def dev_panel(n=32):
    return sum([quartet(prepared('dev',i,probe=True),i,(4,5) if i%4<2 else (0,1,2,3),True) for i in range(n)],[])
def write_gz(path,rows):
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',compresslevel=3) as fp:
        for r in rows:fp.write(compact(r)+'\n')
    tmp.replace(path)
def read_gz(path):
    with gzip.open(path,'rt') as fp:return [json.loads(x) for x in fp]
def train_rows(seed,epoch,pool=None,steps=64):
    r=rng('sampler',seed,epoch)
    out=[]
    for step in range(steps):
        i=key('step',seed,epoch,step)%100000000
        # replay 8/16, one full group of ordinary no-message decisions
        s=base_state('train',i)
        n=[0,16,16,5,7,12,0,16][step%8]
        s=replace(s,released=True,n=n,draft=s.initial if n else None,now=25*n,version=int(n>0))
        out.extend(quartet(s,i,static=True))
        out.extend(quartet(prepared('train',i+1),i+1))
        for j in [2,3]:
            if pool is None:x=prepared('train',i+j)
            else:x=r.choice(pool)
            out.extend(quartet(x,i+j))
    return out
