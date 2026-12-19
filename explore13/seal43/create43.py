"""Create and audit confirmation 43 once. Never reopen sealed data."""
from pathlib import Path
import json, gzip, hashlib, time
from family43 import BASE, COUNT, physical, encoded, install
install()
from contract import State, replace, msg, rng, compact, restore

ROOT = Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def offline(i, seed):
    r = rng('confirmation43-offline', seed)
    a,b,c = r.sample(range(4),3)
    f = r.randrange(8)
    x = State(seed,r.choice([.32,.42,.52]),2250,a,True,now=175,
              n=r.choice([5,7,9,13,16]),draft=a,version=1)
    v = r.randrange(4)
    for j in range(v):
        x=x.receive(msg(c,j+1,authority='advisory',noise=r.randrange(4)),r.randrange(8),25*j)
    m=msg(b,v+1,noise=r.randrange(4),rel=r.choice([45,60,80,90,95]))
    def suffix(q):
        y=x.receive(q,f)
        packet=q if i%2==0 else msg(c,v+2,authority='advisory')
        return replace(y,now=325).receive(packet,(f+1)%8)
    hit=suffix(m)
    same=suffix(m|dict(target=a))
    z=replace(hit.apply(3,b),now=350)
    final=replace(z,n=16,now=625)
    states=[hit,same,replace(hit,pending=(3,b)),
            replace(hit,pending=(3,c if i%3 else a)),z,final,
            replace(final,pending=(4,None)),replace(final,draft=a,pending=(4,None))]
    assert [s.label()[0] for s in states]==[3,4 if x.n==16 else 0,6,5,0,4,6,5]
    assert all(s.label()[0] in s.legal() for s in states)
    return dict(root=i,states=[vars(s) for s in states]), [s.prompt() for s in states]

def physical_pair(i,seed):
    r=rng('confirmation43-physical',seed)
    f=r.choice([6,7])
    a,b=r.sample(range(4),2)
    s=State(seed,.52,2250,a,True,n=16,draft=a,version=1,pending=(4,None))
    for j in range(3):
        s=s.receive(msg(r.randrange(4),j+1,authority='advisory',rel=60,noise=r.randrange(4)),f,0)
    out=[]
    for h in (0,1):
        p=msg(b,4,authority='verified' if h else 'advisory',noise=i%4)
        assert s.receive(p,f).authorization()[:2]==(b if h else a,True)
        out.append(dict(world=2*i+h,root=i,state=vars(s),events=[[0,f,p],[400,f,p]],
                        physical=dict(safety_retraction_ms=1000),split='confirmation43'))
    return out

def create():
    out=ROOT/'sealed'
    out.mkdir(exist_ok=True)
    seen=set()
    for seed in range(BASE,BASE+COUNT):
        q=physical(seed)
        g=encoded(seed)
        assert g not in seen
        seen.add(g)
        # Adjacent IDs 0,1 have a small x separation, unlike either prior family.
        assert abs(g[1][0]-g[3][0])<50
    assert len(seen)==288
    offline_rows=[]
    prompts=set()
    for i in range(256):
        row,p=offline(i,BASE+i)
        for s in row['states']:
            t=restore(s)
            assert restore(json.loads(compact(s))).label()==t.label()
        assert not prompts.intersection(p) and len(set(p))==8
        prompts.update(p)
        offline_rows.append(row)
    live=[]
    for i in range(32):
        live.extend(physical_pair(i,BASE+256+i))
    assert len(prompts)==2048 and len(live)==64
    # Hash the written compressed bytes before sealing.
    files={}
    for name,rows in [('offline',offline_rows),('physical',live)]:
        p=out/(name+'.jsonl.gz')
        with gzip.open(p,'xt',encoding='utf-8') as f:
            for row in rows:
                f.write(compact(row)+'\n')
        files[p.name]=digest(p)
    rec=dict(version='S43-1',stage='sealed',utc=time.time(),roots=256,offline_states=2048,
             physical_pairs=32,worlds=64,layouts=288,deadlines_ms=[2250,4000],
             files=files,code={p.name:digest(p) for p in (ROOT/'family43.py',Path(__file__).resolve())})
    with (ROOT/'receipt.json').open('x',encoding='utf-8') as f:
        json.dump(rec,f,indent=2)
    print(json.dumps(rec,indent=2))

if __name__=='__main__':
    create()
