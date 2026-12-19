from data4 import *
from concurrent.futures import ProcessPoolExecutor
import secrets,os
root=Path('explore13/sealed19')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def offline(job):
    i,seed=job
    r=rng('independent',seed)
    a,b,c=r.sample(range(4),3)
    f=r.randrange(8)
    x=State(seed,r.choice([.32,.42,.52]),r.choice([2000,2250,2400]),a,True,now=175,n=r.choice([5,7,9,13,16]),draft=a,version=1)
    v=r.randrange(4)
    for j in range(v):x=x.receive(msg(c,j+1,authority='advisory',noise=r.randrange(4)),r.randrange(8),25*j)
    m=msg(b,v+1,noise=r.randrange(4),rel=r.choice([45,60,80,90,95]))
    def suffix(q):
        y=x.receive(q,f)
        packet=q if i%2==0 else msg(c,v+2,authority='advisory')
        return replace(y,now=325).receive(packet,(f+1)%8)
    hit=suffix(m)
    same=suffix(m|dict(target=a))
    z=replace(hit.apply(3,b),now=350)
    final=replace(z,n=16,now=625)
    states=[hit,same,replace(hit,pending=(3,b)),replace(hit,pending=(3,c if i%3 else a)),z,final,replace(final,pending=(4,None)),replace(final,draft=a,pending=(4,None))]
    assert [s.label()[0] for s in states]==[3,4 if x.n==16 else 0,6,5,0,4,6,5]
    assert all(s.label()[0] in s.legal() for s in states)
    return dict(root=i,states=[vars(s) for s in states]),[hashlib.sha256(s.prompt().encode()).hexdigest() for s in states]
def physical(job):
    i,seed=job
    r=rng('physical',seed)
    f=r.choice([6,7])
    a,b=r.sample(range(4),2)
    s=State(seed,.52,2250,a,True,n=16,draft=a,version=1,pending=(4,None))
    for j in range(3):s=s.receive(msg(r.randrange(4),j+1,authority='advisory',rel=60,noise=r.randrange(4)),f,0)
    out=[]
    for h in (0,1):
        p=msg(b,4,authority='verified' if h else 'advisory',noise=i%4)
        out.append(dict(world=2*i+h,root=i,state=vars(s),events=[[0,f,p],[400,f,p]],physical=dict(safety_retraction_ms=1000),split='new'))
    return out
def create():
    root.mkdir()
    seeds=json.loads((root.parent/'layouts.json').read_text())['first']
    assert len(set(seeds))==288
    with ProcessPoolExecutor(20) as ex:
        pre=list(ex.map(offline,enumerate(seeds[:256])))
        live=sum(ex.map(physical,enumerate(seeds[256:])),[])
    assert len(set(sum([t for _,t in pre],[])))==2048 and len(live)==64
    files={}
    for name,data in [('offline',[x for x,_ in pre]),('physical',live)]:
        p=root/(name+'.jsonl.gz')
        write_gz(p,data)
        files[name]=sha(p)

    rec=dict(files=files,roots=256,layouts=288,worlds=64,protocol=sha(root.parent/'layouts.json'),generator=sha(Path(__file__)),time=time.time(),stage='sealed')
    with (root.parent/'receipt.json').open('x') as f:json.dump(rec,f,indent=2)
    print(rec)
if __name__=='__main__':create()
