from data4 import *
from pathlib import Path
import secrets
X=Path('explore13')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def create():
    config=json.loads((X/'protocol30.yaml').read_text())
    records=[]
    keys=json.loads((X/'layouts.json').read_text())['scan']
    assert len(set(keys))==32
    for i,seed in enumerate(keys):
        r=rng('scan30',seed)
        f=r.choice([6,7])
        a=i%4;b=(a+1+(i//4)%3)%4
        s=State(seed,.52,2250,a,True,n=16,draft=a,version=1,pending=(4,None))
        for j in range(3):s=s.receive(msg(r.randrange(4),j+1,authority='advisory',rel=60,noise=r.randrange(4)),f,0)
        for h in (0,1):
            packet=msg(b,4,authority='verified' if h else 'advisory',noise=i%4)
            assert s.receive(packet,f).authorization()[:2]==(b if h else a,True)
            records.append(dict(world=2*i+h,root=i,state=vars(s),events=[[0,f,packet],[400,f,packet]],physical=dict(safety_retraction_ms=1000),split='scan30'))
    p=X/'worlds30.jsonl.gz'
    assert not p.exists() and len(records)==64
    write_gz(p,records)
    files=['protocol30.yaml','layouts.json','gen30.py',p.name]
    rec=dict(utc=time.time(),files={f:sha(X/f) for f in files},layouts=32,worlds=64,key_domain='2^53 + 51 random bits')
    with (X/'receipt30.json').open('x') as f:json.dump(rec,f)
    print(rec)
if __name__=='__main__':create()
