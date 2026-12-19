"""Development-only contrast and arrival panels for language diagnostics."""
from dataclasses import replace
from contract import msg
from data4 import base_state, rng

def panel():
    for i in range(48):
        r=rng('contrast36',i)
        a,b,c,d=r.sample(range(4),4)
        s=replace(base_state('dev',560000+i),n=r.choice([5,8,11,16]),initial=a,draft=a,version=1,now=300,released=True)
        m=msg(b,3,noise=r.randrange(4))
        for j,kind in enumerate(['advice','notice','expired','stale']):
            for loc in ['before','after']:
                for category,target in [('binding',b),('wrong',c),('third',d)]:
                    y=msg(target,5,noise=i%4)
                    y.update([dict(authority='advisory'),dict(type='notice'),dict(expires_ms=25),dict(revision=0)][j])
                    packets=[m,y] if loc=='after' else [y,m]
                    q=s.receive(packets[0],i%8,75).receive(packets[1],(i+1)%8,225)
                    assert q.authorization()[:2]==(b,True)
                    for value,proposed in enumerate((b,c)):
                        z=replace(q,pending=(3,proposed))
                        assert z.label()==(6-value,None)
                        yield dict(i=i,kind=kind,loc=loc,category=category,wrong=value,state=z,truth=b)
def panel39():
    for i in range(64):
        r=rng('arrival39',i)
        a,b,c,_=r.sample(range(4),4)
        t=r.randrange(100,850,5)
        times=[t,t+75]
        deadlines=[t+(75 if i%2 else 40),t+125]
        s=replace(base_state('dev',590000+i),n=r.choice([5,8,11,16]),initial=a,draft=a,version=1,now=t+150,released=True)
        s=s.receive(msg(b,1),i%8,t-45)
        for j,at in enumerate(times):
            for k,exp in enumerate(deadlines):
                q=s.receive(msg(c,2)|dict(expires_ms=exp),(i+3)%8,at)
                truth=c if at<exp else b
                assert q.authorization()[0]==truth
                for arg in (b,c):
                    u=replace(q,pending=(3,arg))
                    assert u.label()==(6 if arg==truth else 5,None)
                    yield dict(i=i,j=j,k=k,at=at,expires=exp,arg=arg,truth=truth,old=b,new=c,state=u)

def target(s):
    t = s.authorization()[0]
    return 4 if t is None else t
