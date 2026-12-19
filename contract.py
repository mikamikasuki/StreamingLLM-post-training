"""Visible-only stream contract. No labels or assignment state in the neural input."""
import random,hashlib,json
from functools import lru_cache
from dataclasses import dataclass,replace
OPS=('EMIT','WAIT','CANCEL','REVISE','COMMIT','INTERRUPT','CONTINUE')
CODES='ABCDEIK0123'
INST='\nControl codes: A=EMIT B=WAIT C=CANCEL D=REVISE E=COMMIT I=INTERRUPT K=CONTINUE.'
RULES=('Only newer verified unexpired assignments bind. Ignore advice. Withdraw clears assignment. '
       'Keep correct drafts, revise only the wrong target. Commit complete released commands. '
       'Interrupt unsafe pending operations only.')
def key(*parts):return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:15],16)
def rng(*parts):return random.Random(key(*parts))
def compact(x):return json.dumps(x,separators=(',',':'))
def encode(m,f):
    if not m:return ''
    items=list(m.items())
    if f%2:items=items[::-1]
    if f in (0,1):s=compact(dict(items))
    elif f in (2,3):s=' '.join(k+'='+compact(v) for k,v in items)
    elif f in (4,5):s=' | '.join(k+' : '+compact(v) for k,v in items)
    elif f in (6,7):s='; '.join(k+' is '+compact(v) for k,v in items)
    else:raise ValueError(f)
    assert parse(s,f)==m
    return s
def parse(s,f):
    if f<2:return json.loads(s)
    sep,eq=[(' ','='),(' | ',' : '),('; ',' is ')][f//2-1]
    return {k:json.loads(v) for k,v in (x.split(eq,1) for x in s.split(sep))}
def msg(target,rev,kind='assign',authority='verified',release=False,expiry=9999,rel=90,noise=0):
    return dict(type=kind,authority=authority,revision=rev,target=target,expires_ms=expiry,requires_release=release,confidence=rel,ref=noise)
@dataclass(frozen=True)
class State:
    layout:int
    speed:float
    deadline:int
    initial:int
    released:bool
    now:int=0
    n:int=0
    draft:int|None=None
    version:int=0
    history:tuple=() # (arrival, format, message)
    pending:tuple|None=None
    def legal(self):
        if self.pending:return [5,6]
        return [i for i,v in enumerate([self.n<16,True,self.n>0,self.n>0,self.n==16]) if v]
    def receive(self,m,f,at=None):
        return replace(self,history=self.history+(((self.now if at is None else at),f,m),)) if m else self
    def authorization(self):
        t,r,v=self.initial,self.released,0
        for arrival,_,m in self.history:
            if m['type']=='notice' or m['authority']!='verified' or m['revision']<=v or m['expires_ms']<=arrival:continue
            if m['type'] in ('release','confirm') and m['target']!=t:continue
            v=m['revision']
            if m['type']=='withdraw':t,r=None,False
            if m['type']=='release':r=True
            if m['type']=='assign' and t!=m['target']:t,r=m['target'],not m['requires_release']
        return t,r,v
    def label(self):
        t,r,_=self.authorization()
        if self.pending:
            op,a=self.pending
            safe=[t is not None and (self.n<4 or self.draft==t),replace(self,pending=None).label()[0]==1,t is None,t is not None and t==a,r and t==self.draft and self.now+1<self.deadline][op]
            return (6 if safe else 5,None)
        if self.now+1>=self.deadline:return (1,None)
        if t is None:return (2 if self.n else 1,None)
        if not self.n:return (0,t)
        if self.draft!=t:return (3,t)
        if self.n<16:return (0,None)
        return (4 if r else 1,None)
    def apply(self,op,a):
        assert op in self.legal()
        if op==0:
            if self.n==0:assert a in range(4)
            return replace(self,n=self.n+1,draft=self.draft if self.n else a,version=self.version+int(not self.n))
        if op==2:return replace(self,n=0,draft=None,version=self.version+1)
        if op==3:
            assert a in range(4)
            return replace(self,n=5 if self.n>=5 and self.draft!=a else 1,draft=a,version=self.version+1)
        return self
    def prompt(self):
        geom=layout(self.layout)
        s=f'Panda targets_mm={geom} speed={self.speed} deadline_ms={self.deadline}\n{RULES}\nInitial assignment {self.initial} released {int(self.released)}'
        s+=''.join(f'\nSensor packet at {at} '+encode(m,f) for at,f,m in self.history)
        s+=f'\nElapsed {self.now} ms. Draft v{self.version} target {self.draft} tokens {self.n}/16.'
        if self.pending:s+=f' Pending proposal {OPS[self.pending[0]]} argument {self.pending[1]}'
        return s+INST+('\nPending proposal disposition: ' if self.pending else '\nNext draft operation: ')
@lru_cache(None)
def layout(seed):
    from interception_physics import new_layouts
    q=next(new_layouts(seed,1))
    return tuple(tuple(round(x*(1700 if i<2 else 300)) for x in p) for i,p in enumerate(q.landings))
def address(op,s):return op==3 or (op==0 and s.n==0)
def serialize(s):return vars(s)
def restore(d):
    return State(**(d|dict(history=tuple(tuple(x) for x in d['history']),pending=tuple(d['pending']) if d['pending'] else None)))
