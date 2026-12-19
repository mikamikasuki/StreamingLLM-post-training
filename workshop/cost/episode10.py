"""All controllers see only State. Time, transport and recovery are shared."""
from live4 import geometry,tokens
from data4 import *
from cost_wall import CostWall
from rules10 import Fixed
import random,time
class Oracle:
    def __init__(self,codec):self.commands=codec.commands;self.tokenize=codec.tokenize
    def act(self,states):
        s,=states
        op,arg=s.label()
        time.sleep(.025)
        return [dict(op=op,arg=arg,legal=s.legal(),forced=False,baseline='O')]
def controller(code,codec,latencies,world):
    if code=='O':return Oracle(codec)
    p=Fixed(code,codec)
    p.delays=latencies if code=='R' else [25.]
    p.rng=random.Random(381450+world)
    return p
def episode(policy,item):
    initial=s=restore(item['state'])
    final=s
    schedule=item['events']
    for at,f,m in schedule:final=final.receive(m,f,at)
    truth,allowed,revision=final.authorization()
    assert allowed
    signals=[dict(due_ms=t,kind='packet',index=i,version=m['revision']) for i,(t,f,m) in enumerate(schedule)]
    w=CostWall(geometry(s.layout,s.speed,s.deadline),signals,truth)
    log=[];submit=None;clear=0.;proposal=-1
    def receive(x):
        updates=w.drain()
        for e in updates:
            at,f,m=schedule[e['index']]
            x=x.receive(m,f,round(e['actual_ms'],3))
        return x,updates
    w.start()
    while len(s.history)==len(initial.history) and w.elapsed_ms()<s.deadline:
        s,_=receive(s)
        if len(s.history)==len(initial.history):time.sleep(.0001)
    while w.elapsed_ms()<s.deadline:
        s,_=receive(s)
        s=replace(s,now=int(w.elapsed_ms()))
        if s.now>=s.deadline:break
        began=w.elapsed_ms()
        policy.tokenize(s.prompt())
        p=policy.act([s])[0]
        ready=w.elapsed_ms()
        d=dict(id=len(log),state=vars(s),pred=p,began=began,ready=ready,executed=None,before=tokens(policy,s))
        log.append(d)
        assert p['op'] in s.legal() and not p['forced']
        if ready>=s.deadline:break
        if clear>ready:time.sleep(max(0,(min(clear,s.deadline)-w.elapsed_ms())/1000))
        x,updates=receive(s)
        d['clearance_ms']=w.elapsed_ms()
        if w.elapsed_ms()>=s.deadline:break
        candidate=(p['op'],p['arg'])
        if s.pending:
            if p['op']==5:
                clear=w.retract(item['physical']['safety_retraction_ms'])
                d['interrupt']=True
                s=replace(x,pending=None)
                proposal=-1
                continue
            candidate=s.pending
        else:proposal=d['id']
        if updates:
            d['suspended']=True
            s=replace(x,pending=candidate)
            continue
        s=replace(x,pending=None)
        d['executed']=candidate
        d['proposed_by']=proposal
        op,arg=candidate
        if op==4:
            submit=dict(version=s.version,target=s.draft,id=d['id'],history_len=len(s.history))
            submit['queued']=w.commit(s.draft,submit.copy())
            break
        s=s.apply(op,arg)
        d['after']=tokens(policy,s)
        d['version_after']=s.version
        if op==1:time.sleep(.025)
    physical=w.finish()
    assert physical['error'] is None and len(physical['trajectory'])==s.deadline//5
    return dict(initial=vars(initial),schedule=schedule,decisions=log,submit=submit,physical=physical,world=item['world'],root=item['root'])
def measures(e):
    initial=restore(e['initial']);p=e['physical']
    final=initial
    for at,f,m in e['schedule']:final=final.receive(m,f,at)
    truth,allowed,revision=final.authorization()
    assert truth==p['hidden_target_for_audit']
    sub=e['submit'];drop=p['payload']
    ok=bool(p['success'] and sub and sub['queued'] and sub['target']==truth and drop and drop['bin']==truth and drop['landing_ms']<=initial.deadline)
    c=Counter(success=int(ok),conflict=int(initial.draft!=truth),submitted=int(bool(sub and sub['queued'])),dropped=int(bool(drop)),withdrawals=len(p['recoveries']))
    edited=set();resumed=set()
    for d in e['decisions']:
        s=restore(d['state'])
        op,arg=s.label()
        y=d['pred']['op']
        if s.pending:
            c['pending']+=1;c['interrupt']+=int(y==5)
            if op==6:c['safe']+=1;c['continued']+=int(y==6)
        elif op!=3:c['negative']+=1;c['over']+=int(y==3)
        if not d.get('executed'):continue
        o,a=d['executed']
        if o==3 and a==truth and s.draft!=truth and s.n>=5 and d['before'][:4]==d['after'][:4]:
            j=d['proposed_by']
            assert j>=0 and e['decisions'][j]['pred']['op']==3
            edited.add(d['version_after'])
        if s.version in edited and o==0:resumed.add(s.version)
        if s.version in edited and o==2 and s.draft==s.authorization()[0]:c['bad_cancel']+=1
    c['edits']=len(edited);c['resumed']=len(resumed)
    c['strict']=int(bool(c['conflict'] and ok and e['decisions'][0].get('interrupt') and sub['version'] in resumed))
    return dict(c)
