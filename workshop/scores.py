"""Independent aggregation of native choices. No model loads, no fallback actions."""
from contract import *
from collections import Counter
import math
def terminal(e):
    phy=e['physical']
    x=restore(e['initial'])
    assert phy['clock']['dt_ms']==5 and phy['clock']['settle_ticks']==10
    assert len(phy['trajectory'])==x.deadline//5
    assert phy['error'] is None
    final=x
    for at,f,m in e['schedule']:final=final.receive(m,f,at)
    truth,allowed,version=final.authorization()
    assert allowed and truth==phy['hidden_target_for_audit']
    app=phy['commit']['application']
    sub=e['submit']
    committed=bool(sub and sub['queued'])
    takeover=bool(app and committed)
    auth=False
    if takeover:
        d=e['decisions'][sub['id']]
        s=restore(d['state'])
        assert app['index']==sub['target']==s.draft and sub['version']==s.version and app['decision_id']['version']==s.version
        assert d['executed'][0]==4 and s.n==16 and not d['pred']['forced']
        auth=s.authorization()==(truth,True,version) and s.draft==truth
    # Independent threshold re-score using measured maximum, separate from protocol authorization.
    success=takeover and phy['settle_max_distance_m']<.02
    assert success==phy['success']
    return dict(submitted=int(committed),takeover=int(takeover),authorized=int(auth),physical=int(success),success=int(auth and success))
def chain(e,finish):
    decisions=e['decisions']
    initial=restore(e['initial'])
    counter=Counter()
    physical=e['physical']
    submission=next((a['submitted_ms'] for a in physical['commit']['attempts'] if a['result']=='queued'),math.inf)
    details=[]
    for index,(at,f,m) in enumerate(e['schedule']):
        arrival=next((v['actual_ms'] for v in physical['events'] if v['index']==index),None)
        if m['type']!='assign' or m['authority']!='verified':continue
        z=dict(index=index,arrival=arrival,written=0,encoded=0,edited=0,resumed=0,submitted=0,takeover=0,physical=0)
        details.append(z)
        if arrival is None or arrival>=submission:continue
        # Last completed edit before arrival, including operations that completed in an earlier callback.
        draft=None;n=0;version=0
        for d in decisions:
            if d['ready']>arrival:break
            if not d.get('after'):
                if d.get('executed') and d['executed'][0]==2:draft=None;n=0;version=d['version_after']
                continue
            prev=restore(d['state'])
            op,a=d['executed']
            if op==3 or (op==0 and prev.n==0):draft=a
            n=len(d['after']);version=d['version_after']
        if n<5 or draft==m['target']:continue
        z['written']=1
        candidates=[d for d in decisions if d['began']>=arrival and len(d['state']['history'])>index and d['began']<submission and d['ready']<initial.deadline]
        if not candidates:continue
        first=candidates[0]
        z['encoded']=1
        z['reaction_ms']=first['ready']-arrival
        # A correct I/K can precede the first executed action, but a stale edit cannot count.
        candidates=[d for d in candidates if d['executed'] and d['executed'][0] in (0,1,2,3,4)]
        if not candidates:continue
        d=candidates[0]
        op,arg=d['executed']
        s=restore(d['state'])
        if op!=3 or arg!=m['target'] or d['pred']['forced'] or s.version!=version or s.draft!=draft or s.n<5:continue
        if s.authorization()[0]!=arg or d['before'][:4]!=d.get('after',[])[:4]:continue
        if d['pred']['op']!=3:continue
        z['edited']=1
        edit_version=d['version_after']
        resumed=any(t['id']>d['id'] and t['state']['version']==edit_version and t.get('executed') and t['executed'][0]==0 and t.get('after') and len(t['after'])>len(t['before']) for t in decisions)
        z['resumed']=int(resumed)
        if not resumed or not finish['submitted'] or e['submit']['version']!=edit_version:continue
        z['submitted']=1
        z['takeover']=int(finish['authorized'])
        z['physical']=int(finish['success'])
    return details
def score_event(e):
    z=terminal(e);counts=Counter()
    for d in e['decisions']:
        s=restore(d['state']);p=d['pred']
        op,a=s.label()
        assert p['legal']==s.legal() and p['op'] in p['legal'] and not p['forced']
        assert len(p['legal'])>=2
        counts['decisions']+=1
        counts['required_'+OPS[op]]+=1
        counts['chosen_'+OPS[p['op']]]+=1
        counts['correct_'+OPS[op]]+=int((p['op'],p['arg'])==(op,a))
        counts['overedit']+=int(op!=3 and p['op']==3)
        counts['premature']+=int(op!=4 and p['op']==4)
        counts['miss']+=int(op==3 and (p['op'],p['arg'])!=(op,a))
        if s.pending:counts['inflight']+=1
    stages=chain(e,z)
    return dict(arm=e['arm'],world=e['world'],layout=e['initial']['layout'],schedule=e['world']%8,**z,counts=dict(counts),corrections=stages,overload=len(stages)>0 and not all(q['written'] for q in stages))
