"""Post hoc comparison using real time from the same episode origin, no simulation."""
import json,gzip,csv,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
def save(name,rows):
 with (P/(name+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def record(e):
 p=e['physical'];d=e['decisions'];om=e['arm']=='OM'
 assert [v['pred']['op'] for v in d]==[5,3,6]+[0]*11+[4]
 assert d[0]['interrupt'] and d[1]['suspended'] and d[2]['executed'][0]==3 and d[2]['proposed_by']==1
 assert [v['executed'][0] for v in d[3:]]==[0]*11+[4]
 assert all(not v['pred']['forced'] for v in d)
 t=[3+int(v['pred']['op']==3 or v['pred']['op']==0 and v['state']['n']==0) for v in d]
 if om:
    assert [len(v['pred']['token_ms']) for v in d]==t
 else:assert all('digit' in v['pred'] and 'projected' in v['pred'] for v in d)
 c=p['commit'];s,=c['attempts'];a=c['application']
 assert a['decision_id']==s['decision_id'] and s['result']=='queued' and a['index']==s['index']
 start,stop=p['recoveries'][0]
 assert len(p['recoveries'])==1 and abs(stop-start-1000)<.001
 assert max(d[1]['ready'],p['events'][1]['actual_ms'])<stop<=d[2]['began']
 ts=dict(arrival=p['events'][0]['actual_ms'],first=d[0]['ready'],revise=d[1]['ready'],resume_check_start=d[2]['began'],edit=d[2]['clearance_ms'],first_emit=d[3]['clearance_ms'],last_emit=d[-2]['clearance_ms'],submit=s['submitted_ms'],takeover=a['actual_ms'])
 stages={}
 prev=0
 for k,v in ts.items():
    assert v>=prev
    stages[k]=v-prev;prev=v
 assert abs(sum(stages.values())-ts['takeover'])<1e-5
 stages.update(arrival_to_submit=ts['submit']-ts['arrival'],submit_absolute=ts['submit'],takeover_absolute=ts['takeover'],after_edit_to_submit=ts['submit']-ts['edit'],first_emit_to_submit=ts['submit']-ts['first_emit'],revise_to_edit=ts['edit']-ts['revise'],retraction=stop-start,pre_proposal_calls=1,pre_proposal_tokens=t[0],before_execution_calls=2,before_execution_tokens=sum(t[:2]),through_edit_calls=3,through_edit_tokens=sum(t[:3]),all_calls=len(d),all_tokens=sum(t))
 stages.update({f'decision_{i:02}_ms':v['ready']-v['began'] for i,v in enumerate(d)})
 return stages,ts
q={};events={};raw=[]
def traces():
 root=Path('explore13/scan30')
 groups=json.loads((root/'protocol30.yaml').read_text())['learned']
 for name in ['OM']+sum(groups,[]):
    for w in range(1,64,2):
        with gzip.open(root/'episodes'/name/'3000'/f'{w:03d}.jsonl.gz') as f:
            yield f.read()
for l in traces():
 e=json.loads(l);a=e['arm'];j=e['world']
 assert j%2 and e['deadline']==3000 and (a,j) not in q
 q[a,j],ts=record(e);events[a,j]=(e['schedule'],e['initial'],[v['executed'] for v in e['decisions']])
 raw.append(dict(policy=a,world=j,card=e['card'],second_packet_ms=e['physical']['events'][1]['actual_ms'],**ts,**{k:v for k,v in q[a,j].items() if k not in ts}))
assert len(q)==288
pairs=[];summary=[];pooled=[]
for a in sorted({a for a,j in q}-{'OM'}):
 for j in range(1,64,2):
    assert events[a,j]==events['OM',j]
    pairs.append(dict(policy=a,world=j,**{k:v-q['OM',j][k] for k,v in q[a,j].items()}))
for a in sorted({a for a,j in q}-{'OM'})+['all']:
 z=[r for r in pairs if a=='all' or r['policy']==a]
 summary.append(dict(policy=a,n=len(z),**{k:statistics.median(v[k] for v in z) for k in q['OM',1]}))
 for k in q['OM',1]:
    m=statistics.median
    pooled.append(dict(policy=a,stage=k,n=len(z),oracle=m(q['OM',r['world']][k] for r in z),learned=m(q[r['policy'],r['world']][k] for r in z),median_paired_delta=m(r[k] for r in z),mean_paired_delta=statistics.mean(r[k] for r in z)))
save('stage3000_times',raw);save('stage3000_pairs',pairs);save('stage3000_medians',summary);save('stage3000_comparison',pooled)
for v in pooled:
 if v['policy']=='all':print(v['stage'],*(round(a,3) for a in list(v.values())[3:]))
