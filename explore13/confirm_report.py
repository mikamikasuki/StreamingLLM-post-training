"""Read only closed prediction records. No access to input holdouts."""
import json,gzip,csv,hashlib,sys
from pathlib import Path
from collections import Counter
from contract import restore
import numpy as np
root=Path(sys.argv[1])
assert json.loads((root/'end.json').read_text())['codes']==[0]*4
nomination=root.parents[1]/'nomination.json'
if not nomination.exists():nomination=Path('explore13/nomination.json')
release=json.loads((root/'release.json').read_text())
assert release['nomination']==hashlib.sha256(nomination.read_bytes()).hexdigest()
models=json.loads(nomination.read_text())['models']
assert len(models)==3
records=[]
worlds={}
offline={}
def CI(panel,metric,values):
    n=len(values['A'])
    k=1 if panel=='offline' else 2
    counts=np.random.default_rng(81372).multinomial(n//k,[k/n]*(n//k),size=10000)
    terms={**values,'A-B':values['A']-values['B'],'C-B':values['C']-values['B']}
    for tag,v in terms.items():
        denom=n//2 if metric=='strict' else n
        if metric=='strict':assert not v[::2].any()
        lo,hi=np.percentile(counts@v.reshape(-1,k).sum(1)/denom,[2.5,97.5])
        records.append(dict(panel=panel,metric=metric,arm=tag,count=int(v.sum()),denominator=denom,estimate=float(v.sum()/denom),lower95=lo,upper95=hi))
for idx,a in enumerate('ABCO'):
    if idx<3:
        seq=[json.loads(l) for l in gzip.open(root/a/'offline.jsonl.gz')]
        assert [(r['root'],r['slot']) for r in seq]==[(i,k) for i in range(256) for k in range(8)]
        if idx==0:labels=[r['label'] for r in seq]
        else:assert labels==[r['label'] for r in seq]
        assert all(not r['pred']['forced'] for r in seq)
        offline[a]=np.array([int(r['label']==[r['pred']['op'],r['pred']['arg']]) for r in seq]).reshape(-1,8)
    panel=[]
    for i in range(64):
        with gzip.open(root/a/f'{i:04}.jsonl.gz') as f:e=json.loads(f.readline());assert not f.read()
        assert e['source']==release['panels']['physical'] and e['world']==i and e['root']==i//2
        assert e['arm']==a and e['card']==(idx-i//16)%4
        assert e['cpus']==list(range(5*e['card'],5*e['card']+5))
        assert e['checkpoint']==('oracle' if idx==3 else models[idx]['sha'])
        assert all(not d['pred']['forced'] for d in e['decisions'])
        assert len(e['physical']['trajectory'])==450 and not e['physical']['error']
        assert e['metrics']['conflict']==i%2
        c=Counter(e['metrics'])
        if i%2:
            for d in e['decisions']:
                c['binding_decisions']+=1
                c['binding_correct']+=int(restore(d['state']).label()==(d['pred']['op'],d['pred']['arg']))
            c['binding_timeout']+=int(e['decisions'][-1]['ready']>=e['initial']['deadline'])
        panel.append(c)
    worlds[a]=panel
for j,stage in enumerate(['conflict','old_target','revise_correct','revise_wrong','edited_emit','edited_commit','commit_correct','commit_stale']):
    CI('offline',stage,{a:v[:,j] for a,v in offline.items()})
for label,cols in [('all8',range(8)),('revision_pair',[2,3]),('commit_pair',[6,7])]:
    CI('offline',label,{a:v[:,cols].min(axis=1) for a,v in offline.items()})
for metric in ['success','strict','submitted']:
    CI('wall',metric,{a:np.array([x[metric] for x in z]) for a,z in worlds.items()})
for a,z in worlds.items():
    c=sum(z,Counter())
    for hit,total in [('binding_correct','binding_decisions'),('continued','safe'),('over','negative'),('bad_cancel','edits'),('interrupt','pending')]:
        records.append(dict(panel='wall',metric=hit,arm=a,count=c[hit],denominator=c[total],estimate=c[hit]/c[total] if c[total] else 'NA'))
with (root.parent.parent/'confirmation_counts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
for r in records:
    if r['metric'] in ['all8','success','strict','continued','over','bad_cancel'] and len(r['arm'])==1:print(r['panel'],r['metric'],r['arm'],r['count'],r['denominator'])
