import json, gzip
from pathlib import Path
def score(e):
    p=e['physical'];sub=e['submit'];drop=p['payload'];truth=p['hidden_target_for_audit']
    cutoff=e['initial']['deadline']
    hit=int(bool(p['success'] and sub and sub['queued'] and sub['target']==truth and drop and drop['bin']==truth and drop['landing_ms']<=cutoff))
    c=int(e['initial']['draft']!=truth)
    ed=set();resumed=set()
    for d in e['decisions']:
        if not d.get('executed'):continue
        op,a=d['executed'];s=d['state']
        if op==3 and a==truth and s['draft']!=truth and s['n']>=5 and d['before'][:4]==d['after'][:4]:
            assert e['decisions'][d['proposed_by']]['pred']['op']==3
            ed.add(d['version_after'])
        if op==0 and s['version'] in ed:resumed.add(s['version'])
    strict=int(bool(c and hit and e['decisions'][0].get('interrupt') and sub['version'] in resumed))
    keep=int(not c and hit and not any(d['pred']['op']==5 for d in e['decisions']))
    return c,hit,strict,strict+keep

if __name__=='__main__':
    d=Path('explore13/confirm43')
    lock=json.loads((d/'lock.json').read_text())
    for ms in lock['deadlines']:
        for i,group in enumerate(lock['order']):
            for name in group:
                panel=d/f'd{ms}_g{i}'/name
                totals=[0]*4
                late=[]
                for w in range(64):
                    with gzip.open(panel/f'{w:03d}.jsonl.gz') as f:
                        e=json.load(f)
                    assert e['world']==w and e['arm']==name and e['deadline']==ms
                    if w%2:
                        late.append(e['decisions'][-1]['ready']-ms)
                    totals=[a+b for a,b in zip(totals,score(e))]
                assert totals[0]==32
                from statistics import median
                print('binding late',sum(x>=0 for x in late),'/32 signed median ms',median(late))
                print(ms,name,'physical',totals[1],'/64 strict',totals[2],'/32 joint',totals[3],'/64')
