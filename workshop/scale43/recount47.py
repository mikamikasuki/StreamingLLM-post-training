"""Post-lock evaluation of closed traces only. No access to inputs or any model."""
from pathlib import Path
import gzip,json,csv,statistics as st,hashlib
import numpy as np
from latency import score
P=Path('workshop/scale43')
D=Path('explore13/confirm43')
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,z):
    tmp=P/(f+'.part')
    with tmp.open('w',newline='') as stream:
        w=csv.DictWriter(stream,list(z[0]));w.writeheader();w.writerows(z)
    tmp.replace(P/f)
def med(v):
    z=[x for x in v if x is not None]
    return round(st.median(z),4) if z else 'NA'
def one(e,short,idx,w):
    assert (e['card']+w//16)%4==idx and w==e['world']
    assert e['deadline']==e['initial']['deadline']==2250 and len(e['physical']['trajectory'])==450 and not e['physical']['error']
    c,h,s,j=score(e)
    assert c==w%2 and (h,s)==(e['metrics']['success'],e['metrics']['strict'])
    p=e['physical'];ds=e['decisions'];v=p['commit']
    first=next((i for i,d in enumerate(ds) if d['pred']['op']==3),len(ds))
    tok=retained=0;wait=0
    for i,d in enumerate(ds):
        assert not d['pred']['forced']
        k=d['pred']['op']
        nt=3+int(k==3 or k==0 and d['state']['n']==0)
        if e['arm']=='OM':assert len(d['pred']['token_ms'])==nt
        if i>=first:tok+=nt
        if d.get('retained_suffix_tokens'):
            assert short and d['executed'][0]==0 and d['state']['n']==5 and d['retained_suffix_tokens']==10
            assert d['after'][6:]==locked['commands'][d['state']['draft']][6:]
            retained+=1
        a=d['began'];b=min(2250,d['ready'])
        wait+=max(0,b-a-sum(max(0,min(b,y)-max(a,x)) for x,y in p['recoveries']))
    if 'detail' in e:
        assert abs(wait-e['detail']['wait'])<.001 and tok==e['detail']['after']
    sub=e['submit']
    queued=int(bool(sub and sub['queued']))
    t=v['attempts'][0]['submitted_ms'] if queued else None
    app=v.get('application')
    applied=app['actual_ms'] if app else None
    return dict(world=w,card=e['card'],conflict=c,strict=s,physical=h,joint=j,clean=j if not c else 0,submitted=queued,retained=retained,tokens_since_edit=tok if first<len(ds) else None,wait_fraction=wait/2250,submit_ms=t,takeover_ms=applied)
def main():
    global locked
    assert read(D/'open.json')['lock']==sha(D/'lock.json')
    locked=read(D/'lock.json')['suffix']
    assert locked['files']['workshop/scale43/protocol_suffix47.yaml']==sha(P/'protocol_suffix47.yaml')
    names=locked['order']
    assert names==read(P/'protocol_suffix47.yaml')['order']
    for tag in ['runtime1','runtime0','d2250_g3']:
        assert read(D/tag/'end.json')['codes']==[0]*4
    titles=['Draft-visible fixed symbol, seed 1','Draft-visible fixed symbol, seed 2','Draft-visible second target, seed 1','Matched oracle']
    out=[];counts=[];effects=[]
    rs=np.random.default_rng(4701).integers(0,32,(10000,32))
    for idx,name in enumerate(names):
        both={};source={}
        for short in [0,1]:
            tag='runtime1' if short else ('d2250_g3' if idx<2 else 'runtime0')
            z=[]
            for w in range(64):
                file=D/tag/name/f'{w:03d}.jsonl.gz'
                with gzip.open(file) as f:e=json.load(f)
                assert e['arm']==name and int(e.get('short',0))==short
                assert source.setdefault(w,(e['schedule'],e['initial'],e['card']))==(e['schedule'],e['initial'],e['card'])
                row=dict(policy=titles[idx],runtime='retain' if short else 'original',file=str(file.relative_to(D)),sha256=sha(file),**one(e,short,idx,w))
                z.append(row);out.append(row)
            both[short]=z
            c=z[1::2]
            summary=dict(policy=titles[idx],runtime=z[0]['runtime'])
            for k in ['strict','submitted','retained','clean','physical','joint']:
                v=c if k in ['strict','submitted','retained'] else z[::2] if k=='clean' else z
                summary[k]=str(sum(r[k] for r in v))+'/'+str(len(v))
            for k in ['tokens_since_edit','submit_ms','takeover_ms']:
                summary[k]=med(r[k] for r in c)
                summary[k+'_n']=sum(r[k] is not None for r in c)
            summary['wait_mean']=st.mean(r['wait_fraction'] for r in c)
            counts.append(summary)
            print(summary)
        for metric in ['strict','clean','physical','joint','submitted']:
            diff=np.array([r[metric]-l[metric] for l,r in zip(both[0],both[1])])
            if metric in ('strict','submitted'):diff=diff[1::2]
            elif metric=='clean':diff=diff[::2]
            ci=np.percentile(diff.reshape(32,-1).mean(1)[rs].mean(1),[2.5,97.5])
            effects.append(dict(policy=titles[idx],metric=metric,n=len(diff),gain=int((diff>0).sum()),loss=int((diff<0).sum()),delta_pp=100*diff.mean(),lo_pp=100*ci[0],hi_pp=100*ci[1]))
    assert len(out)==512
    write('suffix_worlds.csv',out);write('suffix_summary.csv',counts);write('suffix_effects.csv',effects)
    print('both pass',all(v['delta_pp']>0 if v['metric']=='strict' else v['delta_pp']>=0 for v in effects[:10] if v['metric'] in ('strict','clean')))
if __name__=='__main__':main()
