import json,hashlib,os,sys,time,datetime,subprocess as sp,shutil
from pathlib import Path
X=Path('explore13')
D=X/'scan30'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,z):
    assert not path.exists(),path
    tmp=path.with_suffix('.part')
    with tmp.open('x') as f:json.dump(z,f,indent=2)
    tmp.replace(path)
def read(p):return json.loads(p.read_text())
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def verify():

    p=read(X/'protocol30.yaml')
    assert p['deadline_ms']==list(range(2250,4001,250))
    return p
def valid():
    assert not Path('STOP').exists() and not (D/'STOP').exists()
def group(label,args):
    valid()
    assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    devs=sp.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    assert len(devs)==4
    g=D/label
    g.mkdir()
    dump(g/'args.json',args|dict(start=utc(),devices=devs))
    if label!='profile':
        for name in args['names']:
            for ms in args['grid']:(D/'episodes'/name/str(ms)).mkdir(parents=True,exist_ok=False)
    ps=[]
    for i in range(4):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devs[i],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (g/f'{i}.log').open('x') as f:ps.append(sp.Popen([sys.executable,'-Bu',__file__,'worker',label,str(i)],env=env,stdout=f,stderr=sp.STDOUT))
    codes=[q.wait() for q in ps]
    dump(g/'end.json',dict(codes=codes,end=utc()))
    assert codes==[0]*4,label
def worker(label,i):
    os.sched_setaffinity(0,set(range(5*i,5*i+5)))
    import controller30 as c
    from episode10 import episode,measures,geometry,restore,read_gz,write_gz
    import gc,torch
    from dataclasses import replace
    g=D/label
    cfg=read(g/'args.json')
    if label=='profile':
        z=c.profile(i)
        dump(g/f'{i}.json',z)
        print('profile',len(z),flush=True)
        return
    lock=read(D/'policy_lock.json')
    assert sha(X/'worlds30.jsonl.gz')==lock['worlds']
    assert sha(D/'profile'/f'{i}.json')==lock['profiles'][i]
    pool=c.pool_for(read(D/'profile'/f'{i}.json'))
    learned=cfg['learned']
    if learned:
        assert sha(D/'protocol30.yaml')==cfg['final'] and (D/'baseline_complete.json').exists()
    else:codec=c.codec()
    panel=read_gz(X/'worlds30.jsonl.gz')
    assert len(panel)==64
    grid=cfg['grid']
    def sync(index):
        p=g/f'sync{i}'
        t=g/f'pending{i}'
        t.write_text(str(index))
        t.replace(p)
        start=time.time()
        while True:
            if (g/'ABORT').exists():raise RuntimeError('peer error')
            if all((g/f'sync{j}').exists() and int((g/f'sync{j}').read_text())>=index for j in range(4)):return
            valid()
            if time.time()-start>240:raise TimeoutError(index)
            time.sleep(.005)
    for b in range(4):
        name=cfg['names'][(i+b)%4]
        if learned:
            ident=c.ident(name)
            assert ident==lock['models'][name]
            model=c.load_policy(name)
        for row in panel[16*b:16*b+16]:
            j=row['world']
            for l in range(len(grid)):
                valid()
                ms=grid[(j+l)%len(grid)]
                st=replace(restore(row['state']),deadline=ms)
                item=row|dict(state=vars(st),physical=row['physical']|dict(deadline_ms=ms))
                geometry(st.layout,st.speed,ms)
                dest=D/'episodes'/name/str(ms)/f'{j:03d}.jsonl.gz'
                assert not dest.exists()
                p=model if learned else c.baseline(name,codec,pool,j)
                sync(j*len(grid)+l)
                started=time.time()
                e=episode(p,item)
                ended=time.time()
                e.update(arm=name,card=i,block=b,cpus=sorted(os.sched_getaffinity(0)),deadline=ms,utc_start=started,utc_end=ended,source=lock['worlds'],policy_hash=ident['weights'] if learned else name)
                assert len(e['physical']['trajectory'])==ms//5 and not e['physical']['error']
                assert e['world']==j and all(not d['pred']['forced'] for d in e['decisions'])
                m=measures(e)
                assert m['conflict']==j%2
                e['metrics']=m
                write_gz(dest,[e])
                ds=e['decisions']
                summary=dict(name=name,ms=ms,world=j,root=j//2,card=i,block=b,utc_start=started,utc_end=ended,sha=sha(dest),n=len(ds),mistakes=sum(restore(d['state']).label()!=(d['pred']['op'],d['pred']['arg']) for d in ds),late=int(ds[-1]['ready']>=ms),last_op=ds[-1]['pred']['op'],draft_len=ds[-1]['state']['n'],latencies=[round(d['ready']-d['began'],4) for d in ds],targets=[d['pred'].get('injected_target_ms',0) for d in ds],fallback=sum(d['pred'].get('fallback',0) for d in ds),**m)
                with (g/f'counts{i}.jsonl').open('a') as f:f.write(json.dumps(summary)+'\n')
                print(time.time(),name,j,ms,flush=True)
                del p
        if learned:del model
        gc.collect();torch.cuda.empty_cache()
def collect(label):
    g=D/label
    args=read(g/'args.json')
    assert read(g/'end.json')['codes']==[0]*4
    z=[json.loads(s) for i in range(4) for s in (g/f'counts{i}.jsonl').read_text().splitlines()]
    assert len(z)==len(args['grid'])*256
    expected={(a,t,w) for a in args['names'] for t in args['grid'] for w in range(64)}
    assert expected=={(r['name'],r['ms'],r['world']) for r in z}
    assert all(r['name']==args['names'][(r['card']+r['world']//16)%4] for r in z)
    return z
def count(z,tag,ms,field):
    s=[r for r in z if r['name']==tag and r['ms']==ms]
    assert len(s)==64
    return sum(r[field] for r in s)
def refine(z,grid):
    brackets={}
    extra=set()
    for name,k in [('OM','strict'),('X','success')]:
        v=[count(z,name,t,k) for t in grid]
        idx=next((i for i,y in enumerate(v) if y>0),None)
        pair=None if not idx else grid[idx-1:idx+1]
        brackets[name]=dict(metric=k,raw=v,bracket=pair,censor='right' if idx is None else 'left' if idx==0 else None)
        if pair:extra.update([pair[0]+100,pair[0]+200])
    return brackets,sorted(extra)
def main():
    p=verify()

    valid()
    D.mkdir()
    import controller30 as c
    models={n:c.ident(n) for cohort in p['learned'] for n in cohort}
    source=[*X.glob('*.py'),Path('workshop/text12.py'),Path('workshop/rules10.py'),Path('workshop/cost/cost_wall.py'),Path('workshop/cost/episode10.py'),Path('contract.py'),Path('policy.py'),Path('data4.py'),Path('live4.py'),Path('base/model.safetensors'),Path('base/tokenizer.json')]
    dump(D/'sources.json',{str(path):sha(path) for path in source})
    group('profile',{})
    dump(D/'policy_lock.json',dict(utc=utc(),models=models,profiles=[sha(D/'profile'/f'{i}.json') for i in range(4)],worlds=sha(X/'worlds30.jsonl.gz'),protocol=sha(X/'protocol30.yaml'),sources=sha(D/'sources.json')))
    dump(D/'release.json',dict(utc=utc(),lock=sha(D/'policy_lock.json')))
    grid=p['deadline_ms']
    z=[];hashes={}
    for phase in ('initial','refined'):
        current=grid if phase=='initial' else extra
        if current:
            for i,names in enumerate(p['controls']):
                label=f'{phase}_{i}'
                group(label,dict(grid=current,names=names,learned=False))
                z+=collect(label)
                for j in range(4):
                    f=D/label/f'counts{j}.jsonl'
                    hashes[str(f)]=sha(f)
        if phase=='initial':
            bounds,_=refine(z,grid)
            extra=p['extra']  # Replay the published grid even if hardware changes the transitions.
            dump(D/'brackets.json',dict(utc=utc(),bounds=bounds,extra=extra))
    from rules33 import gate
    final=sorted(grid+extra)
    dump(D/'gates.json',gate(z,final))
    p['revisions'].append(dict(at_utc=utc(),prior=sha(X/'protocol30.yaml'),bounds=bounds,extra=extra,final_grid=final,control_files=hashes))
    p['final_grid']=final
    dump(D/'protocol30.yaml',p)
    h=sha(D/'protocol30.yaml')
    dump(D/'baseline_complete.json',dict(utc=utc(),n=len(z),final=h))
    for i,names in enumerate(p['learned']):



        label=f'model_{i}'
        group(label,dict(grid=[3000],names=names,learned=True,final=h))
        collect(label)
    dump(D/'complete.json',dict(utc=utc(),protocol=h))
if __name__=='__main__':
    if sys.argv[1]=='run':main()
    elif sys.argv[1]=='worker':
        try:worker(sys.argv[2],int(sys.argv[3]))
        except BaseException:
            (D/sys.argv[2]/'ABORT').touch()
            raise
    elif sys.argv[1]=='check':
        p=verify()
        import controller30 as c
        print(len([c.ident(n) for ns in p['learned'][:3]+p['learned'][5:] for n in ns]))
        print(c.codec().commands[0])
