from confirm47 import *
T=Path('workshop/scale43/protocol_suffix47.yaml')
def verify47():
    from tokenizers import Tokenizer
    from contract import compact
    tok=Tokenizer.from_file('base/tokenizer.json')
    cfg=load(T)
    cmds=[tok.encode(compact(dict(target_index=i,tool='set_target',command_version=1)),add_special_tokens=False).ids for i in range(4)]
    assert all(len(c)==16 and c[4]==15+i and c[6:]==cfg['suffix_ids'] for i,c in enumerate(cmds))
    assert all([k for k in range(16) if a[k]!=b[k]]==[4] for a in cmds for b in cmds if a!=b)
    files=[T,Path(__file__),X/'confirm47.py',X/'episode34.py',X/'controller30.py',Path('base/tokenizer.json'),Path('workshop/cost/episode10.py'),Path('contract.py'),Path('policy.py')]
    profiles=[X/f'scan30/profile/{i}.json' for i in range(4)]
    assert [sha(f) for f in profiles]==load(X/'scan30/policy_lock.json')['profiles']
    assert cfg['order'][:2]==lineup()[3][:2]
    return dict(order=cfg['order'],commands=cmds,suffix=tok.decode(cmds[0][6:]),models={n:meta(n) for n in cfg['order'][:-1]},files={str(f):sha(f) for f in files+profiles})
def launch47(short):
    gates()
    assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    parent=load(P/'lock.json')
    assert parent['suffix']==verify47()
    g=P/f'runtime{short}'
    g.mkdir()
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    ps=[]
    for i in range(4):
        with (g/f'{i}.log').open('x') as f:
            ps.append(sp.Popen(['taskset','-c',f'{5*i}-{5*i+4}',sys.executable,'-Bu',__file__,str(i),str(short)],env=env|dict(CUDA_VISIBLE_DEVICES=str(i)),stdout=f,stderr=sp.STDOUT))
    codes=[p.wait() for p in ps]
    dump(g/'end.json',dict(end=time.time(),codes=codes,retained=short,order=parent['suffix']['order']))
    assert not any(codes)
def run(i,short,g):
    gates()
    assert load(P/'open.json')['lock']==sha(P/'lock.json')
    assert set(os.sched_getaffinity(0))==set(range(i*5,i*5+5))
    sys.path.insert(0,str(S))
    import family43
    family43.install()
    from episode10 import geometry,measures,restore,read_gz,write_gz
    import torch,episode34,controller30 as c
    from data4 import prepared
    from contract import layout
    group=load(P/'lock.json')['suffix']['order']
    panel=read_gz(S/'sealed/physical.jsonl.gz')
    assert len(panel)==64
    pool=c.pool_for(load(X/f'scan30/profile/{i}.json'))
    def sync(k):
        tmp=g/f'{i}.syncpart'
        tmp.write_text(str(k));tmp.replace(g/f'{i}.sync')
        start=time.time()
        while True:
            gates()
            if (g/'ABORT').exists():raise RuntimeError('peer failed')
            if all((g/f'{j}.sync').exists() and int((g/f'{j}.sync').read_text())>=k for j in range(4)):return
            if time.time()-start>180:raise TimeoutError(k)
            time.sleep(.005)
    for b in range(4):
        idx=(i+b)%4;name=group[idx]
        skip=not short and idx<2
        if not skip:
            if name=='OM':model=c.codec()
            else:
                model=setup_model(name)
                for j in range(5):model.act([prepared('dev',j,probe=True)])
                torch.cuda.synchronize()
            dest=g/name
            dest.mkdir(exist_ok=True)
        for item in panel[b*16:b*16+16]:
            w=item['world']
            if skip:
                sync(w)
                continue
            s=replace(restore(item['state']),deadline=2250)
            assert layout(s.layout)==family43.encoded(s.layout)
            geometry(s.layout,s.speed,2250)
            policy=c.baseline(name,model,pool,w) if name=='OM' else model
            f=dest/f'{w:03d}.jsonl.gz'
            assert not f.exists()
            sync(w)
            started=time.time()
            e=episode34.run(policy,item|dict(state=vars(s),physical=item['physical']|dict(deadline_ms=2250)),bool(short))
            assert not e['physical']['error'] and len(e['physical']['trajectory'])==450 and not any(d['pred']['forced'] for d in e['decisions'])
            e.update(arm=name,card=i,block=b,deadline=2250,short=short,utc_start=started,utc_end=time.time(),metrics=measures(e),detail=episode34.detail(e))
            write_gz(f,[e])
            print(time.time(),name,w,flush=True)
            del policy
        if not skip:
            del model
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    if sys.argv[1]=='check':
        assert not P.exists()
        print(json.dumps(verify47()))
    else:
        i,short=map(int,sys.argv[1:]);g=P/f'runtime{short}'
        try:run(i,short,g)
        except BaseException:
            (g/'ABORT').touch();raise
