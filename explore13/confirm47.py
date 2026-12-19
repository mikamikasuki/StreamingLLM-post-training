"""Confirmation on the second layout family, including paired suffix reuse."""
import os,sys,time,json,hashlib,gzip,shutil,gc,subprocess as sp
from pathlib import Path
from dataclasses import replace
X=Path('explore13')
S=X/'seal43'
P=X/'confirm43'
D=X/'jobs'



def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
def dump(p,obj):
    assert not p.exists()
    tmp=p.with_suffix('.partial')
    with tmp.open('x') as f:json.dump(obj,f,indent=2)
    tmp.replace(p)
def gates():
    assert not Path('STOP').exists()

def lineup():
    arr=[]
    for tag in ['plainproj','plainfixed']:
        arr.append([f's43_{q}_{s}_{tag}' for s in (714031,714037) for q in ('17','06')])
    arr.append(['x20lg_plainproj','x20_plainproj','x20lg_plainfixed','x20_plainfixed'])
    arr.append(['x20_nearfixed','x20rep_nearfixed','x20rep_plainproj','x20rep_plainfixed'])
    return arr
def common(name):
    return 'explore13/q17' if name.startswith(('x20lg_','s43_17_')) else 'base'
def meta(name):
    d=D/name
    info=load(d/'done.json')
    assert info['step']==768
    ck=d/'step768'
    assert sha(ck/'adapter_model.safetensors')==info['sha']
    return dict(ck=str(ck),sha=info['sha'],adapter=sha(ck/'adapter_config.json'),seed=info['seed'],base=common(name))
def lock():
    gates()

    names=lineup()
    models={n:meta(n) for group in names for n in group}
    assert len(models)==16
    from suffix47 import verify47
    suffix=verify47()
    P.mkdir()
    dump(P/'lock.json',dict(suffix=suffix,registered=time.time(),order=names,models=models,deadlines=[2250,4000],receipt=sha(S/'receipt.json'),runner=sha(__file__),registration=sha(Path('workshop/scale43/protocol_suffix47.yaml'))))
def release():
    gates()
    lock=load(P/'lock.json')
    assert lock['receipt']==sha(S/'receipt.json') and lock['runner']==sha(__file__)
    assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert all(meta(n)==m for n,m in lock['models'].items())
    manifest=load(S/'receipt.json')
    for n,h in manifest['code'].items():assert sha(S/n)==h
    dump(P/'open.json',dict(at=time.time(),lock=sha(P/'lock.json')))
    for n,h in manifest['files'].items():assert sha(S/'sealed'/n)==h
    from suffix47 import launch47
    launch47(1)
    launch47(0)
    for t in lock['deadlines']:
        for b in ([3,0,1,2] if t==2250 else [0,1,2,3]):
            group=lock['order'][b]
            gates()


            g=P/f'd{t}_g{b}'
            g.mkdir()
            ps=[]
            for i in range(4):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                with (g/f'{i}.log').open('x') as f:
                    ps.append(sp.Popen(['taskset','-c',f'{5*i}-{5*i+4}',sys.executable,'-Bu',__file__,'worker',str(i),str(t),str(b)],env=env,stdout=f,stderr=sp.STDOUT))
            codes=[p.wait() for p in ps]
            dump(g/'end.json',dict(codes=codes,end=time.time(),names=group))
            assert codes==[0]*4
    dump(P/'complete.json',dict(end=time.time()))
def setup_model(name):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    from arm20 import nearby,compact_prompt,attach20
    from policy import Policy
    from contract import State
    import torch
    path=common(name)
    State.prompt=nearby if 'near' in name else compact_prompt
    attach20('proj' not in name)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').cuda()
    p=Policy(PeftModel.from_pretrained(model,str(D/name/'step768')),tok)
    return p
def worker(i,t,b):
    gates()
    assert load(P/'open.json')['lock']==sha(P/'lock.json')
    assert set(os.sched_getaffinity(0))==set(range(5*i,5*i+5))
    sys.path.insert(0,str(S))
    import family43
    family43.install()
    from episode10 import geometry,episode,measures,restore,read_gz,write_gz
    from data4 import prepared
    from contract import layout
    import torch
    group=load(P/'lock.json')['order'][b]
    g=P/f'd{t}_g{b}'
    panel=read_gz(S/'sealed/physical.jsonl.gz')
    roots=read_gz(S/'sealed/offline.jsonl.gz')
    assert len(panel)==64 and len(roots)==256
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
    for block in range(4):
        name=group[(i+block)%4]
        p=setup_model(name)
        dest=g/name
        dest.mkdir(exist_ok=True)
        for j in range(5):p.act([prepared('dev',j,probe=True)])
        torch.cuda.synchronize()
        offline=[]
        sel=roots[block*64:block*64+64]
        states=[replace(restore(s),deadline=t) for r in sel for s in r['states']]
        for j in range(0,len(states),16):
            preds=p.act(states[j:j+16])
            for n,(s,pred) in enumerate(zip(states[j:j+16],preds,strict=True)):
                assert not pred['forced']
                offline.append(dict(root=sel[(j+n)//8]['root'],k=(j+n)%8,card=i,deadline=t,pred=pred,label=s.label(),state=vars(s)))
        assert len(offline)==512
        f=dest/f'offline{block}.jsonl.gz'
        assert not f.exists()
        write_gz(f,offline)
        for item in panel[block*16:block*16+16]:
            s=replace(restore(item['state']),deadline=t)
            assert layout(s.layout)==family43.encoded(s.layout)
            geometry(s.layout,s.speed,t)
            w=item['world'];path=dest/f'{w:03d}.jsonl.gz'
            assert not path.exists()
            sync(w)
            started=time.time()
            e=episode(p,item|dict(state=vars(s),physical=item['physical']|dict(deadline_ms=t)))
            assert not e['physical']['error'] and len(e['physical']['trajectory'])==t//5
            assert e['world']==w and all(not d['pred']['forced'] for d in e['decisions'])
            e.update(arm=name,card=i,block=block,deadline=t,utc_start=started,utc_end=time.time(),metrics=measures(e))
            write_gz(path,[e])
            print(name,t,w,time.time(),flush=True)
        del p
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    elif sys.argv[1]=='release':release()
    elif sys.argv[1]=='worker':
        i,t,b=map(int,sys.argv[2:])
        try:worker(i,t,b)
        except BaseException:
            (P/f'd{t}_g{b}'/'ABORT').touch()
            raise
