"""Independent one-shot runner. Reads a fresh sealed panel only after candidate and source freeze."""
from pathlib import Path
import os,sys,time,json,hashlib,subprocess as sp
X=Path('explore13')
ROOT=X/'jobs/confirmation'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inputs():
    lock=json.loads((X/'nomination.json').read_text())
    receipt=json.loads((X/'receipt.json').read_text())
    assert lock['receipt']==sha(X/'receipt.json')
    assert len(lock['models'])==3 and len(set(q['sha'] for q in lock['models']))==3
    for row in lock['models']:
        ck=X/'jobs'/row['name']/row['step']
        assert sha(ck/'adapter_model.safetensors')==row['sha']
        assert sha(ck/'adapter_config.json')==row['config']
    for k,v in lock['code'].items():assert sha(Path(k))==v
    return lock,receipt
def model(row):
    import policy
    from contract import State
    from arm20 import nearby,attach20
    State.prompt=nearby
    policy.Policy.act=basic
    attach20(row['fixed'])
    return policy.init(0,X/'jobs'/row['name']/row['step'])
def barrier(i):
    root=ROOT/'sync'
    (root/f'{i}_{CARD}').touch(exist_ok=False)
    t=time.time()
    while not all((root/f'{i}_{j}').is_file() for j in range(4)):
        assert time.time()-t<360 and not Path('STOP').exists()
        time.sleep(.01)
def worker():
    global original,basic
    os.sched_setaffinity(0,set(range(5*CARD,5*CARD+5)))
    from episode10 import Oracle,episode,measures
    from data4 import read_gz,restore,write_gz,prepared,State
    from policy import Policy
    import torch,gc
    original=State.prompt
    basic=Policy.act
    lock,receipt=inputs()
    w=read_gz(X/'sealed19/physical.jsonl.gz')
    assert len(w)==64
    names='ABCO'
    rows=lock['models']
    if CARD<3:
        p=model(rows[CARD])
        data=read_gz(X/'sealed19/offline.jsonl.gz')
        assert len(data)==256
        results=[]
        for i in range(0,256,2):
            batch=[restore(x) for r in data[i:i+2] for x in r['states']]
            pred=p.act(batch)
            for j,s in enumerate(batch):
                assert not pred[j]['forced'] and pred[j]['op'] in s.legal()
                results.append(dict(root=i+j//8,slot=j%8,pred=pred[j],label=s.label(),prompt=hashlib.sha256(s.prompt().encode()).hexdigest()))
        write_gz(ROOT/names[CARD]/'offline.jsonl.gz',results)
        del p
        gc.collect();torch.cuda.empty_cache()
    barrier(999)
    for b in range(4):
        idx=(CARD+b)%4
        tag=names[idx]
        if idx<3:
            p=model(rows[idx]);ident=rows[idx]['sha']
            for _ in range(4):p.act([prepared('dev',1,probe=True)])
            torch.cuda.synchronize()
        else:
            from transformers import AutoTokenizer
            State.prompt=original
            class Codec:
                def get_base_model(self):return self
            p=Oracle(Policy(Codec(),AutoTokenizer.from_pretrained('base',local_files_only=True)))
            ident='oracle'
        for item in w[b*16:b*16+16]:
            i=item['world']
            s=restore(item['state'])
            from live4 import geometry
            geometry(s.layout,s.speed,s.deadline)
            dest=ROOT/tag/f'{i:04}.jsonl.gz'
            assert not dest.exists() and not Path('STOP').exists()
            barrier(i)
            now=time.time()
            e=episode(p,item)
            e.update(arm=tag,card=CARD,block=b,pid=os.getpid(),utc_start=now,utc_end=time.time(),cpus=sorted(os.sched_getaffinity(0)),checkpoint=ident,source=receipt['files']['physical'])
            e['metrics']=measures(e)
            write_gz(dest,[e])
            print(tag,i,time.time(),flush=True)
        del p
        gc.collect();torch.cuda.empty_cache()
        barrier(100+b)
def main():
    models=[]
    for name in ['x20_nearfixed','x20_nearproj','x20rep_nearfixed']:
        ck=X/'jobs'/name/'step768'
        models.append(dict(name=name,step='step768',fixed='fixed' in name,sha=sha(ck/'adapter_model.safetensors'),config=sha(ck/'adapter_config.json')))
    with (X/'nomination.json').open('x') as f:
        json.dump(dict(models=models,receipt=sha(X/'receipt.json'),code={str(p):sha(p) for p in [Path(__file__),X/'arm20.py',Path('workshop/cost/episode10.py')]}),f)
    lock,receipt=inputs()
    assert not Path('STOP').exists()
    assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    devices=sp.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    assert len(devices)==4
    ROOT.mkdir(exist_ok=False)
    with (ROOT/'release.json').open('x') as f:json.dump(dict(utc=time.time(),nomination=sha(X/'nomination.json'),panels=receipt['files']),f)
    for k,v in receipt['files'].items():assert sha(X/'sealed19'/(k+'.jsonl.gz'))==v
    for d in ['A','B','C','O','sync']:(ROOT/d).mkdir()
    ps=[]
    for i in range(4):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (ROOT/f'card{i}.log').open('x') as log:ps.append(sp.Popen([sys.executable,'-Bu',__file__,str(i)],env=env,stdout=log,stderr=sp.STDOUT))
    code=[p.wait() for p in ps]
    (ROOT/'end.json').write_text(json.dumps(dict(utc=time.time(),codes=code)))
    assert not any(code)
if __name__=='__main__':
    if len(sys.argv)>1:
        CARD=int(sys.argv[1]);worker()
    else:main()
