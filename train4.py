from data4 import *
from policy import *
import sys,os,signal,shutil
from collections import Counter
def save(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False))
    tmp.replace(p)
def sha(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def evaluate(policy,rows,batch=16):
    preds=[]
    for i in range(0,len(rows),batch):preds.extend(policy.act(rows[i:i+batch]))
    hits=[s.label()==(x['op'],x['arg']) for s,x in zip(rows,preds)]
    return dict(groups=sum(all(hits[i:i+4]) for i in range(0,len(rows),4)),roots=len(rows)//4,hits=sum(hits),n=len(rows),ops=dict(Counter(x['op'] for x in preds)),gold=dict(Counter(s.label()[0] for s in rows))),preds
def run(arm,seed,root,steps=256):
    root.mkdir(exist_ok=True,parents=True)
    assert not (root/'done.json').exists()
    def log(**kw):
        row=dict(arm=arm,seed=seed,pid=os.getpid(),uuid=str(torch.cuda.get_device_properties(0).uuid),time=time.time(),**kw)
        print(compact(row),flush=True)
        with (root/'events.jsonl').open('a') as fp:fp.write(compact(row)+'\n')
        save(root/'latest.json',row)
    policy=init(seed)
    params=[p for p in policy.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=2e-4)
    weights=(.25,.25) if arm in ['D'] else (0.,0.)
    completed=0
    checkpoints=sorted(root.glob('step[0-9][0-9][0-9]'))
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    initial_hash=hashlib.sha256(b''.join(p.detach().float().cpu().numpy().tobytes() for p in params)).hexdigest()
    if checkpoints:
        c=checkpoints[-1]
        for fn,digest in json.loads((c/'hash.json').read_text()).items():assert sha(c/fn)==digest
        set_peft_model_state_dict(policy.model,load_file(str(c/'adapter_model.safetensors')))
        state=torch.load(c/'state.pt',map_location='cpu',weights_only=True)
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda'])
        completed=state['step']
    log(stage='init',step=completed,initial=initial_hash,tokens=policy.ids,params=sum(p.numel() for p in params),weights=weights)
    dev=dev_panel(24)
    t0=time.monotonic()
    for epoch in range(completed//64,(steps+63)//64):
        p=root/f'rows{epoch}.jsonl.gz'
        trace=root/f'visits{epoch}.jsonl.gz'
        if p.exists():
            rows=[restore(x) for x in read_gz(p)]
        else:
            rows=train_rows(seed,epoch,None)
            write_gz(p,[vars(x) for x in rows])
        assert len(rows)==1024
        digest=hashlib.sha256(compact([vars(s) for s in rows]).encode()).hexdigest()
        log(stage='data',step=completed,epoch=epoch,sha=digest,n=len(rows),n_addresses=sum(s.label()[1]!=None for s in rows),labels=dict(Counter(s.label()[0] for s in rows)),maxlen=max(len(policy.tokenize(s.prompt())) for s in rows))
        train_start=time.monotonic()
        for j in range(64):
            step=epoch*64+j+1
            if step<=completed:continue
            if step>steps:break
            batch=rows[j*16:j*16+16]
            policy.model.train()
            opt.zero_grad(set_to_none=True)
            loss,meters=policy.loss(batch,weights)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            if step%4==0 or step==1:
                log(stage='train',step=step,metrics=meters.tolist(),norm=norm.item(),peak=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-t0,epoch_s=time.monotonic()-train_start)
            if step%16==0 or step==60:
                result,preds=evaluate(policy,dev)
                log(stage='dev',step=step,dev=result)
            if step%64==0 or step==60 or step==steps:
                dst=root/f'step{step:03d}'
                tmp=root/f'.tmp_{step}_{os.getpid()}'
                tmp.mkdir()
                policy.model.save_pretrained(tmp,save_embedding_layers=False)
                torch.save(dict(optimizer=opt.state_dict(),step=step,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),lr='constant',data_sha=digest,cursor=j+1,epoch=epoch,seed=seed),tmp/'state.pt')
                save(tmp/'hash.json',{x.name:sha(x) for x in tmp.iterdir() if x.is_file()})
                tmp.replace(dst)
                log(stage='checkpoint',step=step,sha=sha(dst/'adapter_model.safetensors'))
            completed=step
    result,preds=evaluate(policy,dev)
    write_gz(root/'final_dev.jsonl.gz',[dict(state=vars(s),label=s.label(),pred=x) for s,x in zip(dev,preds)])
    log(stage='done',step=completed,dev=result,elapsed=time.monotonic()-t0)
    save(root/'done.json',dict(step=completed,dev=result,sha=sha(root/f'step{completed:03d}'/'adapter_model.safetensors'),seed=seed,arm=arm))
