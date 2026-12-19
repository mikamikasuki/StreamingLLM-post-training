import torch, time, json, os
from torch.nn import functional as F
from contract import *
from pathlib import Path
def js(a,b):
    logm=torch.logaddexp(a,b)-0.6931471805599453
    return ((a.exp()*(a-logm)).sum(-1)+(b.exp()*(b-logm)).sum(-1))*.5
def flip(a,b,i,j,margin=.5):
    u=torch.arange(len(i),device=a.device)
    return (F.relu(margin-a[u,i]+a[u,j])+F.relu(margin-b[u,j]+b[u,i]))/2
def pairs(p,q,labels,params):
    # contiguous four-branch roots: meaning 0 formats 0/1 then meaning 1 formats 0/1
    z=p.sum()*0
    ops=p.reshape(-1,4,7)
    ads=q.reshape(-1,4,4)
    y=labels.reshape(-1,4)
    a=params.reshape(-1,4)
    fmt=js(ops[:,::2],ops[:,1::2]).mean()
    valid=(a[:,::2]>=0)
    fmt=fmt+(js(ads[:,::2],ads[:,1::2])*valid).sum()/valid.sum().clamp_min(1)
    x,y1=y[:,:2].flatten(),y[:,2:].flatten()
    u,v=a[:,:2].flatten(),a[:,2:].flatten()
    change=x!=y1
    arg=(~change)&(u!=v)&(u>=0)&(v>=0)
    na=change.sum()+arg.sum()
    m=flip(ops[:,:2].reshape(-1,7),ops[:,2:].reshape(-1,7),x,y1)
    n=flip(ads[:,:2].reshape(-1,4),ads[:,2:].reshape(-1,4),u.clamp_min(0),v.clamp_min(0))
    return fmt,((m*change).sum()+(n*arg).sum())/na.clamp_min(1)+z,na
def init(seed,adapter=None):
    from peft import get_peft_model,LoraConfig,PeftModel
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.manual_seed(seed)
    tok=AutoTokenizer.from_pretrained(os.environ.get('STREAM_BASE','base'),local_files_only=True)
    lm=AutoModelForCausalLM.from_pretrained(os.environ.get('STREAM_BASE','base'),local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').cuda()
    model=PeftModel.from_pretrained(lm,str(adapter)) if adapter else get_peft_model(lm,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],lora_dropout=0.))
    return Policy(model,tok)
class Policy:
    def __init__(self,model,tok):
        self.model,self.tok=model,tok
        self.lm=model.get_base_model()
        self.ids=[tok.encode(c,add_special_tokens=False) for c in CODES]
        assert all(len(k)==1 for k in self.ids)
        self.ids=[k[0] for k in self.ids]
        assert len(set(self.ids))==11
        self.codes=torch.tensor(self.ids,device='cuda')
        self.commands=[tok.encode(compact(dict(target_index=i,tool='set_target',command_version=1)),add_special_tokens=False) for i in range(4)]
        assert all(len(x)==16 and x[4]==self.ids[7+i] for i,x in enumerate(self.commands))
    @lru_cache(32768)
    def tokenize(self,s):return self.tok.encode(s,add_special_tokens=False)
    def raw(self,rows,forced=None):
        ctx=[self.tokenize(r.prompt()) for r in rows]
        lengths=torch.tensor([len(v) for v in ctx],device='cuda')
        if forced is not None:ctx=[x+[self.ids[o]] for x,o in zip(ctx,forced,strict=True)]
        width=max(map(len,ctx))
        assert width<4096
        x=torch.tensor([v+[self.tok.pad_token_id]*(width-len(v)) for v in ctx],device='cuda')
        mask=torch.arange(width,device='cuda')[None,:]<lengths[:,None]+int(forced is not None)
        h=self.lm.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
        idx=torch.arange(len(rows),device='cuda')
        op=self.lm.lm_head(h[idx,lengths-1]).float()
        args=self.lm.lm_head(h[idx,lengths]).float() if forced is not None else None
        return op,args
    def legal(self,rows):
        return torch.tensor([[j in s.legal() for j in range(7)] for s in rows],device='cuda')
    def loss(self,rows,weights):
        labels=[s.label() for s in rows]
        y=torch.tensor([a for a,b in labels],device='cuda')
        d=torch.tensor([b if b!=None else -1 for a,b in labels],device='cuda')
        out,ad=self.raw(rows,[a for a,b in labels])
        sft=F.cross_entropy(out,self.codes[y])+F.cross_entropy(ad,self.codes[d+7],reduction='none').mul(d>=0).sum()/(d>=0).sum().clamp_min(1)
        p=out[:,self.codes[:7]].masked_fill(~self.legal(rows),-1e4).log_softmax(-1)
        q=ad[:,self.codes[7:]].log_softmax(-1)
        fmt,sem,na=pairs(p,q,y,d)
        total=sft+weights[0]*fmt+weights[1]*sem
        metrics=torch.stack([total,sft,fmt,sem,na.float(),-(p.exp()*p).sum(-1).mean(),(d>=0).sum().float(),*p.exp().mean(0)])
        return total,metrics.detach()
    @torch.inference_mode()
    def act(self,rows,force_revision=False):
        self.model.eval()
        out,_=self.raw(rows)
        a=out[:,self.codes[:7]]
        p=a.masked_fill(~self.legal(rows),-1e4).softmax(-1)
        choice=p.argmax(-1).tolist()
        need=[i for i,s in enumerate(rows) if address(choice[i],s) or force_revision]
        preds={}
        if need:
            _,ad=self.raw([rows[i] for i in need],[choice[i] if address(choice[i],rows[i]) else 3 for i in need])
            q=ad[:,self.codes[7:]].softmax(-1)
            preds=dict(zip(need,zip(q.argmax(-1).tolist(),q.tolist(),ad.argmax(-1).tolist())))
        raw=out.argmax(-1).tolist()
        results=[]
        for i,(s,op,prob,pre) in enumerate(zip(rows,choice,p.tolist(),a.tolist())):
            arg,probs,raw_arg=preds.get(i,(None,None,None))
            results.append(dict(op=op,arg=arg if address(op,s) else None,token=self.ids[op],raw=raw[i],logits=pre,probs=prob,addr=probs,raw_arg=raw_arg,legal=s.legal(),forced=False))
        return results
