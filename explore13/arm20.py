from contract import *
import policy, train4, memory4, torch
from torch.nn import functional as F
def compact_prompt(s):
    h='Panda targets_mm='+str(layout(s.layout))+f' speed={s.speed} deadline_ms={s.deadline}\n'+RULES
    h+=f'\nInitial target {s.initial} released {int(s.released)}\nPackets at | type | authority | revision | target | expires_ms | requires_release | confidence | ref'
    for at,_,m in s.history:
        assert set(m)==set('type authority revision target expires_ms requires_release confidence ref'.split())
        h+='\n'+' | '.join(map(str,[at]+[m[k] for k in 'type authority revision target expires_ms requires_release confidence ref'.split()]))
    h+=f'\nTime {s.now} ms | Draft {s.version} | Target {s.draft} | Length {s.n}/16'
    if s.pending:h+=f'\nProposed action {OPS[s.pending[0]]} | Proposed target {s.pending[1]}'
    return h+INST+('\nPending proposal disposition: ' if s.pending else '\nNext draft operation: ')
def feature(s):
    t=s.authorization()[0]
    return 4 if t is None else t
def attach20(fixed):
    def forward(self,rows,extras):
        ctx=[self.tokenize(r.prompt()+'\nAssignment digit, proposed target digit, then decision (4 means withdrawn): ')+list(a) for r,a in zip(rows,extras)]
        w=max(map(len,ctx))
        assert w<4096
        ids=torch.tensor([x+[self.tok.pad_token_id]*(w-len(x)) for x in ctx],device='cuda')
        lens=torch.tensor(list(map(len,ctx)),device='cuda')
        hidden=self.lm.model(input_ids=ids,attention_mask=torch.arange(w,device='cuda')[None,:]<lens[:,None],use_cache=False).last_hidden_state
        k=len(extras[0])+1
        pos=lens[:,None]-k+torch.arange(k,device='cuda')
        return self.lm.lm_head(hidden[torch.arange(len(rows),device='cuda')[:,None],pos]).float()
    def digits(self):
        return [*self.ids[7:],self.tokenize('4')[0]]
    def loss(self,rows,weights):
        d=digits(self)
        labels=[s.label() for s in rows]
        def projection(s):
            address=s.pending[1] if s.pending and s.pending[0]==3 else s.draft
            return 4 if address is None else address
        ys=[[d[feature(s)],d[0 if fixed else projection(s)],self.ids[o],self.ids[7+a] if a is not None else -100] for s,(o,a) in zip(rows,labels)]
        out=forward(self,rows,[x[:3] for x in ys])
        y=torch.tensor(ys,device='cuda')
        v=F.cross_entropy(out.transpose(1,2),y,reduction='none').sum(0)/(y>=0).sum(0).clamp_min(1)
        return v.sum(),torch.cat([v.sum().view(1),v]).detach()
    @torch.inference_mode()
    def act(self,rows,force_revision=False):
        assert not force_revision
        self.model.eval()
        d=digits(self)
        first=forward(self,rows,[[] for _ in rows])[:,0,d].argmax(-1).tolist()
        inp=[[d[v]] for v in first]
        second=forward(self,rows,inp)[:,-1,d].argmax(-1).tolist()
        inp=[[d[a],d[b]] for a,b in zip(first,second)]
        op=forward(self,rows,inp)[:,-1,self.codes[:7]]
        y=op.masked_fill(~self.legal(rows),-1e4).argmax(-1).tolist()
        need=[j for j,s in enumerate(rows) if address(y[j],s)]
        args={}
        if need:
            z=forward(self,[rows[j] for j in need],[inp[j]+[self.ids[y[j]]] for j in need])[:,-1,self.codes[7:]]
            args=dict(zip(need,z.argmax(-1).tolist()))
        return [dict(op=k,arg=args.get(j),forced=False,digit=first[j],projected=second[j],logits=z,legal=rows[j].legal()) for j,(k,z) in enumerate(zip(y,op.tolist()))]
    policy.Policy.loss=loss
    policy.Policy.act=act
def nearby(s):
    return compact_prompt(s).replace('Proposed action ',f'Written address {s.draft} | Proposed action ')

def setup(base, compact=True):
    import os
    os.environ['STREAM_BASE'] = os.environ.get('STREAM_Q17', base) if base == 'explore13/q17' else os.environ.get('STREAM_BASE', base)
    if compact:
        State.prompt = compact_prompt
