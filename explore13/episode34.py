"""Development only. Reuse verified identical syntax suffix on an actual learned resume decision."""
import inspect
import episode10
def compile_episode():
    src=inspect.getsource(episode10.episode)
    src=src.replace('def episode(policy,item):','def run(policy,item,short):\n    repair=None')
    k='        s=s.apply(op,arg)'
    assert src.count(k)==1
    src=src.replace(k,'''        original=s
        s=s.apply(op,arg)
        if op==3:
            repair=None
            if short and original.n==16 and original.draft!=arg:
                before=policy.commands[original.draft]
                after=policy.commands[arg]
                assert before[:4]==after[:4] and before[5:]==after[5:] and len(after)==16
                repair=s.version
        if short and op==0 and original.n==5 and original.version==repair:
            assert original.draft==s.draft and s.version==repair and s.n==6
            s=replace(s,n=16)
            d['retained_suffix_tokens']=10
            repair=None''')
    env=dict(vars(episode10))
    exec(src,env)
    return env['run']
run=compile_episode()
def detail(e):
    rec=e['physical']['recoveries']
    z=e['decisions'];cut=e['initial']['deadline']
    first=next((i for i,q in enumerate(z) if q['pred']['op']==3),len(z))
    for i,d in enumerate(z):
        s=episode10.restore(d['state'])
        pred=d['pred']
        d['output_tokens']=3+int(episode10.address(pred['op'],s))
        d['model_ms']=d['ready']-d['began']
        a,b=d['began'],min(cut,d['ready'])
        overlap=sum(max(0,min(hi,b)-max(lo,a)) for lo,hi in rec)
        d['wait_ms']=max(0,b-a-overlap)
        d['from_edit']=i>=first
    return dict(tokens=sum(d['output_tokens'] for d in z),after=sum(d['output_tokens'] for d in z[first:]),calls=len(z),wait=sum(d['wait_ms'] for d in z),emits=sum(bool(d['executed']) and d['executed'][0]==0 for d in z[first:]),deadline=cut)
