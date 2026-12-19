"""Evaluate the sealed original and cost panels using the native scorers."""
import argparse, json, random
from pathlib import Path
from data4 import *
import live4
from workshop.rules8 import Fixed
from workshop.cost.episode10 import episode as cost_episode, measures, Oracle

class Codec:
    def __init__(self):
        import os
        from transformers import AutoTokenizer
        self.tok=AutoTokenizer.from_pretrained(os.environ.get('STREAM_BASE','base'),local_files_only=True)
        self.commands=[self.tok.encode(compact(dict(target_index=i,tool='set_target',command_version=1)),add_special_tokens=False) for i in range(4)]
        assert all(len(x)==16 for x in self.commands)
    def tokenize(self,s):return self.tok.encode(s,add_special_tokens=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['B','O','X','Y','R','original-X','original-R'])
    p.add_argument('--checkpoint')
    p.add_argument('--seed',type=int,default=172)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    original=a.mode.startswith('original-')
    panel=read_gz('workshop/sealed/worlds.jsonl.gz' if original else 'workshop/cost/formal.jsonl.gz')
    assert len(panel)==64
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if a.mode=='B':
        from policy import init
        assert a.checkpoint
        model=init(a.seed,Path(a.checkpoint))
        model.act([prepared('dev',1,probe=True)])
    else:codec=Codec()
    total=Counter()
    for item in panel:
        i=item['world']; path=out/f'{i:04}.jsonl.gz'
        if path.exists():e=read_gz(path)[0]
        else:
            if a.mode=='B':policy=model
            elif a.mode=='O':policy=Oracle(codec)
            else:
                policy=Fixed(a.mode[-1],codec)
            state=restore(item['state'])
            live4.geometry(state.layout,state.speed,state.deadline)
            if original:
                s=restore(item['state']);events=item['events'];final=s
                for at,f,m in events:final=final.receive(m,f,at)
                truth,released,_=final.authorization()
                assert released
                e=live4.episode(policy,s,events,truth)
            else:
                e=cost_episode(policy,item)
            e.update(arm=a.mode,world=i)
            write_gz(path,[e])
        if original:
            from workshop.scores import score_event
            z=score_event(e)
            for k in ('submitted','takeover','authorized','physical','success'):total[k]+=z[k]
            total['dynamic_success']+=int(i%8!=0 and z['success'])
            total['dynamic_worlds']+=int(i%8!=0)
            total['strict']+=sum(x['physical'] for x in z['corrections'])
            total['correction_opportunities']+=len(z['corrections'])
            total.update(z['counts'])
            for d in e['decisions']:
                state=restore(d['state'])
                if state.pending and state.label()[0]==6:
                    total['safe']+=1
                    total['continued']+=int(d['pred']['op']==6)
        else:total.update(measures(e))
    print(json.dumps(dict(total),indent=2))
if __name__=='__main__':main()
