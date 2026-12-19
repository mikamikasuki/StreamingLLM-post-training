"""Transparent comparators, never used to guide learned choices."""
import time
class Fixed:
    def __init__(self,mode,codec):
        self.mode=mode
        self.commands=codec.commands
        self.tokenize=codec.tokenize
        self.consumed=0
    def act(self,states):
        begin=time.monotonic()
        s,=states
        if not s.history:self.consumed=0
        t=s.initial
        revision=0
        for arrived,f,m in s.history:
            if m['authority']!='verified' or m['revision']<=revision or m['expires_ms']<=arrived:continue
            if m['type']=='assign':t=m['target'];revision=m['revision']
            if m['type']=='withdraw':t=None;revision=m['revision']
        conflict=t is not None and s.n>0 and s.draft!=t
        mode=self.mode
        arg=None
        if s.pending:
            op=5 if mode=='X' or (mode=='R' and conflict) else 6
        elif mode=='X' and len(s.history)>self.consumed and s.n:
            self.consumed=len(s.history)
            op=2
        elif mode=='X' and t is None:op=1
        elif mode=='R' and conflict:op,arg=3,t
        else:
            self.consumed=len(s.history)
            op=0 if s.n<16 else 4
            if not s.n:arg=s.initial if mode=='Y' or t is None else t
        assert op in s.legal()
        if self.delays:
            delay=self.rng.choice(self.delays)
            time.sleep(max(0,delay/1000-(time.monotonic()-begin)))
        else:delay=0
        return [dict(op=op,arg=arg,legal=s.legal(),forced=False,baseline=mode,injected_target_ms=delay)]
