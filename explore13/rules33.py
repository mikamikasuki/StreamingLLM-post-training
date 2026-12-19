"""Nonlearning controllers. No table of hidden targets or future packets."""
import time
class Simple:
    def __init__(self,name,codec):
        self.commands,self.tokenize=codec.commands,codec.tokenize
        self.name=name
    def act(self,rows):
        t=time.monotonic()
        s,=rows
        if self.name=='L':
            target=s.history[-1][2]['target'] if s.history else s.initial
            delay=False
        else:
            assert self.name=='W'
            target=s.authorization()[0]
            delay=s.deadline-s.now>750
        arg=None
        if s.pending:
            u,a=s.pending
            if u==1:keep=True
            elif u==3:keep=a==target
            else:keep=s.draft==target and not (u==4 and delay)
            op=6 if keep else 5
        elif delay:op=1
        elif s.n and target!=s.draft:op,arg=3,target
        elif s.n==16:op=4
        else:op,arg=0,None if s.n else target
        assert op in s.legal()
        time.sleep(max(0,.025-(time.monotonic()-t)))
        return [dict(op=op,arg=arg,legal=s.legal(),forced=False,baseline=self.name,injected_target_ms=25.)]

def gate(z,grid):
    report=[]
    for t in grid:
        v={}
        for tag in ('OM','O','X','Y','R','P','L','W'):
            rows=[r for r in z if r['name']==tag and r['ms']==t]
            assert sorted(r['world'] for r in rows)==list(range(64))
            v[tag]={k:sum(r[k] for r in rows) for k in ('strict','success')}
        om=v['OM']
        feasible=10*om['strict']>=9*32 and 10*om['success']>=9*64
        no_chain=[tag for tag in 'XYRPLW' if 10*(om['strict']-v[tag]['strict'])<3*32]
        no_phys=[tag for tag in 'XYL' if 10*(om['success']-v[tag]['success'])<3*64]
        report.append(dict(ms=t,raw=v,feasible=feasible,strict_gap_failed=no_chain,physical_gap_failed=no_phys,qualifies=feasible and not no_chain and not no_phys))
    return dict(points=report,decision_quality_ms=min((r['ms'] for r in report if r['qualifies']),default=None))
