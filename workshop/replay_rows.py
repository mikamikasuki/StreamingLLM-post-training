"""Trace original B/D seed-172 training rows to executed revisions."""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from contract import restore, compact, key, rng, OPS
from data4 import quartet, train_rows

ROOT = Path('workshop')
OUT = Path('out/coverage')

def read(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def equal(a,b):
    return compact(a) == compact(b)

def visit_pool(arm,ep):
    paths = ([ROOT/'inputs'/f'visits_shared_0_{j}.jsonl.gz' for j in range(3)]
             if ep == 0 else [ROOT/'inputs'/f'visits_{arm}_{ep}_0.jsonl.gz'])
    log = sum((read(p) for p in paths),[])
    log.sort(key=lambda x:(x['s']['now'],x['world']))
    assert len({(x['world'],x['s']['now']) for x in log}) == len(log)
    worlds = defaultdict(list)
    for x in log:
        worlds[x['world']].append(x)
    assert set(worlds) == set(range(32))
    witnesses = {}
    transitions = Counter()
    for world, items in worlds.items():
        lineage = None
        for i,row in enumerate(items):
            s = restore(row['s'])
            if lineage and (s.version != lineage['version'] or s.draft != lineage['draft']):
                lineage = None
            witnesses[(world,s.now)] = lineage
            if i+1 == len(items):
                continue
            x = replace(s,now=s.now+25)
            for at,fmt,msg in row['events']:
                x = x.receive(msg,fmt,at)
            if s.pending:
                x = replace(x,pending=None)
            elif row['events']:
                x = replace(x,pending=(row['pred']['op'],row['pred']['arg']))
            applied = row['applied']
            op,arg = applied if applied is not None else (None,None)
            before = x
            if op is not None and op != 4:
                x = x.apply(op,arg)
            nxt = restore(items[i+1]['s'])
            assert equal(vars(x),vars(nxt)), (arm,ep,world,s.now)
            if op == 3:
                transitions['revisions'] += 1
                if s.n > 0 and s.draft != arg and before.authorization()[0] == arg:
                    lineage = dict(world=world,executed_at=s.now+25,version=x.version,
                                   draft=x.draft,old_draft=s.draft,old_n=s.n)
                    transitions['correct_written_target_revisions'] += 1
                else:
                    lineage = None
            elif x.version != s.version:
                lineage = None
    return log,witnesses,transitions,paths

def run(arm):
    totals = Counter()
    details = []
    sources = {}
    for ep in range(4):
        log,witnesses,transitions,paths = visit_pool(arm,ep)
        rows=[vars(s) for s in train_rows(172,ep,[restore(x['s']) for x in log])]
        assert len(rows)==1024
        for p in paths:
            sources[str(p)] = digest(p)
        c = Counter()
        c.update(transitions)
        chooser = rng('sampler',172,ep)
        for step in range(64):
            index = key('step',172,ep,step)%100000000
            # First two quartets are static/prepared. Neither can have v>=2.
            for row in rows[step*16:step*16+8]:
                s = restore(row)
                assert s.version < 2
                tally(c,s,False,'prepared_or_static')
            for j in (2,3):
                selected = chooser.choice(log)
                origin = restore(selected['s'])
                expected = quartet(origin,index+j)
                offset = step*16+j*4
                actual = rows[offset:offset+4]
                assert all(equal(vars(s),r) for s,r in zip(expected,actual)), (arm,ep,step,j)
                witness = witnesses[(selected['world'],origin.now)]
                for row in actual:
                    s = restore(row)
                    linked = witness is not None and s.version == witness['version'] and s.draft == witness['draft']
                    # The quartet may append one message without changing the draft.
                    assert equal(vars(s)|{'history':origin.history},vars(origin))
                    assert equal(s.history[:len(origin.history)],origin.history)
                    assert len(s.history) in (len(origin.history),len(origin.history)+1)
                    tally(c,s,linked,'pool')
        assert c['rows'] == 1024
        totals.update(c)
        details.append(dict(epoch=ep,counts=dict(c)))
    return dict(counts=dict(totals),epochs=details,source_sha256=sources)

def tally(c,s,witnessed,origin):
    op,_ = s.label()
    group = 'witnessed' if witnessed else 'other'
    c['rows'] += 1
    c[f'{group}/rows'] += 1
    c[f'{group}/label/{OPS[op]}'] += 1
    c[f'{group}/version_ge2'] += int(s.version >= 2)
    c['version_ge2'] += int(s.version >= 2)
    changed = False
    t = s.initial
    v = 0
    for at,_,m in s.history:
        if m['type']=='notice' or m['authority']!='verified' or m['revision']<=v or m['expires_ms']<=at:continue
        if m['type'] in ('release','confirm') and m['target']!=t:continue
        v=m['revision']
        if m['type']=='withdraw':t=None
        if m['type']=='assign':
            changed |= t is not None and t != m['target']
            t=m['target']
    c['changed_and_version_ge2'] += int(changed and s.version>=2)
    if s.n == 16:
        c[f'{group}/n16'] += 1
        c[f'{group}/n16_commit'] += int(op==4)
        # Immediate COMMIT eligibility requires a complete, nonpending draft
        # and time remaining. Authorization and release are separate conditions.
        if not s.pending and s.now+1 < s.deadline:
            c[f'{group}/eligible_n16'] += 1
            c[f'{group}/eligible_n16_commit'] += int(op==4)
            t, released, _ = s.authorization()
            if t is not None and released and s.draft == t:
                c[f'{group}/authorized_n16'] += 1
                c[f'{group}/authorized_n16_commit'] += int(op==4)
    c[f'{origin}/rows'] += 1

def main():
    results = {arm:run(arm) for arm in 'BD'}
    (OUT/'trace.json').write_text(json.dumps(results,indent=2,sort_keys=True),encoding='utf-8')
    for arm,r in results.items():
        c=r['counts']
        print(arm, c.get('witnessed/label/COMMIT',0), '/', c['rows'])

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    main()
