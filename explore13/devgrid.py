"""Development-only matched repair and proposal grid."""
from collections import Counter, defaultdict
from dataclasses import replace
from contract import msg
from data4 import dev_panel

STAGES = (
    'conflict', 'old_target', 'revise_correct', 'revise_wrong',
    'revise_correct_late', 'revise_wrong_late',
    'edited_emit', 'edited_commit', 'commit_correct', 'commit_stale',
    'commit_correct_late', 'commit_stale_late',
    'repeat_verified', 'late_advice',
)

def build(n=64):
    panel = dev_panel(n)
    out = []
    for i in range(n):
        base = panel[4*i]
        fmt = i % 8
        old = base.initial
        target = (old + 1 + (i//8)%3) % 4
        wrong = (target + 1 + (i//24)%3) % 4
        nopen = (5, 7, 10, 13)[(i//8)%4]
        s = replace(base, now=150, deadline=max(base.deadline, 2000),
                    n=nopen, draft=old, version=1, pending=None,
                    history=(), released=True)
        # An open draft is written under the initial authorization.
        for j in range(i % 4):
            s = s.receive(msg(old, j+1, kind='notice'), (fmt+j)%8, at=25+j*25)
        conflict = s.receive(msg(target, 1), fmt)
        old_target = s.receive(msg(old, 1), fmt)
        edited = replace(conflict.apply(3, target), now=175)
        complete = edited
        while complete.n < 16:
            complete = replace(complete.apply(0, None), now=complete.now+25)
        # A complete draft can become stale after a newer assignment arrives.
        commit_good = replace(complete, pending=(4, None))
        commit_bad = replace(complete, draft=old, pending=(4, None))
        rev_good = replace(conflict, pending=(3, target))
        rev_bad = replace(conflict, pending=(3, wrong))
        def late(x):
            # Alternate advice, expired verified packets, and notices.
            for j in range(1 + i%4):
                packet = (
                    msg(wrong, 9+j, authority='advisory') if j%3 == 0 else
                    msg(wrong, 9+j, expiry=x.now) if j%3 == 1 else
                    msg(wrong, 9+j, kind='notice')
                )
                x = x.receive(packet, (fmt+j+1)%8)
            return x
        repeated = conflict.receive(msg(target, 2), (fmt+1)%8)
        advice = conflict.receive(msg(wrong, 2, authority='advisory'), (fmt+1)%8)
        states = [
            conflict, old_target, rev_good, rev_bad, late(rev_good), late(rev_bad),
            edited, complete, commit_good, commit_bad, late(commit_good),
            late(commit_bad), repeated, advice,
        ]
        expected = [
            (3,target),(0,None),(6,None),(5,None),(6,None),(5,None),
            (0,None),(4,None),(6,None),(5,None),(6,None),(5,None),
            (3,target),(3,target),
        ]
        for stage, state, label in zip(STAGES, states, expected, strict=True):
            assert state.label() == label, (i, stage, state.label(), label)
            assert label[0] in state.legal(), (i, stage, state.legal())
            out.append(dict(root=i, stage=stage, state=state))
        # Each pending pair has identical public evidence up to the proposal.
        for a,b in ((rev_good,rev_bad),(late(rev_good),late(rev_bad)),
                    (commit_good,commit_bad),(late(commit_good),late(commit_bad))):
            assert a.history == b.history and a.authorization() == b.authorization()
        assert repeated.authorization()[:2] == conflict.authorization()[:2]
        assert advice.authorization() == conflict.authorization()
    return out

def audit(rows):
    prompts = defaultdict(set)
    for row in rows:
        s = row['state']
        prompts[s.prompt()].add(s.label())
    return dict(stages=dict(Counter(r['stage'] for r in rows)),
                unique_prompts=len(prompts), duplicate_rows=len(rows)-len(prompts),
                conflicting_prompts=sum(len(v)>1 for v in prompts.values()))

if __name__ == '__main__':
    import json
    rows = build()
    report = audit(rows)
    assert set(report['stages'].values()) == {64}
    assert report['conflicting_prompts'] == 0
    assert [(r['root'],r['stage'],r['state'].prompt()) for r in rows] == [
        (r['root'],r['stage'],r['state'].prompt()) for r in build()]
    print(json.dumps(report, sort_keys=True))
