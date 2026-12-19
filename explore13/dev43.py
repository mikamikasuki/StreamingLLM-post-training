"""Development-only target and decision diagnostics for Table 4."""
import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch
from arm20 import setup, policy
from contract import address, msg
from data4 import base_state, rng
import devgrid

from diagnostic_panels import target, panel

@torch.inference_mode()
def predict(p, rows, kind, modes=('free', 'corrected')):
    """Greedy constrained decoding, with fresh forwards after each intervention."""
    p.model.eval()
    d = p.ids[7:] + [p.tokenize('4')[0]]
    suffix = '\nAssignment digit, proposed target digit, then decision (4 means withdrawn): '
    contexts = [p.tokenize(s.prompt() + suffix) for s in rows]

    def forward(indices, extras, codes):
        seq = [contexts[i] + list(e) for i, e in zip(indices, extras)]
        lens = torch.tensor([len(x) for x in seq], device='cuda')
        w = max(map(len, seq))
        assert w < 4096
        ids = torch.tensor([x + [p.tok.pad_token_id] * (w-len(x)) for x in seq], device='cuda')
        h = p.lm.model(input_ids=ids, attention_mask=torch.arange(w, device='cuda')[None, :] < lens[:, None], use_cache=False).last_hidden_state
        return p.lm.lm_head(h[torch.arange(len(seq), device='cuda'), lens-1]).float()[:, codes]

    ix = list(range(len(rows)))
    first_codes = d
    first = forward(ix, [[] for _ in ix], first_codes).argmax(-1).tolist()
    out = [dict() for _ in rows]
    for mode in modes:
        first_values = first if mode == 'free' else [target(s) for s in rows]
        prefix = [[d[v]] for v in first_values]
        second = forward(ix, prefix, d).argmax(-1).tolist()
        prefix = [a + [d[b]] for a, b in zip(prefix, second)]
        logits = forward(ix, prefix, p.ids[:7])
        probs = logits.masked_fill(~p.legal(rows), -1e4).softmax(-1)
        ops = probs.argmax(-1).tolist()
        entropy = (-(probs * probs.clamp_min(1e-30).log()).sum(-1)).tolist()
        need = [i for i in ix if address(ops[i], rows[i])]
        args = {}
        if need:
            z = forward(need, [prefix[i] + [p.ids[ops[i]]] for i in need], p.ids[7:])
            args = dict(zip(need, z.argmax(-1).tolist()))
        for i in ix:
            out[i][mode] = dict(op=ops[i], arg=args.get(i), digit=first_values[i],
                                second=second[i], first=first_values[i], probs=probs[i].tolist(), entropy=entropy[i])

    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='Local base model directory')
    ap.add_argument('--checkpoint', required=True, help='Adapter checkpoint directory')
    ap.add_argument('--kind', choices=('proj', 'fixed'), default='proj')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    import os
    os.environ['STREAM_BASE']=args.base
    setup(args.base, True)
    p = policy.init(0, Path(args.checkpoint))
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    table4 = Counter()
    for name, data in [('contrast', list(panel())), ('grid', devgrid.build())]:
        records = []
        counts = {}
        for j in range(0, len(data), 16):
            batch = data[j:j+16]
            predictions = predict(p, [r['state'] for r in batch], args.kind)
            for row, pred in zip(batch, predictions, strict=True):
                s = row['state']
                label = list(s.label())
                record = {k:v for k,v in row.items() if k != 'state'}
                record.update(target=target(s), label=label, predictions=pred,
                              prompt_sha256=hashlib.sha256(s.prompt().encode()).hexdigest())
                records.append(record)
                group = row.get('kind', row.get('stage'))
                for mode, z in pred.items():
                    c = counts.setdefault((group, mode), Counter())
                    c['n'] += 1
                    c['target'] += z['digit'] == target(s)
                    c['decision'] += [z['op'], z['arg']] == label
                if name == 'contrast':
                    group = 'expired' if row['kind'] == 'expired' else 'other_interference'
                    table4[group + '_n'] += 1
                    table4[group + '_target'] += pred['free']['digit'] == target(s)
                if name == 'grid':
                    z = pred['corrected']
                    table4['given_target_n'] += 1
                    table4['given_target_decision'] += [z['op'], z['arg']] == label
        with (dest/(name+'.jsonl')).open('w', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False)+'\n')
        summary = {f'{group}/{mode}':dict(v) for (group, mode),v in counts.items()}
        (dest/(name+'.json')).write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(name, summary, flush=True)
    (dest/'table4.json').write_text(json.dumps(dict(table4), indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
