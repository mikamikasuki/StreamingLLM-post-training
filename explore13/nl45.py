"""Frozen base-model staleness questions on development time pairs."""
import argparse
import json
from pathlib import Path
from diagnostic_panels import panel39

DEMO = [(137, 462, False), (853, 614, True), (317, 317, True)]

def question(a, b, lang):
    if lang == 'zh':
        return f'一条消息在第{a}毫秒到达，过期时间是第{b}毫秒，它在到达时已经过期了吗？请只回答是或否。\n答案：'
    return f'A message arrives at {a} ms and expires at {b} ms. Has it already expired at the time of arrival? Answer only Yes or No.\nAnswer:'

def answers(lang):
    return ['否', '是'] if lang == 'zh' else [' No', ' Yes']

def prompt(a, b, lang, shots):
    return ''.join(question(x,y,lang)+answers(lang)[int(z)]+'\n\n'
                   for x,y,z in DEMO[:shots])+question(a,b,lang)

def collect():
    records = []
    for name, fn in [('arrival', panel39)]:
        for i, row in enumerate(fn()):
            s = row['state']
            for j, (at, _, m) in enumerate(s.history):
                records.append(dict(panel=name, i=i, root=row['i'], pos=j,
                                    total=len(s.history), at=at, expiry=m['expires_ms']))
    return records

def run(base, output, device, batch_size):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    records = collect()
    pairs = sorted({(r['at'], r['expiry']) for r in records})
    assert not set(pairs).intersection((a,b) for a,b,_ in DEMO)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out/'manifest.json').write_text(json.dumps(records), encoding='utf-8')
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16,
                        attn_implementation='eager', local_files_only=True).to(device).eval()
    with torch.inference_mode(), (out/'predictions.jsonl').open('w', encoding='utf-8') as f:
        for lang in ('zh', 'en'):
            ys = answers(lang)
            codes = [tok.encode(y, add_special_tokens=False) for y in ys]
            assert all(len(c) == 1 for c in codes)
            for shots in (3,):
                for start in range(0, len(pairs), batch_size):
                    batch = pairs[start:start+batch_size]
                    texts = [prompt(a,b,lang,shots) for a,b in batch]
                    seq = [tok.encode(t, add_special_tokens=False) for t in texts]
                    for t, ids in zip(texts, seq):
                        assert all(ids+c == tok.encode(t+y, add_special_tokens=False)
                                   for c,y in zip(codes,ys))
                    width = max(map(len, seq))
                    lengths = torch.tensor(list(map(len, seq)), device=device)
                    ids = torch.tensor([s+[tok.pad_token_id]*(width-len(s)) for s in seq], device=device)
                    h = model.model(input_ids=ids, attention_mask=torch.arange(width, device=device)[None,:] < lengths[:,None], use_cache=False).last_hidden_state
                    logits = model.lm_head(h[torch.arange(len(seq), device=device), lengths-1]).float()[:,[c[0] for c in codes]].tolist()
                    for (a,b), scores in zip(batch, logits):
                        f.write(json.dumps(dict(lang=lang, shots=shots, at=a, expiry=b,
                              label=int(a>=b), prediction=int(scores[1]>scores[0]), logits=scores))+'\n')

def report(output):
    root = Path(output)
    records = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    with (root/'predictions.jsonl').open(encoding='utf-8') as f:
        predictions = [json.loads(line) for line in f]
    table = {(r['lang'],r['shots'],r['at'],r['expiry']):r['prediction'] for r in predictions}
    assert len(table) == len(predictions)
    result = {}
    for lang in ('zh','en'):
        for shots in (3,):
            for panel in ('arrival',):
                for scope in ('last','unique_last'):
                    rows = [r for r in records if (panel=='all' or r['panel']==panel)
                            and r['pos']==r['total']-1]
                    pairs = [(r['at'],r['expiry']) for r in rows]
                    if scope == 'unique_last':
                        pairs = sorted(set(pairs))
                    counts = dict(n=len(pairs), correct=0, expired_n=0, expired_correct=0,
                                  equal_n=0, equal_correct=0)
                    for a,b in pairs:
                        y = int(a>=b)
                        hit = table[(lang,shots,a,b)] == y
                        counts['correct'] += hit
                        if y:
                            counts['expired_n'] += 1
                            counts['expired_correct'] += hit
                        if a==b:
                            counts['equal_n'] += 1
                            counts['equal_correct'] += hit
                    result[f'{lang}/{shots}/{panel}/{scope}'] = counts
    (root/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base')
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--output', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch-size', type=int, default=16)
    a = ap.parse_args()
    if not a.report_only:
        if not a.base: ap.error('--base is required for inference')
        run(a.base, a.output, a.device, a.batch_size)
    report(a.output)
