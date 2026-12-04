"""Geo3K (CFPO official test, Avg@8) judge for the synthetic-geometry step-60 models.
Same rules as llm_judge/build_D.py + aggregate_D.py (math part, the 'judge' column of report table 15):
rule-correct -> 1; boxed atomic answer clearly different from atomic GT -> 0; else LLM judge (+veto).
usage: python geo3k_judge.py build   -> todo.jsonl + labels.json
       python geo3k_judge.py agg     -> summary.json (rule / judge per model)"""
import json, re, glob, hashlib, sys
from pathlib import Path
G = Path('/path/to/mmr1/outside_bench/geo3k'); J = '/path/to/llm_judge'
MODELS = ['ao', 'gr']
W = {'zero':'0','one':'1','two':'2','three':'3','four':'4','five':'5','six':'6','seven':'7','eight':'8','nine':'9','ten':'10','true':'yes','false':'no'}
def norm(x):
    x = str(x).strip().lower().strip(' .\'"()')
    x = re.sub(r'^\\text\{(.*)\}$', r'\1', x)
    return W.get(x, x)
atomic = lambda x: bool(re.fullmatch(r'-?\d+(\.\d+)?|yes|no|[a-j]', x))
def differ(a, g):
    try: return abs(float(a) - float(g)) > 1e-6
    except ValueError: return a != g
key = lambda q, gt, resp: hashlib.sha1(json.dumps([q, str(gt), resp]).encode()).hexdigest()[:20]

def details(m):
    fs = glob.glob(str(G / 'results' / m / '*geometry3k*avg@8_COT.json'))
    assert len(fs) == 1, (m, fs)
    return json.loads(Path(fs[0]).read_text())['details']

def build():
    todo, labels = {}, {}
    for m in MODELS:
        for qi, r in enumerate(details(m)):
            for k, ro in enumerate(r['rollouts'], 1):
                resp, rule = ro[f'model_output_{k}'], ro[f'score_{k}']
                rid = f'{m}|{qi}|{k}'
                if rule:
                    labels[rid] = ('rule', 1); continue
                b = re.findall(r'\\boxed\{([^{}]*)\}', resp)
                if b:
                    a, g = norm(b[-1]), norm(r['ground_truth'])
                    if atomic(a) and atomic(g) and differ(a, g):
                        labels[rid] = ('definite', 0); continue
                h = key(r['question'], r['ground_truth'], resp)
                labels[rid] = ('judge', h)
                todo.setdefault(h, dict(id=h, question=r['question'], gt=r['ground_truth'], response=resp))
    with open(G / 'todo.jsonl', 'w') as fo:
        for r in todo.values():
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    (G / 'labels.json').write_text(json.dumps(labels))
    print('labels', len(labels), 'unique to judge', len(todo))

def agg():
    sys.path.insert(0, J)
    from veto import veto
    todo = {r['id']: r for r in map(json.loads, open(G / 'todo.jsonl'))}
    jv = {}
    for l in open(G / 'judge_out.jsonl'):
        o = json.loads(l); t = todo[o['id']]; v = o['verdict'] or 0
        if v and veto(t['response'], o['final']): v = 0
        jv[o['id']] = v
    assert len(jv) == len(todo), (len(jv), len(todo))
    out = {}
    for m in MODELS:
        ls = {k: v for k, v in json.loads((G / 'labels.json').read_text()).items() if k.startswith(m + '|')}
        rule = sum(1 for kind, _ in ls.values() if kind == 'rule')
        judge = rule + sum(jv[v] for kind, v in ls.values() if kind == 'judge')
        box = sum(1 for r in details(m) for k, ro in enumerate(r['rollouts'], 1) if '\\boxed{' in ro[f'model_output_{k}'])
        out[m] = dict(n=len(ls), rule=100 * rule / len(ls), judge=100 * judge / len(ls), boxed=100 * box / len(ls))
        print(m, '{n} rollouts  rule {rule:.2f}  judge {judge:.2f}  boxed {boxed:.1f}%'.format(**out[m]))
    (G / 'summary.json').write_text(json.dumps(out, indent=1))

{'build': build, 'agg': agg}[sys.argv[1]]()
