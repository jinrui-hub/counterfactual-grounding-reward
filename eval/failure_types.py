"""Label the failure type of every wrong pair-test response at step 60, with the same text-only judge for every model.

The judge sees the problem, the true figure facts (the 'items' list from the pair-test data, e.g. "x=∠FCE",
"20=∠ABC"), the correct answer and the model's response; it cannot see the image, so it decides from the facts.
"Repeats the old answer" is not judged: it is the eval's own foil flag (final answer == the twin's answer).

usage: python failure_types.py JUDGE_PATH OUT_JSON NAME=PRED_DIR [NAME=PRED_DIR ...]
"""
import json, re, sys
from collections import Counter

import pyarrow.parquet as pq

DATA = '/path/to/mmr1/vlm_pairs_runtime/test.parquet'
PROMPT = """You are grading why a model got a geometry problem wrong. You cannot see the figure, but you are given the true facts of the figure.

Problem: {q}
True facts of the figure (value=angle/segment; "x=..." names the quantity being asked for): {facts}
Correct answer: {gold}
Model's (wrong) final answer: {pred}

Model's response:
<<<
{resp}
>>>

Answer each question about the model's response with true or false:
- wrong_angle: the model solves for, or treats as x, a different angle/segment than the one x actually is, OR attaches a given value to the wrong angle/segment (e.g. uses 20 for an angle that is not the 20 angle).
- parallel_equal: the model claims two angles or segments are equal (or supplementary) because of parallel lines, symmetry, an assumed isosceles triangle, or "looks equal", when the true facts do not support that equality. This is the shortcut of assuming an equality instead of deriving it.
- facts_all_correct: every figure fact the model states or uses matches the true facts (right values on the right angles, right target x); the error is only in the reasoning, theorem or arithmetic.
- arithmetic_only: the setup and relations are right and the only mistake is a calculation slip.
- no_answer: the response is cut off or gives no usable final answer.

Output only a JSON object, e.g. {{"wrong_angle": false, "parallel_equal": true, "facts_all_correct": false, "arithmetic_only": false, "no_answer": false}}"""
KEYS = ['wrong_angle', 'parallel_equal', 'facts_all_correct', 'arithmetic_only', 'no_answer']


def truthy(v):
    return str(v).strip().lower() in ('true', '1', '1.0')


def main(jp, out_json, specs):
    from vllm import LLM, SamplingParams
    meta = {}
    for r in pq.read_table(DATA, columns=['sample_id', 'problem', 'answer']).to_pylist():
        a = json.loads(r['answer'])
        meta[r['sample_id']] = (r['problem'].replace('<image>', '').strip(), a['items'], a['answer'])
    jobs = []  # (name, pred row)
    for spec in specs:
        name, d = spec.split('=', 1)
        for l in open(f'{d}/predictions.jsonl'):
            p = json.loads(l)
            if not truthy(p['correct']):
                jobs.append((name, p))
    llm = LLM(model=jp, max_model_len=4096, gpu_memory_utilization=0.92, enable_prefix_caching=True,
              limit_mm_per_prompt={'image': 0, 'video': 0}, trust_remote_code=True, max_num_seqs=48)
    tok = llm.get_tokenizer()
    ps = []
    for name, p in jobs:
        q, items, gold = meta[p['sample_id']]
        resp = p['response'] if len(p['response']) <= 5000 else p['response'][:2000] + '\n...\n' + p['response'][-2500:]
        m = [{'role': 'user', 'content': PROMPT.format(q=q, facts='; '.join(items), gold=gold, pred=p['prediction'], resp=resp)}]
        ps.append(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    outs = llm.generate(ps, SamplingParams(temperature=0, max_tokens=96))
    rows, bad = [], 0
    for (name, p), o in zip(jobs, outs):
        t = o.outputs[0].text
        mm = re.search(r'\{.*?\}', t, re.S)
        try:
            lab = {k: bool(json.loads(mm.group(0)).get(k, False)) for k in KEYS}
        except Exception:
            lab, bad = {k: False for k in KEYS}, bad + 1
        rows.append({'model': name, 'sample_id': p['sample_id'], 'role': p['role'], 'family': p['family'],
                     'foil': truthy(p['foil']), 'see': p.get('see'), **lab, 'raw': t})
    summary = {}
    for spec in specs:
        name = spec.split('=', 1)[0]
        R = [r for r in rows if r['model'] == name]
        nf = [r for r in R if not r['foil']]
        c = Counter()
        for r in R:
            for k in KEYS:
                c[k] += r[k]
        summary[name] = {'wrong_responses': len(R), 'repeats_old_answer(foil)': sum(r['foil'] for r in R),
                         'repeats_old_answer_on_edited': sum(r['foil'] and r['role'] == 'cf' for r in R),
                         **{k: c[k] for k in KEYS},
                         'wrong_angle_excl_foil': sum(r['wrong_angle'] for r in nf),
                         'parallel_equal_excl_foil': sum(r['parallel_equal'] for r in nf)}
    json.dump({'summary': summary, 'unparsed': bad, 'rows': rows}, open(out_json, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(summary, indent=1), '\nunparsed', bad, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
