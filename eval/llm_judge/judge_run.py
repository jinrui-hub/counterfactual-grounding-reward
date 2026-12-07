"""Run the judge on a jsonl of {id, question, gt, response}; writes {id, verdict, final, raw}.
Usage: judge_run.py IN.jsonl OUT.jsonl --model PATH [--shard i --nshard k]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_prompt import build, parse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--model', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--chunk', type=int, default=20000); ap.add_argument('--max_seqs', type=int, default=48); ap.add_argument('--tp', type=int, default=1)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.inp)]
    rows = rows[a.shard::a.nshard]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['id'] for l in open(a.out)}
    rows = [r for r in rows if r['id'] not in done]
    print(f'shard {a.shard}/{a.nshard}: {len(rows)} todo, {len(done)} done', flush=True)
    if not rows:
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, max_model_len=3072, gpu_memory_utilization=0.92, enable_prefix_caching=True,
              limit_mm_per_prompt={'image': 0, 'video': 0}, trust_remote_code=True, max_num_seqs=a.max_seqs, tensor_parallel_size=a.tp)
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    tok = llm.get_tokenizer()

    def chat(p):
        return tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    LIM = 3072 - 64 - 8
    def fit(rr):
        # default prompt unchanged; shrink only when it would overflow the context
        for kw in ({}, dict(head=200, tail=1200, qmax=3000), dict(head=100, tail=600, qmax=1500),
                   dict(head=50, tail=300, qmax=600), dict(head=0, tail=150, qmax=200)):
            p = chat(build(rr['question'], rr['gt'], rr['response'], **kw))
            if len(tok(p, add_special_tokens=False).input_ids) <= LIM:
                return p
        ids = tok(p, add_special_tokens=False).input_ids
        return tok.decode(ids[-LIM:])

    t0 = time.time()
    with open(a.out, 'a') as fo:
        for s in range(0, len(rows), a.chunk):
            batch = rows[s:s + a.chunk]
            outs = llm.generate([fit(r) for r in batch], sp)
            for r, o in zip(batch, outs):
                txt = o.outputs[0].text
                v, f = parse(txt)
                fo.write(json.dumps({'id': r['id'], 'verdict': v, 'final': f, 'raw': txt}, ensure_ascii=False) + '\n')
            fo.flush()
            n = s + len(batch)
            print(f'{n}/{len(rows)} done, {n / (time.time() - t0):.1f}/s', flush=True)


if __name__ == '__main__':
    main()
