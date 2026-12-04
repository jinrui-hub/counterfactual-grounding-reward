"""Outside benchmarks for the pair-test models: MathVision, MathVerse (mini, vision-only), MathVista (mini).

Fixed sample of 100 problems per benchmark (seed 0), the same for every model. Prompt, system message,
image pixel limits and max_tokens follow myeval/inference.py; temperature 0 (greedy) so one run is enough.

usage: python math_bench.py gen   MODEL_PATH OUT_DIR
       python math_bench.py judge JUDGE_PATH OUT_DIR [OUT_DIR ...]
gen writes OUT_DIR/{bench}.jsonl; judge adds 'judge' (Yes/No) to each row and writes OUT_DIR/{bench}_judged.jsonl.
"""
import base64, csv, io, json, os, random, re, sys

csv.field_size_limit(1 << 30)
LMU = '/path/to/mmr1/tacc_import/LMUData'
FILES = {'mathvision': 'MathVision.tsv', 'mathverse': 'MathVerse_MINI_Vision_Only.tsv', 'mathvista': 'MathVista_MINI.tsv'}
N, SEED = 100, 0
SUFFIX = (r" You FIRST think about the reasoning process as an internal monologue and then provide the final answer."
          r" The reasoning process MUST BE enclosed within <think> </think> tags. The final answer MUST BE put in \boxed{}.")


def load(bench):
    with open(f'{LMU}/{FILES[bench]}', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    rows = [r for r in rows if r.get('image') and len(r['image']) > 100]  # skip rows that only reference another row's image
    random.Random(SEED).shuffle(rows)
    return rows[:N]


def question(r):
    q = r['question'].replace('<image>', '').strip()
    opts = [f'{k}. {r[k]}' for k in 'ABCDEFGH' if r.get(k) not in (None, '', 'nan')]
    if opts:
        q += '\n Choices: ' + ',\n'.join(opts)
    return q


def gold(r):
    """Ground truth as 'letter. option text' for multiple choice, so the judge accepts either form."""
    import ast
    a = r['answer'].strip()
    try:
        ch = ast.literal_eval(r.get('choices') or '[]')
    except (ValueError, SyntaxError):
        ch = []
    if ch and len(a) == 1 and a in 'ABCDEFGH' and ord(a) - 65 < len(ch):  # MathVision: answer is the letter
        return f'({a}) {ch[ord(a) - 65]}'
    if r.get('answer_option'):  # MathVista multiple choice: answer is the text, answer_option the letter
        return f"({r['answer_option']}) {a}"
    return a


def judge_question(r):
    return r.get('question_for_eval') or r['question']  # MathVerse vision-only: the real question is in the image


def last_boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0:
        return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1].strip()


def gen(mp, out):
    from PIL import Image
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    os.makedirs(out, exist_ok=True)
    proc = AutoProcessor.from_pretrained(mp, max_pixels=1204224)
    llm = LLM(model=mp, limit_mm_per_prompt={'image': 1}, dtype='bfloat16', gpu_memory_utilization=0.85,
              max_model_len=8192, seed=0)
    sp = SamplingParams(temperature=0, max_tokens=4096)
    for b in FILES:
        fn = f'{out}/{b}.jsonl'
        if os.path.exists(fn):
            continue
        rows, reqs = load(b), []
        for r in rows:
            img = Image.open(io.BytesIO(base64.b64decode(r['image']))).convert('RGB')
            msgs = [{'role': 'system', 'content': 'You are a helpful assistant.'},
                    {'role': 'user', 'content': [{'type': 'image', 'min_pixels': 224 * 224, 'max_pixels': 1280 * 28 * 28},
                                                 {'type': 'text', 'text': question(r) + SUFFIX}]}]
            p = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            w, h = img.size  # same pixel bounds as inference.py
            s = min(1.0, (1280 * 28 * 28 / (w * h)) ** 0.5); s = max(s, (224 * 224 / (w * h)) ** 0.5)
            img = img.resize((max(28, int(w * s)), max(28, int(h * s))))
            reqs.append({'prompt': p, 'multi_modal_data': {'image': img}})
        with open(fn + '.tmp', 'w') as f:
            for r, o in zip(rows, llm.generate(reqs, sp)):
                f.write(json.dumps({'index': r['index'], 'question': judge_question(r), 'gold': gold(r),
                                    'output': o.outputs[0].text}, ensure_ascii=False) + '\n')
        os.rename(fn + '.tmp', fn)
        print(b, 'done', flush=True)


JUDGE = """You are an objective math grader. Compare the "Answer" (ground truth) and the "Response" and decide whether the Response expresses the same mathematical meaning and correctly answers the Question.
Rules:
1) Mathematical equivalence: compare meaning, not wording; accept equivalent forms (fraction/decimal within tolerance, rearrangements, an option letter that matches the correct option).
2) Output exactly `Yes` if the Response correctly matches the Answer, otherwise exactly `No`.

Question: {q}
Answer (ground truth): {g}
Response: {r}

Directly output only your verdict (Yes or No)."""


def judge(jp, outs):
    from vllm import LLM, SamplingParams
    # same engine args as llm_judge/judge_run.py (known to work for this hybrid-attention judge)
    llm = LLM(model=jp, max_model_len=3072, gpu_memory_utilization=0.92, enable_prefix_caching=True,
              limit_mm_per_prompt={'image': 0, 'video': 0}, trust_remote_code=True, max_num_seqs=48,
              tensor_parallel_size=int(os.environ.get('TP', 1)))
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0, max_tokens=8)
    for out in outs:
        for b in FILES:
            rows = [json.loads(l) for l in open(f'{out}/{b}.jsonl')]
            ps = []
            for r in rows:
                resp = last_boxed(r['output']) or r['output'].split('</think>')[-1][-1500:]
                m = [{'role': 'user', 'content': JUDGE.format(q=r['question'][:2500], g=r['gold'][:500], r=resp[:1500])}]
                ps.append(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            for r, o in zip(rows, llm.generate(ps, sp)):
                r['judge'] = 'Yes' if re.match(r'\s*yes', o.outputs[0].text, re.I) else 'No'
            with open(f'{out}/{b}_judged.jsonl', 'w') as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            print(out, b, f"{sum(r['judge'] == 'Yes' for r in rows)}/{len(rows)}", flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'gen':
        gen(sys.argv[2], sys.argv[3])
    else:
        judge(sys.argv[2], sys.argv[3:])
