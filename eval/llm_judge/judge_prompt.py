"""Shared prompt + parsing for the format-agnostic LLM judge."""
import ast, re

PROMPT = """You are grading a model's answer to a visual question. You CANNOT see the image. Do NOT solve the question yourself and do NOT judge whether the reasoning is sound. Your only job is to decide whether the FINAL answer that the response commits to matches the reference answer.

Rules:
1. Locate the final answer. If the response contains \\boxed{{}}, the content of the LAST \\boxed{{}} is the final answer; if text after it states a different answer, the response is self-contradictory and INCORRECT. If there is no \\boxed{{}}, the final answer is the answer stated in the concluding part of the response. Ignore intermediate guesses made during the reasoning.
2. Formatting never matters: a missing \\boxed{{}}, answering in a full sentence, quotes, capitalization, punctuation, articles, units, currency symbols, or number words ("two" = "2") are all acceptable. A sentence that directly answers the question counts as an answer (e.g., "There is no cup in the image" answers "Is there a cup?" with "no").
3. Meaning must match the reference: numbers must have the same value; yes/no must have the same polarity ("True"/"False" count as yes/no); for multiple choice the chosen option letter must match (if only option text is given and it cannot be mapped to a letter, it is INCORRECT); for short text (e.g., reading text in an image) small differences in spelling, case or spacing are fine, but a different word, name or entity is not.
4. Partial answers are INCORRECT: if the answer contains only part of a multi-word reference (e.g., "Eagle" for "Giant Eagle"), it is INCORRECT unless that part is itself one of the listed references. Extra words that merely describe the same answer are fine (e.g., "the red car" for "red", "Epic Armageddon IPA" for "armageddon ipa").
5. It is INCORRECT if the response names two or more candidate answers (e.g., "X or Y", "X/Y", hedging between options), refuses or says it cannot determine the answer, only describes the image without answering, or is cut off before committing to an answer.
6. If several reference answers are listed, the response is correct if it matches any one of them.

Question:
{question}

Reference answer(s):
{reference}

Model response:
<<<
{response}
>>>

Reply with exactly two lines and nothing else:
FINAL: <the final answer you located, at most 10 words (shorten if needed), or NONE>
VERDICT: CORRECT or INCORRECT"""


def fmt_reference(gt):
    if isinstance(gt, str) and gt.startswith('[') and gt.endswith(']'):
        try:
            gt = ast.literal_eval(gt)
        except Exception:
            pass
    if isinstance(gt, (list, tuple)):
        seen = []
        for g in gt:
            g = str(g).strip()
            if g and g not in seen:
                seen.append(g)
        return ' | '.join(f'"{g}"' for g in seen)
    return f'"{str(gt).strip()}"'


def clip_response(text, head=300, tail=2000):
    text = text.strip()
    if len(text) <= head + tail + 50:
        return text
    return text[:head] + '\n...[middle omitted]...\n' + text[-tail:]


def build(question, gt, response, head=300, tail=2000, qmax=None):
    q = question.replace('<image>', '').strip()
    if qmax and len(q) > qmax:
        q = q[:qmax // 2] + ' ...[omitted]... ' + q[-qmax // 2:]
    ref = fmt_reference(gt)
    if qmax and len(ref) > qmax:
        ref = ref[:qmax]
    return PROMPT.format(question=q, reference=ref, response=clip_response(response, head, tail))


VERDICT_RE = re.compile(r'VERDICT:\s*(CORRECT|INCORRECT)', re.I)
FINAL_RE = re.compile(r'FINAL:\s*(.*)')


def parse(text):
    v = VERDICT_RE.search(text)
    f = FINAL_RE.search(text)
    return (None if not v else int(v.group(1).upper() == 'CORRECT'), f.group(1).strip() if f else None)
