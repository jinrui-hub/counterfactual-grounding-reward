"""Counterfactual Grounding Reward for paired geometry pictures (EasyR1 batch reward).

Every picture has a twin with the same prompt but a different drawing and a different answer.
`ground_truth` is a JSON string written by prepare_vlm_pairs.py:
    {"answer", "pair_id", "role", "items", "optional", "twin_answer"}

Per response, in [0, 1]:
    overall = w_format * format + w_see * see + w_answer * answer + w_pair * pair
  format  1 if the response is <think>I see: ...</think> ... \\boxed{...}
  see     F1 between the "I see:" line and the reference reading of this picture
  answer  1 if the boxed answer is right for this picture
  pair    answer * (share of the twin picture's rollouts that are right in this batch)

`pair` is the expected value of the "+2 if both answers are right" bonus over a random pairing of
this rollout with one rollout of the twin. It needs both pictures of a pair in the same batch.
With w_see = w_pair = 0 this is the plain answer-only reward on the same data.
"""
import json
import re
from collections import defaultdict

try:
    from mathruler.grader import extract_boxed_content, grade_answer
except ImportError:  # local tests without mathruler
    def extract_boxed_content(text):
        i = text.rfind("\\boxed{")
        if i < 0:
            return "None"
        j, depth = i + 7, 1
        k = j
        while k < len(text) and depth:
            depth += text[k] == "{"
            depth -= text[k] == "}"
            k += 1
        return text[j:k - 1]

    def grade_answer(a, b):
        return _value(a) == _value(b)

DEGREE = re.compile(r"(?:\^\s*(?:\{\s*\\circ\s*\}|\\circ)|\\circ|\\degree|°)")
FORMAT = re.compile(r"<think>\s*I see:.*</think>.*\\boxed\{.*\}.*", re.DOTALL)
SEE = re.compile(r"I see:(.*)")


def _value(text):
    text = DEGREE.sub("", str(text)).replace("−", "-").replace("\\pi", "π").replace("$", "")
    text = re.sub(r"\s+", "", text).strip("().,;").lower()
    try:
        return f"{float(text):g}"
    except ValueError:
        return text


def _token(text):
    """Canonical form of one side of a statement: ∠ABC = ∠CBA, AB = BA, arc AB = arc BA."""
    text = text.strip().replace("\\angle", "∠")
    text = re.sub(r"^angle\s+", "∠", text, flags=re.I)
    m = re.fullmatch(r"∠\s*([A-Z])([A-Z])([A-Z])", text)
    if m:
        return "∠" + m.group(2) + "".join(sorted(m.group(1) + m.group(3)))
    if re.fullmatch(r"[A-Z]{2}", text):
        return "".join(sorted(text))
    m = re.fullmatch(r"arc\s+([A-Z]{2,3})", text, flags=re.I)
    if m:
        return "arc" + "".join(sorted(m.group(1)))
    return _value(text)


def see_items(line):
    """Turn 'x = ∠CFG, ∠BEH = 70°, DE ∥ BC' into a set of order-free statements."""
    items = set()
    for part in line.split(","):
        part = part.strip().strip(".")
        if not part:
            continue
        for op in ("∥", "⊥", "="):
            if op in part:
                items.add(op.join(sorted(_token(t) for t in part.split(op))))
                break
        else:
            items.add(_token(part))
    return items


def see_score(response, reference_items, optional_items=()):
    """F1 against the reference reading. Drawn marks (right angles, equal ticks) are optional:
    stating them is neither required nor counted as a hallucination."""
    m = SEE.search(response)
    if not m:
        return 0.0
    predicted, reference = see_items(m.group(1)) - set(optional_items), set(reference_items)
    if not predicted:
        return 0.0
    hit = len(predicted & reference)
    if not hit:
        return 0.0
    precision, recall = hit / len(predicted), hit / len(reference)
    return 2 * precision * recall / (precision + recall)


def answer_correct(prediction, truth):
    return bool(grade_answer(DEGREE.sub("", str(prediction)).strip(), DEGREE.sub("", str(truth)).strip()))


def compute_score(reward_inputs, w_format=0.1, w_see=0.3, w_answer=0.3, w_pair=0.3):
    rows, right = [], defaultdict(list)
    for item in reward_inputs:
        truth = json.loads(item["ground_truth"])
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", item["response"])
        boxed = extract_boxed_content(response)
        answer = float(answer_correct(boxed, truth["answer"]))
        rows.append({
            "truth": truth,
            "answer": answer,
            "format": float(bool(FORMAT.fullmatch(response))),
            "see": see_score(response, truth["items"], truth.get("optional", ())),
            "foil": float(not answer and answer_correct(boxed, truth["twin_answer"])),
        })
        right[(truth["pair_id"], truth["role"])].append(answer)
    scores = []
    for row in rows:
        truth = row["truth"]
        twin = right.get((truth["pair_id"], "cf" if truth["role"] == "orig" else "orig"))
        pair = row["answer"] * (sum(twin) / len(twin)) if twin else 0.0
        scores.append({
            "overall": w_format * row["format"] + w_see * row["see"] + w_answer * row["answer"] + w_pair * pair,
            "accuracy": row["answer"], "format": row["format"], "see": row["see"], "pair": pair,
            "foil": row["foil"], "twin_missing": float(twin is None),
        })
    return scores


def compute_score_answer_only(reward_inputs):
    """Control arm: same data and prompt, reward = 0.9 answer + 0.1 format."""
    return compute_score(reward_inputs, w_format=0.1, w_see=0.0, w_answer=0.9, w_pair=0.0)
