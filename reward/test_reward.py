"""Sanity-check the reward on the dataset's own target responses and foils."""
import json, sys, zipfile, collections
from counterfactual_grounding import compute_score, see_items

z = zipfile.ZipFile(sys.argv[1])
pairs = [json.loads(l) for l in z.read("vlm_pairs/train/pairs_dataset.jsonl").decode().splitlines()]

def truth(p, role):
    other = "cf" if role == "orig" else "orig"
    return json.dumps({"answer": p[role]["answer"], "pair_id": p["pair_id"], "role": role,
                       "items": sorted(see_items(p[role]["i_see"].split("I see:", 1)[1])), "twin_answer": p[other]["answer"]})

def resp(see, ans):
    return f"<think>\n{see}\nreasoning\n</think>\n\\boxed{{{ans}}}"

tot = collections.defaultdict(float); n = 0; bad_items = 0
for p in pairs:
    o, c = p["orig"], p["cf"]
    s = p["orig"]["i_see_struct"]
    bad_items += len(see_items(o["i_see"].split("I see:", 1)[1])) != 1 + len(s["givens"]) + len(s["marks"])
    cases = {
        "looks (both right)":       [resp(o["i_see"], o["answer"]), resp(c["i_see"], c["answer"])],
        "ignores picture":          [resp(o["i_see"], o["answer"]), resp(o["i_see"], o["answer"])],
        "reads, math slip on cf":   [resp(o["i_see"], o["answer"]), resp(c["i_see"], o["incorrect_answers"]["math_slip_foils"][0])],
        "wrong reading, right ans": [resp(c["i_see"], o["answer"]), resp(o["i_see"], c["answer"])],
        "no I-see line":            [f"<think>reasoning</think>\\boxed{{{o['answer']}}}", f"<think>reasoning</think>\\boxed{{{c['answer']}}}"],
    }
    for name, (ro, rc) in cases.items():
        sc = compute_score([{"response": ro, "ground_truth": truth(p, "orig")}, {"response": rc, "ground_truth": truth(p, "cf")}])
        tot[name] += (sc[0]["overall"] + sc[1]["overall"]) / 2
    n += 1
for k, v in tot.items():
    print(f"{k:28s} mean reward per picture = {v / n:.3f}")
print("pairs whose parsed item count != 1 + givens + marks:", bad_items, "of", n)
