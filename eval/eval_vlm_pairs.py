#!/usr/bin/env python3
"""Evaluate a model on the 600 test pairs (orig + counterfactual picture of every problem).

Same sampling settings and grader as eval_synthetic_geometry.py, so the accuracy on the original
pictures is comparable with the single-image run. Adds pair accuracy, foil rate and "I see" F1.
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path


def summarize(results):
    by_pair = defaultdict(dict)
    for r in results:
        by_pair[r["pair_id"]][r["role"]] = r
    def mean(rows, key):
        return sum(float(r[key]) for r in rows) / len(rows)
    out = {"pairs": len(by_pair), "responses": len(results)}
    for role in ("orig", "cf"):
        rows = [r for r in results if r["role"] == role]
        out[role] = {"accuracy": mean(rows, "correct"), "correct": sum(r["correct"] for r in rows),
                     "foil_rate": mean(rows, "foil"), "see_f1": mean(rows, "see"),
                     "see_exact": mean([{"e": r["see"] == 1.0} for r in rows], "e"),
                     "think_boxed_format": mean(rows, "format_correct"), "i_see_format": mean(rows, "i_see_format"),
                     "truncated": sum(r["finish_reason"] == "length" for r in rows)}
    both = [p for p in by_pair.values() if len(p) == 2]
    out["pair_accuracy"] = sum(p["orig"]["correct"] and p["cf"]["correct"] for p in both) / len(both)
    out["pair_correct"] = sum(p["orig"]["correct"] and p["cf"]["correct"] for p in both)
    out["orig_only"] = sum(p["orig"]["correct"] and not p["cf"]["correct"] for p in both)
    out["cf_only"] = sum(p["cf"]["correct"] and not p["orig"]["correct"] for p in both)
    out["same_answer_both_pictures"] = sum(p["orig"]["prediction"] == p["cf"]["prediction"] for p in both) / len(both)
    fam = defaultdict(list)
    for p in both:
        fam[p["orig"]["family"]].append(p)
    out["per_family"] = {f: {"pairs": len(ps), "orig": sum(p["orig"]["correct"] for p in ps),
                             "cf": sum(p["cf"]["correct"] for p in ps),
                             "both": sum(p["orig"]["correct"] and p["cf"]["correct"] for p in ps)}
                         for f, ps in sorted(fam.items())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from datasets import Dataset
    from jinja2 import Template
    from mathruler.grader import extract_boxed_content
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from verl.utils.dataset import process_image
    from examples.reward_function.counterfactual_grounding import FORMAT, answer_correct, see_score

    a.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = Dataset.from_parquet(a.data, cache_dir=str(Path(a.data).parent / ".arrow_cache"))
    template = Template(Path(a.template).read_text().strip())
    processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    config = {"model": str(Path(a.model).resolve()), "data": a.data, "template": Path(a.template).name,
              "temperature": 0.6, "top_p": 0.95, "seed": 1, "max_tokens": 2048,
              "min_pixels": 262144, "max_pixels": 4194304}
    cfg = a.output_dir / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise RuntimeError("Existing evaluation has different settings")
    cfg.write_text(json.dumps(config, indent=2) + "\n")
    path = a.output_dir / "predictions.jsonl"
    results = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    done = {(r["sample_id"], r["role"]) for r in results}
    pending = [r for r in dataset if (r["sample_id"], r["role"]) not in done]
    if pending:
        llm = LLM(model=a.model, dtype="bfloat16", tensor_parallel_size=1, gpu_memory_utilization=0.85,
                  max_model_len=4096, max_num_seqs=24, limit_mm_per_prompt={"image": 1},
                  enforce_eager=True, disable_log_stats=True, seed=1)
        sampling = SamplingParams(n=1, temperature=0.6, top_p=0.95, top_k=-1, max_tokens=2048, seed=1)
        for start in range(0, len(pending), a.batch_size):
            batch = pending[start:start + a.batch_size]
            requests = []
            for row in batch:
                content = []
                for i, part in enumerate(template.render(content=row["problem"]).split("<image>")):
                    if i:
                        content.append({"type": "image"})
                    if part:
                        content.append({"type": "text", "text": part})
                prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                                       add_generation_prompt=True, tokenize=False)
                images = [process_image(im, config["min_pixels"], config["max_pixels"]) for im in row["images"]]
                requests.append({"prompt": prompt, "multi_modal_data": {"image": images}})
            outputs = llm.generate(requests, sampling, use_tqdm=False)
            assert len(outputs) == len(batch)
            with path.open("a") as handle:
                for row, output in zip(batch, outputs):
                    cand, truth = output.outputs[0], json.loads(row["answer"])
                    response = cand.text
                    norm = re.sub(r"\s*(<|>|/)\s*", r"\1", response)
                    pred = extract_boxed_content(norm)
                    correct = answer_correct(pred, truth["answer"])
                    rec = {"sample_id": row["sample_id"], "pair_id": row["pair_id"], "role": row["role"],
                           "family": row["family"], "ground_truth": truth["answer"], "twin_answer": truth["twin_answer"],
                           "response": response, "prediction": pred, "correct": correct,
                           "foil": (not correct) and answer_correct(pred, truth["twin_answer"]),
                           "see": see_score(norm, truth["items"], truth.get("optional", ())),
                           "format_correct": bool(re.fullmatch(r"<think>.*</think>.*\\boxed\{.*\}.*", norm, re.DOTALL)),
                           "i_see_format": bool(FORMAT.fullmatch(norm)),
                           "finish_reason": cand.finish_reason, "output_tokens": len(cand.token_ids)}
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    results.append(rec)
            print(f"Completed {len(results)}/{len(dataset)}; correct={sum(r['correct'] for r in results)}", flush=True)
    assert len(results) == len(dataset)
    summary = {"model": config["model"], "template": config["template"], **summarize(results)}
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_family"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
