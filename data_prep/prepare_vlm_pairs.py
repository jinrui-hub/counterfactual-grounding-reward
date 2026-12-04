#!/usr/bin/env python3
"""Build parquet splits for the counterfactual pairs, read straight from vlm_pairs.zip.

Train rows are written pair by pair (orig, cf adjacent) and the pair order is reshuffled for each
epoch, so with `data.shuffle=false` and an even rollout batch both pictures of a pair always land
in the same batch. The `answer` column is a JSON string consumed by counterfactual_grounding.py.
Train pairs with either picture also present in test (pixel-identical) are dropped.
"""
import argparse, hashlib, io, json, random, zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Features, Image as HFImage, Sequence, Value
from PIL import Image

from counterfactual_grounding import see_items


def pixel_hash(data):
    with Image.open(io.BytesIO(data)) as image:
        return hashlib.sha256(str(image.size).encode() + image.convert("RGB").tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    features = Features({"images": Sequence(HFImage()), "problem": Value("string"), "answer": Value("string"),
                         "plain_answer": Value("string"), "sample_id": Value("string"), "pair_id": Value("string"),
                         "role": Value("string"), "family": Value("string")})
    summary, test_hashes = {}, set()
    with zipfile.ZipFile(a.zip) as z:
        for split in ("test", "train"):
            prefix = f"vlm_pairs/{split}/"
            pairs, dropped = [], 0
            for line in z.read(prefix + "pairs_dataset.jsonl").decode().splitlines():
                p = json.loads(line)
                rows, hashes = [], []
                for role, other in (("orig", "cf"), ("cf", "orig")):
                    m = p[role]
                    data = z.read(prefix + "images/" + m["image"])
                    hashes.append(pixel_hash(data))
                    s = m["i_see_struct"]
                    truth = {"answer": m["answer"], "pair_id": p["pair_id"], "role": role,
                             "items": sorted(see_items(m["i_see"].split("I see:", 1)[1])),
                             "optional": sorted(set().union(*[see_items(x) for x in s["marks"]]) if s["marks"] else []),
                             "twin_answer": p[other]["answer"]}
                    rows.append({"images": [{"bytes": data, "path": None}], "problem": p["problem"],
                                 "answer": json.dumps(truth, ensure_ascii=False), "plain_answer": m["answer"],
                                 "sample_id": m["id"], "pair_id": p["pair_id"], "role": role, "family": p["family"]})
                if split == "test":
                    test_hashes.update(hashes)
                elif set(hashes) & test_hashes:
                    dropped += 1
                    continue
                pairs.append(rows)
            if split == "train":
                rng, ordered = random.Random(a.seed), []
                for _ in range(a.epochs):
                    order = list(range(len(pairs))); rng.shuffle(order)
                    ordered += [row for i in order for row in pairs[i]]
            else:
                ordered = [row for rows in pairs for row in rows]
            tmp = out / f"{split}.parquet.tmp"
            schema = features.arrow_schema  # carries the HF feature metadata, so images load as PIL
            with pq.ParquetWriter(str(tmp), schema) as writer:  # chunked: the login node is short on memory
                for i in range(0, len(ordered), 256):
                    writer.write_table(pa.Table.from_pylist(ordered[i:i + 256], schema=schema))
            tmp.replace(out / f"{split}.parquet")
            summary[split] = {"pairs": len(pairs), "rows": len(ordered), "dropped_pairs": dropped}
    summary["epochs_in_train_parquet"] = a.epochs
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
