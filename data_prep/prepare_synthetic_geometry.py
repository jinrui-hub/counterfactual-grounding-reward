#!/usr/bin/env python3
"""Build embedded-image parquet splits, excluding every train image seen in test."""
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from datasets import Dataset, Features, Image as HFImage, Sequence, Value
from PIL import Image


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "runtime/synthetic_geometry"
    output.mkdir(parents=True, exist_ok=True)
    splits, dropped = {}, []
    with zipfile.ZipFile(root / "dataset.zip") as archive:
        for split in ("test", "train"):
            prefix = f"dataset/out/vlm/{split}/"
            source = [json.loads(x) for x in archive.read(prefix + "dataset.jsonl").splitlines()]
            rows, hashes = [], set()
            for row in source:
                name = row["images"][0]
                data = archive.read(prefix + "images/" + name)
                with Image.open(io.BytesIO(data)) as image:
                    digest = hashlib.sha256(str(image.size).encode() + image.convert("RGB").tobytes()).hexdigest()
                identity = Path(name).stem
                if split == "train" and digest in splits["test"]["hashes"]:
                    dropped.append({"sample_id": identity, "pixel_sha256": digest})
                    continue
                hashes.add(digest)
                rows.append({"images": [{"bytes": data, "path": None}], "problem": row["problem"],
                             "answer": row["answer"], "sample_id": identity,
                             "family": identity.rsplit("-", 2)[0]})
            features = Features({"images": Sequence(HFImage()), "problem": Value("string"),
                                 "answer": Value("string"), "sample_id": Value("string"), "family": Value("string")})
            dataset = Dataset.from_list(rows, features=features)
            temporary = output / f"{split}.parquet.tmp"
            dataset.to_parquet(str(temporary))
            temporary.replace(output / f"{split}.parquet")
            splits[split] = {"hashes": hashes, "rows": rows}
    assert len(dropped) == 47 and len(splits["train"]["rows"]) == 2053
    assert len(splits["test"]["rows"]) == 600
    assert not splits["train"]["hashes"] & splits["test"]["hashes"]
    # Verify the image feature survives parquet round-trip for the training loader.
    for split in splits:
        restored = Dataset.from_parquet(str(output / f"{split}.parquet"), cache_dir=str(output / ".arrow_cache"))
        assert isinstance(restored[0]["images"][0], Image.Image)
    manifest = {"source": "dataset.zip", "source_sha256": hashlib.sha256((root / "dataset.zip").read_bytes()).hexdigest(),
                "dropped_train": dropped,
                "splits": {s: {"rows": len(v["rows"]), "families": dict(Counter(r["family"] for r in v["rows"])),
                                "sample_ids": [r["sample_id"] for r in v["rows"]],
                                "parquet_sha256": hashlib.sha256((output / f"{s}.parquet").read_bytes()).hexdigest()}
                           for s, v in splits.items()}, "cross_split_pixel_overlap": 0}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), "train": 2053, "test": 600, "dropped_train": len(dropped), "overlap": 0}))


if __name__ == "__main__":
    main()
