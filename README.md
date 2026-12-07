# Counterfactual Grounding Reward for Geometry Reasoning

Code and evaluation outputs for the course project *Visually Grounded Multi-Step Reasoning*
(Mehreen Naveed, Jinrui Fang, Yining Wu).

We post-train Qwen2.5-VL-3B-Instruct with GRPO on pairs of geometry problems that share a prompt but
differ in the figure, and compare a reward that also scores the model's stated reading of the figure
and consistency across the pair with the usual answer-only reward.

## Layout

| Folder | Content |
|---|---|
| `reward/` | `counterfactual_grounding.py` (grounding reward and its answer-only variant), `synthetic_geometry.py` (answer-only reward on single images), `test_reward.py` |
| `prompts/` | `math.jinja` (plain prompt), `i_see_math.jinja` ("I see" prompt) |
| `data_prep/generator/` | the problem generator (`math_simulator.py`), its pinned environment, and the commands that regenerate the full dataset |
| `data_prep/` | builds the training/test parquet files; `prepare_vlm_pairs.py` keeps both images of a pair in one batch |
| `data_samples/` | 30 counterfactual pairs from the test split (one per problem family, 60 images) and `SCHEMA.md`, which documents every field |
| `train/` | launch scripts for the grounding run and the answer-only runs |
| `eval/` | pair test (`eval_vlm_pairs.py`), outside benchmarks (`math_bench.py`), Geometry3K (`run_geo3k.sh`, `geo3k_judge.py`, `judge_geo3k.sh`), failure-type labelling, and `report_stats.py`, which computes the numbers in the report |
| `eval/llm_judge/` | the LLM judge used on Geometry3K: prompt (`judge_prompt.py`), runner (`judge_run.py`) and a rule-based post-check (`veto.py`) |
| `results/` | per-response predictions and summaries for every evaluated model |

## Training framework

Training uses the EasyR1/veRL-based code released with Zhang et al., *Understanding the Role of
Hallucination in Reinforcement Post-Training of Multimodal Reasoning Models* (CVPR 2026). Copy
`reward/*.py` to `examples/reward_function/`, `prompts/*.jinja` to `examples/format_prompt/` and the
scripts to `scripts/` in that code base. Paths in the scripts are placeholders (`/path/to/...`).

## Reward

```
r = 0.1 * format + 0.3 * see + 0.3 * answer + 0.3 * pair
```

- `format`: `<think>I see: ...</think> ... \boxed{...}`
- `see`: F1 between the "I see" line and the reference reading of the image
- `answer`: boxed answer is correct for this image
- `pair`: `answer` times the share of the twin image's rollouts that are correct in the same batch

## Main result (600 test pairs, both images correct)

| Model | Prompt | Both correct | Figure-reading F1 |
|---|---|---|---|
| Untrained | math | 10.3% | – |
| Answer-only GRPO, step 60 | math | 42.7% | – |
| Grounding reward, step 60 | I see | 38.8% | 0.71 |
| Grounding reward, step 60 | math | 24.3% | – |

Known issue: the `wrong_angle` label in `results/outside/failure_types_step60.json` is unreliable,
because the judge was given angle names in a vertex-first canonical form.

## Data

The full dataset (2,100 training and 600 test problems, each with a counterfactual twin; about 575 MB)
is not stored here. `data_samples/` holds 30 test pairs, one per problem family, with the schema in
`data_samples/SCHEMA.md`. The full dataset can be regenerated deterministically with the generator;
see `data_prep/generator/README.md`.

## Setup and reproduction

The steps below are in the order we ran them. Paths in the scripts are placeholders (`/path/to/...`).

**Environment.** We used Linux with NVIDIA RTX A6000 GPUs (48 GB), CUDA 12.8 and these versions:

| | Training | Evaluation | LLM judge |
|---|---|---|---|
| Python | 3.12.7 | 3.10.22 | vLLM 0.17 container |
| torch | 2.8.0 (cu128) | 2.7.0 | |
| vllm | 0.11.0 | 0.9.1 | 0.17 |
| transformers | 4.57.0 | 4.52.4 | |
| other | ray 2.56.1, flash-attn 2.8.3, datasets 5.0.0, mathruler 0.1.0, qwen-vl-utils 0.0.14 | datasets 3.6.0, mathruler 0.1.0 | |

Base model: `Qwen/Qwen2.5-VL-3B-Instruct`, revision `66285546d2b821cf421d4f5eb2576359d3770cd3`.
Judge model: Qwen3.8-27B (FP8), text-only, temperature 0. The data generator has its own environment
(`data_prep/generator/environment.yml`).

**1. Generate the data.**

```sh
cd data_prep/generator
conda env create -f environment.yml && conda activate manim-tikz
# then run the four generation commands and the verification command in data_prep/generator/README.md
```

This writes `out/vlm/{train,test}` (single-image problems) and `out/vlm_pairs/{train,test}` (pairs).

**2. Set up the training code.** Install the EasyR1/veRL-based code base of Zhang et al. (see
"Training framework" above) following its own instructions, then copy our files into it:

```sh
cp reward/*.py        <code base>/examples/reward_function/
cp prompts/*.jinja    <code base>/examples/format_prompt/
cp data_prep/*.py train/*.sh eval/*.py eval/*.sh  <code base>/scripts/
```

**3. Build the training files.**

```sh
mkdir dataset && mv out dataset/ && zip -qr dataset.zip dataset/out/vlm      # prepare_synthetic_geometry.py reads dataset.zip
python scripts/prepare_synthetic_geometry.py                               # single-image parquet for the answer-only run
(cd dataset/out && zip -qr ../../vlm_pairs.zip vlm_pairs)                   # pack the pair folders
python scripts/prepare_vlm_pairs.py --zip vlm_pairs.zip --out vlm_pairs_runtime --epochs 8 --seed 1
```

**4. Train** (60 steps each; about 31 hours on four 48 GB GPUs).

```sh
bash scripts/run_synthetic_geometry_grpo_3b_2gpu.sh                       # answer-only reward
CF_GPUS=0,1,2,3 bash scripts/run_vlm_pairs_grounding_3b_miata60.sh        # grounding reward; also runs the pair test
```

**5. Evaluate.**

```sh
# pair test (600 pairs); use prompts/i_see_math.jinja for the grounding model
python scripts/eval_vlm_pairs.py --model <checkpoint> --output-dir results/pair_test/<name> \
    --data vlm_pairs_runtime/test.parquet --template examples/format_prompt/math.jinja

# MathVision / MathVerse / MathVista (100 problems each), then the LLM judge
python scripts/math_bench.py gen   <checkpoint> results/outside/<name>
python scripts/math_bench.py judge <judge model> results/outside/<name>

# Geometry3K test set (601 problems, 8 samples each) with the CFPO evaluation code, then rule + LLM judge
bash scripts/run_geo3k.sh ao|gr <gpu>                 # generation with the CFPO runner (Yu et al., CFPO, ICML 2026)
python eval/geo3k_judge.py build                      # rule check; writes the responses the judge must grade
bash eval/judge_geo3k.sh <gpu> 0 1                    # LLM judge (eval/llm_judge/judge_prompt.py)
python eval/geo3k_judge.py agg                        # rule-only and judged accuracy

# numbers reported in the paper (run from this repository; reads results/)
python eval/report_stats.py
```

Our outputs for every step-5 command are in `results/`, so `eval/report_stats.py` can be run without
retraining.
