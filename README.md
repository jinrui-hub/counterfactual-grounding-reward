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
| `data_prep/` | builds the training/test parquet files; `prepare_vlm_pairs.py` keeps both images of a pair in one batch |
| `train/` | launch scripts for the grounding run and the answer-only runs |
| `eval/` | pair test (`eval_vlm_pairs.py`), outside benchmarks (`math_bench.py`), Geometry3K judging, failure-type labelling, and `report_stats.py`, which computes the numbers in the report |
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

The generated geometry pairs are not included in this repository; see the Data section of the report.
