# Dataset schema

The generator writes two kinds of split folders:

- `out/vlm/{train,test}/`: single-image problems, the training data for the answer-only baseline.
- `out/vlm_pairs/{train,test}/`: counterfactual pairs, the training data for the grounding reward.

Each folder holds an `images/` directory (PNG, 200 dpi) and the files below.

## `pairs_dataset.jsonl` (pair folders only)

One JSON object per counterfactual pair. `samples/pairs_samples.jsonl` uses this format.

| Field | Type | Meaning |
|---|---|---|
| `pair_id` | string | ID of the pair. Equal to the original problem's ID, e.g. `"triangle_exterior-10020-703b"` |
| `family` | string | Problem family (one of 30), e.g. `"triangle_exterior"` |
| `problem` | string | Prompt shared by both images. Starts with `<image>` and states no given values, e.g. `"<image>Solve for x."` |
| `param_diff` | object | Generator parameters that differ between the two versions, as `{name: [original value, twin value]}` |
| `is_integer` | bool | Whether the answer is an integer (same for both versions) |
| `answer_form` | string | `"integer"`, `"exact"` (fractions, surds or π) or `"decimal"` (same for both versions) |
| `orig` | object | The original problem, see below |
| `cf` | object | The counterfactual twin, see below |

### `orig` and `cf`

| Field | Type | Meaning |
|---|---|---|
| `id` | string | Problem ID. The twin's ID ends in `_cf` |
| `image` | string | File name in `images/` |
| `answer` | string | Ground-truth answer with no units, in LaTeX when exact, e.g. `91`, `8\sqrt{2}`, `\frac{180}{7}` |
| `solution` | string | Worked solution, step by step |
| `i_see` | string | Reference figure reading: the unknown and every drawn given, e.g. `"I see: x = ∠ACD, ∠BAC = 45°, ∠ABC = 46°"` |
| `i_see_struct` | object | The same reading in structured form, see below |
| `target_response` | string | A correct full response: the `i_see` line, a newline, then `"Answer: x = …"` |
| `incorrect_answers` | object | Wrong answers for diagnosing errors, see below |

### `i_see_struct`

| Field | Type | Meaning |
|---|---|---|
| `unknown` | object | What the question asks for: `symbol` (e.g. `"x"`), `kind`, `name` (e.g. `"∠ACD"`), `ids` (vertex letters), `reflex` (bool), `text` (e.g. `"x = ∠ACD"`) |
| `givens` | list | One object per labelled value in the figure, see below |
| `marks` | list of strings | Equalities shown by tick marks, e.g. `"AB = AC"` |
| `canonical_line` | string | Same as `i_see` |

`unknown.kind` is one of `angle`, `length`, `arc`, `arc_length`, `area` or `global` (a whole-figure quantity, such as the sum of a polygon's angles).

Each entry in `givens` has:

| Field | Type | Meaning |
|---|---|---|
| `kind` | string | `angle`, `length`, `arc`, `arc_length` or `area` |
| `name` | string | e.g. `"∠BAC"` or `"AB"` |
| `ids` | list of strings | Vertex letters |
| `label` | string | Text drawn in the figure, e.g. `"45°"` or `"(3x + 30)°"` |
| `value` | number or null | Numeric value. `null` when the label contains the unknown |
| `expr` | list or null | For labels that contain the unknown, coefficients `[a, b]` meaning `a·x + b`. Otherwise `null` |
| `statement` | string | e.g. `"∠BAC = 45°"` |

### `incorrect_answers`

| Field | Meaning |
|---|---|
| `ignores_picture_foil` | The other version's answer: what a model gives if it ignores the edit |
| `ignores_picture_i_see` | The other version's `i_see` line |
| `math_slip_foils` | 4 plausible slips (e.g. `180 − A`, `A/2`, `2A`, echoed givens) |
| `hallucinated_i_see_foil` | A wrong figure reading paired with the correct answer: a right answer reached from a misread figure |

## `dataset.jsonl`

One line per image, in the format used for training.

| Field | Type | Meaning |
|---|---|---|
| `images` | list of strings | One file name in `images/` |
| `problem` | string | Prompt, starting with `<image>` |
| `answer` | string | Ground-truth answer |
| `solution` | string | Worked solution |
| `is_integer`, `answer_form` | | As above |

In pair folders each line also has `pair_id`, `role` (`"orig"` or `"cf"`), `i_see`, `target_response` and `incorrect_answers`, and each original is followed directly by its twin.

## Other files

| Path | Contents |
|---|---|
| `answers/<id>.json` | Full answer key: parameters, seed, letters, givens, point coordinates and the results of every check |
| `solutions/<id>.txt` | The worked solution as plain text |
| `labels/<id>.layout.json`, `labels/<id>.render.json` | Bounding box and text of every label, as laid out and as rendered |
| `manifest.jsonl` | Full record per problem, used to exclude train problems from the test build and to pair originals with twins |
| `verify_report.txt`, `generation_report.txt` | Results of the checks and of generation |
| `review.html`, `review_pairs.html` | Pages for reviewing problems and pairs side by side |
