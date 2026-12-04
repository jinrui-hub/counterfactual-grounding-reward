"""Geometry reward: accept degree symbols for the dataset's unitless scalars."""
import re

from mathruler.grader import extract_boxed_content, grade_answer

GRADING_VERSION = "synthetic_geometry_degree_normalized_v1"


def normalize_geometry_answer(answer):
    return re.sub(r"(?:\^\s*(?:\{\s*\\circ\s*\}|\\circ)|\\circ|\\degree|°)", "", str(answer)).strip()


def geometry_correct(prediction, ground_truth):
    return bool(grade_answer(normalize_geometry_answer(prediction), normalize_geometry_answer(ground_truth)))


def compute_score(reward_inputs, format_weight=0.1):
    scores = []
    for item in reward_inputs:
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", item["response"])
        answer = extract_boxed_content(response)
        accuracy = float(geometry_correct(answer, item["ground_truth"]))
        formatting = float(bool(re.fullmatch(r"<think>.*</think>.*\\boxed\{.*\}.*", response, re.DOTALL)))
        scores.append({"overall": (1 - format_weight) * accuracy + format_weight * formatting,
                       "accuracy": accuracy, "format": formatting})
    return scores
