import math
from typing import Literal

PriorityTrack = Literal["normal", "high"]


def classify_priority(score: float, threshold: float) -> PriorityTrack:
    if math.isnan(score) or math.isinf(score) or not (0.0 <= score <= 1.0):
        raise ValueError(f"Invalid score '{score}': must be within [0.0, 1.0].")
    if math.isnan(threshold) or math.isinf(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Invalid threshold '{threshold}': must be within [0.0, 1.0].")
    return "high" if score >= threshold else "normal"
