from itertools import groupby
import math


def _report(fake_total: int, real_total: int, fake_accepts: int, real_accepts: int) -> dict:
    return {
        "matrix": {
            "fake_as_fake": fake_total - fake_accepts,
            "fake_as_real": fake_accepts,
            "real_as_fake": real_total - real_accepts,
            "real_as_real": real_accepts,
        },
        "fake_accept_rate": fake_accepts / fake_total,
        "real_reject_rate": (real_total - real_accepts) / real_total,
    }


def _labeled_scores(labels: list[int], scores: list[float]) -> list[tuple[float, int]]:
    if set(labels) != {0, 1}:
        raise ValueError("Both FAKE and REAL examples are required to compute error rates.")
    examples = list(zip(scores, labels, strict=True))
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score, _ in examples):
        raise ValueError("Predicted probabilities must be finite and in [0, 1].")
    return examples


def binary_report(labels: list[int], scores: list[float], threshold: float) -> dict:
    examples = _labeled_scores(labels, scores)
    return _report(
        labels.count(0),
        labels.count(1),
        sum(label == 0 and score > threshold for score, label in examples),
        sum(label == 1 and score > threshold for score, label in examples),
    )


def choose_threshold(labels: list[int], scores: list[float], max_fake_accept_rate: float) -> float:
    """Maximize live accepts under the validation limit, then minimize fake accepts."""
    examples = _labeled_scores(labels, scores)
    fake_total = labels.count(0)
    fake_accepts = fake_total
    real_accepts = labels.count(1)
    best = None

    # At threshold 0 all positive scores pass. At each tied score, those examples
    # become rejections together because the REAL comparison is strict.
    boundaries = [(0.0, None), *sorted(examples), (1.0, None)]
    for threshold, tied in groupby(boundaries, key=lambda example: example[0]):
        for _, label in tied:
            fake_accepts -= label == 0
            real_accepts -= label == 1
        if fake_accepts / fake_total <= max_fake_accept_rate:
            candidate = (real_accepts, -fake_accepts, threshold)
            if best is None or candidate > best:
                best = candidate

    if best is None:
        raise ValueError("The maximum fake acceptance rate must be at least zero.")
    lower = best[2]
    upper = min((score for score, _ in examples if score > lower), default=lower)
    # Leave a margin for rounding differences between batched scoring and live inference.
    midpoint = lower + (upper - lower) / 2
    return min(midpoint, math.nextafter(upper, lower))
