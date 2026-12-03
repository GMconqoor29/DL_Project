"""Shared Human → AI boundary decoding for both boundary models."""

import math
from collections.abc import Sequence


def step_decode(sent_probs: Sequence[float]) -> int:
    """Return the first AI sentence index, or len(sent_probs) for all-human.

    Scan the prefix log-likelihood differences from the all-AI boundary in
    O(N). Keep the smallest boundary when scores tie.
    """
    eps = 1e-6
    boundary = 0
    score = best = 0.0
    for index, probability in enumerate(sent_probs, start=1):
        p = min(max(probability, eps), 1 - eps)
        score += math.log1p(-p) - math.log(p)
        if score > best:
            boundary, best = index, score
    return boundary


def threshold_decode(sent_probs: Sequence[float]) -> int:
    """Return the first sentence with an AI probability of at least 0.5."""
    return next((i for i, p in enumerate(sent_probs) if p >= 0.5), len(sent_probs))


def moving_average(sent_probs: Sequence[float]) -> list[float]:
    """Average each sentence with its immediate neighbors that exist."""
    return [
        sum(sent_probs[max(0, i - 1):i + 2]) / (1 + (i > 0) + (i + 1 < len(sent_probs)))
        for i in range(len(sent_probs))
    ]
