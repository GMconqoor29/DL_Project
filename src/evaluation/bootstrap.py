"""Document-level, class-stratified percentile bootstrap with fixed thresholds.

Paired comparisons reuse EXACTLY the same resampled document indices.
Undefined replicates (e.g. no mixed docs) are excluded and counted explicitly.
"""
import random


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def bootstrap(pairs, metric, other=None, iterations=1000, seed=42, other_metric=None):
    if iterations < 1 or not pairs:
        raise ValueError('Need documents and positive iterations')
    if other is not None and [r['sample_id'] for r, _ in pairs] != [r['sample_id'] for r, _ in other]:
        raise ValueError('Paired bootstrap requires identical document order')
    strata = [[i for i, (r, _) in enumerate(pairs) if r['doc_label'] == label] for label in (0, 1)]
    rng = random.Random(seed)
    point = metric(pairs)
    other_metric = other_metric or metric
    comparison = other_metric(other) if other is not None else None
    values = {name: [] for name, value in point.items() if value is not None and not name.startswith('n')}
    for _ in range(iterations):
        indices = [rng.choice(group) for group in strata for _ in group]
        a = metric([pairs[i] for i in indices])
        b = other_metric([other[i] for i in indices]) if other is not None else None
        for name in values:
            if a.get(name) is not None and (b is None or b.get(name) is not None):
                values[name].append(a[name] - b[name] if b is not None else a[name])
    return {name: dict(estimate=(point[name] - comparison[name] if comparison[name] is not None else None) if comparison is not None else point[name],
                       ci95=[percentile(v, .025), percentile(v, .975)] if v else None,
                       valid_replicates=len(v), iterations=iterations)
            for name, v in values.items()}
