"""C1/C3 evaluation. Positive class is AI; thresholds never fitted on test.

Sentence-F1 is micro positive-class F1 across sentences. Boundary MAE/Acc@k
use mixed documents only; pure accuracy requires b_hat=0 (AI) or N (human).
Undefined metrics are None, not zero. No third-party dependency is required.
"""
from __future__ import annotations

import math


def auc(labels, scores):
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ordered = sorted(zip(scores, labels))
    rank_sum = 0.0
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        rank_sum += ((i + 1 + j) / 2) * sum(y for _, y in ordered[i:j])
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def classification(labels, predictions):
    """Binary metrics, with class counts next to macro-F1 (zero division=0)."""
    tp = sum(y == p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    f1 = lambda a, b, c: 2 * a / (2 * a + b + c) if 2 * a + b + c else 0.0
    tpr = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    return dict(n=len(labels), n_human=tn + fp, n_ai=tp + fn,
                accuracy=(tp + tn) / len(labels) if labels else None,
                balanced_accuracy=(tpr + 1 - fpr) / 2 if tpr is not None and fpr is not None else None,
                macro_f1=(f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
                ai_f1=f1(tp, fp, fn), tpr=tpr, fpr=fpr)


def align(rows, predictions, require_doc=False, require_boundary=False):
    """Fail closed on duplicate/missing/extra IDs, invalid labels and C3 values."""
    ids = [r['sample_id'] for r in rows]
    pred_ids = [p['sample_id'] for p in predictions]
    if not ids or len(ids) != len(set(ids)) or len(pred_ids) != len(set(pred_ids)):
        raise ValueError('Empty data or duplicate sample_id')
    if set(ids) != set(pred_ids):
        raise ValueError(f'C3 coverage mismatch: missing={len(set(ids)-set(pred_ids))}, extra={len(set(pred_ids)-set(ids))}')
    indexed = {p['sample_id']: p for p in predictions}
    paired = []
    for row in rows:
        p = indexed[row['sample_id']]
        n = len(row['sentences'])
        b = row['boundary_sentence_idx']
        if (not n or type(b) is not int or not 0 <= b <= n
                or row['sentence_labels'] != [int(i >= b) for i in range(n)]
                or row['doc_label'] != int(b < n)):
            raise ValueError(f'Invalid C1 labels: {row["sample_id"]}')
        score = p.get('doc_score')
        if require_doc and score is None:
            raise ValueError('Document score is required')
        if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)):
            raise ValueError('Non-finite/invalid document score')
        probs, boundary = p.get('sent_probs'), p.get('b_hat')
        if require_boundary and (probs is None or boundary is None):
            raise ValueError('Boundary probabilities and b_hat are required')
        if probs is not None:
            if len(probs) != n or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in probs):
                raise ValueError('Invalid sentence probabilities')
        if boundary is not None and (type(boundary) is not int or not 0 <= boundary <= n):
            raise ValueError('Invalid b_hat')
        paired.append((row, p))
    return paired


def fit_thresholds(val_pairs, calib_pairs, target_fpr=0.01):
    """Youden on Val core; low-FPR threshold on human-only Val-Calib."""
    if not 0 <= target_fpr < 1:
        raise ValueError('target_fpr must be in [0,1)')
    if any(r['split'] != 'val' or r.get('subset') != 'core' for r, _ in val_pairs):
        raise ValueError('Youden requires Val core only')
    if any(r['split'] != 'val_calib' or r.get('subset') != 'calib' or r['doc_label'] != 0 for r, _ in calib_pairs):
        raise ValueError('FPR threshold requires human-only Val-Calib')
    scores = [p['doc_score'] for _, p in val_pairs]
    labels = [r['doc_label'] for r, _ in val_pairs]
    if set(labels) != {0, 1} or not calib_pairs:
        raise ValueError('Need both Val classes and nonempty Val-Calib')
    # Include all-negative operating point; highest threshold wins ties (O(N log N) scan).
    ordered = sorted(zip(scores, labels), key=lambda pair: pair[0], reverse=True)
    positives = sum(labels)
    negatives = len(labels) - positives
    youden = math.nextafter(ordered[0][0], math.inf)
    best_j = 0.0
    tp = fp = i = 0
    while i < len(ordered):
        t = ordered[i][0]
        while i < len(ordered) and ordered[i][0] == t:
            if ordered[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        j = tp / positives - fp / negatives
        if j > best_j:
            best_j, youden = j, t
    human = sorted((p['doc_score'] for _, p in calib_pairs), reverse=True)
    fpr = math.nextafter(human[math.floor(target_fpr * len(human))], math.inf)
    return dict(youden=youden, low_fpr=fpr, target_fpr=target_fpr)


def doc_metrics(pairs, thresholds):
    if any(not isinstance(thresholds.get(key), (int, float)) or not math.isfinite(thresholds[key]) for key in ('youden', 'low_fpr')):
        raise ValueError('Frozen thresholds must be finite')
    labels = [r['doc_label'] for r, _ in pairs]
    scores = [p['doc_score'] for _, p in pairs]
    result = classification(labels, [int(s >= thresholds['youden']) for s in scores])
    result['auroc'] = auc(labels, scores)
    low = classification(labels, [int(s >= thresholds['low_fpr']) for s in scores])
    result.update(tpr_low_fpr=low['tpr'], fpr_low_fpr=low['fpr'])
    return result


def boundary_metrics(pairs, decoded=True):
    """Raw uses individual p>=.5 labels, never reconstructs them from b_hat."""
    truth, predicted, errors, pure = [], [], [], []
    for r, p in pairs:
        n, b, bh = len(r['sentences']), r['boundary_sentence_idx'], p['b_hat']
        truth.extend(r['sentence_labels'])
        predicted.extend([int(i >= bh) for i in range(n)] if decoded else [int(v >= .5) for v in p['sent_probs']])
        if 0 < b < n:
            errors.append(abs(b - bh))
        else:
            pure.append(b == bh)
    result = dict(n_docs=len(pairs), n_mixed=len(errors), n_pure=len(pure), n_sentences=len(truth),
                  sentence_f1=classification(truth, predicted)['ai_f1'],
                  mae=sum(errors) / len(errors) if errors else None,
                  pure_doc_accuracy=sum(pure) / len(pure) if pure else None)
    result.update({f'acc_at_{k}': sum(e <= k for e in errors) / len(errors) if errors else None for k in (0, 1, 2)})
    return result


def groups(pairs, key):
    return {value: [pair for pair in pairs if key(pair[0]) == value] for value in sorted({key(r) for r, _ in pairs})}


def baseline_pairs(rows, ratio=.5):
    """Trivial fixed/Train-median boundary baseline (Python round)."""
    return [(r, dict(b_hat=round(ratio * len(r['sentences'])), sent_probs=[float(i >= round(ratio * len(r['sentences']))) for i in range(len(r['sentences']))])) for r in rows]
