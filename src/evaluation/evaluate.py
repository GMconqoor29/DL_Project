"""TV5 CLI: calibrate on Val, then evaluate frozen thresholds on Test/Stress.

python -m src.evaluation.evaluate {calibrate,evaluate} --help
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from src.evaluation.metrics import (align, baseline_pairs, boundary_metrics,
                                    doc_metrics, fit_thresholds, groups)
from src.evaluation.bootstrap import bootstrap
from src.features.io_utils import load_jsonl, git_commit


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluation_track(row):
    """Core Test membership includes humans; generator novelty cannot define it."""
    track = row.get('eval_track')
    if track in ('test_id', 'test_ood'):
        return 'ID' if track == 'test_id' else 'OOD'
    if row.get('split') == 'test' and row.get('subset') == 'core':
        raise ValueError(f"Core Test requires valid eval_track: {row['sample_id']}")
    return 'OOD' if row.get('is_ood_generator', False) else 'ID'


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load_pairs(data, preds, task):
    return align(load_jsonl(data), load_jsonl(preds), require_doc=task == 'doc', require_boundary=task == 'boundary')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    calibrate = sub.add_parser('calibrate')
    for name in ('val-data', 'val-preds', 'calib-data', 'calib-preds'):
        calibrate.add_argument('--' + name, type=Path, required=True)
    calibrate.add_argument('--target-fpr', type=float, default=.01)
    evaluate = sub.add_parser('evaluate')
    evaluate.add_argument('--task', choices=('doc', 'boundary'), required=True)
    evaluate.add_argument('--data', type=Path, required=True)
    evaluate.add_argument('--preds', type=Path, required=True)
    evaluate.add_argument('--thresholds', type=Path)
    evaluate.add_argument('--test-calib-data', type=Path)
    evaluate.add_argument('--test-calib-preds', type=Path)
    evaluate.add_argument('--train-data', type=Path, help='Train core only; fits median boundary ratio baseline')
    evaluate.add_argument('--decoding', choices=('raw', 'step'), default='step')
    evaluate.add_argument('--compare-preds', type=Path)
    evaluate.add_argument('--compare-thresholds', type=Path)
    evaluate.add_argument('--compare-decoding', choices=('raw', 'step'), help='Boundary comparator interpretation; defaults to --decoding')
    evaluate.add_argument('--token-counts', type=Path, help='JSON sample_id -> token count (NOT word count)')
    evaluate.add_argument('--bootstrap', type=int, default=1000)
    evaluate.add_argument('--seed', type=int, default=42)
    for p in (calibrate, evaluate):
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--data-version', default='data-v1')
    args = parser.parse_args()
    report = dict(commit=git_commit(), data_version=args.data_version,
                  evaluator_sha256={name: digest(Path(__file__).parent/name) for name in ('metrics.py','bootstrap.py','evaluate.py')})
    if args.command == 'calibrate':
        val = load_pairs(args.val_data, args.val_preds, 'doc')
        calib = load_pairs(args.calib_data, args.calib_preds, 'doc')
        for key in ('sample_id', 'source_article_id'):
            if {r[key] for r, _ in val} & {r[key] for r, _ in calib}:
                parser.error(f'Val/Val-Calib overlap: {key}')
        report.update(thresholds=fit_thresholds(val, calib, args.target_fpr),
                      provenance={name: dict(path=str(getattr(args, name)), sha256=digest(getattr(args, name)))
                                  for name in ('val_data', 'val_preds', 'calib_data', 'calib_preds')})
        write_report(args.output, report)
        return
    pairs = load_pairs(args.data, args.preds, args.task)
    if any(not ((r['split'] == 'test' and r.get('subset') == 'core') or
                (r['split'] in ('stress_test_vtp', 'stress_test_iccies', 'stress_test_rewriting') and r.get('subset') == 'stress')) for r, _ in pairs):
        parser.error('Final evaluation accepts Test core or Stress only')
    report.update(seed=args.seed, provenance=dict(data_sha256=digest(args.data), preds_sha256=digest(args.preds)),
                  task=args.task, decoding=args.decoding if args.task == 'boundary' else None)
    if args.task == 'doc':
        if not args.thresholds:
            parser.error('Doc evaluation requires frozen --thresholds')
        thresholds = json.loads(args.thresholds.read_text(encoding='utf-8'))['thresholds']
        metric = lambda p: doc_metrics(p, thresholds)
        report['thresholds'] = thresholds
        report['provenance']['thresholds_sha256'] = digest(args.thresholds)
    else:
        metric = lambda p: boundary_metrics(p, args.decoding == 'step')
    report['overall'] = metric(pairs)
    report['ci95'] = bootstrap(pairs, metric, iterations=args.bootstrap, seed=args.seed)
    grouping = {
        'id_ood': evaluation_track,
        'domain': lambda r: r.get('domain', 'unknown'),
        'generator_doctype': lambda r: f'{r.get("generator")} / {r["doc_type"]}',
    }
    for name, key in grouping.items():
        reference_human = [(r, p) for r, p in pairs if r['doc_label'] == 0]
        report[name] = {group: metric(reference_human + part if args.task == 'doc' and name == 'generator_doctype'
                                     and all(r['doc_label'] == 1 for r, _ in part) else part)
                        for group, part in groups(pairs, key).items()}
    report['breakdown_note'] = 'Document generator/doctype and boundary-position AUROC reuse the same human reference group; n includes those humans.'
    report['id_ood_ci95'] = {group: bootstrap(part, metric, iterations=args.bootstrap, seed=args.seed)
                             for group, part in groups(pairs, grouping['id_ood']).items()}
    if args.token_counts:
        counts = json.loads(args.token_counts.read_text(encoding='utf-8'))
        if any(type(counts.get(r['sample_id'])) is not int or counts[r['sample_id']] < 1 for r, _ in pairs):
            parser.error('Token counts must cover every sample with positive integers')
        length_key = lambda r: '<250' if counts[r['sample_id']] < 250 else '250-450' if counts[r['sample_id']] <= 450 else '>450'
        report['length_tokens'] = {k: metric(v) for k, v in groups(pairs, length_key).items()}
        report['provenance']['token_counts_sha256'] = digest(args.token_counts)
    mixed = [(r, p) for r, p in pairs if 0 < r['boundary_sentence_idx'] < len(r['sentences'])]
    position_key = lambda r: '<0.4' if r['boundary_sentence_idx']/len(r['sentences']) < .4 else '0.4-0.6' if r['boundary_sentence_idx']/len(r['sentences']) <= .6 else '>0.6'
    report['boundary_position'] = {k: metric(reference_human + v if args.task == 'doc' else v)
                                    for k, v in groups(mixed, position_key).items()}
    if args.task == 'doc' and any('rewrite_stage' in r for r, _ in pairs):
        humans = [(r, p) for r, p in pairs if r.get('rewrite_stage') == 'human']
        report['rewriting_stages'] = {
            stage: metric(humans + [(r, p) for r, p in pairs if r.get('rewrite_stage') == stage])
            for stage in sorted({r['rewrite_stage'] for r, _ in pairs if r.get('rewrite_stage') not in (None, 'human')})}
    if args.task == 'boundary':
        report['baseline_half'] = boundary_metrics(baseline_pairs([r for r, _ in pairs]))
        if args.train_data:
            train = load_jsonl(args.train_data)
            align(train, [dict(sample_id=r['sample_id']) for r in train])
            if any(r['split'] != 'train' or r.get('subset') != 'core' for r in train):
                parser.error('Baseline ratio requires Train core only')
            for key in ('sample_id', 'source_article_id'):
                if {r[key] for r in train} & {r[key] for r, _ in pairs}:
                    parser.error(f'Train/Test overlap: {key}')
            ratios = [r['boundary_sentence_idx'] / len(r['sentences']) for r in train]
            ratio = statistics.median(ratios)
            report['baseline_train_median'] = dict(ratio=ratio, **boundary_metrics(baseline_pairs([r for r, _ in pairs], ratio)))
            report['provenance']['train_sha256'] = digest(args.train_data)
    if bool(args.test_calib_data) != bool(args.test_calib_preds):
        parser.error('Provide both Test-Calib data and predictions')
    if args.test_calib_data:
        if args.task != 'doc' or any(r.get('subset') != 'core' for r, _ in pairs):
            parser.error('Combined human FPR requires document-level Core Test')
        calib = load_pairs(args.test_calib_data, args.test_calib_preds, 'doc')
        if any(r['split'] != 'test_calib' or r.get('subset') != 'calib' or r['doc_label'] != 0 for r, _ in calib):
            parser.error('Expected human-only Test-Calib')
        for key in ('sample_id', 'source_article_id'):
            if {r[key] for r, _ in pairs} & {r[key] for r, _ in calib}:
                parser.error(f'Core/Test-Calib overlap: {key}')
        human = [(r, p) for r, p in pairs if r['doc_label'] == 0] + calib
        report['combined_human_fpr'] = metric(human)
        report['combined_human_fpr_by_domain'] = {k: metric(v) for k, v in groups(human, grouping['domain']).items()}
        report['combined_human_ci95'] = bootstrap(human, metric, iterations=args.bootstrap, seed=args.seed)
        report['provenance'].update(test_calib_data_sha256=digest(args.test_calib_data), test_calib_preds_sha256=digest(args.test_calib_preds))
    if args.compare_preds:
        other = load_pairs(args.data, args.compare_preds, args.task)
        other_metric = metric
        if args.task == 'boundary' and args.compare_decoding:
            other_metric = lambda p: boundary_metrics(p, args.compare_decoding == 'step')
        if args.task == 'doc':
            if not args.compare_thresholds:
                parser.error('Comparison model needs its own --compare-thresholds')
            other_thresholds = json.loads(args.compare_thresholds.read_text(encoding='utf-8'))['thresholds']
            other_metric = lambda p: doc_metrics(p, other_thresholds)
            report['comparison_thresholds'] = other_thresholds
            report['provenance']['compare_thresholds_sha256'] = digest(args.compare_thresholds)
        report['paired_difference_a_minus_b'] = bootstrap(pairs, metric, other=other, other_metric=other_metric,
                                                          iterations=args.bootstrap, seed=args.seed)
        report['paired_difference_id_ood'] = {}
        for group in ('ID', 'OOD'):
            indices = [i for i, (r, _) in enumerate(pairs) if grouping['id_ood'](r) == group]
            if indices:
                report['paired_difference_id_ood'][group] = bootstrap(
                    [pairs[i] for i in indices], metric, other=[other[i] for i in indices],
                    other_metric=other_metric, iterations=args.bootstrap, seed=args.seed)
        report['provenance']['compare_preds_sha256'] = digest(args.compare_preds)
    write_report(args.output, report)
    print(args.output)


if __name__ == '__main__':
    main()
