"""Portable TV5 runner for Windows/Kaggle/Colab. No uploads or fake results.

train: train one boundary model, select on Val only, export C3 raw/step.
evaluate-all: evaluate available C3 models, report missing artifacts explicitly.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.io_utils import load_jsonl, git_commit


def run(module, *args):
    command = [sys.executable, '-m', module, *map(str, args)]
    print(' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate-all'))
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--preds-dir', type=Path, default=ROOT/'data'/'preds')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'reports'/'tv5_results')
    parser.add_argument('--checkpoint-dir', type=Path, default=ROOT/'weights'/'phobert_boundary')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--shuffle-labels', action='store_true')
    parser.add_argument('--models', nargs='+', help='Optional model names, excluding split suffix')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == 'train':
        train = args.data_dir/'sample_debug.jsonl' if args.debug else args.data_dir/'processed'/'train.jsonl'
        val = train if args.debug else args.data_dir/'processed'/'val.jsonl'
        for seed in args.seeds:
            label = f'phobert_boundary_seed{seed}' + ('_debug' if args.debug else '') + ('_shuffled' if args.shuffle_labels else '')
            checkpoint = args.checkpoint_dir/label/'best_model.pt'
            extra = ['--shuffle-labels'] if args.shuffle_labels else []
            run('src.models.boundary_phobert','train','--train',train,'--val',val,'--checkpoint',checkpoint,
                '--seed',seed,'--epochs',args.epochs,'--device',args.device,'--window-batch-size',2,
                '--gradient-checkpointing','--data-version','sample_debug' if args.debug else 'data-v1',*extra)
            # Debug and shuffled controls never produce official Test predictions.
            inputs = [val] if args.debug or args.shuffle_labels else [val, args.data_dir/'processed'/'test.jsonl']
            for path in inputs:
                run('src.models.boundary_phobert','predict','--data',path,'--checkpoint',checkpoint,
                    '--device',args.device,'--output-dir',args.preds_dir,'--model-name',label)
            if args.shuffle_labels:
                from src.evaluation.metrics import align, auc
                predictions = load_jsonl(args.preds_dir/f'{label}_raw_{val.stem}.jsonl')
                pairs = align(load_jsonl(val),predictions,require_boundary=True)
                sanity = dict(control='TRAIN sentence labels shuffled; Val labels untouched',
                              sentence_auroc=auc([y for r,_ in pairs for y in r['sentence_labels']],
                                                 [p for _,r in pairs for p in r['sent_probs']]),
                              note='Boundary sentence AUROC only, not document AUROC; chance expectation ~0.5, not a forced pass.')
                (args.output_dir/f'{label}_sanity.json').write_text(json.dumps(sanity,indent=2),encoding='utf-8')
        return
    if args.debug or args.shuffle_labels:
        parser.error('Debug/control predictions cannot be used as final evaluation')
    splits = {'test': args.data_dir/'processed'/'test.jsonl',
              'test_vtp_domain': args.data_dir/'stress_test'/'test_vtp_domain.jsonl',
              'test_iccies_commercial': args.data_dir/'stress_test'/'test_iccies_commercial.jsonl',
              'test_rewriting_robustness': args.data_dir/'stress_test'/'test_rewriting_robustness.jsonl'}
    models = args.models or sorted({p.name[:-len('_test.jsonl')] for p in args.preds_dir.glob('*_test.jsonl')})
    models = [m for m in models if '_debug' not in m and '_shuffled' not in m and not m.startswith('fake_tv5_')]
    manifest = dict(commit=git_commit(), evaluated=[], missing=[], models=models)
    seed_reports = {}
    if not models:
        manifest['missing'].append('No official *_test.jsonl predictions found')
    for model in models:
        core_pred = args.preds_dir/f'{model}_test.jsonl'
        if not core_pred.exists():
            manifest['missing'].append(str(core_pred))
            continue
        rows = load_jsonl(core_pred)
        if not rows:
            raise ValueError(f'Empty prediction file: {core_pred}')
        task = 'doc' if all(r.get('doc_score') is not None for r in rows) else 'boundary'
        threshold = args.output_dir/f'{model}_thresholds.json'
        if task == 'doc':
            calibration_inputs = [args.data_dir/'processed'/'val.jsonl',args.preds_dir/f'{model}_val.jsonl',
                                  args.data_dir/'calib'/'val_calib.jsonl',args.preds_dir/f'{model}_val_calib.jsonl']
            absent = [str(p) for p in calibration_inputs if not p.exists()]
            if absent:
                manifest['missing'].extend(absent)
                continue
            run('src.evaluation.evaluate','calibrate','--val-data',calibration_inputs[0],'--val-preds',calibration_inputs[1],
                '--calib-data',calibration_inputs[2],'--calib-preds',calibration_inputs[3],'--output',threshold)
        for split, data in splits.items():
            if task == 'boundary' and split != 'test':
                continue  # Stress sets have no mixed boundaries; plan requires Doc-only.
            prediction = args.preds_dir/f'{model}_{split}.jsonl'
            absent = [str(p) for p in (data,prediction) if not p.exists()]
            if absent:
                manifest['missing'].extend(absent)
                continue
            extra = ['--thresholds',threshold] if task == 'doc' else ['--decoding','raw' if model.endswith(('_raw','_moving_avg')) else 'step',
                                                                 '--train-data',args.data_dir/'processed'/'train.jsonl']
            if task == 'doc' and split == 'test':
                cdata, cpred = args.data_dir/'calib'/'test_calib.jsonl',args.preds_dir/f'{model}_test_calib.jsonl'
                if cdata.exists() and cpred.exists():
                    extra += ['--test-calib-data',cdata,'--test-calib-preds',cpred]
                else:
                    manifest['missing'].extend(str(p) for p in (cdata,cpred) if not p.exists())
            if task == 'boundary' and model.endswith('_step'):
                raw = args.preds_dir/f'{model[:-5]}_raw_test.jsonl'
                if raw.exists():
                    extra += ['--compare-preds',raw,'--compare-decoding','raw']
            counts = args.data_dir/'token_counts'/f'{split}.json'
            if counts.exists():
                extra += ['--token-counts',counts]
            else:
                manifest['missing'].append(str(counts))
            report = args.output_dir/f'{model}_{split}.json'
            run('src.evaluation.evaluate','evaluate','--task',task,'--data',data,'--preds',prediction,
                '--output',report,'--bootstrap',args.bootstrap,*extra)
            manifest['evaluated'].append(str(report))
            if re.search(r'_seed\d+(?=_|$)',model):
                group = re.sub(r'_seed\d+(?=_|$)','',model) + '_' + split
                seed_reports.setdefault(group,[]).append(json.loads(report.read_text(encoding='utf-8'))['overall'])
    seed_summary = {}
    for group, results in seed_reports.items():
        seed_summary[group] = dict(n_seeds=len(results), metrics={})
        for name in results[0]:
            values = [r[name] for r in results if isinstance(r[name],(float,int)) and not name.startswith('n')]
            if values:
                seed_summary[group]['metrics'][name] = dict(mean=statistics.mean(values),
                    std=statistics.pstdev(values), n_seeds=len(values))
    (args.output_dir/'seed_summary.json').write_text(json.dumps(seed_summary,indent=2),encoding='utf-8')
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Evaluated {len(manifest["evaluated"])} files; missing {len(set(manifest["missing"]))} artifacts. See manifest.json.')


if __name__ == '__main__':
    main()
