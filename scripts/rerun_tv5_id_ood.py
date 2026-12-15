"""Re-evaluate Core Test from original C3 and frozen thresholds; no training.

Run after processed/test.jsonl and processed/train.jsonl are available locally.
Outputs go to a separate folder; stale published reports are not overwritten.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.io_utils import load_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handover', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'reports'/'tv5_corrected')
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--reports-dir',type=Path,default=(ROOT/'reports/tv5_archive' if (ROOT/'reports/tv5_archive').exists() else ROOT/'data/reports/tv5'))
    args = parser.parse_args()
    test = args.data_dir/'processed'/'test.jsonl'
    train = args.data_dir/'processed'/'train.jsonl'
    missing = [str(p) for p in (test, train) if not p.is_file()]
    if missing:
        parser.error('Missing original data (do not reconstruct labels from predictions): '+', '.join(missing))
    rows = load_jsonl(test)
    counts = {track: [r for r in rows if r.get('eval_track') == track] for track in ('test_id','test_ood')}
    actual = [(len(counts[t]),sum(r['doc_label']==0 for r in counts[t])) for t in counts]
    if len(rows) != 1237 or actual != [(389,170),(848,150)]:
        parser.error(f'Unexpected data-v1 Test composition: {actual}; expected [(389,170),(848,150)]')
    predictions = args.data_dir/'preds'
    predictions.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.handover) as z:
        for name in z.namelist():
            if name.startswith('data/preds/') and name.endswith('.jsonl'):
                if '/' in name[len('data/preds/'):]:
                    raise ValueError('Unexpected nested prediction path')
                (predictions/Path(name).name).write_bytes(z.read(name))
    originals = args.reports_dir
    manifest = dict(status='complete', reports=[], missing_optional=[])
    for old_path in sorted(originals.glob('*_test.json')):
        old = json.loads(old_path.read_text(encoding='utf-8'))
        model = old_path.name[:-len('_test.json')]
        output = args.output_dir/old_path.name
        args.output_dir.mkdir(parents=True,exist_ok=True)
        command = [sys.executable,'-m','src.evaluation.evaluate','evaluate','--task',old['task'],
                   '--data',str(test),'--preds',str(predictions/f'{model}_test.jsonl'),
                   '--output',str(output),'--bootstrap',str(args.bootstrap)]
        if old['task']=='doc':
            command += ['--thresholds',str(originals/f'{model}_thresholds.json')]
            calibration = args.data_dir/'calib'/'test_calib.jsonl'
            calibration_preds = predictions/f'{model}_test_calib.jsonl'
            if calibration.exists() and calibration_preds.exists():
                command += ['--test-calib-data',str(calibration),'--test-calib-preds',str(calibration_preds)]
            else:
                manifest['missing_optional'].append(f'{model}: combined human FPR inputs')
        else:
            command += ['--train-data',str(train),'--decoding',old.get('decoding') or 'step']
            raw = predictions/f'{model[:-5]}_raw_test.jsonl'
            if model.endswith('_step') and raw.exists():
                command += ['--compare-preds',str(raw),'--compare-decoding','raw']
        # Reproduce all unaffected sections when their original inputs exist.
        tokens = args.data_dir/'token_counts'/'test.json'
        if tokens.exists():
            command += ['--token-counts',str(tokens)]
        else:
            manifest['missing_optional'].append(f'{model}: token counts')
        subprocess.run(command,cwd=ROOT,check=True)
        new = json.loads(output.read_text(encoding='utf-8'))
        if new['provenance']['data_sha256'] != old['provenance']['data_sha256']:
            raise ValueError('Test source hash changed; do not compare incompatible artifacts')
        if new['provenance']['preds_sha256'] != old['provenance']['preds_sha256'] or new['overall'] != old['overall']:
            raise ValueError('Predictions/overall changed unexpectedly')
        manifest['reports'].append(output.name)
    if not manifest['reports']:
        raise ValueError('No original Core Test reports found')
    (args.output_dir/'rerun_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
