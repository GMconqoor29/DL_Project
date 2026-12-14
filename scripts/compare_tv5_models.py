"""Run the four requested paired comparisons from C3; fixed thresholds, no GPU."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    p.add_argument('--preds-dir',type=Path,default=ROOT/'data/preds')
    p.add_argument('--threshold-dir',type=Path,default=(ROOT/'reports/tv5_archive' if (ROOT/'reports/tv5_archive').exists() else ROOT/'data/reports/tv5'))
    p.add_argument('--output-dir',type=Path,default=ROOT/'reports/tv5_comparisons')
    p.add_argument('--boundary-model',default='phobert_boundary_seed42_step')
    p.add_argument('--bootstrap',type=int,default=1000)
    args=p.parse_args()
    pairs=[('hybrid','phobert_doc','doc'),('hybrid_lite','phobert_doc','doc'),
           ('seqxgpt_step',args.boundary_model,'boundary'),('seqxgpt_lite_step',args.boundary_model,'boundary')]
    needed=[args.data_dir/'processed/test.jsonl']
    for a,b,task in pairs:
        needed += [args.preds_dir/f'{m}_test.jsonl' for m in (a,b)]
        if task=='doc':needed += [args.threshold_dir/f'{m}_thresholds.json' for m in (a,b)]
    missing=[str(path) for path in needed if not path.is_file()]
    if missing:p.error('Missing comparison inputs: '+', '.join(missing))
    for a,b,task in pairs:
        command=[sys.executable,'-m','src.evaluation.evaluate','evaluate','--task',task,
                 '--data',str(needed[0]),'--preds',str(args.preds_dir/f'{a}_test.jsonl'),
                 '--compare-preds',str(args.preds_dir/f'{b}_test.jsonl'),
                 '--output',str(args.output_dir/f'{a}_vs_{b}.json'),'--bootstrap',str(args.bootstrap)]
        if task=='doc':
            command += ['--thresholds',str(args.threshold_dir/f'{a}_thresholds.json'),
                        '--compare-thresholds',str(args.threshold_dir/f'{b}_thresholds.json')]
        else:command += ['--decoding','step','--compare-decoding','step']
        subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
