"""Create reproducible FAKE C3 for interface checks, never benchmark results."""
import argparse
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.features.io_utils import load_jsonl,write_jsonl
from src.models.smoothing import step_decode
from src.evaluation.metrics import align


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/sample_debug.jsonl')
    p.add_argument('--output',type=Path,default=ROOT/'preds/fake_tv5_sample_debug.jsonl')
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if not args.output.name.startswith('fake_tv5_'):p.error('Output must be named fake_tv5_* to prevent confusion')
    rng=random.Random(args.seed);rows=load_jsonl(args.data);predictions=[]
    for row in rows:
        probs=[rng.random() for _ in row['sentences']]
        predictions.append(dict(sample_id=row['sample_id'],doc_score=rng.random(),sent_probs=probs,b_hat=step_decode(probs)))
    align(rows,predictions,require_doc=True,require_boundary=True)
    write_jsonl(args.output,predictions)
    print(f'FAKE C3 validated: {len(predictions)} documents; not suitable for benchmark.')


if __name__=='__main__':main()
