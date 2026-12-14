"""Real CPU smoke of TV6 Fast adapter using TV3 + TV5 trained checkpoints.

Read TV6 source from a Git ref into a temporary import path; never merge/modify it.
Downloads the pinned TV3 checkpoint and backbone; no UI or mock predictor.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.features.io_utils import load_jsonl


def rss_mb():
    if os.name!='nt':return None
    import ctypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in
                  ('peak','rss','qpp','qp','qnp','qn','page','peakpage','private')]
    counters=Counters();counters.cb=ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    function=ctypes.windll.psapi.GetProcessMemoryInfo
    function.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]
    if function(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        return round(counters.rss/1024**2,2)
    return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--boundary',type=Path,required=True)
    p.add_argument('--tv6-ref',default='origin/feat/tv6-web-demo')
    p.add_argument('--output',type=Path,default=ROOT/'reports/tv5_results/fast_real_smoke.json')
    args=p.parse_args()
    import torch
    torch.set_num_threads(2)
    from huggingface_hub import hf_hub_download
    from src.models.boundary_phobert import PhoBERTBoundary
    def git(path):return subprocess.check_output(['git','show',f'{args.tv6_ref}:{path}'],cwd=ROOT)
    manifest=json.loads(git('config/weights_manifest.json'))
    artifact=manifest['artifacts']['phobert_doc']
    doc=hf_hub_download(repo_id=manifest['repo_id'],filename=artifact['path'],revision=artifact['revision'])
    source=git('app/inference_pipeline.py')
    with tempfile.TemporaryDirectory(prefix='tv5_fast_smoke_') as directory:
        package=Path(directory)/'app';package.mkdir();(package/'__init__.py').write_text('')
        (package/'inference_pipeline.py').write_bytes(source)
        sys.path.insert(0,directory)
        module=importlib.import_module('app.inference_pipeline')
        started=time.monotonic()
        boundary=PhoBERTBoundary.from_checkpoint(args.boundary,'cpu')
        adapter=module.FastPredictor(Path(doc),boundary)
        module.register_predictor('fast',adapter)
        results=[]
        rows=load_jsonl(ROOT/'data/sample_debug.jsonl')
        for i,row in enumerate(rows,1):
            begin=time.monotonic();prediction=module.predict(row['full_text'],'fast')
            assert 0<=prediction['doc_score']<=1 and math.isfinite(prediction['doc_score'])
            assert len(prediction['sent_probs'])==len(prediction['sentences'])
            assert 0<=prediction['b_hat']<=len(prediction['sentences'])
            results.append(dict(sample_id=row['sample_id'],seconds=round(time.monotonic()-begin,3),
                                rss_mb=rss_mb(),label=prediction['doc_pred_label'],n_sentences=len(prediction['sentences'])))
            print(f'Real Fast smoke {i}/{len(rows)} passed',flush=True)
        report=dict(status='passed',n=len(results),device='cpu',mock=False,results=results,
                    total_seconds=round(time.monotonic()-started,3),tv6_source_sha256=hashlib.sha256(source).hexdigest(),
                    tv6_revision=subprocess.check_output(['git','rev-parse',args.tv6_ref],cwd=ROOT,text=True).strip(),
                    doc_revision=artifact['revision'],boundary_sha256=hashlib.sha256(args.boundary.read_bytes()).hexdigest(),
                    limitation='Adapter smoke only; does not verify Docker, web UI auto-registration or long-running memory stability.')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
