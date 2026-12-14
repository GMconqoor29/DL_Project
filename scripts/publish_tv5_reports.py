"""Upload ONLY JSON reports under reports/tv5/ in batches of <=10 files."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.download_data import load_dotenv_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'reports/tv5_results/hf_reports_manifest.json')
    args=p.parse_args()
    from huggingface_hub import HfApi,CommitOperationAdd,get_token
    token=os.environ.get('HF_TOKEN') or load_dotenv_file(ROOT/'.env').get('HF_TOKEN') or get_token()
    if not token:p.error('Configure HF_TOKEN with write access first')
    files=sorted(args.reports_dir.rglob('*.json'))
    if not files:p.error('No report JSON files found')
    for path in files:
        report=json.loads(path.read_text(encoding='utf-8'))
        if path.name.endswith('_test.json') and 'id_ood' in report:
            counts=[report['id_ood'][group].get('n',report['id_ood'][group].get('n_docs')) for group in ('ID','OOD')]
            if counts!=[389,848]:p.error('Refusing stale ID/OOD reports: '+str(path))
    api=HfApi(token=token);repo='DLProject05/vi-mixed-ai-detection';api.dataset_info(repo)
    result=dict(repo=repo,root='reports/tv5/',commits=[])
    for begin in range(0,len(files),10):
        batch=files[begin:begin+10]
        operations=[CommitOperationAdd(path_in_repo='reports/tv5/'+path.relative_to(args.reports_dir).as_posix(),path_or_fileobj=str(path)) for path in batch]
        commit=api.create_commit(repo_id=repo,repo_type='dataset',operations=operations,
                                commit_message=f'TV5 reviewed reports batch {begin//10+1}: {len(batch)} files')
        result['commits'].append(dict(revision=commit.oid,files=[operation.path_in_repo for operation in operations]))
        result['revision']=commit.oid
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(f'Reports batch {begin//10+1} committed: {commit.oid}',flush=True)


if __name__=='__main__':main()
