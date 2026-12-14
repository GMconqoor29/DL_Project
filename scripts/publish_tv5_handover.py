"""Publish real TV5 artifacts to the two existing team HF repositories.

Reads HF_TOKEN from environment/.env/HF login; never prints credentials.
Default checkpoint is the ORIGINAL seed42 real run. Do not use debug/shuffled.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.download_data import load_dotenv_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--handover',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42,help='Select seed by validation results only')
    p.add_argument('--reports-dir',type=Path,help='Optional corrected results directory; never pass stale legacy reports')
    p.add_argument('--output',type=Path,default=ROOT/'reports/tv5_results/hf_handover_manifest.json')
    args=p.parse_args()
    from huggingface_hub import HfApi,CommitOperationAdd,get_token
    token=os.environ.get('HF_TOKEN') or load_dotenv_file(ROOT/'.env').get('HF_TOKEN') or get_token()
    if not token:p.error('No HF_TOKEN available; configure a write-scoped token in environment/.env, not in code/chat')
    api=HfApi(token=token)
    api.whoami()  # fail before preparing a 521 MB checkpoint if credentials invalid
    model_repo='DLProject05/vi-mixed-ai-weights'
    data_repo='DLProject05/vi-mixed-ai-detection'
    api.model_info(model_repo);api.dataset_info(data_repo)
    extra=[]
    if args.reports_dir:
        for path in args.reports_dir.glob('*.json'):
            report=json.loads(path.read_text(encoding='utf-8'))
            if path.name.endswith('_test.json') and 'id_ood' in report:
                if report['id_ood']['ID'].get('n_human',170)!=170 or report['id_ood']['OOD'].get('n_human',150)!=150:
                    p.error('Refusing to publish stale ID/OOD reports: '+str(path))
            extra.append(CommitOperationAdd(path_in_repo='reports/tv5/'+path.name,path_or_fileobj=str(path)))
    with tempfile.TemporaryDirectory(prefix='tv5_publish_') as directory, zipfile.ZipFile(args.handover) as z:
        checkpoint_name=f'weights/phobert_boundary/phobert_boundary_seed{args.seed}/best_model.pt'
        checkpoint=Path(directory)/'best_model.pt'
        with z.open(checkpoint_name) as source,checkpoint.open('wb') as destination:
            import shutil
            shutil.copyfileobj(source,destination)
        import torch
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved.get('format')!='tv5-boundary-v1' or saved['metadata'].get('shuffle_labels') or saved['metadata'].get('data_version')!='data-v1':
            p.error('Not an official data-v1 checkpoint')
        if not saved.get('tokenizer_files') or any(not torch.isfinite(t).all().item() for t in saved['state_dict'].values()):
            p.error('Missing tokenizer or non-finite weights')
        sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        del saved
        predictions=[]
        for name in z.namelist():
            short=name.removeprefix('data/preds/')
            if name.startswith(f'data/preds/phobert_boundary_seed{args.seed}_') and short.endswith(('_val.jsonl','_test.jsonl')) and '/' not in short:
                predictions.append(CommitOperationAdd(path_in_repo='preds/'+short,path_or_fileobj=z.read(name)))
        if len(predictions)!=4:p.error('Expected exactly four official seed42 raw/step Val/Test C3 files')
        model_commit=api.create_commit(repo_id=model_repo,repo_type='model',
            operations=[CommitOperationAdd(path_in_repo='phobert_boundary/best_model.pt',path_or_fileobj=str(checkpoint))],
            commit_message='TV5: publish validated seed42 PhoBERT Boundary checkpoint with embedded tokenizer')
        # Persist model revision even if the second repository upload fails.
        result=dict(model_repo=model_repo,model_path='phobert_boundary/best_model.pt',model_revision=model_commit.oid,
                    checkpoint_sha256=sha,seed=args.seed,dataset_repo=data_repo,dataset_revision=None)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
        result['dataset_commits']=[]
        # Separate C3 files and small report batches, retaining success after each commit.
        batches=[[operation] for operation in predictions]+[extra[i:i+10] for i in range(0,len(extra),10)]
        for number,operations in enumerate(batches,1):
            data_commit=api.create_commit(repo_id=data_repo,repo_type='dataset',operations=operations,
                commit_message=f'TV5 handover batch {number}/{len(batches)}: '+operations[0].path_in_repo)
            result['dataset_revision']=data_commit.oid
            result['dataset_commits'].append(dict(revision=data_commit.oid,files=[op.path_in_repo for op in operations]))
            args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2))


if __name__=='__main__':main()
