"""Build a self-contained Kaggle/Colab notebook with the LOCAL TV5 source.

The source overlay avoids assuming unpushed TV5 code already exists on GitHub.
Regenerate after editing TV5 files. No credentials are embedded.
"""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FILES = ['requirements-tv5.txt', 'src/models/boundary_phobert.py',
         'src/evaluation/metrics.py','src/evaluation/bootstrap.py','src/evaluation/evaluate.py',
         'scripts/run_tv5.py','scripts/compare_tv5_models.py','scripts/publish_tv5_handover.py','scripts/publish_tv5_reports.py',
         'scripts/make_tv5_fake_predictions.py','tests/test_tv5_evaluation.py','tests/test_tv5_boundary.py']


def main():
    cells = []
    def markdown(source):
        cells.append(dict(cell_type='markdown',metadata={},source=source.splitlines(True)))
    def code(source):
        cells.append(dict(cell_type='code',metadata={},source=source.splitlines(True),execution_count=None,outputs=[]))
    base = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    sources = {name:(ROOT/name).read_text(encoding='utf-8') for name in FILES}
    hashes = {name:hashlib.sha256(text.encode()).hexdigest() for name,text in sources.items()}
    markdown('# TV5 — PhoBERT Boundary và đánh giá\n\n'
             'Chạy trên **Kaggle GPU T4/P100** (bật Internet) hoặc **Colab GPU**. '
             'Thêm secret `HF_TOKEN` có quyền đọc dataset nếu repo HF đang private. '
             'Notebook chứa code TV5 tại thời điểm tạo; không cần push GitHub. '
             'Chạy các cell theo thứ tự. Không công bố hay upload weights tự động.\n\n'
             'Đầu ra: `weights/`, `data/preds/`, `reports/tv5_results/` và file ZIP cuối notebook. '
             'Unit test dùng encoder nhỏ ngẫu nhiên; kết quả đó không đại diện cho PhoBERT thật.')
    code('import os, sys, subprocess, json, hashlib\nfrom pathlib import Path\n'
         'BASE_COMMIT = '+repr(base)+'\n'
         "ROOT = Path('/kaggle/working/DL_Project_TV5' if Path('/kaggle').exists() else '/content/DL_Project_TV5')\n"
         "if not ROOT.exists():\n    subprocess.run(['git','clone','https://github.com/GMconqoor29/DL_Project.git',str(ROOT)],check=True)\n"
         "subprocess.run(['git','checkout','--detach',BASE_COMMIT],cwd=ROOT,check=True)\n"
         'SOURCES = '+repr(sources)+'\nHASHES = '+repr(hashes)+'\n'
         'for name, text in SOURCES.items():\n    assert hashlib.sha256(text.encode()).hexdigest() == HASHES[name]\n'
         '    path = ROOT/name\n    path.parent.mkdir(parents=True,exist_ok=True)\n    path.write_text(text,encoding="utf-8")\n'
         '(ROOT/"TV5_SOURCE_MANIFEST.json").write_text(json.dumps(HASHES,indent=2),encoding="utf-8")\n'
         'os.chdir(ROOT)\nimport uuid\nRUNTIME = ROOT/"runs"/("review_v2_"+uuid.uuid4().hex[:8])\n'
         'RESULTS = RUNTIME/"results"\nCOMPARISONS = RUNTIME/"comparisons"\n'
         'print("TV5 source ready:",ROOT)\nprint("Fresh result folder:",RUNTIME)')
    code("subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements-tv5.txt'],check=True)\n"
         "import torch\nprint('torch:',torch.__version__,'CUDA:',torch.cuda.is_available())\n"
         "if not torch.cuda.is_available():\n    raise RuntimeError('Chọn GPU trong cài đặt Kaggle/Colab rồi chạy lại.')")
    code("# Read credentials from secrets, never print or save them in outputs.\n"
         "token = os.environ.get('HF_TOKEN')\nif not token:\n    try:\n        from kaggle_secrets import UserSecretsClient\n        token = UserSecretsClient().get_secret('HF_TOKEN')\n    except Exception:\n        try:\n            from google.colab import userdata\n            token = userdata.get('HF_TOKEN')\n        except Exception:\n            pass\n"
         "if token:\n    os.environ['HF_TOKEN'] = token\n"
         "subprocess.run([sys.executable,'-m','pytest','tests/test_tv5_evaluation.py','tests/test_tv5_boundary.py','-q'],check=True)")
    markdown('## 1. Chạy debug trước\nFine-tune PhoBERT thật 1 epoch trên 20 mẫu debug; đây chỉ là kiểm tra pipeline, không phải benchmark.')
    code("subprocess.run([sys.executable,'scripts/run_tv5.py','train','--debug','--epochs','1','--seeds','42'],check=True)")
    markdown('## 2. Tải data-v1 và huấn luyện\nChỉ dùng Train/Val để chọn model. Nếu bị OOM, giảm `--window-batch-size` xuống 1 trong runner; gradient checkpointing đã bật. '
             'Bản review chạy sanity và đủ 3 seed 42/43/44; đây là các lượt train mới với recipe v2.')
    code("subprocess.run([sys.executable,'scripts/download_data.py','--subdir','processed','calib','stress_test','preds'],check=True)\n"
         "# Negative control first; no Test predictions or model selection from this run.\n"
         "subprocess.run([sys.executable,'scripts/run_tv5.py','train','--shuffle-labels','--epochs','10','--seeds','42','--output-dir',str(RESULTS)],check=True)\n"
         "SEEDS = ['42','43','44']\nsubprocess.run([sys.executable,'scripts/run_tv5.py','train','--epochs','10','--seeds',*SEEDS,'--output-dir',str(RESULTS)],check=True)")
    markdown('## 3. Đánh giá sau khi chốt model\nNgưỡng doc được chọn riêng từ Val core/Val-Calib. '
             'Bootstrap mặc định 1.000 lần theo tài liệu, phân tầng lớp. '
             'Runner đánh giá các model có đủ C3 và ghi rõ artifact thiếu trong `manifest.json`. '
             'Token count dùng tokenizer PhoBERT + PyVi, không dùng số từ.')
    code("from transformers import AutoTokenizer\nfrom pyvi import ViTokenizer\n"
         "tokenizer = AutoTokenizer.from_pretrained('vinai/phobert-base-v2',use_fast=False)\n"
         "from src.features.io_utils import load_jsonl\n"
         "for path in [Path('data/processed/test.jsonl'),*Path('data/stress_test').glob('*.jsonl')]:\n"
         "    counts = {r['sample_id']:len(tokenizer.encode(ViTokenizer.tokenize(r['full_text']),add_special_tokens=False,truncation=False)) for r in load_jsonl(path)}\n"
         "    out = Path('data/token_counts')/(path.stem+'.json')\n    out.parent.mkdir(parents=True,exist_ok=True)\n    out.write_text(json.dumps(counts),encoding='utf-8')\n"
         "subprocess.run([sys.executable,'scripts/run_tv5.py','evaluate-all','--output-dir',str(RESULTS)],check=True)\n"
         "for seed in SEEDS:\n    subprocess.run([sys.executable,'scripts/compare_tv5_models.py','--threshold-dir',str(RESULTS),'--boundary-model',f'phobert_boundary_seed{seed}_step','--output-dir',str(COMPARISONS/f'seed{seed}')],check=True)\n"
         "print((RESULTS/'manifest.json').read_text(encoding='utf-8'))")
    markdown('## 4. Đóng gói bàn giao\nZIP có checkpoint, tokenizer, dự đoán và báo cáo. Không chứa token. '
             'Colab: tải bằng Files; Kaggle: Save Version/Save & Run All để giữ Output trước khi phiên GPU kết thúc. '
             'Không xem việc tạo notebook hay test encoder nhỏ là đã hoàn tất huấn luyện.')
    code("import zipfile\noutput = ROOT.parent/'tv5_handover.zip'\n"
         "with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as z:\n"
         "    for folder in ['weights/phobert_boundary','data/preds']:\n"
         "        for path in (ROOT/folder).rglob('*'):\n            if path.is_file():\n                z.write(path,path.relative_to(ROOT))\n"
         "    for local, archive in [(RESULTS,'reports/tv5_results'),(COMPARISONS,'reports/tv5_comparisons')]:\n"
         "        for path in local.rglob('*'):\n            if path.is_file():\n                z.write(path,Path(archive)/path.relative_to(local))\n"
         "    z.write(ROOT/'TV5_SOURCE_MANIFEST.json','TV5_SOURCE_MANIFEST.json')\n"
         "print('Download:',output)")
    markdown('## 5. Bàn giao Hugging Face (chỉ khi có quyền ghi)\n'
             'Cell này mặc định tắt. Token cần quyền ghi vào hai repo DLProject05, '
             'không chỉ quyền đọc. Bật PUBLISH=True để upload checkpoint của seed '
             'có Val BCE thấp nhất và C3/báo cáo; không chọn seed bằng Test. '
             'Manifest trả về revision thật để TV6 tích hợp. Giữ Output ngay cả khi upload lỗi.')
    code("PUBLISH = False\nif PUBLISH:\n"
         "    candidates = []\n    for seed in SEEDS:\n"
         "        recipe = json.loads((ROOT/f'weights/phobert_boundary/phobert_boundary_seed{seed}/best_model.recipe.json').read_text())\n"
         "        candidates.append((recipe['best_val_bce'],int(seed)))\n"
         "    selected_seed = min(candidates)[1]\n"
         "    subprocess.run([sys.executable,'scripts/publish_tv5_handover.py','--handover',str(output),'--seed',str(selected_seed),'--output',str(RESULTS/'hf_handover_manifest.json')],check=True)\n"
         "    import shutil, tempfile\n    with tempfile.TemporaryDirectory() as staging:\n"
         "        shutil.copytree(RESULTS,Path(staging)/'results')\n"
         "        shutil.copytree(COMPARISONS,Path(staging)/'results/comparisons')\n"
         "        subprocess.run([sys.executable,'scripts/publish_tv5_reports.py','--reports-dir',str(Path(staging)/'results'),'--output',str(RESULTS/'hf_reports_manifest.json')],check=True)\n"
         "    with zipfile.ZipFile(output,'a',compression=zipfile.ZIP_DEFLATED) as z:\n"
         "        for name in ['hf_handover_manifest.json','hf_reports_manifest.json']:\n"
         "            z.write(RESULTS/name,'reports/tv5_results/'+name)\n"
         "else:\n    print('HF publishing skipped; configure write access and set PUBLISH=True when ready.')")
    notebook = dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                    language_info=dict(name='python'),accelerator='GPU'),cells=cells)
    for i, cell in enumerate(cells):
        cell['id'] = f'tv5-{i:02d}'
    path = ROOT/'scripts'/'kaggle_colab_tv5.ipynb'
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
