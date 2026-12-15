"""TV5: PhoBERT multi-sentence windows -> sentence mean pooling -> BiLSTM.

Every sentence starts a window (stride 1). Long windows are split into token
chunks, never truncated, preserving supervision for EVERY sentence. Repeated
sentence representations are averaged before document-level BiLSTM decoding.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import hashlib
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from src.features.io_utils import load_jsonl, write_jsonl, git_commit
from src.models.smoothing import step_decode, threshold_decode


@dataclass(frozen=True)
class BoundaryPrediction:
    sentences: list[str]
    sent_probs: list[float]


def build_windows(sentences, tokenizer, window_size=5, max_length=256, segment=None):
    """Return special-token wrapped IDs and sentence indices (-1=special).

Sentence tokenization is independent so sentence boundaries stay exact after
PyVi word segmentation. Oversized sentences span chunks instead of disappearing.
"""
    if not sentences or any(not isinstance(s, str) or not s.strip() for s in sentences):
        raise ValueError('Need nonempty sentences')
    if not 3 <= window_size <= 5 or not 4 <= max_length <= 256:
        raise ValueError('window_size must be 3..5 and max_length 4..256')
    if segment is None:
        from pyvi import ViTokenizer
        segment = ViTokenizer.tokenize
    tokenized = [tokenizer.encode(segment(s), add_special_tokens=False) for s in sentences]
    if any(not ids for ids in tokenized):
        raise ValueError('A sentence has no tokens')
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if budget < 1:
        raise ValueError('Insufficient token budget')
    windows = []
    for start in range(len(sentences)):
        ids, indices = [], []
        for j in range(start, min(start + window_size, len(sentences))):
            ids.extend(tokenized[j])
            indices.extend([j] * len(tokenized[j]))
        for offset in range(0, len(ids), budget):
            chunk = ids[offset:offset + budget]
            mapping = iter(indices[offset:offset + budget])
            wrapped = tokenizer.build_inputs_with_special_tokens(chunk)
            special = tokenizer.get_special_tokens_mask(chunk, already_has_special_tokens=False)
            windows.append((wrapped, [-1 if is_special else next(mapping) for is_special in special]))
    return windows


class PhoBERTBoundary(nn.Module):
    def __init__(self, encoder, tokenizer, window_size=5, max_length=256, hidden_size=128, dropout=.1, window_batch_size=8):
        super().__init__()
        self.encoder, self.tokenizer = encoder, tokenizer
        self.window_size, self.max_length = window_size, max_length
        self.window_batch_size = window_batch_size
        self.hidden_size, self.dropout_rate = hidden_size, dropout
        self.lstm = nn.LSTM(encoder.config.hidden_size, hidden_size, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, 1)

    def forward(self, sentences):
        windows = build_windows(sentences, self.tokenizer, self.window_size, self.max_length)
        device = next(self.parameters()).device
        sums, occurrences = [], []
        for begin in range(0, len(windows), self.window_batch_size):
            part = windows[begin:begin + self.window_batch_size]
            length = max(len(ids) for ids, _ in part)
            ids = torch.full((len(part), length), self.tokenizer.pad_token_id, dtype=torch.long, device=device)
            mask = torch.zeros_like(ids)
            for i, (tokens, _) in enumerate(part):
                ids[i, :len(tokens)] = torch.tensor(tokens, device=device)
                mask[i, :len(tokens)] = 1
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            # Mean token vectors within each window, then mean across windows.
            for i, (_, mapping) in enumerate(part):
                index = torch.tensor(mapping, device=device)
                valid = index >= 0
                pooled = hidden.new_zeros(len(sentences), hidden.size(-1)).index_add(0, index[valid], hidden[i, :len(mapping)][valid])
                counts = torch.bincount(index[valid], minlength=len(sentences))
                sums.append(pooled / counts.clamp_min(1).unsqueeze(-1))
                occurrences.append((counts > 0).to(hidden.dtype))
        vectors = torch.stack(sums).sum(0) / torch.stack(occurrences).sum(0).unsqueeze(-1)
        encoded, _ = self.lstm(vectors.unsqueeze(0))
        return self.classifier(self.dropout(encoded)).squeeze(0).squeeze(-1)

    @torch.inference_mode()
    def predict_sentences(self, sentences):
        self.eval()
        probabilities = self(sentences).sigmoid().cpu().tolist()
        import math
        if any(not math.isfinite(p) for p in probabilities):
            raise ValueError('Boundary model returned NaN/Inf')
        # Use the exact shared type expected by TV6 when its app is installed.
        try:
            from app.inference_pipeline import BoundaryPrediction as Result
        except ModuleNotFoundError as exc:
            if exc.name not in ('app', 'app.inference_pipeline'):
                raise
            Result = BoundaryPrediction
        return Result(sentences=list(sentences), sent_probs=probabilities)

    def save_checkpoint(self, path, **metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(path.parent / 'tokenizer')
        tokenizer_files = {p.name: p.read_bytes() for p in (path.parent / 'tokenizer').iterdir() if p.is_file()}
        config = dict(window_size=self.window_size, max_length=self.max_length,
                      hidden_size=self.hidden_size, dropout=self.dropout_rate,
                      window_batch_size=self.window_batch_size)
        temporary = path.with_suffix('.tmp')
        torch.save(dict(format='tv5-boundary-v1', encoder_config=self.encoder.config.to_dict(),
                        model_config=config, state_dict=self.state_dict(), metadata=metadata,
                        tokenizer_files=tokenizer_files), temporary)
        temporary.replace(path)

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        path = Path(path)
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved.get('format') != 'tv5-boundary-v1':
            raise ValueError('Unsupported boundary checkpoint')
        config = dict(saved['encoder_config'])
        model_type = config.pop('model_type')
        encoder = AutoModel.from_config(AutoConfig.for_model(model_type, **config))
        # Self-contained .pt handoff: TV6's downloader may fetch only this file.
        tokenizer_dir = path.parent / 'tokenizer'
        if not all((tokenizer_dir / name).is_file() for name in saved['tokenizer_files']):
            tokenizer_dir.mkdir(parents=True, exist_ok=True)
            for name, content in saved['tokenizer_files'].items():
                if Path(name).name != name or '/' in name or '\\' in name:
                    raise ValueError('Invalid embedded tokenizer filename')
                tmp = tokenizer_dir / (name + '.tmp')
                tmp.write_bytes(content)
                tmp.replace(tokenizer_dir / name)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=False, local_files_only=True)
        model = cls(encoder, tokenizer, **saved['model_config'])
        model.load_state_dict(saved['state_dict'])
        return model.to(device).eval()


def build_optimizer(model, encoder_lr=2e-5, head_lr=1e-3, weight_decay=.01):
    """Explicit separate rates for pretrained encoder and freshly initialized head."""
    return torch.optim.AdamW([
        {'params': list(model.encoder.parameters()), 'lr': encoder_lr},
        {'params': list(model.lstm.parameters()) + list(model.classifier.parameters()), 'lr': head_lr},
    ], weight_decay=weight_decay)


def linear_schedule(optimizer, total_steps, warmup_ratio=.1):
    warmup = math.ceil(total_steps * warmup_ratio)
    def scale(step):
        if warmup and step < warmup:
            return step / warmup
        return max(0., (total_steps - step) / max(1, total_steps - warmup))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def epoch(model, rows, optimizer=None, accumulation=1, scheduler=None, progress_every=0):
    model.train(optimizer is not None)
    total, count = 0., 0
    started = time.monotonic()
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    for i, row in enumerate(rows):
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(row['sentences'])
            labels = torch.tensor(row['sentence_labels'], dtype=logits.dtype, device=logits.device)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            if optimizer:
                # Normalize the final partial accumulation group correctly.
                group_size = min(accumulation, len(rows) - (i // accumulation) * accumulation)
                (loss / group_size).backward()
                if (i + 1) % accumulation == 0 or i + 1 == len(rows):
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
        total += loss.item() * len(labels)
        count += len(labels)
        if progress_every and ((i+1) % progress_every == 0 or i+1 == len(rows)):
            elapsed = time.monotonic()-started
            print(dict(phase='train' if optimizer else 'val', documents=i+1, total=len(rows),
                       bce=total/count, elapsed_seconds=round(elapsed,1),
                       remaining_seconds=round(elapsed/(i+1)*(len(rows)-i-1),1)), flush=True)
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train')
    predict = sub.add_parser('predict')
    for p in (train, predict):
        p.add_argument('--checkpoint', type=Path, required=True)
        p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    train.add_argument('--train', type=Path, required=True)
    train.add_argument('--val', type=Path, required=True)
    train.add_argument('--backbone', default='vinai/phobert-base-v2')
    train.add_argument('--epochs', type=int, default=10)
    train.add_argument('--patience', type=int, default=3)
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--lr', type=float, default=2e-5)
    train.add_argument('--head-lr', type=float, default=1e-3)
    train.add_argument('--weight-decay', type=float, default=.01)
    train.add_argument('--warmup-ratio', type=float, default=.1)
    train.add_argument('--progress-every', type=int, default=50)
    train.add_argument('--accumulation', type=int, default=4)
    train.add_argument('--window-size', type=int, default=5)
    train.add_argument('--window-batch-size', type=int, default=2)
    train.add_argument('--gradient-checkpointing', action='store_true')
    train.add_argument('--data-version', default='data-v1')
    train.add_argument('--shuffle-labels', action='store_true', help='TRAIN-only negative control; never use as final model')
    predict.add_argument('--data', type=Path, required=True)
    predict.add_argument('--output-dir', type=Path, default=Path('preds'))
    predict.add_argument('--model-name', default='phobert_boundary')
    args = parser.parse_args()
    if args.command == 'predict':
        model = PhoBERTBoundary.from_checkpoint(args.checkpoint, args.device)
        rows = []
        for row in load_jsonl(args.data):
            result = model.predict_sentences(row['sentences'])
            rows.append(dict(sample_id=row['sample_id'], doc_score=None, sent_probs=result.sent_probs))
        for suffix, decoder in (('raw', threshold_decode), ('step', step_decode)):
            write_jsonl(args.output_dir / f'{args.model_name}_{suffix}_{args.data.stem}.jsonl',
                        [dict(row, b_hat=decoder(row['sent_probs'])) for row in rows])
        return
    if min(args.epochs, args.patience, args.accumulation, args.window_batch_size) < 1 or args.lr <= 0:
        parser.error('Training settings must be positive')
    if args.head_lr <= 0 or args.weight_decay < 0 or not 0 <= args.warmup_ratio < 1 or args.progress_every < 0:
        parser.error('Invalid head LR, weight decay, warmup ratio or progress interval')
    from transformers import AutoModel, AutoTokenizer
    from src.evaluation.metrics import align
    training, validation = load_jsonl(args.train), load_jsonl(args.val)
    # sample_debug contains both Train and Val. Reject held-out inputs before
    # filtering so a mistaken test path never becomes a training source.
    if any(r['split'] not in ('train', 'val') or r.get('subset') != 'core' for r in training + validation):
        parser.error('Training inputs must contain only Train/Val core')
    training = [r for r in training if r['split'] == 'train']
    validation = [r for r in validation if r['split'] == 'val']
    for rows, split in ((training, 'train'), (validation, 'val')):
        align(rows, [dict(sample_id=r['sample_id']) for r in rows])
        if any(r['split'] != split or r.get('subset') != 'core' for r in rows):
            parser.error('Training/model selection require Train/Val core only')
    for key in ('sample_id', 'source_article_id'):
        if {r[key] for r in training} & {r[key] for r in validation}:
            parser.error(f'Train/Val leakage: {key}')
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if args.shuffle_labels:
        labels = [y for r in training for y in r['sentence_labels']]
        rng.shuffle(labels)
        offset = 0
        for row in training:
            n = len(row['sentences'])
            row['sentence_labels'] = labels[offset:offset+n]
            offset += n
    encoder = AutoModel.from_pretrained(args.backbone)
    if args.gradient_checkpointing:
        encoder.gradient_checkpointing_enable()
    model = PhoBERTBoundary(encoder, AutoTokenizer.from_pretrained(args.backbone, use_fast=False),
                           window_size=args.window_size, window_batch_size=args.window_batch_size).to(args.device)
    optimizer = build_optimizer(model, args.lr, args.head_lr, args.weight_decay)
    scheduler = linear_schedule(optimizer, math.ceil(len(training)/args.accumulation)*args.epochs, args.warmup_ratio)
    best, stale, history = float('inf'), 0, []
    for index in range(args.epochs):
        rng.shuffle(training)
        train_loss = epoch(model, training, optimizer, args.accumulation, scheduler, args.progress_every)
        val_loss = epoch(model, validation, progress_every=args.progress_every)
        history.append(dict(epoch=index+1, train_bce=train_loss, val_bce=val_loss))
        print(history[-1], flush=True)
        if val_loss < best:
            best, stale = val_loss, 0
            model.save_checkpoint(args.checkpoint, seed=args.seed, commit=git_commit(),
                                  data_version=args.data_version, shuffle_labels=args.shuffle_labels,
                                  train_path=str(args.train), val_path=str(args.val), best_val_bce=best,
                                  train_sha256=hashlib.sha256(args.train.read_bytes()).hexdigest(),
                                  val_sha256=hashlib.sha256(args.val.read_bytes()).hexdigest(),
                                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            # Human-readable recipe is stored separately from weights and never selected on Test.
            import json
            args.checkpoint.with_suffix('.recipe.json').write_text(json.dumps(dict(
                recipe='tv5-review-v2', encoder_lr=args.lr, head_lr=args.head_lr,
                weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio,
                accumulation=args.accumulation, seed=args.seed, selected_epoch=index+1,
                best_val_bce=best), indent=2), encoding='utf-8')
        else:
            stale += 1
        if stale >= args.patience:
            break
    import json
    args.checkpoint.with_suffix('.history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
