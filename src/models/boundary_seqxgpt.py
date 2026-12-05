"""Train and export SeqXGPT boundary predictions from C1 data and C2-v1 caches.

Requires PyTorch. Run from the repository root with
`python -m src.models.boundary_seqxgpt {train,predict} --help`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader

from src.data.probes import load_jsonl
from src.models.smoothing import moving_average, step_decode, threshold_decode


TOKEN_FIELDS = ("logp_M1", "logp_M2", "xent_12", "ent_1", "ent_2", "var_1", "rank_M2")


def token_sentence_index(char_offsets, sentence_char_spans) -> list[int]:
    """Map tokens using their start offsets, following TV2's C2-v1 rules."""
    if not sentence_char_spans:
        raise ValueError("At least one sentence span is required")
    ends = []
    for start, end in sentence_char_spans:
        if not (0 <= start < end) or (ends and start < ends[-1]):
            raise ValueError("Sentence spans must be nonempty, sorted and disjoint")
        ends.append(end)
    # A token starting in a gap belongs to the next sentence, or the last at EOF.
    return [min(bisect_right(ends, start), len(ends) - 1) for start, _ in char_offsets]


class Example(NamedTuple):
    sample_id: str
    token_features: Tensor
    sentence_indices: Tensor
    labels: Tensor


def load_examples(data_path: Path, cache_path: Path, split: str | None = None):
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    meta = cache.get("meta") if isinstance(cache, dict) else None
    if (not isinstance(meta, dict) or meta.get("contract") != "C2-v1"
            or not meta.get("pair") or not isinstance(cache.get("samples"), dict)):
        raise ValueError(f"{cache_path}: expected a C2-v1 cache with a model pair and samples")

    examples = []
    seen = set()
    for row in load_jsonl(data_path):
        if split is not None and row["split"] != split:
            continue
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise ValueError(f"{data_path}: duplicate sample_id {sample_id}")
        seen.add(sample_id)
        entry = cache["samples"].get(sample_id)
        if entry is None or entry["text_sha1"] != hashlib.sha1(row["full_text"].encode("utf-8")).hexdigest():
            raise ValueError(f"{cache_path}: missing or stale features for {sample_id}")
        offsets = entry["char_offsets"]
        if (offsets.ndim != 2 or offsets.shape[1] != 2 or not len(offsets)
                or ((offsets[:, 0] < 0) | (offsets[:, 0] > offsets[:, 1])
                    | (offsets[:, 1] > len(row["full_text"]))).any()):
            raise ValueError(f"{cache_path}: invalid token offsets for {sample_id}")
        columns = [entry[field].float() for field in TOKEN_FIELDS]
        if any(column.shape != (len(offsets),) for column in columns) or (columns[-1] < 1).any():
            raise ValueError(f"{cache_path}: invalid feature shape or rank for {sample_id}")
        columns[-1] = columns[-1].log()
        features = torch.stack(columns, dim=1)
        if not features.isfinite().all():
            raise ValueError(f"{cache_path}: non-finite features for {sample_id}")
        spans = row["sentence_char_spans"]
        labels = torch.tensor(row["sentence_labels"], dtype=torch.float32)
        if labels.shape != (len(spans),) or not ((labels == 0) | (labels == 1)).all():
            raise ValueError(f"{data_path}: invalid sentence labels for {sample_id}")
        indices = torch.tensor(token_sentence_index(offsets.tolist(), spans), dtype=torch.long)
        examples.append(Example(sample_id, features, indices, labels))

    if not examples:
        raise ValueError(f"{data_path}: no examples for {split or 'prediction'}")
    return meta["pair"], examples


def collate_examples(examples: list[Example]):
    ids, features, indices, labels = zip(*examples)
    return (
        ids,
        pad_sequence(features, batch_first=True),
        pad_sequence(indices, batch_first=True, padding_value=-1),
        pad_sequence(labels, batch_first=True, padding_value=-1),
    )


def clip_token_features(features: Tensor) -> Tensor:
    clipped = features.clone()
    clipped[..., :2].clamp_(min=-30)
    clipped[..., TOKEN_FIELDS.index("xent_12")].clamp_(max=100)
    clipped[..., TOKEN_FIELDS.index("var_1")].clamp_(max=100)
    return clipped


def fit_feature_stats(training: list[Example]) -> tuple[Tensor, Tensor]:
    """Fit per-token population statistics before batching can add padding."""
    tokens = torch.cat([example.token_features for example in training])
    std, mean = torch.std_mean(clip_token_features(tokens), dim=0, correction=0)
    std = torch.where(std > 1e-6, std, 1.0)
    return mean, std


class SeqXGPTBoundary(nn.Module):
    def __init__(self, feature_stats: tuple[Tensor, Tensor] | None = None):
        super().__init__()
        mean, std = feature_stats if feature_stats is not None else (None, None)
        self.register_buffer("feature_mean", mean, persistent=False)
        self.register_buffer("feature_std", std, persistent=False)
        self.conv1 = nn.Conv1d(len(TOKEN_FIELDS), 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 32, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(32, 32, num_layers=2, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(64, 1)

    def forward(self, token_features: Tensor, indices: Tensor, num_sentences: int):
        token_mask = indices >= 0
        if self.feature_mean is not None:
            token_features = (clip_token_features(token_features) - self.feature_mean) / self.feature_std
            token_features = token_features.masked_fill(~token_mask.unsqueeze(-1), 0)
        hidden = self.conv1(token_features.transpose(1, 2)).relu()
        hidden = hidden.masked_fill(~token_mask[:, None, :], 0)
        hidden = self.conv2(hidden).relu().transpose(1, 2)

        index = indices.clamp_min(0)
        batch_size, _, channels = hidden.shape
        counts = hidden.new_zeros(batch_size, num_sentences)
        counts.scatter_add_(1, index, token_mask.to(hidden.dtype))
        pooled = hidden.new_zeros(batch_size, num_sentences, channels)
        pooled.scatter_add_(1, index.unsqueeze(-1).expand_as(hidden), hidden.masked_fill(~token_mask.unsqueeze(-1), 0))
        pooled = pooled / counts.clamp_min(1).unsqueeze(-1)

        lengths = indices.amax(dim=1) + 1
        packed = pack_padded_sequence(pooled, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=num_sentences)
        return self.classifier(encoded).squeeze(-1), counts > 0, lengths


def epoch(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = total_sentences = 0
    with torch.set_grad_enabled(training):
        for _, features, indices, labels in batches:
            logits, observed, _ = model(features.to(device), indices.to(device), labels.size(1))
            loss = F.binary_cross_entropy_with_logits(logits[observed], labels.to(device)[observed], reduction="sum")
            count = int(observed.sum())
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss / count).backward()
                optimizer.step()
            total_loss += loss.item()
            total_sentences += count
    return total_loss / total_sentences


@torch.inference_mode()
def export_predictions(model, examples, args, device):
    model.eval()
    rows = []
    batches = DataLoader(examples, batch_size=args.batch_size, collate_fn=collate_examples)
    for ids, features, indices, labels in batches:
        logits, _, lengths = model(features.to(device), indices.to(device), labels.size(1))
        counts = (labels >= 0).sum(dim=1).tolist()
        for sample_id, probs, length, count in zip(ids, logits.sigmoid().cpu().tolist(), lengths.tolist(), counts):
            # shortcut: repeat the last score for missing tail sentences until full-context features are available.
            probs = probs[:length] + [probs[length - 1]] * (count - length)
            rows.append(dict(sample_id=sample_id, doc_score=None, sent_probs=probs))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temp_dir:
        for suffix, decode in (("raw", threshold_decode), ("step", step_decode), ("moving_avg", threshold_decode)):
            output = args.output_dir / f"{args.model_name}_{suffix}_{args.data.stem}.jsonl"
            temp_file = Path(temp_dir) / output.name
            with temp_file.open("w", encoding="utf-8") as handle:
                for row in rows:
                    probs = moving_average(row["sent_probs"]) if suffix == "moving_avg" else row["sent_probs"]
                    handle.write(json.dumps(dict(row, sent_probs=probs, b_hat=decode(probs)), allow_nan=False) + "\n")
            temp_file.replace(output)
            print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train one seed and save the best validation checkpoint")
    predict = commands.add_parser("predict", help="Export C3 predictions for a split")
    for command in (train, predict):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for name in ("train", "train-cache", "val", "val-cache"):
        train.add_argument(f"--{name}", type=Path, required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=10)
    predict.add_argument("--data", type=Path, required=True)
    predict.add_argument("--cache", type=Path, required=True)
    predict.add_argument("--output-dir", type=Path, default=Path("preds"))
    predict.add_argument("--model-name", default="seqxgpt")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.command == "train" and args.epochs < 1):
        parser.error("Batch size and epoch count must be positive")
    device = torch.device(args.device)

    if args.command == "predict":
        pair, examples = load_examples(args.data, args.cache)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["pair"] != pair:
            parser.error(f"Checkpoint expects cache pair {checkpoint['pair']}, got {pair}")
        # Checkpoints saved before normalization expect the original features.
        model = SeqXGPTBoundary(checkpoint.get("feature_stats")).to(device)
        model.load_state_dict(checkpoint["model"])
        export_predictions(model, examples, args, device)
        return

    pair, training = load_examples(args.train, args.train_cache, "train")
    val_pair, validation = load_examples(args.val, args.val_cache, "val")
    if pair != val_pair or {row.sample_id for row in training} & {row.sample_id for row in validation}:
        parser.error("Train and validation require the same model pair and disjoint sample IDs")
    torch.manual_seed(args.seed)
    feature_stats = fit_feature_stats(training)
    model = SeqXGPTBoundary(feature_stats).to(device)
    batches = DataLoader(training, batch_size=args.batch_size, shuffle=True, collate_fn=collate_examples)
    val_batches = DataLoader(validation, batch_size=args.batch_size, collate_fn=collate_examples)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for n in range(1, args.epochs + 1):
        train_loss = epoch(model, batches, device, optimizer)
        val_loss = epoch(model, val_batches, device)
        print(f"epoch={n} seed={args.seed} train_bce={train_loss:.5f} val_bce={val_loss:.5f}")
        if val_loss < best:
            best = val_loss
            with TemporaryDirectory(dir=args.checkpoint.parent) as temp_dir:
                temp_file = Path(temp_dir) / args.checkpoint.name
                torch.save(dict(model=model.state_dict(), pair=pair, seed=args.seed, feature_stats=feature_stats), temp_file)
                temp_file.replace(args.checkpoint)


if __name__ == "__main__":
    main()
