"""Unit tests & end-to-end smoke tests cho TV3 (`src/models/doc_classifier.py`)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import RobertaConfig, RobertaModel

from src.data.text_utils import normalize_text_basic
from src.models.doc_classifier import (
    C2_CONTRACT_VERSION,
    STAT_FEATURE_NAMES,
    DocClassifierPredictor,
    DocDataset,
    DocSample,
    FeatureScaler,
    MaskedWindowAttentionPool,
    PhoBERTDocEncoder,
    chunk_token_ids,
    evaluate_model,
    extract_doc_stat_features,
    load_doc_samples,
    load_jsonl,
    main,
    make_collate_fn,
    predict_from_checkpoint,
    run_stat_ablation,
    segment_vi_text,
    split_sentence_spans,
    stat_dict_to_vector,
    text_sha1,
    token_sentence_index,
    train_single_seed,
    upload_preds_to_hf,
    validate_c3_files,
    write_c3_predictions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DEBUG = PROJECT_ROOT / "data" / "sample_debug.jsonl"


class _TinyWordTokenizer:
    """Tokenizer nhẹ dùng cho unit test CPU không cần tải mạng."""

    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    model_max_length = 256

    def __call__(self, text: str, add_special_tokens: bool = False, truncation: bool = False) -> Dict[str, List[int]]:
        tokens = text.split()
        # Ánh xạ ổn định vào [3, 63]
        ids = [3 + (sum(ord(ch) for ch in tok) % 60) for tok in tokens]
        return {"input_ids": ids}


def _tiny_encoder() -> RobertaModel:
    cfg = RobertaConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=260,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
    )
    return RobertaModel(cfg)


def _make_fake_c2_cache(data_path: Path, out_cache: Path, pair: str = "fake", seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    rows = load_jsonl(data_path)
    samples: Dict[str, Dict[str, Any]] = {}

    for row in rows:
        text = row["full_text"]
        spans = row["sentence_char_spans"]
        is_ai = int(row["doc_label"]) == 1
        offsets: List[List[int]] = []
        for st, ed in spans:
            cursor = st
            while cursor < ed:
                nxt = min(cursor + 8, ed)
                offsets.append([cursor, nxt])
                cursor = nxt
        L = len(offsets)

        # Tạo phân phối có tín hiệu nhẹ khác nhau giữa Human/AI để test học và ablation
        base_lp = -1.2 if is_ai else -2.6
        lp1 = rng.normal(base_lp, 0.35, size=L).astype(np.float16)
        lp2 = rng.normal(base_lp + 0.1, 0.35, size=L).astype(np.float16)
        xent = np.clip(rng.normal(2.2 if is_ai else 3.1, 0.25, size=L), 0.2, 20.0).astype(np.float16)
        ent1 = np.clip(rng.normal(1.8 if is_ai else 2.8, 0.25, size=L), 0.1, 15.0).astype(np.float16)
        ent2 = np.clip(rng.normal(1.7 if is_ai else 2.7, 0.25, size=L), 0.1, 15.0).astype(np.float16)
        var1 = np.clip(rng.normal(1.5, 0.2, size=L), 0.1, 10.0).astype(np.float16)
        rank2 = rng.integers(1, 12 if is_ai else 40, size=L, dtype=np.int32)

        samples[row["sample_id"]] = {
            "text_sha1": text_sha1(text),
            "logp_M1": torch.from_numpy(lp1),
            "logp_M2": torch.from_numpy(lp2),
            "xent_12": torch.from_numpy(xent),
            "ent_1": torch.from_numpy(ent1),
            "ent_2": torch.from_numpy(ent2),
            "var_1": torch.from_numpy(var1),
            "rank_M2": torch.from_numpy(rank2),
            "char_offsets": torch.tensor(offsets, dtype=torch.int32),
            "n_tokens_full": L,
            "truncated": False,
        }

    out_cache.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": {"contract": C2_CONTRACT_VERSION, "pair": pair, "max_length": 1024}, "samples": samples}
    torch.save(payload, out_cache)
    return out_cache


def test_pyvi_segmentation_consistent() -> None:
    s1 = segment_vi_text("Học sinh Việt Nam đang sử dụng trí tuệ nhân tạo.", normalize=True)
    s2 = segment_vi_text("Học sinh Việt Nam đang sử dụng trí tuệ nhân tạo.", normalize=True)
    assert s1 == s2
    assert "_" in s1


def test_sliding_window_chunking_preserves_tail_and_bounds() -> None:
    # Văn bản ngắn -> 1 cửa sổ
    short_wins = chunk_token_ids(list(range(10, 60)), max_len=256, stride=128, max_windows=6)
    assert len(short_wins) == 1
    assert short_wins[0][0] == 0 and short_wins[0][-1] == 2
    assert len(short_wins[0]) == 52

    # Văn bản trung bình (500 tokens) -> 3 cửa sổ (0..254, 128..382, 256..500)
    med_ids = list(range(100, 600))
    med_wins = chunk_token_ids(med_ids, max_len=256, stride=128, max_windows=6)
    assert len(med_wins) == 3
    assert all(len(w) <= 256 for w in med_wins)
    assert med_wins[-1][-2] == med_ids[-1]

    # Văn bản rất dài (1500 tokens) -> đúng 6 cửa sổ và cửa sổ cuối neo đúng đuôi (không cắt mất phần AI)
    long_ids = list(range(1000, 2500))
    long_wins = chunk_token_ids(long_ids, max_len=256, stride=128, max_windows=6)
    assert len(long_wins) == 6
    assert all(len(w) == 256 for w in long_wins)
    assert long_wins[-1][1:-1] == long_ids[-254:]


def test_masked_attention_pooling_invariant_to_padding() -> None:
    torch.manual_seed(7)
    pool = MaskedWindowAttentionPool(hidden_size=16, attn_dim=8, dropout=0.0).eval()

    real_embs = torch.randn(1, 2, 16)
    real_mask = torch.tensor([[True, True]])
    doc_no_pad, w_no_pad = pool(real_embs, real_mask)

    # Thêm 4 cửa sổ padding chứa nhiễu biên độ cực lớn -> output phải giống hệt
    junk = torch.randn(1, 4, 16) * 1e3
    padded_embs = torch.cat([real_embs, junk], dim=1)
    padded_mask = torch.tensor([[True, True, False, False, False, False]])
    doc_padded, w_padded = pool(padded_embs, padded_mask)

    assert torch.allclose(doc_no_pad, doc_padded, atol=1e-6)
    assert torch.allclose(w_padded[:, :2], w_no_pad, atol=1e-6)
    assert torch.allclose(w_padded[:, 2:], torch.zeros(1, 4), atol=1e-7)
    assert torch.allclose(w_padded.sum(dim=-1), torch.ones(1), atol=1e-6)


def test_stat_features_length_invariant_and_no_forbidden_fields() -> None:
    # Kiểm tra tên đặc trưng tuyệt đối không chứa các trường độ dài bị cấm
    forbidden = ("num_tokens", "num_sentences", "char_len", "length", "count")
    for name in STAT_FEATURE_NAMES:
        assert not any(bad in name for bad in forbidden), f"Đặc trưng vi phạm quy tắc độ dài: {name}"

    # Tạo văn bản gồm 4 câu giống cặp nửa đầu/nửa sau, rồi lặp 3x để gấp 3 độ dài
    def _build_entry(repeats: int):
        sent_lps = [-2.5, -2.5, -1.0, -1.0] * repeats
        spans = []
        offsets = []
        lp1, lp2, xent, ent1, ent2, var1, rank2 = [], [], [], [], [], [], []
        cursor = 0
        for s_val in sent_lps:
            st = cursor
            for _ in range(4):
                offsets.append([cursor, cursor + 3])
                cursor += 3
                lp1.append(s_val - 0.1)
                lp2.append(s_val)
                xent.append(2.5)
                ent1.append(2.0)
                ent2.append(1.9)
                var1.append(1.2)
                rank2.append(3)
            spans.append([st, cursor])
            cursor += 1
        entry = {
            "logp_M1": torch.tensor(lp1, dtype=torch.float16),
            "logp_M2": torch.tensor(lp2, dtype=torch.float16),
            "xent_12": torch.tensor(xent, dtype=torch.float16),
            "ent_1": torch.tensor(ent1, dtype=torch.float16),
            "ent_2": torch.tensor(ent2, dtype=torch.float16),
            "var_1": torch.tensor(var1, dtype=torch.float16),
            "rank_M2": torch.tensor(rank2, dtype=torch.int32),
            "char_offsets": torch.tensor(offsets, dtype=torch.int32),
        }
        return entry, spans

    e1, s1 = _build_entry(repeats=1)
    e3, s3 = _build_entry(repeats=3)
    f1 = extract_doc_stat_features(e1, s1)
    f3 = extract_doc_stat_features(e3, s3)

    # Các đại lượng trung bình/std quần thể phải khớp tuyệt đối khi nhân 3 độ dài
    for key in ("binoculars", "fastdetectgpt_norm", "sent_logp_m2_mean", "sent_logp_m2_std", "logrank_m2_mean", "ent_2_mean"):
        assert abs(f1[key] - f3[key]) < 1e-4, f"{key} thay đổi theo độ dài: {f1[key]} vs {f3[key]}"

    # Đảm bảo token_sentence_index khớp khoảng trắng giữa câu
    idx = token_sentence_index([[0, 3], [12, 13], [13, 16]], [[0, 12], [13, 25]])
    assert idx.tolist() == [0, 1, 1]


def test_c2_cache_validation_rejects_stale_or_mismatch(tmp_path: Path) -> None:
    cache_path = _make_fake_c2_cache(SAMPLE_DEBUG, tmp_path / "fake.pt", pair="phogpt4b")
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    first_key = next(iter(payload["samples"]))
    payload["samples"][first_key]["text_sha1"] = "0" * 40
    bad_cache = tmp_path / "stale.pt"
    torch.save(payload, bad_cache)

    with pytest.raises(ValueError, match="text_sha1"):
        load_doc_samples(SAMPLE_DEBUG, tokenizer=_TinyWordTokenizer(), cache_path=bad_cache)


def test_end_to_end_phobert_hybrid_and_ablation_on_sample_debug(tmp_path: Path) -> None:
    assert SAMPLE_DEBUG.exists(), "Thiếu data/sample_debug.jsonl"
    tok = _TinyWordTokenizer()
    enc = _tiny_encoder()
    cache_path = _make_fake_c2_cache(SAMPLE_DEBUG, tmp_path / "cache" / "sample_debug.pt", pair="fake")

    # 1. PhoBERT Sliding-Window Doc (1 epoch train -> C3 predict -> DocClassifierPredictor)
    _, samples_no_cache = load_doc_samples(SAMPLE_DEBUG, tokenizer=tok, cache_path=None)
    pho_dir = tmp_path / "weights_phobert"
    res_pho = train_single_seed(
        mode="phobert",
        train_samples=samples_no_cache,
        val_samples=samples_no_cache,
        pad_token_id=tok.pad_token_id,
        backbone=enc,
        backbone_name="tiny-test",
        cache_pair=None,
        scaler=None,
        seed=42,
        epochs=1,
        batch_size=4,
        grad_accum=2,
        backbone_lr=1e-3,
        head_lr=2e-3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        patience=2,
        max_len=256,
        stride=128,
        max_windows=6,
        attn_dim=16,
        mlp_hidden=32,
        dropout=0.1,
        grad_checkpointing=False,
        fp16=False,
        pos_weight=None,
        device=torch.device("cpu"),
        output_dir=pho_dir,
    )
    pho_ckpt = Path(res_pho["checkpoint"])
    assert pho_ckpt.exists()

    preds_dir = tmp_path / "preds"
    c3_pho = predict_from_checkpoint(
        checkpoint_path=pho_ckpt,
        data_path=SAMPLE_DEBUG,
        output_dir=preds_dir,
        model_name="phobert_doc",
        batch_size=4,
        device_str="cpu",
        backbone_override=_tiny_encoder(),
        tokenizer_override=tok,
    )
    c3_rows = load_jsonl(c3_pho)
    assert len(c3_rows) == 20
    for row in c3_rows:
        assert set(row.keys()) == {"sample_id", "doc_score", "sent_probs", "b_hat"}
        assert 0.0 <= row["doc_score"] <= 1.0
        assert row["sent_probs"] is None and row["b_hat"] is None

    # Kiểm tra interface cho TV6 Demo
    predictor = DocClassifierPredictor.from_checkpoint(
        pho_ckpt, device="cpu", backbone_override=_tiny_encoder(), tokenizer_override=tok
    )
    single_score = predictor.predict_text("Học sinh Việt Nam học tập rất chăm chỉ. Công nghệ AI đang phát triển nhanh.")
    assert 0.0 <= single_score <= 1.0

    # 2. Hybrid End-to-End (1 epoch train -> C3 predict -> từ chối sai cache pair)
    pair, samples_hybrid = load_doc_samples(SAMPLE_DEBUG, tokenizer=tok, cache_path=cache_path)
    scaler = FeatureScaler.fit(np.stack([s.stat_vec for s in samples_hybrid], axis=0), cache_pair=str(pair))
    hyb_dir = tmp_path / "weights_hybrid"
    res_hyb = train_single_seed(
        mode="hybrid",
        train_samples=samples_hybrid,
        val_samples=samples_hybrid,
        pad_token_id=tok.pad_token_id,
        backbone=enc,
        backbone_name="tiny-test",
        cache_pair=pair,
        scaler=scaler,
        seed=42,
        epochs=1,
        batch_size=4,
        grad_accum=2,
        backbone_lr=1e-3,
        head_lr=2e-3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        patience=2,
        max_len=256,
        stride=128,
        max_windows=6,
        attn_dim=16,
        mlp_hidden=32,
        dropout=0.1,
        grad_checkpointing=False,
        fp16=False,
        pos_weight=None,
        device=torch.device("cpu"),
        output_dir=hyb_dir,
    )
    hyb_ckpt = Path(res_hyb["checkpoint"])
    assert (hyb_dir / "seed_42" / "scaler.json").exists()

    c3_hyb = predict_from_checkpoint(
        checkpoint_path=hyb_ckpt,
        data_path=SAMPLE_DEBUG,
        cache_path=cache_path,
        output_dir=preds_dir,
        model_name="hybrid",
        batch_size=4,
        device_str="cpu",
        backbone_override=_tiny_encoder(),
        tokenizer_override=tok,
    )
    assert len(load_jsonl(c3_hyb)) == 20

    # Đảm bảo từ chối nếu truyền nhầm cặp cache (ví dụ dùng qwen05b cho model train trên fake)
    wrong_cache = _make_fake_c2_cache(SAMPLE_DEBUG, tmp_path / "cache" / "wrong_pair.pt", pair="qwen05b")
    with pytest.raises(ValueError, match="cache pair"):
        predict_from_checkpoint(
            checkpoint_path=hyb_ckpt,
            data_path=SAMPLE_DEBUG,
            cache_path=wrong_cache,
            output_dir=preds_dir,
            model_name="hybrid_wrong",
            device_str="cpu",
            backbone_override=_tiny_encoder(),
            tokenizer_override=tok,
        )

    # 3. Ablation Stat-only (LogReg & LightGBM) -> xuất C3
    abl_dir = tmp_path / "weights_ablation"
    abl_summary = run_stat_ablation(
        train_path=SAMPLE_DEBUG,
        train_cache=cache_path,
        val_path=SAMPLE_DEBUG,
        val_cache=cache_path,
        output_dir=abl_dir,
        seed=42,
    )
    assert abl_summary["logreg"]["val_auroc"] >= 0.0
    assert abl_summary["lightgbm"]["val_auroc"] >= 0.0

    c3_lr = predict_from_checkpoint(
        checkpoint_path=abl_dir / "logreg_model.json",
        data_path=SAMPLE_DEBUG,
        cache_path=cache_path,
        output_dir=preds_dir,
        model_name="stat_logreg",
    )
    c3_lgb = predict_from_checkpoint(
        checkpoint_path=abl_dir / "lgbm_meta.json",
        data_path=SAMPLE_DEBUG,
        cache_path=cache_path,
        output_dir=preds_dir,
        model_name="stat_lgbm",
    )
    assert len(load_jsonl(c3_lr)) == 20
    assert len(load_jsonl(c3_lgb)) == 20


def _build_cache_entry_for_spans(text: str, spans: List[List[int]], sent_logp_vals: List[float]) -> Dict[str, Any]:
    offsets: List[List[int]] = []
    lp1, lp2, xent, ent1, ent2, var1, rank2 = [], [], [], [], [], [], []
    for (st, ed), s_val in zip(spans, sent_logp_vals):
        cursor = st
        while cursor < ed:
            nxt = min(cursor + 6, ed)
            offsets.append([cursor, nxt])
            cursor = nxt
            lp1.append(s_val - 0.1)
            lp2.append(s_val)
            xent.append(2.3)
            ent1.append(1.9)
            ent2.append(1.8)
            var1.append(1.4)
            rank2.append(3)
    L = len(offsets)
    return {
        "text_sha1": text_sha1(text),
        "logp_M1": torch.tensor(lp1, dtype=torch.float16),
        "logp_M2": torch.tensor(lp2, dtype=torch.float16),
        "xent_12": torch.tensor(xent, dtype=torch.float16),
        "ent_1": torch.tensor(ent1, dtype=torch.float16),
        "ent_2": torch.tensor(ent2, dtype=torch.float16),
        "var_1": torch.tensor(var1, dtype=torch.float16),
        "rank_M2": torch.tensor(rank2, dtype=torch.int32),
        "char_offsets": torch.tensor(offsets, dtype=torch.int32),
        "n_tokens_full": L,
        "truncated": False,
    }


def test_hybrid_predict_text_without_spans_preserves_exclamations_and_validates_cache(tmp_path: Path) -> None:
    tok = _TinyWordTokenizer()
    enc = _tiny_encoder()
    cache_path = _make_fake_c2_cache(SAMPLE_DEBUG, tmp_path / "cache" / "sample_debug.pt", pair="fake")
    pair, samples_hybrid = load_doc_samples(SAMPLE_DEBUG, tokenizer=tok, cache_path=cache_path)
    scaler = FeatureScaler.fit(np.stack([s.stat_vec for s in samples_hybrid], axis=0), cache_pair=str(pair))
    res = train_single_seed(
        mode="hybrid",
        train_samples=samples_hybrid,
        val_samples=samples_hybrid,
        pad_token_id=tok.pad_token_id,
        backbone=enc,
        backbone_name="tiny-test",
        cache_pair=pair,
        scaler=scaler,
        seed=42,
        epochs=1,
        batch_size=4,
        grad_accum=2,
        backbone_lr=1e-3,
        head_lr=2e-3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        patience=2,
        max_len=256,
        stride=128,
        max_windows=6,
        attn_dim=16,
        mlp_hidden=32,
        dropout=0.1,
        grad_checkpointing=False,
        fp16=False,
        pos_weight=None,
        device=torch.device("cpu"),
        output_dir=tmp_path / "weights_hybrid",
    )
    predictor = DocClassifierPredictor.from_checkpoint(
        Path(res["checkpoint"]), device="cpu", backbone_override=_tiny_encoder(), tokenizer_override=tok
    )

    raw_text = (
        "Thật tuyệt vời! Học sinh Việt Nam rất chăm chỉ.\n\n"
        "Tóm lại, hãy kiểm tra kỹ kết quả này! Mọi thông số đều rõ ràng."
    )
    norm_text = normalize_text_basic(raw_text)
    spans = split_sentence_spans(norm_text)
    assert len(spans) == 4
    assert [norm_text[st:ed] for st, ed in spans] == [
        "Thật tuyệt vời!",
        "Học sinh Việt Nam rất chăm chỉ.",
        "Tóm lại, hãy kiểm tra kỹ kết quả này!",
        "Mọi thông số đều rõ ràng.",
    ]

    cache_entry = _build_cache_entry_for_spans(norm_text, spans, [-2.5, -0.8, -2.2, -0.5])
    feats = extract_doc_stat_features(cache_entry, spans)
    for k in ("sent_logp_m2_std", "sent_logp_m2_half_diff", "sent_logp_m2_max_drop", "sent_logp_m2_max_rise"):
        assert abs(feats[k]) > 1e-4, f"{k} không được suy biến về 0"

    score_auto = predictor.predict_text(raw_text, cache_entry=cache_entry)
    score_explicit = predictor.predict_text(raw_text, cache_entry=cache_entry, sentence_char_spans=spans)
    assert 0.0 <= score_auto <= 1.0
    assert abs(score_auto - score_explicit) < 1e-6

    # Nếu cache_entry trích trên văn bản thô trước normalize_text_basic -> phải bị từ chối
    unnorm_text = "**Thật tuyệt vời!**   Học sinh Việt Nam rất chăm chỉ."
    bad_entry = _build_cache_entry_for_spans(unnorm_text, [[0, len(unnorm_text)]], [-1.5])
    with pytest.raises(ValueError, match="text_sha1"):
        predictor.predict_text(unnorm_text, cache_entry=bad_entry)


def test_high_logit_precision_not_rounded_or_saturated_in_c3(tmp_path: Path) -> None:
    class _FixedLogitsModel(nn.Module):
        def forward(self, input_ids, attention_mask, window_mask, stat_features=None):
            return torch.tensor([15.0, 20.0], dtype=torch.float32, device=input_ids.device)

    samples = [
        DocSample(sample_id="s1", windows=[[0, 5, 2]], label=0, stat_vec=None),
        DocSample(sample_id="s2", windows=[[0, 6, 2]], label=1, stat_vec=None),
    ]
    loader = DataLoader(DocDataset(samples), batch_size=2, shuffle=False, collate_fn=make_collate_fn(1))
    ids, scores, _ = evaluate_model(_FixedLogitsModel(), loader, torch.device("cpu"))
    assert scores[0] < scores[1] < 1.0

    out_file = write_c3_predictions(tmp_path / "high_logits.jsonl", ids, scores)
    rows = load_jsonl(out_file)
    assert rows[0]["doc_score"] < rows[1]["doc_score"] < 1.0
    assert rows[0]["doc_score"] == pytest.approx(scores[0], rel=0.0, abs=1e-15)


def test_phobert_doc_encoder_fp16_mean_pool_no_overflow() -> None:
    class _OutlierFp16Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=16)

        def forward(self, input_ids, attention_mask):
            bsz, seq_len = input_ids.shape
            hidden = torch.full((bsz, seq_len, 16), 500.0, dtype=torch.float16, device=input_ids.device)
            return SimpleNamespace(last_hidden_state=hidden)

    doc_enc = PhoBERTDocEncoder(backbone=_OutlierFp16Backbone(), attn_dim=8, dropout=0.0).eval().half()
    input_ids = torch.ones((1, 1, 256), dtype=torch.long)
    attention_mask = torch.ones((1, 1, 256), dtype=torch.long)
    window_mask = torch.ones((1, 1), dtype=torch.bool)

    doc_emb, weights = doc_enc(input_ids, attention_mask, window_mask)
    assert torch.isfinite(doc_emb).all()
    assert torch.isfinite(weights).all()
    assert torch.allclose(doc_emb.float(), torch.full((1, 16), 500.0), atol=1.0)


def test_collate_fn_handles_partial_missing_labels() -> None:
    collate_fn = make_collate_fn(pad_token_id=1)
    batch = [
        {"sample_id": "a", "windows": [[0, 4, 2]], "label": 1, "stat_vec": None},
        {"sample_id": "b", "windows": [[0, 5, 2]], "label": None, "stat_vec": None},
    ]
    out = collate_fn(batch)
    assert out["labels"] is None


def test_cli_main_train_and_predict_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok = _TinyWordTokenizer()
    monkeypatch.setattr("src.models.doc_classifier.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)
    monkeypatch.setattr("src.models.doc_classifier.AutoModel.from_pretrained", lambda *a, **kw: _tiny_encoder())

    out_dir = tmp_path / "cli_weights"
    preds_dir = tmp_path / "cli_preds"

    main(
        [
            "train",
            "--mode",
            "phobert",
            "--train",
            str(SAMPLE_DEBUG),
            "--val",
            str(SAMPLE_DEBUG),
            "--output-dir",
            str(out_dir),
            "--backbone",
            "tiny-cli",
            "--seeds",
            "42",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--grad-accum",
            "2",
            "--attn-dim",
            "16",
            "--device",
            "cpu",
        ]
    )
    assert tok.model_max_length == 1_000_000
    summary = json.loads((out_dir / "summary_3seeds.json").read_text(encoding="utf-8"))
    assert summary["best_seed"] == 42

    main(
        [
            "predict",
            "--checkpoint",
            str(out_dir / "seed_42" / "best_model.pt"),
            "--data",
            str(SAMPLE_DEBUG),
            "--output-dir",
            str(preds_dir),
            "--model-name",
            "cli_phobert",
            "--batch-size",
            "4",
            "--device",
            "cpu",
        ]
    )
    c3_rows = load_jsonl(preds_dir / "cli_phobert_sample_debug.jsonl")
    assert len(c3_rows) == 20
    assert all(set(r.keys()) == {"sample_id", "doc_score", "sent_probs", "b_hat"} for r in c3_rows)


def test_train_resume_skips_completed_seed_and_rejects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = _TinyWordTokenizer()
    monkeypatch.setattr("src.models.doc_classifier.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)
    monkeypatch.setattr("src.models.doc_classifier.AutoModel.from_pretrained", lambda *a, **kw: _tiny_encoder())

    out_dir = tmp_path / "resume_weights"
    base_args = [
        "train",
        "--mode",
        "phobert",
        "--train",
        str(SAMPLE_DEBUG),
        "--val",
        str(SAMPLE_DEBUG),
        "--output-dir",
        str(out_dir),
        "--backbone",
        "tiny-cli",
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--grad-accum",
        "2",
        "--attn-dim",
        "16",
        "--device",
        "cpu",
    ]
    main([*base_args, "--seeds", "42"])

    trained_seeds: List[int] = []
    orig_train_single_seed = train_single_seed

    def _spy_train_single_seed(**kwargs: Any) -> Dict[str, Any]:
        trained_seeds.append(int(kwargs["seed"]))
        return orig_train_single_seed(**kwargs)

    monkeypatch.setattr("src.models.doc_classifier.train_single_seed", _spy_train_single_seed)
    main([*base_args, "--seeds", "42", "43", "--resume"])

    assert trained_seeds == [43]
    summary = json.loads((out_dir / "summary_3seeds.json").read_text(encoding="utf-8"))
    assert summary["seeds"] == [42, 43]
    assert [r["seed"] for r in summary["runs"]] == [42, 43]

    with pytest.raises(ValueError, match="khác cấu hình hiện tại"):
        main([
            "train",
            "--mode",
            "phobert",
            "--train",
            str(SAMPLE_DEBUG),
            "--val",
            str(SAMPLE_DEBUG),
            "--output-dir",
            str(out_dir),
            "--backbone",
            "different-backbone",
            "--seeds",
            "42",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--resume",
        ])


def test_validate_c3_valid_and_invalid_cases(tmp_path: Path) -> None:
    rows = load_jsonl(SAMPLE_DEBUG)
    sample_ids = [r["sample_id"] for r in rows]
    scores = [0.85 if r["doc_label"] == 1 else 0.15 for r in rows]

    preds_dir = tmp_path / "preds"
    c3_path = write_c3_predictions(preds_dir / "tv3_test_sample_debug.jsonl", sample_ids, scores)

    reports = validate_c3_files(
        preds_dir=preds_dir,
        data_files=[SAMPLE_DEBUG],
        model_prefixes=["tv3_test"],
    )
    assert len(reports) == 1
    assert reports[0]["n_samples"] == len(rows)
    assert reports[0]["auroc"] == pytest.approx(1.0)

    # 1. Thiếu 1 dòng
    raw_lines = c3_path.read_text(encoding="utf-8").splitlines()
    c3_path.write_text("\n".join(raw_lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lệch sample_id"):
        validate_c3_files(preds_dir=preds_dir, data_files=[SAMPLE_DEBUG], model_prefixes=["tv3_test"])

    # 2. Trùng sample_id
    dup_lines = raw_lines[:-1] + [raw_lines[0]]
    c3_path.write_text("\n".join(dup_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="trùng sample_id"):
        validate_c3_files(preds_dir=preds_dir, data_files=[SAMPLE_DEBUG], model_prefixes=["tv3_test"])

    # 3. doc_score ngoài [0, 1]
    bad_score = json.loads(raw_lines[0])
    bad_score["doc_score"] = 1.2
    c3_path.write_text("\n".join([json.dumps(bad_score)] + raw_lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ngoài \\[0, 1\\]"):
        validate_c3_files(preds_dir=preds_dir, data_files=[SAMPLE_DEBUG], model_prefixes=["tv3_test"])

    # 4. b_hat khác None
    bad_bhat = json.loads(raw_lines[0])
    bad_bhat["b_hat"] = 2
    c3_path.write_text("\n".join([json.dumps(bad_bhat)] + raw_lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="b_hat=None"):
        validate_c3_files(preds_dir=preds_dir, data_files=[SAMPLE_DEBUG], model_prefixes=["tv3_test"])


def test_upload_preds_filters_patterns_and_uploads_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: Dict[str, List[Dict[str, Any]]] = {"folder": [], "file": []}

    class _DummyHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def upload_folder(self, **kwargs: Any) -> None:
            calls["folder"].append({"token": self.token, **kwargs})

        def upload_file(self, **kwargs: Any) -> None:
            calls["file"].append({"token": self.token, **kwargs})

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _DummyHfApi)

    preds_dir = tmp_path / "preds"
    preds_dir.mkdir()
    (preds_dir / "phobert_doc_val.jsonl").write_text("{}\n", encoding="utf-8")
    (preds_dir / "zs-binoculars-phogpt4b_val.jsonl").write_text("{}\n", encoding="utf-8")
    report_file = tmp_path / "summary_3seeds.json"
    report_file.write_text('{"best_seed": 42}\n', encoding="utf-8")

    uploaded = upload_preds_to_hf(
        preds_dir=preds_dir,
        patterns=["phobert_doc_val.jsonl"],
        report_files=[report_file],
        report_subdir="phobert",
        repo_id="DLProject05/vi-mixed-ai-detection",
        token="hf_test_token",
    )

    assert uploaded == ["preds/phobert_doc_val.jsonl", "reports/tv3/phobert/summary_3seeds.json"]
    assert len(calls["folder"]) == 1
    assert calls["folder"][0]["repo_type"] == "dataset"
    assert calls["folder"][0]["path_in_repo"] == "preds"
    assert calls["folder"][0]["allow_patterns"] == ["phobert_doc_val.jsonl"]
    assert len(calls["file"]) == 1
    assert calls["file"][0]["path_in_repo"] == "reports/tv3/phobert/summary_3seeds.json"
