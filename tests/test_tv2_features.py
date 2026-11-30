"""Unit test cho phần TV2 (chạy trên CPU, không cần tải model):  python -m pytest tests/ -q"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.cache import (load_cache, make_entry, save_cache, text_sha1, token_sentence_index,  # noqa: E402
                                validate_entry)
from src.features.extractor import token_features_from_logits  # noqa: E402
from src.models.thresholds import auroc, closest_threshold, fpr_threshold, youden_threshold  # noqa: E402
from src.models.zeroshot import DETECTORS, raw_binoculars, raw_fast_detectgpt  # noqa: E402


def _brute(l1: np.ndarray, l2: np.ndarray, tgt: np.ndarray):
    lp1 = l1 - np.log(np.exp(l1 - l1.max(-1, keepdims=True)).sum(-1, keepdims=True)) - l1.max(-1, keepdims=True)
    lp2 = l2 - np.log(np.exp(l2 - l2.max(-1, keepdims=True)).sum(-1, keepdims=True)) - l2.max(-1, keepdims=True)
    p1, p2 = np.exp(lp1), np.exp(lp2)
    T = len(tgt)
    r = np.arange(T)
    mu = (p1 * lp1).sum(-1)
    return {
        "logp_M1": lp1[r, tgt],
        "logp_M2": lp2[r, tgt],
        "xent_12": -(p1 * lp2).sum(-1),
        "ent_1": -mu,
        "ent_2": -(p2 * lp2).sum(-1),
        "var_1": (p1 * (lp1 - mu[:, None]) ** 2).sum(-1),
        "rank_M2": np.array([(lp2[t] > lp2[t, tgt[t]]).sum() + 1 for t in r]),
    }


def test_token_features_match_bruteforce():
    rng = np.random.default_rng(0)
    T, V = 37, 50
    l1, l2 = rng.normal(size=(T, V)) * 3, rng.normal(size=(T, V)) * 3
    tgt = rng.integers(0, V, size=T)
    got = token_features_from_logits(torch.tensor(l1), torch.tensor(l2), torch.tensor(tgt), chunk=8)
    ref = _brute(l1, l2, tgt)
    for k, v in ref.items():
        np.testing.assert_allclose(got[k].numpy(), v, rtol=1e-4, atol=1e-4, err_msg=k)


def test_vocab_mismatch_uses_common_prefix():
    l1 = torch.randn(5, 12)
    l2 = torch.randn(5, 10)
    out = token_features_from_logits(l1, l2, torch.tensor([0, 1, 2, 3, 9]))
    ref = token_features_from_logits(l1[:, :10], l2, torch.tensor([0, 1, 2, 3, 9]))
    for k in out:
        assert torch.allclose(out[k].float(), ref[k].float())


def test_binoculars_and_fastdetectgpt_from_cache_match_definition():
    rng = np.random.default_rng(1)
    T, V = 40, 30
    l1, l2 = rng.normal(size=(T, V)) * 2, rng.normal(size=(T, V)) * 2
    tgt = rng.integers(0, V, size=T)
    f = _brute(l1, l2, tgt)
    entry = {k: torch.tensor(v) for k, v in f.items()}
    # định nghĩa trực tiếp theo paper
    log_ppl = -f["logp_M2"].mean()
    log_xppl = f["xent_12"].mean()
    assert raw_binoculars(entry) == pytest.approx(log_ppl / log_xppl, rel=1e-9)
    mu = -f["ent_1"]
    assert raw_fast_detectgpt(entry) == pytest.approx((f["logp_M1"] - mu).sum() / np.sqrt(f["var_1"].sum()), rel=1e-9)


def test_cache_roundtrip_and_validation(tmp_path):
    text = "Câu một. Câu hai do AI."
    L = 4
    feats = {k: torch.randn(L) for k in ("logp_M1", "logp_M2", "xent_12", "ent_1", "ent_2")}
    feats["var_1"] = torch.rand(L)
    feats["rank_M2"] = torch.tensor([1, 2, 3, 4])
    offsets = [(0, 3), (3, 8), (8, 12), (12, 23)]
    e = make_entry(text, feats, offsets, n_tokens_full=4, truncated=False)
    assert validate_entry(e, text) == []
    assert validate_entry(e, text + "x") != []  # sha1 sai
    save_cache(tmp_path / "x.pt", {"id1": e}, {"pair": "t"})
    back = load_cache(tmp_path / "x.pt")
    assert back["meta"]["contract"] == "C2-v1"
    assert back["samples"]["id1"]["text_sha1"] == text_sha1(text)
    assert back["samples"]["id1"]["logp_M1"].dtype == torch.float16
    for d in DETECTORS.values():
        assert np.isfinite(d(back["samples"]["id1"]))


def test_token_sentence_index():
    # "Câu 1. Câu 2." spans [[0,6],[7,13]]; token " Câu" bắt đầu ở khoảng trắng (6) -> câu 1
    spans = [[0, 6], [7, 13]]
    offsets = [(0, 3), (3, 5), (5, 6), (6, 10), (10, 12), (12, 13)]
    assert token_sentence_index(offsets, spans).tolist() == [0, 0, 0, 1, 1, 1]


def test_auroc_and_thresholds():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.5, 0.5], [0, 1]) == 0.5
    s, y = [0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]
    assert auroc(s, y) == pytest.approx(0.75)
    s2 = [0.1, 0.3, 0.35, 0.8]  # tách hoàn hảo tại 0.35 => duy nhất một ngưỡng tối ưu
    assert youden_threshold(s2, y) == 0.35 and closest_threshold(s2, y) == 0.35
    human = np.linspace(0, 1, 1000)
    t = fpr_threshold(human, 0.01)
    assert (human >= t).mean() <= 0.01
    assert (human >= t).mean() >= 0.009


def test_fpr_threshold_rejects_nan_and_empty():
    with pytest.raises(ValueError):
        fpr_threshold([])
    with pytest.raises(ValueError):
        fpr_threshold([0.1, float("nan")])


def test_masked_minus_inf_logits_do_not_give_nan():
    l1 = torch.randn(3, 8)
    l2 = torch.randn(3, 8)
    l1[:, 5:] = float("-inf")
    l2[:, 6:] = float("-inf")
    out = token_features_from_logits(l1, l2, torch.tensor([0, 1, 2]))
    for k, v in out.items():
        assert torch.isfinite(v.float()).all(), k


# ---------------------------------------------------------------- end-to-end với model GPT-2 tí hon (không tải gì)
def _tiny_extractor(prefix: bool):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    from src.features.extractor import PairConfig, PairExtractor

    words = ["<pad>", "<s>", "<unk>"] + "câu một hai ba do ai viết . người tiếp".split()
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", pad_token="<pad>", unk_token="<unk>")
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=len(words), n_layer=2, n_embd=32, n_head=2, n_positions=64)
    ex = object.__new__(PairExtractor)
    ex.pair = PairConfig("tiny", "m1", "m2", prefix_token="bos" if prefix else None)
    ex.dtype, ex.max_length, ex.devices, ex.placement = "float32", 64, ("cpu", "cpu"), "single"
    ex.stats = {"tokens": 0, "seconds": 0.0, "docs": 0, "nonfinite_docs": 0}
    ex.tokenizer, ex.pad_id = tok, tok.pad_token_id
    ex.prefix_id = tok.bos_token_id if prefix else None
    ex.m1, ex.m2 = GPT2LMHeadModel(cfg).eval(), GPT2LMHeadModel(cfg).eval()
    return ex


@pytest.mark.parametrize("prefix", [True, False])
def test_extract_batch_alignment_and_padding(prefix):
    ex = _tiny_extractor(prefix)
    texts = ["câu một do người viết .", "câu hai do ai viết tiếp . câu ba do ai viết ."]
    batched = ex.extract_batch(texts)
    for text, out in zip(texts, batched):
        single = ex.extract_batch([text])[0]
        for k in out["feats"]:  # padding không ảnh hưởng token thật
            assert torch.allclose(out["feats"][k].float(), single["feats"][k].float(), atol=1e-4), k
        words = text.split()
        L = out["feats"]["logp_M1"].shape[0]
        assert L == (len(words) if prefix else len(words) - 1)
        assert len(out["offsets"]) == L
        scored_words = words if prefix else words[1:]
        assert [text[a:b] for a, b in out["offsets"]] == scored_words
        # logp_M1[t] == log_softmax(m1(ids))[t, ids[t+1]]
        ids = ([ex.prefix_id] if prefix else []) + ex.tokenizer(text, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            lp = torch.log_softmax(ex.m1(torch.tensor([ids])).logits[0].float(), -1)
        manual = torch.stack([lp[t, ids[t + 1]] for t in range(len(ids) - 1)])
        assert torch.allclose(out["feats"]["logp_M1"].float(), manual, atol=1e-5)


def test_binoculars_matches_official_implementation():
    """So với cách tính của repo chính thức ahans30/Binoculars (perplexity + entropy trên logits thô)."""
    import torch.nn.functional as F

    ex = _tiny_extractor(True)
    text = "câu hai do ai viết tiếp . câu ba do ai viết ."
    out = ex.extract_batch([text])[0]
    ids = torch.tensor([[ex.prefix_id] + ex.tokenizer(text, add_special_tokens=False)["input_ids"]])
    with torch.no_grad():
        obs = ex.m1(ids).logits[..., :-1, :].float()   # observer
        perf = ex.m2(ids).logits[..., :-1, :].float()  # performer
    tgt = ids[..., 1:]
    ppl = F.cross_entropy(perf.transpose(1, 2), tgt, reduction="none").mean()
    x_ppl = (-(F.softmax(obs, -1) * F.log_softmax(perf, -1)).sum(-1)).mean()
    entry = {k: v.double() for k, v in out["feats"].items()}
    assert raw_binoculars(entry) == pytest.approx(float(ppl / x_ppl), rel=1e-5)
