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
    assert validate_entry(dict(e, logp_M1=e["logp_M1"][0]), text)
    assert validate_entry(dict(e, char_offsets=e["char_offsets"].flatten()), text)
    assert validate_entry(dict(e, char_offsets=e["char_offsets"] - 1), text)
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


# ---------------------------------------------------------------- review PR #12: fallback fp32, đủ bài, G1 trên điểm C3
def _load_script(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"_script_{name}", PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extract_sequential_matches_extract_batch():
    from src.features.extractor import extract_sequential

    ex = _tiny_extractor(True)
    texts = ["câu một do người viết .", "câu hai do ai viết tiếp . câu ba do ai viết ."]
    models = {"m1": ex.m1, "m2": ex.m2}
    seq = extract_sequential(ex.pair, texts, ex.tokenizer, ex.prefix_id, ex.max_length, torch.float32,
                             loader=models.__getitem__)
    for a, b in zip(seq, ex.extract_batch(texts)):
        assert a["offsets"] == b["offsets"] and a["nonfinite"] == 0
        for k in a["feats"]:
            assert torch.allclose(a["feats"][k].float(), b["feats"][k].float(), atol=1e-4), k


def _entry(text: str, L: int = 4, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    feats = {k: -torch.rand(L, generator=g) * 3 for k in ("logp_M1", "logp_M2")}
    feats.update({k: torch.rand(L, generator=g) + 0.5 for k in ("xent_12", "ent_1", "ent_2", "var_1")})
    feats["rank_M2"] = torch.ones(L, dtype=torch.int64)
    return make_entry(text, feats, [[0, 1]] * L, L, False)


def test_merge_cache_fails_on_skipped_docs(tmp_path):
    import json
    import subprocess

    rows = [{"sample_id": f"d{i}", "full_text": f"văn bản {i}", "doc_label": i % 2} for i in range(3)]
    data = tmp_path / "test.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    parts = tmp_path / "cache" / "pp" / "parts"
    meta = {"pair": "pp", "observer": "a", "performer": "b", "dtype": "float16", "max_length": 8, "prefix_id": 1}
    save_cache(parts / "test" / "s0of1_p0000.pt", {r["sample_id"]: _entry(r["full_text"]) for r in rows[:2]}, meta)
    (tmp_path / "cache" / "pp" / "skipped_s0of1.tsv").write_text("test\td2\tfloat16\tnonfinite\n", encoding="utf-8")
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts/merge_cache.py"), "--pair", "pp", "--parts-dir", str(parts),
           "--out-dir", str(tmp_path / "out"), "--inputs", str(data)]
    assert subprocess.run(cmd, capture_output=True).returncode != 0  # bài bị skip = thiếu -> lỗi
    assert not (tmp_path / "out" / "test.pt").exists()
    # trích lại fp32 xong (part mới có meta fp32_fallback_ids) -> gộp được, meta ghi lại bài trích lại
    save_cache(parts / "test" / "s0of1_p0001.pt", {"d2": _entry("văn bản 2")}, {**meta, "fp32_fallback_ids": ["d2"]})
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    merged = load_cache(tmp_path / "out" / "test.pt")
    assert sorted(merged["samples"]) == ["d0", "d1", "d2"]
    assert merged["meta"]["fp32_fallback_ids"] == ["d2"] and merged["meta"]["missing_ids"] == {}


def test_run_zeroshot_coverage_problems():
    rz = _load_script("run_zeroshot")
    rows = [{"sample_id": "a", "full_text": "x"}, {"sample_id": "b", "full_text": "y"}]
    assert rz.coverage_problems({"a": _entry("x"), "b": _entry("y")}, rows) == []
    probs = rz.coverage_problems({"a": _entry("x"), "c": _entry("z")}, rows)
    assert any(p.startswith("thiếu 1") and "'b'" in p for p in probs) and any(p.startswith("thừa 1") for p in probs)
    assert any(p.startswith("lệch sha1") for p in rz.coverage_problems({"a": _entry("x"), "b": _entry("khác")}, rows))


def test_g1_gate_uses_c3_scores_scale_free():
    """G1 xét D gốc (điểm C3) theo sai số / độ phân tán giữa các bài, Binoculars thêm ngưỡng tuyệt đối 1e-2."""
    g1 = _load_script("g1_check")
    L = 900
    a = {k: torch.zeros(L, dtype=torch.float64) for k in ("logp_M2", "ent_1", "logp_M1")}
    a.update({"xent_12": torch.ones(L, dtype=torch.float64), "var_1": torch.ones(L, dtype=torch.float64)})
    b = dict(a)
    # lệch logp_M1 đều delta mỗi token, var = 1: D lệch L*delta/sqrt(L) = 30*delta = 0.02, D/sqrt(L) lệch 0.02/30
    b["logp_M1"] = torch.full((L,), 0.02 / 30, dtype=torch.float64)
    e = g1.score_errors(a, b)
    assert e["fastdetectgpt"] == pytest.approx(0.02)
    assert e["fastdetectgpt_norm"] == pytest.approx(0.02 / 30)
    wide = {"binoculars": 1.0, "fastdetectgpt": 1.0, "fastdetectgpt_norm": 1.0}
    assert g1.error_check([e], wide)["pass"]  # |ΔD| = 0.02 > 1e-2 nhưng chỉ 2% độ phân tán -> PASS
    narrow = {**wide, "fastdetectgpt": 0.1}  # |ΔD| = 20% độ phân tán của D -> FAIL dù D/sqrt(L) lệch rất nhỏ
    chk = g1.error_check([e], narrow)
    assert not chk["pass"] and chk["max_err_over_std_fastdetectgpt"] == pytest.approx(0.2)
    b["logp_M2"] = torch.full((L,), -0.05, dtype=torch.float64)  # Binoculars lệch 0.05 > 1e-2 -> FAIL
    assert not g1.error_check([g1.score_errors(a, b)], wide)["pass"]
    c = dict(a)
    c["logp_M1"] = torch.full((L,), 0.1, dtype=torch.float64)
    sp = g1.score_spread([a, c])
    assert sp["fastdetectgpt"] == pytest.approx(abs(g1.raw_fast_detectgpt(c) - g1.raw_fast_detectgpt(a)) / 2 ** 0.5)


@pytest.mark.parametrize("mode", ["ok", "error", "nan"])
def test_extract_features_fp32_fallback_flow(tmp_path, monkeypatch, capsys, mode):
    """Bài NaN ở fp16 -> ghi skip log -> trích lại fp32 vào part riêng. Ở fp32: lỗi khi chạy (error) -> thử lại
    lần sau; vẫn NaN (nan) -> fallback_failed, không thử lại.
    Cùng sample_id ở split khác không bị ảnh hưởng (skip log lọc theo split)."""
    import json

    from src.features.extractor import extract_sequential

    ef = _load_script("extract_features")
    ex = _tiny_extractor(True)
    ex.dtype = "float16"  # chỉ là nhãn trong meta (model tí hon vẫn chạy fp32), khớp --dtype mặc định
    models = {"m1": ex.m1, "m2": ex.m2}
    bad_text = "câu ba do ai viết ."
    calls = {"seq": 0}

    def fake_safe(texts):
        outs = ex.extract_batch(texts)
        for t, o in zip(texts, outs):
            o["nonfinite"] = int(t == bad_text)
        return outs

    def fake_seq(*a, **k):
        calls["seq"] += 1
        if mode == "error":
            return [None] * len(a[1])
        outs = extract_sequential(*a, loader=models.__getitem__, **k)
        for o in outs:
            o["nonfinite"] = int(mode == "nan")
        return outs

    monkeypatch.setattr(ex, "extract_batch_safe", fake_safe)
    monkeypatch.setattr(ef, "PAIRS", {"tiny": ex.pair})
    monkeypatch.setattr(ef, "build_extractor", lambda *a, **k: (ex, 2))
    monkeypatch.setattr(ef, "load_pair_tokenizer", lambda pair: (ex.tokenizer, ex.prefix_id))
    monkeypatch.setattr(ef, "extract_sequential", fake_seq)
    monkeypatch.setattr(ex, "close", lambda: None)
    rows = {"a": [("d0", "câu một do người viết ."), ("d1", bad_text), ("d2", "câu hai do ai viết tiếp .")],
            "b": [("d1", "câu một do ai viết .")]}  # d1 cũng có ở split b, văn bản khác, không lỗi
    for split, rs in rows.items():
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps({"sample_id": s, "full_text": t}, ensure_ascii=False)
                                                         + "\n" for s, t in rs), encoding="utf-8")
    base = ["x", "--pair", "tiny", "--out-dir", str(tmp_path / "fc"), "--max-length", "64", "--inputs"]
    monkeypatch.setattr(sys, "argv", base + [str(tmp_path / "a.jsonl")])
    ef.main()
    skip_log = (tmp_path / "fc/tiny/skipped_s0of1.tsv").read_text(encoding="utf-8").splitlines()
    assert skip_log[0] == "a\td1\tfloat16\tnonfinite" and calls["seq"] == 1
    parts_a = sorted((tmp_path / "fc/tiny/parts/a").glob("*.pt"))
    got_a = {s: load_cache(f) for f in parts_a for s in load_cache(f)["samples"]}
    # split b chạy sau, khi skip log đã có a/d1: d1 của b phải được trích bình thường, không qua fp32
    monkeypatch.setattr(sys, "argv", base + [str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")])
    ef.main()
    parts_b = sorted((tmp_path / "fc/tiny/parts/b").glob("*.pt"))
    assert len(parts_b) == 1 and "fp32_fallback_ids" not in load_cache(parts_b[0])["meta"]
    assert "d1" in load_cache(parts_b[0])["samples"]
    retried = 1 if mode == "error" else 0
    assert calls["seq"] == 1 + retried
    if mode == "ok":
        assert sorted(got_a) == ["d0", "d1", "d2"] and got_a["d1"]["meta"]["fp32_fallback_ids"] == ["d1"]
        assert validate_entry(got_a["d1"]["samples"]["d1"], bad_text) == []
    elif mode == "error":  # lỗi khi chạy (có thể tạm thời): không ghi fallback_failed, lần sau thử lại
        assert sorted(got_a) == ["d0", "d2"] and len(skip_log) == 1
    else:
        assert sorted(got_a) == ["d0", "d2"] and skip_log[-1] == "a\td1\tfloat16\tfallback_failed"
    capsys.readouterr()
    ef.main()  # chạy lại
    if mode == "error":  # vẫn thử lại fp32 bài a/d1
        assert calls["seq"] == 3
    else:  # không còn gì: không trích lại, không thử lại fp32
        assert calls["seq"] == 1 and "Không còn gì phải trích" in capsys.readouterr().out
