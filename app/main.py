"""Vietnamese Gradio demo for the TV6 inference contract.

Run ``python -m app.main --dev`` to enable the explicit mock predictor.
Real modes appear only after their predictors have been registered.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
from functools import partial
from pathlib import Path

import gradio as gr

from app import inference_pipeline


DISCLAIMER = (
    "Kết quả mang tính xác suất, chỉ để tham khảo sàng lọc, "
    "không dùng làm bằng chứng duy nhất để kết luận gian lận."
)
MODE_LABELS = {"fast": "Fast", "lite": "Lite", "full": "Full"}
MOCK_LABEL = "Mô phỏng (development)"

CAPYBARA_EXAMPLE = (
        "Capybara là loài gặm nhấm lớn sống gần sông hồ tại nhiều vùng ở Nam Mỹ. "
        "Cơ thể chúng có lớp lông nâu và bàn chân hơi có màng, giúp việc di chuyển dưới nước thuận tiện hơn. "
        "Trong một đàn capybara, các con thường nghỉ cạnh nhau trên bờ và cùng xuống nước khi cảm thấy nguy hiểm. "
        "Chúng ăn cỏ, cây thủy sinh và dành khá nhiều thời gian tìm thức ăn vào buổi sáng hoặc chiều muộn. "
        "Dù vẻ ngoài hiền lành khiến nhiều người thích thú, capybara vẫn là động vật hoang dã cần môi trường sống phù hợp."
)


def _load_examples() -> dict[str, str]:
    """Use the project's labeled debug data for the three provenance examples."""
    path = Path(__file__).resolve().parents[1] / "data" / "sample_debug.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = {}
    for label, doc_type in (("100% Người", "human"), ("100% AI", "ai"), ("Mixed Human–AI", "mixed_human_ai")):
        matches = (row for row in rows if row.get("doc_type") == doc_type)
        examples[label] = min(matches, key=lambda row: len(row["full_text"].split()))["full_text"]
    examples["Capybara"] = CAPYBARA_EXAMPLE
    return examples


EXAMPLES = _load_examples()


def _color(probability: float) -> str:
    """Map an AI probability from green through yellow to red."""
    if probability <= 0.5:
        blend = probability * 2
        start, end = (53, 163, 110), (249, 207, 66)
    else:
        blend = (probability - 0.5) * 2
        start, end = (249, 207, 66), (226, 77, 75)
    rgb = tuple(round(a + (b - a) * blend) for a, b in zip(start, end))
    return "#{:02x}{:02x}{:02x}".format(*rgb)


# One color step per percentage point gives a smooth green-to-red sentence view.
COLOR_MAP = {f"{step}% AI": _color(step / 100) for step in range(101)}


def _display_score(score: float, threshold: float) -> float:
    """Map the document decision threshold to 50 on a 0–100 display scale."""
    for name, value in (("doc_score", score), ("doc_threshold", threshold)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"{name} phải là số hữu hạn trong [0, 1].")
    if score < threshold:
        value = 50 * score / threshold  # threshold is positive on this branch
    elif threshold == 1:
        value = 50.0  # score can only be 1 here
    else:
        value = 50 + 50 * (score - threshold) / (1 - threshold)
    return min(100.0, max(0.0, value))


def _empty_result(message: str = "") -> tuple[str, str, str, list, str]:
    return message, "", "", [], ""


def _result_view(result: inference_pipeline.PredictionResult, mock: bool) -> tuple[str, str, str, list, str]:
    raw_score = result["doc_score"]
    threshold = result["doc_threshold"]
    score = round(_display_score(raw_score, threshold), 1)
    if raw_score < threshold and score >= 50:
        score = 49.9  # The displayed rounding must stay below the decision mark.
    boundary = result["b_hat"]
    count = len(result["sentences"])
    label = {"Người": "Do người viết", "Lai": "Lai Người–AI", "AI": "Do AI viết"}[result["doc_pred_label"]]
    if boundary == count:
        boundary_text = "**Dự đoán cấp câu (Boundary):** Không phát hiện câu nào chuyển sang AI."
        if result["doc_pred_label"] == "AI":
            boundary_text = ("**Dự đoán cấp câu (Boundary):** Không xác định được điểm chuyển sang AI "
                             "trong văn bản; kết luận cấp văn bản vẫn là AI.")
    elif boundary == 0:
        boundary_text = "**Dự đoán cấp câu (Boundary):** Bắt đầu từ Câu thứ 1 (toàn bộ văn bản)."
    else:
        boundary_text = f"**Dự đoán cấp câu (Boundary):** Bắt đầu chuyển sang AI từ Câu thứ {boundary + 1}."
    if result["doc_pred_label"] == "Người" and boundary < count:
        boundary_text = (
            f"**Dự đoán cấp câu (Boundary):** Boundary đánh dấu khả năng AI từ Câu thứ {boundary + 1}; "
            "Doc kết luận cấp văn bản là do người viết. Hai dự đoán khác nhau."
        )

    highlights = []
    for index, (sentence, probability) in enumerate(zip(result["sentences"], result["sent_probs"])):
        step = min(100, max(0, round(probability * 100)))
        marker = "▶ " if index == boundary and boundary < count else ""
        prefix = f"{marker}Câu {index + 1} · {probability * 100:.1f}% AI theo Boundary: "
        highlights.append((prefix + sentence + " ", f"{step}% AI"))

    status = ("**Kết quả mô phỏng — không phải dự đoán của model đã huấn luyện.**" if mock
              else "Phân tích hoàn tất. Kết luận cấp văn bản và dự đoán cấp câu được hiển thị riêng.")
    bar_color = "#35a36e" if result["doc_pred_label"] == "Người" else "#e24d4b"
    bar = (
        '<div class="score-card" role="img" '
        f'aria-label="Chỉ số nghi ngờ AI quy đổi theo ngưỡng: {score} trên 100; '
        f'doc_score gốc: {raw_score!r}; ngưỡng quyết định: {threshold!r}; '
        'không phải xác suất văn bản do AI viết hoặc tỷ lệ câu AI">'
        f'<strong>{score}/100</strong><span>chỉ số nghi ngờ AI quy đổi theo ngưỡng</span>'
        f'<div class="score-track"><div class="score-fill" style="width:{score}%;background:{bar_color}"></div>'
        '<div class="score-midpoint" title="Mốc 50: ngưỡng quyết định"></div></div>'
        f'<p>doc_score gốc: {raw_score!r} · ngưỡng quyết định: {threshold!r}</p>'
        '<p>50 là ngưỡng quyết định. Chỉ số quy đổi này không phải xác suất văn bản do AI viết '
        'hoặc tỷ lệ câu AI.</p>'
        '</div>'
    )
    return status, bar, f"### Kết luận cấp văn bản: {label}", highlights, boundary_text


def analyze(text: str, mode_label: str, dev_mode: bool):
    """Stream a running status, then render the pipeline's prediction."""
    modes = {MODE_LABELS[mode]: mode for mode in inference_pipeline.available_modes()}
    if dev_mode:
        modes[MOCK_LABEL] = inference_pipeline.MOCK_MODE
    if mode_label not in modes:
        yield _empty_result("**Lỗi:** Chế độ suy luận đã chọn hiện không khả dụng.")
        return

    yield _empty_result("⏳ Đang phân tích văn bản, vui lòng chờ...")
    try:
        result = inference_pipeline.predict(text, modes[mode_label])
    except ValueError as error:
        explanation = " Văn bản quá ngắn không đủ độ tin cậy thống kê." if "ít nhất" in str(error) else ""
        yield _empty_result(f"**Lỗi:** {error}{explanation}")
    except Exception:
        yield _empty_result("**Lỗi:** Không thể hoàn tất suy luận. Vui lòng kiểm tra model của chế độ đã chọn và thử lại.")
    else:
        yield _result_view(result, mode_label == MOCK_LABEL)


def _load_example(name: str):
    return EXAMPLES[name], *_empty_result()


def _clear():
    return "", *_empty_result()


CSS = """
.gradio-container {max-width: 1120px !important; margin: auto;}
.hero {padding: 1.5rem 0 .5rem;}
.hero h1 {font-size: clamp(1.8rem, 4vw, 2.5rem); margin-bottom: .3rem;}
.score-card {padding: 1.2rem 1.35rem; border: 1px solid #dbe4e3; border-radius: 16px; background: #f9fbfa;}
.score-card strong {font-size: 2rem; margin-right: .6rem; color: #193b36;}
.score-card span {color: #52615e;}
.score-track {position: relative; height: 14px; margin-top: .9rem; border-radius: 999px; background: #e7eeec; overflow: hidden;}
.score-fill {height: 100%; border-radius: inherit; transition: width .35s ease;}
.score-midpoint {position: absolute; top: 0; left: 50%; height: 100%; border-left: 2px solid #193b36;}
.warning {position: sticky; top: .6rem; z-index: 20; padding: 1rem 1.2rem; border: 1px solid #e7c985; border-radius: 12px; background: #fff9e8; color: #59421e; box-shadow: 0 4px 12px #4d3f2018;}
"""


def _appearance_kwargs() -> tuple[dict, dict]:
    """Place appearance options where the installed Gradio exposes them."""
    options = {"css": CSS, "theme": gr.themes.Soft()}
    blocks_params = inspect.signature(gr.Blocks).parameters
    launch_params = inspect.signature(gr.Blocks.launch).parameters
    if options.keys() <= blocks_params.keys():
        return options, {}
    if options.keys() <= launch_params.keys():
        return {}, options
    raise RuntimeError("Gradio does not expose css and theme on Blocks or launch")


def _new_blocks(title: str) -> gr.Blocks:
    blocks_kwargs, _ = _appearance_kwargs()
    return gr.Blocks(title=title, **blocks_kwargs)


def build_demo(dev_mode: bool = False) -> gr.Blocks:
    choices = [MODE_LABELS[mode] for mode in inference_pipeline.available_modes()]
    if dev_mode:
        choices.append(MOCK_LABEL)

    with _new_blocks("Phân tích văn bản tiếng Việt") as demo:
        gr.HTML('<div class="hero"><h1>Phân tích văn bản tiếng Việt</h1><p>Ước lượng mức độ có AI và vị trí chuyển giao theo từng câu.</p></div>')
        gr.HTML(f'<div class="warning" role="note">⚠️ {DISCLAIMER}</div>')
        if dev_mode:
            gr.Markdown("**Chế độ development:** Kết quả mô phỏng chỉ dùng để kiểm tra giao diện.")
        if not choices:
            gr.Markdown("**Chưa có chế độ suy luận khả dụng.** Hãy kiểm tra log khởi động và bổ sung checkpoint/model còn thiếu.")

        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label="Văn bản tiếng Việt", placeholder="Dán ít nhất 50 từ và 3 câu hoàn chỉnh vào đây...", lines=11)
                gr.Markdown("**Mẫu thử** · Ba mẫu có nhãn lấy từ `data/sample_debug.jsonl`; Capybara là chủ đề lạ để thử giao diện.")
                example_buttons = []
                with gr.Row():
                    for name in EXAMPLES:
                        button = gr.Button(name, size="sm", variant="secondary")
                        example_buttons.append((name, button))
            with gr.Column(scale=2):
                mode = gr.Dropdown(choices=choices, value=choices[0] if choices else None, label="Chế độ suy luận", interactive=bool(choices))
                with gr.Row():
                    run = gr.Button("Phân tích", variant="primary", interactive=bool(choices))
                    clear = gr.Button("Xóa văn bản")
                status = gr.Markdown()
                score = gr.HTML()
                conclusion = gr.Markdown()
                boundary = gr.Markdown()

        gr.Markdown("### Dự đoán cấp câu (Boundary)\nXanh: thấp · Vàng: trung bình · Đỏ: cao. Màu thể hiện xác suất AI của từng câu, không thay thế kết luận cấp văn bản.")
        highlighted = gr.HighlightedText(label="Dự đoán cấp câu (Boundary)", color_map=COLOR_MAP, show_legend=False, show_inline_category=False, combine_adjacent=False)

        outputs = [status, score, conclusion, highlighted, boundary]
        run.click(partial(analyze, dev_mode=dev_mode), inputs=[text, mode], outputs=outputs, show_progress="full", api_name="analyze")
        clear.click(_clear, outputs=[text, *outputs], queue=False)
        for name, button in example_buttons:
            button.click(partial(_load_example, name), outputs=[text, *outputs], queue=False)

    return demo


def launch_demo(demo: gr.Blocks) -> None:
    _, launch_kwargs = _appearance_kwargs()
    demo.queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=7860,
        share=False, **launch_kwargs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Web Demo phát hiện văn bản tiếng Việt có AI")
    parser.add_argument("--dev", action="store_true", help="Bật predictor mô phỏng để kiểm tra giao diện")
    args = parser.parse_args()
    launch_demo(build_demo(dev_mode=args.dev))


if __name__ == "__main__":
    main()
