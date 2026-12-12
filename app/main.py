"""Vietnamese Gradio demo for the TV6 inference contract.

Run ``python -m app.main --dev`` to enable the explicit mock predictor.
Real modes appear only after their predictors have been registered.
"""

from __future__ import annotations

import argparse
import json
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


def _empty_result(message: str = "") -> tuple[str, str, str, list, str]:
    return message, "", "", [], ""


def _result_view(result: inference_pipeline.PredictionResult, mock: bool) -> tuple[str, str, str, list, str]:
    score = round(result["doc_score"] * 100, 1)
    boundary = result["b_hat"]
    count = len(result["sentences"])
    label = {"Người": "Do người viết", "Lai": "Lai Người–AI", "AI": "Do AI viết"}[result["doc_pred_label"]]
    if boundary == count:
        boundary_text = "**Ranh giới ước lượng:** Không phát hiện câu nào chuyển sang AI."
    elif boundary == 0:
        boundary_text = "**Ranh giới ước lượng:** Bắt đầu từ Câu thứ 1 (toàn bộ văn bản)."
    else:
        boundary_text = f"**Ranh giới ước lượng:** Bắt đầu chuyển sang AI từ Câu thứ {boundary + 1}."

    highlights = []
    for index, (sentence, probability) in enumerate(zip(result["sentences"], result["sent_probs"])):
        step = min(100, max(0, round(probability * 100)))
        marker = "▶ " if index == boundary and boundary < count else ""
        prefix = f"{marker}Câu {index + 1} · {probability * 100:.1f}% AI: "
        highlights.append((prefix + sentence + " ", f"{step}% AI"))

    status = "**Kết quả mô phỏng — không phải dự đoán của model đã huấn luyện.**" if mock else "Phân tích hoàn tất."
    bar = (
        '<div class="score-card" role="img" '
        f'aria-label="Mức nghi ngờ có AI: {score}%">'
        f'<strong>{score}%</strong><span>mức nghi ngờ có AI</span>'
        f'<div class="score-track"><div class="score-fill" style="width:{score}%;background:{_color(score / 100)}"></div></div>'
        '</div>'
    )
    return status, bar, f"### {label}", highlights, boundary_text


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
.score-track {height: 14px; margin-top: .9rem; border-radius: 999px; background: #e7eeec; overflow: hidden;}
.score-fill {height: 100%; border-radius: inherit; transition: width .35s ease;}
.warning {position: sticky; top: .6rem; z-index: 20; padding: 1rem 1.2rem; border: 1px solid #e7c985; border-radius: 12px; background: #fff9e8; color: #59421e; box-shadow: 0 4px 12px #4d3f2018;}
"""


def build_demo(dev_mode: bool = False) -> gr.Blocks:
    choices = [MODE_LABELS[mode] for mode in inference_pipeline.available_modes()]
    if dev_mode:
        choices.append(MOCK_LABEL)

    with gr.Blocks(title="Phân tích văn bản tiếng Việt") as demo:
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

        gr.Markdown("### Mức nghi ngờ theo từng câu\nXanh: thấp · Vàng: trung bình · Đỏ: cao. Màu thể hiện xác suất AI do pipeline trả về.")
        highlighted = gr.HighlightedText(label="Văn bản đã phân tích", color_map=COLOR_MAP, show_legend=False, show_inline_category=False, combine_adjacent=False)

        outputs = [status, score, conclusion, highlighted, boundary]
        run.click(partial(analyze, dev_mode=dev_mode), inputs=[text, mode], outputs=outputs, show_progress="full", api_name="analyze")
        clear.click(_clear, outputs=[text, *outputs], queue=False)
        for name, button in example_buttons:
            button.click(partial(_load_example, name), outputs=[text, *outputs], queue=False)

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Web Demo phát hiện văn bản tiếng Việt có AI")
    parser.add_argument("--dev", action="store_true", help="Bật predictor mô phỏng để kiểm tra giao diện")
    args = parser.parse_args()
    build_demo(dev_mode=args.dev).queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=7860,
        share=False, css=CSS, theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
