from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch

from inference import load_inference_model, predict_image
from post_process import FCOSPostProcessor


WEIGHTS_PATH = Path(__file__).resolve().parent / "checkpoints" / "last_checkpoint.pth"


@lru_cache(maxsize=1)
def get_model(modified_ns, device_name):
    # Cache the model while the configured weight file is unchanged.
    return load_inference_model(WEIGHTS_PATH, torch.device(device_name))


def detect_objects(image, score_threshold):
    if image is None:
        raise gr.Error("Hãy tải ảnh lên trước.")
    if not WEIGHTS_PATH.is_file():
        raise gr.Error(f"Không tìm thấy weight: {WEIGHTS_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(WEIGHTS_PATH.stat().st_mtime_ns, device.type)
    postprocessor = FCOSPostProcessor(score_threshold=score_threshold)
    annotated, detections = predict_image(model, image.convert("RGB"), postprocessor, device)
    return annotated, f"Tìm thấy {len(detections['boxes'])} box"


def create_app():
    with gr.Blocks(title="FCOS - Nhận diện vật thể") as demo:
        gr.Markdown("# FCOS - Nhận diện vật thể\nTải ảnh lên, rồi bấm Nhận diện.")
        with gr.Row():
            image = gr.Image(label="Ảnh đầu vào", type="pil", sources=["upload"])
            result = gr.Image(label="Ảnh kết quả", format="png")
        threshold = gr.Slider(0, 1, value=0.05, step=0.01, label="Ngưỡng điểm tối thiểu")
        run = gr.Button("Nhận diện", variant="primary")
        count = gr.Textbox(label="Số box", interactive=False)
        run.click(detect_objects, inputs=[image, threshold], outputs=[result, count])
    return demo


if __name__ == "__main__":
    create_app().launch(inbrowser=True, server_name="127.0.0.1")
