import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

import config
from data.transforms import get_transform
from models.fcos import FCOS
from post_process import FCOSPostProcessor
from utils import batch_images


def load_inference_model(weights_path, device):
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    # A resume checkpoint wraps model weights with optimizer and training state.
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model = FCOS(pretrained_backbone=False)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def draw_detections(image, detections):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    boxes = detections["boxes"].detach().cpu().tolist()
    scores = detections["scores"].detach().cpu().tolist()
    labels = detections["labels"].detach().cpu().tolist()

    for box, score, label in zip(boxes, scores, labels):
        if not 1 <= label <= len(config.VOC_CLASSES):
            raise ValueError(f"Unknown VOC class label: {label}")
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
        caption = f"{config.VOC_CLASSES[label - 1]} {score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), caption)
        text_height = bottom - top
        text_y = max(0, y1 - text_height - 4)
        draw.rectangle((x1, text_y, x1 + right - left + 6, text_y + text_height + 4), fill="red")
        draw.text((x1 + 3, text_y + 2 - top), caption, fill="white")

    return annotated


@torch.inference_mode()
def predict_image(model, image, postprocessor, device):
    # Evaluation uses deterministic resize (when configured), tensor conversion and normalization.
    original_size = (image.height, image.width)
    image_tensor, _ = get_transform(augmentation=False)(image, None)
    images, image_sizes = batch_images([image_tensor])
    predictions, _ = model(images.to(device))
    detections = postprocessor(predictions, image_sizes, original_sizes=[original_size])[0]
    return draw_detections(image, detections), detections


def run_inference(weights_path, image_path, output_path, *, device=None, score_threshold=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    model = load_inference_model(weights_path, device)
    postprocessor = FCOSPostProcessor(score_threshold=score_threshold)
    annotated, detections = predict_image(model, image, postprocessor, device)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(output_path)
    return annotated, detections


def main():
    parser = argparse.ArgumentParser(description="Run FCOS inference on one image.")
    parser.add_argument("--weights", required=True, help="VOC weight file or resume checkpoint")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--output", required=True, help="Annotated output image path")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--score-threshold", type=float, default=None)
    args = parser.parse_args()
    _, detections = run_inference(
        args.weights, args.image, args.output,
        device=args.device, score_threshold=args.score_threshold,
    )
    print(f"Saved {len(detections['boxes'])} detections to {args.output}")


if __name__ == "__main__":
    main()
