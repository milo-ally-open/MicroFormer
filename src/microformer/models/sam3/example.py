"""SAM3 local inference examples using Torch-TensorRT."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


# Run from the repository root:
#   HWLOC_COMPONENTS=-gl PYTHONPATH="$PWD/src" python -m microformer.models.sam3.example
# Change EXAMPLE_TO_RUN to select an end-to-end example. No CLI arguments are used.
ROOT = Path(__file__).resolve().parents[4]
MODEL_PATH = ROOT / "checkpoints" / "sam3"
ARTIFACT_DIR = ROOT / "artifacts" / "sam3"
IMAGE_PATH = ROOT / "test1.png"
VIDEO_PATH = ROOT / "test1.mp4"
OUTPUT_DIR = ROOT / "outputs" / "sam3"

EXAMPLE_TO_RUN = "image_text"  # all | image_text | image_point | image_box | video_text | video_point
MAX_VIDEO_FRAMES = 8
SCORE_THRESHOLD = 0.5
MASK_THRESHOLD = 0.5
# Edit these prompts here before selecting/running an example.
TEXT_PROMPT = "thief"  # Used by image_text and video_text.
IMAGE_POINT_PROMPT = [[660, 100]]
IMAGE_POINT_LABELS = [1]  # 1 = foreground, 0 = background.
IMAGE_BOX_PROMPT = [560, 50, 720, 450]  # xyxy pixel coordinates.
VIDEO_POINT_PROMPT = [[480, 140]]
VIDEO_POINT_LABELS = [1]  # 1 = foreground, 0 = background.
TRACK_DISPLAY_LABEL = "thief"  # Overlay label only; point/box prompts do not classify.
AOT_PROGRAMS = {
    "sam3_detector": "sam3_detector.pt2",
    "sam3_tracker_step": "sam3_tracker_step.pt2",
}

backend = None
processor = None
runtime = None


def save_prediction_visualization(
    image: Image.Image, result: dict, name: str, category: str
) -> Path:
    """Save a report image with the original and colored SAM3 masks side by side."""
    source = image.convert("RGB")
    if "high_res_masks" in result:
        masks = processor.restore_tracker_masks(
            result["high_res_masks"],
            result["original_sizes"],
            mask_threshold=MASK_THRESHOLD,
        )[0][:, 0]
        scores = result["object_score_logits"].reshape(-1).sigmoid().detach().cpu().tolist()
        boxes = []
        for mask in masks:
            ys, xs = np.where(mask.detach().cpu().numpy() > 0)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if len(xs) else [0] * 4)
    else:
        masks = result["masks"]
        boxes = result["boxes"]
        scores = result["scores"]

    if isinstance(masks, torch.Tensor):
        masks = masks.detach().cpu().numpy()
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.detach().cpu().tolist()
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().cpu().tolist()
    masks = np.asarray(masks) if len(masks) else np.empty((0, source.height, source.width))
    if masks.ndim == 2:
        masks = masks[None]

    colors = ((255, 80, 80), (60, 190, 255), (255, 190, 45), (100, 220, 120), (200, 110, 255))
    overlay = np.asarray(source, dtype=np.float32).copy()
    for index, raw_mask in enumerate(masks):
        mask = np.asarray(raw_mask).squeeze() > 0
        if mask.shape != (source.height, source.width):
            mask = np.asarray(
                Image.fromarray(mask.astype(np.uint8) * 255).resize(
                    source.size, resample=Image.Resampling.NEAREST
                )
            ) > 0
        color = np.asarray(colors[index % len(colors)], dtype=np.float32)
        overlay[mask] = overlay[mask] * 0.45 + color * 0.55

    prediction = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(prediction)
    font = ImageFont.load_default()
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(round(float(value))) for value in box)
        if x2 <= x1 or y2 <= y1:
            continue
        color = colors[index % len(colors)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, source.width // 320))
        label = f"{category} {float(scores[index]):.2f}" if index < len(scores) else category
        draw.text((x1, y1), label, fill=color, font=font, stroke_width=2, stroke_fill=(0, 0, 0))

    header = 36
    canvas = Image.new("RGB", (source.width * 2, source.height + header), (245, 245, 245))
    canvas.paste(source, (0, header))
    canvas.paste(prediction, (source.width, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 11), "Input image", fill=(35, 35, 35), font=font)
    draw.text((source.width + 12, 11), f"SAM3 TensorRT | {name}", fill=(35, 35, 35), font=font)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"sam3-{name}-{datetime.now():%Y%m%d-%H%M%S-%f}.png"
    canvas.save(path)
    print(f"Saved report image: {path}")
    return path


def image_text_example() -> None:
    """Text prompt: detect and segment matching objects in an image."""
    with Image.open(IMAGE_PATH) as file:
        image = file.convert("RGB").copy()

    prediction = runtime.predict(image=image, text=TEXT_PROMPT)
    result = runtime.postprocess(prediction)
    print(f"Text prompt: {TEXT_PROMPT!r}; instances: {len(result['scores'])}")
    save_prediction_visualization(image, result, "image-text", TEXT_PROMPT)


def image_point_example() -> None:
    """Point prompt: segment the object at the positive point."""
    with Image.open(IMAGE_PATH) as file:
        image = file.convert("RGB").copy()

    result = runtime.predict_tracker_prompt(
        image=image,
        points=IMAGE_POINT_PROMPT,
        point_labels=IMAGE_POINT_LABELS,
    )
    print(f"Point prompt: {IMAGE_POINT_PROMPT}; labels: {IMAGE_POINT_LABELS}")
    save_prediction_visualization(image, result, "image-point", TRACK_DISPLAY_LABEL)


def image_box_example() -> None:
    """Box prompt: segment the object inside an xyxy pixel box."""
    with Image.open(IMAGE_PATH) as file:
        image = file.convert("RGB").copy()

    result = runtime.predict_tracker_prompt(image=image, box=IMAGE_BOX_PROMPT)
    print(f"Box prompt (xyxy pixels): {IMAGE_BOX_PROMPT}")
    save_prediction_visualization(image, result, "image-box", TRACK_DISPLAY_LABEL)


def video_text_example() -> None:
    """Text prompt: detect an object in the first frame and track it in video."""
    from transformers.video_utils import load_video

    frames, _ = load_video(
        str(VIDEO_PATH),
        sample_indices_fn=lambda metadata, **_: np.arange(
            min(MAX_VIDEO_FRAMES, metadata.total_num_frames)
        ),
    )
    frames = [Image.fromarray(np.asarray(frame).astype(np.uint8)).convert("RGB") for frame in frames]
    if not frames:
        raise RuntimeError(f"No frames could be decoded from {VIDEO_PATH}")

    detection = runtime.postprocess(runtime.predict(image=frames[0], text=TEXT_PROMPT))
    print(f"Video text prompt: {TEXT_PROMPT!r}; first-frame detections: {len(detection['scores'])}")
    save_prediction_visualization(frames[0], detection, "video-text-frame-0", TEXT_PROMPT)
    if not len(detection["boxes"]):
        print("No object matched the video prompt.")
        return

    tracked = runtime.predict_tracker_prompt(
        image=frames[0],
        box=detection["boxes"][0].detach().cpu().tolist(),
    )
    state = tracked["tracker_state"]
    for index, frame in enumerate(frames[1:], start=1):
        tracked = runtime.predict_tracker_prompt(image=frame, previous_state=state)
        state = tracked["tracker_state"]
        save_prediction_visualization(frame, tracked, f"video-text-frame-{index}", TEXT_PROMPT)


def video_point_example() -> None:
    """Point prompt: select an object in the first frame and track it through video."""
    from transformers.video_utils import load_video

    frames, _ = load_video(
        str(VIDEO_PATH),
        sample_indices_fn=lambda metadata, **_: np.arange(
            min(MAX_VIDEO_FRAMES, metadata.total_num_frames)
        ),
    )
    frames = [Image.fromarray(np.asarray(frame).astype(np.uint8)).convert("RGB") for frame in frames]
    if not frames:
        raise RuntimeError(f"No frames could be decoded from {VIDEO_PATH}")

    print(f"Video point prompt: {VIDEO_POINT_PROMPT}; labels: {VIDEO_POINT_LABELS}")
    tracked = runtime.predict_tracker_prompt(
        image=frames[0],
        points=VIDEO_POINT_PROMPT,
        point_labels=VIDEO_POINT_LABELS,
    )
    save_prediction_visualization(frames[0], tracked, "video-point-frame-0", TRACK_DISPLAY_LABEL)
    state = tracked["tracker_state"]
    for index, frame in enumerate(frames[1:], start=1):
        tracked = runtime.predict_tracker_prompt(image=frame, previous_state=state)
        state = tracked["tracker_state"]
        save_prediction_visualization(frame, tracked, f"video-point-frame-{index}", TRACK_DISPLAY_LABEL)


def main() -> None:
    global backend, processor, runtime

    if not torch.cuda.is_available():
        raise RuntimeError("SAM3 TensorRT inference requires a CUDA device.")
    if not (MODEL_PATH / "config.json").is_file():
        raise FileNotFoundError(f"Local SAM3 checkpoint not found: {MODEL_PATH}")
    examples = {
        "image_text": image_text_example,
        "image_point": image_point_example,
        "image_box": image_box_example,
        "video_text": video_text_example,
        "video_point": video_point_example,
    }
    if EXAMPLE_TO_RUN != "all" and EXAMPLE_TO_RUN not in examples:
        raise ValueError(f"Unknown EXAMPLE_TO_RUN: {EXAMPLE_TO_RUN}")

    from ...backends.tensorrt import TensorRTBackend
    from .modeling_sam3 import Sam3TensorRTRuntime
    from .processing_sam3 import Sam3ProcessorBundle

    processor = Sam3ProcessorBundle(MODEL_PATH)
    processor.start()
    if EXAMPLE_TO_RUN == "all" or EXAMPLE_TO_RUN == "video_text":
        programs = AOT_PROGRAMS
    elif EXAMPLE_TO_RUN == "image_text":
        programs = {"sam3_detector": AOT_PROGRAMS["sam3_detector"]}
    elif EXAMPLE_TO_RUN in {"image_point", "image_box", "video_point"}:
        programs = {"sam3_tracker_step": AOT_PROGRAMS["sam3_tracker_step"]}

    backend = TensorRTBackend(ARTIFACT_DIR, programs)
    try:
        backend.start()
        runtime = Sam3TensorRTRuntime(
            backend,
            processor,
            score_threshold=SCORE_THRESHOLD,
            mask_threshold=MASK_THRESHOLD,
        )
        selected_examples = examples.items() if EXAMPLE_TO_RUN == "all" else [(EXAMPLE_TO_RUN, examples[EXAMPLE_TO_RUN])]
        for name, example in selected_examples:
            print(f"\n=== Running SAM3 example: {name} ===")
            example()
    finally:
        backend.close()
        processor.close()


if __name__ == "__main__":
    main()
