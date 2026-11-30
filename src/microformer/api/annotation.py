"""SAM3 image and video annotation routes backed by Torch-TensorRT AOT inference."""

from __future__ import annotations

import base64
import json
import math
import tempfile
import uuid
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

router = APIRouter(tags=["Annotation"])
image_perception_router = APIRouter(tags=["Image Perception"])


# Request parsing, validation, serialization, and video-session helpers.


def _image(data: bytes) -> Image.Image:
    try:
        return Image.open(BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Upload must contain a valid image.") from exc


async def _read_upload(upload: UploadFile, request: Request) -> bytes:
    limit = int(request.app.state.max_request_bytes)
    value = await upload.read(limit + 1)
    if len(value) > limit:
        raise HTTPException(status_code=413, detail=f"Upload exceeds the configured {limit}-byte limit.")
    if not value:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return value


def _json_list(raw: str | None, name: str) -> list[Any] | None:
    if raw is None or raw == "":
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"{name} must be a JSON array.") from exc
    if not isinstance(value, list):
        raise HTTPException(status_code=422, detail=f"{name} must be a JSON array.")
    return value


def _finite_coordinate(value: Any, name: str) -> float:
    try:
        coordinate = float(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"{name} coordinates must be finite numbers.") from exc
    if not math.isfinite(coordinate):
        raise HTTPException(status_code=422, detail=f"{name} coordinates must be finite numbers.")
    return coordinate


def _prompt_label(value: Any) -> int:
    try:
        numeric_label = float(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Prompt labels must be 1 (positive) or 0 (negative).") from exc
    if not math.isfinite(numeric_label) or numeric_label not in (0.0, 1.0):
        raise HTTPException(status_code=422, detail="Prompt labels must be 1 (positive) or 0 (negative).")
    return int(numeric_label)


def _threshold(value: float | None, name: str, default: float) -> float:
    """Validate an optional 0..1 threshold and resolve the manifest default."""
    resolved = float(default) if value is None else float(value)
    if not math.isfinite(resolved) or not 0.0 <= resolved <= 1.0:
        raise HTTPException(status_code=422, detail=f"{name} must be between 0 and 1.")
    return resolved


def _boxes_from_prompts(
    *,
    width: int,
    height: int,
    points: list[Any] | None,
    point_labels: list[Any] | None,
    boxes: list[Any] | None,
    box_labels: list[Any] | None,
) -> tuple[list[list[float]], list[int]]:
    result_boxes: list[list[float]] = []
    result_labels: list[int] = []
    if points and len(points) > 2:
        raise HTTPException(status_code=422, detail="At most two points can be combined for one tracker object.")
    if point_labels is not None and len(point_labels) != len(points or []):
        raise HTTPException(status_code=422, detail="point_labels must contain one label per point.")
    if box_labels is not None and len(box_labels) != len(boxes or []):
        raise HTTPException(status_code=422, detail="box_labels must contain one label per box.")
    if boxes:
        for index, value in enumerate(boxes):
            if not isinstance(value, list) or len(value) != 4:
                raise HTTPException(status_code=422, detail="Each box must be [x1, y1, x2, y2].")
            x1, y1, x2, y2 = (
                _finite_coordinate(item, "Box") for item in value
            )
            if x2 <= x1 or y2 <= y1:
                raise HTTPException(status_code=422, detail="Boxes must have positive width and height.")
            clipped_box = [
                max(0.0, min(float(width), x1)),
                max(0.0, min(float(height), y1)),
                max(0.0, min(float(width), x2)),
                max(0.0, min(float(height), y2)),
            ]
            if clipped_box[2] <= clipped_box[0] or clipped_box[3] <= clipped_box[1]:
                raise HTTPException(status_code=422, detail="Boxes must overlap the image after clipping.")
            result_boxes.append(clipped_box)
            result_labels.append(_prompt_label(box_labels[index]) if box_labels is not None else 1)
    if points:
        radius = max(4.0, min(width, height) * 0.01)
        for index, value in enumerate(points):
            if not isinstance(value, list) or len(value) != 2:
                raise HTTPException(status_code=422, detail="Each point must be [x, y].")
            x = max(0.0, min(float(width), _finite_coordinate(value[0], "Point")))
            y = max(0.0, min(float(height), _finite_coordinate(value[1], "Point")))
            result_boxes.append([
                max(0.0, x - radius), max(0.0, y - radius),
                min(float(width), x + radius), min(float(height), y + radius),
            ])
            result_labels.append(_prompt_label(point_labels[index]) if point_labels is not None else 1)
    if any(label not in (0, 1) for label in result_labels):
        raise HTTPException(status_code=422, detail="Prompt labels must be 1 (positive) or 0 (negative).")
    if len(result_boxes) > 32:
        raise HTTPException(status_code=422, detail="At most 32 geometry prompts are supported per image.")
    return result_boxes, result_labels


def _encode_mask(mask: Any) -> dict[str, Any]:
    array = np.asarray(mask, dtype=np.bool_)
    packed = np.packbits(array.reshape(-1), bitorder="little")
    return {
        "encoding": "base64-packbits-little",
        "shape": [int(array.shape[0]), int(array.shape[1])],
        "data": base64.b64encode(packed.tobytes()).decode("ascii"),
    }


def _instances(
    runtime: Any,
    image: Image.Image,
    text: str,
    boxes=None,
    labels=None,
    score_threshold: float | None = None,
    mask_threshold: float | None = None,
    semantic_threshold: float = 0.5,
    include_semantic: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    prompts = [(None, None)] if not boxes else list(zip(boxes, labels or [1] * len(boxes)))
    instances: list[dict[str, Any]] = []
    semantic_masks: list[dict[str, Any]] | None = [] if include_semantic else None
    for prompt_index, (box, label) in enumerate(prompts):
        prediction = runtime.predict(
            image=image,
            text=text,
            input_boxes=None if box is None else [box],
            input_boxes_labels=None if label is None else [label],
        )
        result = runtime.postprocess(
            prediction, score_threshold=score_threshold, mask_threshold=mask_threshold
        )
        if include_semantic:
            if prediction.get("semantic_seg") is None:
                semantic_masks = None
            elif semantic_masks is not None:
                semantic = runtime.processor.postprocess_semantic(prediction, threshold=semantic_threshold)
                semantic_masks.append(
                    {
                        "prompt_index": prompt_index,
                        "mask": _encode_mask(semantic.detach().cpu().numpy()),
                    }
                )
        scores = result["scores"].detach().cpu().tolist()
        output_boxes = result["boxes"].detach().cpu().tolist()
        masks = result["masks"].detach().cpu().numpy()
        instances.extend(
            {
                "score": float(score),
                "box_xyxy": [float(coordinate) for coordinate in output_box],
                "mask": _encode_mask(mask),
            }
            for score, output_box, mask in zip(scores, output_boxes, masks)
        )
    return (instances, semantic_masks) if include_semantic else instances


def _tracker_instances(
    runtime: Any,
    image: Image.Image,
    *,
    points: list[list[float]] | None = None,
    point_labels: list[int] | None = None,
    box: list[float] | None = None,
    previous_state: dict[str, Any] | None = None,
    score_threshold: float | None = None,
    mask_threshold: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prediction = runtime.predict_tracker_prompt(
        image=image,
        points=points,
        point_labels=point_labels,
        box=box,
        previous_state=previous_state,
    )
    restored = runtime.processor.restore_tracker_masks(
        prediction["high_res_masks"],
        prediction["original_sizes"],
        mask_threshold=(
            runtime.tracker_mask_threshold if mask_threshold is None
            else mask_threshold
        ),
    )
    masks = restored[0][:, 0]
    score_logits = prediction["object_score_logits"].reshape(-1)
    threshold = runtime.score_threshold if score_threshold is None else score_threshold
    instances: list[dict[str, Any]] = []
    for index in range(masks.shape[0]):
        score = float(score_logits[index].sigmoid().detach().cpu())
        if score < threshold:
            continue
        mask = masks[index].detach().cpu().numpy().astype(np.bool_)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        instances.append(
            {
                "score": score,
                "box_xyxy": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                "mask": _encode_mask(mask),
            }
        )
    return instances, prediction["tracker_state"]


def _video_frames(data: bytes, suffix: str, max_frames: int) -> tuple[list[Image.Image], list[int]]:
    try:
        from transformers.video_utils import load_video
    except ImportError as exc:
        raise HTTPException(status_code=500, detail="Transformers video utilities are unavailable.") from exc
    path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as handle:
            handle.write(data)
            path = Path(handle.name)
        frames, metadata = load_video(str(path), num_frames=max_frames)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode the uploaded video. Check that PyAV is installed and the file is valid: {exc}",
        ) from exc
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
    frame_list = [Image.fromarray(np.asarray(frame).astype(np.uint8)).convert("RGB") for frame in frames]
    frame_indices = None
    if isinstance(metadata, dict):
        frame_indices = metadata.get("frames_indices")
    else:
        frame_indices = getattr(metadata, "frames_indices", None)
    if frame_indices is None or len(frame_indices) != len(frame_list):
        frame_indices = list(range(len(frame_list)))
    return frame_list, [int(index) for index in frame_indices]


@dataclass
class _VideoSession:
    frames: list[Image.Image]
    source_indices: list[int]
    prompts: dict[int, list[dict[str, Any]]]
    score_threshold: float
    mask_threshold: float
    tracker_states: dict[int, dict[str, Any]] = field(default_factory=dict)
    prompt_object_ids: dict[int, list[int]] = field(default_factory=dict)
    next_object_id: int = 1
    last_frame_index: int | None = None


class _VideoSessionStore:
    def __init__(self) -> None:
        self.sessions: dict[str, _VideoSession] = {}

    @property
    def count(self) -> int:
        return len(self.sessions)

    def get_or_create(self, app: Any) -> "_VideoSessionStore":
        current = getattr(app.state, "sam3_video_sessions", None)
        if current is None:
            current = self
            app.state.sam3_video_sessions = current
        app.state.live_sessions = current.count
        return current


# HTTP routes are grouped below, with image endpoints followed by video endpoints.
# Image annotation routes
@image_perception_router.post("/v1/image/pcs")
async def wevis_image_pcs(
    request: Request,
    image: UploadFile = File(...),
    text: str = Form(...),
    task: str = Form("segmentation"),
    mask_threshold: float = Form(0.5),
    model: str | None = Form(default=None),
) -> dict[str, Any]:
    """Run WeVisOne text-conditioned detection or segmentation in the image API."""
    if model not in {None, request.app.state.model_id}:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model}")
    if not text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty.")
    source = _image(await _read_upload(image, request))
    runtime = request.app.state.runtime
    mask_threshold = _threshold(mask_threshold, "mask_threshold", 0.5)
    try:
        result = await run_in_threadpool(
            runtime.predict,
            source,
            task=task,
            query=text,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Image perception failed.") from exc

    width, height = source.size
    instances = []
    for index, box in enumerate(result.boxes):
        instance: dict[str, Any] = {
            "score": None,
            "box_xyxy": [
                float(box[0] * width),
                float(box[1] * height),
                float(box[2] * width),
                float(box[3] * height),
            ],
            "bbox_xyxy_normalized": [float(value) for value in box],
        }
        if index < len(result.masks):
            mask = np.asarray(result.masks[index]) >= mask_threshold
            instance["mask"] = _encode_mask(mask)
        instances.append(instance)
    return {
        "model": request.app.state.model_id,
        "image_size": {"width": width, "height": height},
        "text": text,
        "parameters": {"task": task, "mask_threshold": mask_threshold},
        "instances": instances,
        "response": result.response,
        "latency_s": result.latency_s,
    }


@router.post("/v1/image/pcs")
async def image_pcs(
    request: Request,
    image: UploadFile = File(...),
    text: str = Form(...),
    boxes: str | None = Form(None, description="Optional JSON array of boxes [x1,y1,x2,y2] in original-image pixels."),
    box_labels: str | None = Form(None, description="Optional JSON array aligned with boxes; 1 positive, 0 negative."),
    score_threshold: float | None = Form(None, description="Detection confidence cutoff in [0, 1]; defaults to model.yml."),
    mask_threshold: float | None = Form(None, description="Instance-mask logit cutoff in [0, 1]; defaults to model.yml."),
    semantic_threshold: float | None = Form(None, description="Semantic-mask probability cutoff in [0, 1]; defaults to model.yml."),
) -> dict[str, Any]:
    if not text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty.")
    source = _image(await _read_upload(image, request))
    runtime = request.app.state.runtime
    raw_boxes = _json_list(boxes, "boxes")
    raw_box_labels = _json_list(box_labels, "box_labels")
    input_boxes, input_box_labels = _boxes_from_prompts(
        width=source.width,
        height=source.height,
        points=None,
        point_labels=None,
        boxes=raw_boxes,
        box_labels=raw_box_labels,
    )
    score_threshold = _threshold(score_threshold, "score_threshold", runtime.score_threshold)
    mask_threshold = _threshold(mask_threshold, "mask_threshold", runtime.mask_threshold)
    semantic_threshold = _threshold(semantic_threshold, "semantic_threshold", runtime.semantic_threshold)
    try:
        instances, semantic_masks = _instances(
            runtime, source, text,
            boxes=input_boxes or None,
            labels=input_box_labels or None,
            score_threshold=score_threshold,
            mask_threshold=mask_threshold,
            semantic_threshold=semantic_threshold,
            include_semantic=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SAM3 TensorRT image inference failed: {exc}") from exc
    return {
        "model": request.app.state.model_id,
        "image_size": {"width": source.width, "height": source.height},
        "text": text,
        "parameters": {
            "score_threshold": score_threshold,
            "mask_threshold": mask_threshold,
            "semantic_threshold": semantic_threshold,
        },
        "instances": instances,
        "semantic_masks": semantic_masks,
        "semantic_segmentation_available": semantic_masks is not None,
    }


@router.post("/v1/image/pcs/batch")
async def image_pcs_batch(
    request: Request,
    images: list[UploadFile] = File(...),
    texts: str = Form(...),
    boxes: str | None = Form(None, description="Optional JSON array: one box-list per image, each box [x1,y1,x2,y2]."),
    box_labels: str | None = Form(None, description="Optional JSON array of per-image box labels (1 positive, 0 negative)."),
    score_threshold: float | None = Form(None, description="Detection confidence cutoff in [0, 1]; defaults to model.yml."),
    mask_threshold: float | None = Form(None, description="Instance-mask logit cutoff in [0, 1]; defaults to model.yml."),
    semantic_threshold: float | None = Form(None, description="Semantic-mask probability cutoff in [0, 1]; defaults to model.yml."),
) -> dict[str, Any]:
    prompts = _json_list(texts, "texts")
    if not 1 <= len(images) <= 8:
        raise HTTPException(status_code=422, detail="Batch requests support between one and eight images.")
    if prompts is None or len(prompts) != len(images) or any(not isinstance(text, str) or not text.strip() for text in prompts):
        raise HTTPException(status_code=422, detail="texts must be a JSON array with one non-empty prompt per image.")
    raw_box_groups = _json_list(boxes, "boxes")
    raw_label_groups = _json_list(box_labels, "box_labels")
    if raw_box_groups is not None and len(raw_box_groups) != len(images):
        raise HTTPException(status_code=422, detail="boxes must contain one box-list per image.")
    if raw_label_groups is not None and len(raw_label_groups) != len(images):
        raise HTTPException(status_code=422, detail="box_labels must contain one label-list per image.")
    if raw_box_groups is not None and any(not isinstance(group, list) for group in raw_box_groups):
        raise HTTPException(status_code=422, detail="Each boxes item must be a JSON array of boxes.")
    if raw_label_groups is not None and any(not isinstance(group, list) for group in raw_label_groups):
        raise HTTPException(status_code=422, detail="Each box_labels item must be a JSON array of labels.")
    runtime = request.app.state.runtime
    score_threshold = _threshold(score_threshold, "score_threshold", runtime.score_threshold)
    mask_threshold = _threshold(mask_threshold, "mask_threshold", runtime.mask_threshold)
    semantic_threshold = _threshold(semantic_threshold, "semantic_threshold", runtime.semantic_threshold)
    results = []
    try:
        for index, (upload, text) in enumerate(zip(images, prompts)):
            source = _image(await _read_upload(upload, request))
            group_boxes = raw_box_groups[index] if raw_box_groups is not None else None
            group_labels = raw_label_groups[index] if raw_label_groups is not None else None
            input_boxes, input_labels = _boxes_from_prompts(
                width=source.width,
                height=source.height,
                points=None,
                point_labels=None,
                boxes=group_boxes,
                box_labels=group_labels,
            )
            instances, semantic_masks = _instances(
                runtime,
                source,
                text,
                boxes=input_boxes or None,
                labels=input_labels or None,
                score_threshold=score_threshold,
                mask_threshold=mask_threshold,
                semantic_threshold=semantic_threshold,
                include_semantic=True,
            )
            results.append(
                {
                    "image_size": {"width": source.width, "height": source.height},
                    "text": text,
                    "parameters": {
                        "score_threshold": score_threshold,
                        "mask_threshold": mask_threshold,
                        "semantic_threshold": semantic_threshold,
                    },
                    "instances": instances,
                    "semantic_masks": semantic_masks,
                    "semantic_segmentation_available": semantic_masks is not None,
                }
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SAM3 TensorRT batch image inference failed: {exc}") from exc
    return {
        "model": request.app.state.model_id,
        "parameters": {
            "score_threshold": score_threshold,
            "mask_threshold": mask_threshold,
            "semantic_threshold": semantic_threshold,
        },
        "results": results,
    }


@router.post("/v1/image/pvs")
async def image_pvs(
    request: Request,
    image: UploadFile = File(...),
    points: str | None = Form(None, description="JSON array of original-image pixel coordinates [x,y]."),
    point_labels: str | None = Form(None, description="JSON array aligned with points; 1 positive, 0 negative."),
    boxes: str | None = Form(None, description="JSON array of original-image pixel boxes [x1,y1,x2,y2]."),
    box_labels: str | None = Form(None, description="JSON array aligned with boxes; 1 positive, 0 negative."),
    score_threshold: float | None = Form(None, description="Tracker object-confidence cutoff in [0, 1]; defaults to model.yml."),
    mask_threshold: float | None = Form(None, description="Tracker mask-logit cutoff in [0, 1]; defaults to runtime.tracker_mask_threshold."),
) -> dict[str, Any]:
    source = _image(await _read_upload(image, request))
    raw_points = _json_list(points, "points")
    raw_point_labels = _json_list(point_labels, "point_labels")
    raw_boxes = _json_list(boxes, "boxes")
    raw_box_labels = _json_list(box_labels, "box_labels")
    _boxes_from_prompts(
        width=source.width,
        height=source.height,
        points=raw_points,
        point_labels=raw_point_labels,
        boxes=raw_boxes,
        box_labels=raw_box_labels,
    )
    if not raw_points and not raw_boxes:
        raise HTTPException(status_code=422, detail="Provide at least one point or box prompt.")
    runtime = request.app.state.runtime
    score_threshold = _threshold(score_threshold, "score_threshold", runtime.score_threshold)
    mask_threshold = _threshold(mask_threshold, "mask_threshold", runtime.tracker_mask_threshold)
    try:
        instances = []
        if raw_points:
            point_coords = [
                [
                    max(0.0, min(float(source.width), float(value[0]))),
                    max(0.0, min(float(source.height), float(value[1]))),
                ]
                for value in raw_points
            ]
            labels = [int(value) for value in raw_point_labels] if raw_point_labels is not None else [1] * len(point_coords)
            predicted, _ = _tracker_instances(
                runtime,
                source,
                points=point_coords,
                point_labels=labels,
                score_threshold=score_threshold,
                mask_threshold=mask_threshold,
            )
            instances.extend(predicted)
        for index, value in enumerate(raw_boxes or []):
            label = int(raw_box_labels[index]) if raw_box_labels and index < len(raw_box_labels) else 1
            box = [
                max(0.0, min(float(source.width), float(value[0]))),
                max(0.0, min(float(source.height), float(value[1]))),
                max(0.0, min(float(source.width), float(value[2]))),
                max(0.0, min(float(source.height), float(value[3]))),
            ]
            if label == 0:
                point = [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]]
                predicted, _ = _tracker_instances(
                    runtime,
                    source,
                    points=point,
                    point_labels=[0],
                    score_threshold=score_threshold,
                    mask_threshold=mask_threshold,
                )
                instances.extend(predicted)
            else:
                predicted, _ = _tracker_instances(
                    runtime,
                    source,
                    box=box,
                    score_threshold=score_threshold,
                    mask_threshold=mask_threshold,
                )
                instances.extend(predicted)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SAM3 TensorRT tracker segmentation failed: {exc}") from exc
    return {
        "model": request.app.state.model_id,
        "image_size": {"width": source.width, "height": source.height},
        "prompt_points_xy": raw_points or [],
        "prompt_boxes_xyxy": raw_boxes or [],
        "parameters": {"score_threshold": score_threshold, "mask_threshold": mask_threshold},
        "instances": instances,
    }


# Video annotation routes
@router.post("/v1/video/pcs")
async def video_pcs(
    request: Request,
    video: UploadFile = File(...),
    text: str = Form(...),
    max_frames: int = Form(50, description="Number of uniformly sampled frames; capped by runtime.max_video_frames."),
    score_threshold: float | None = Form(None, description="Detection/tracker confidence cutoff in [0, 1]; defaults to model.yml."),
    mask_threshold: float | None = Form(None, description="Initial detector mask-logit cutoff in [0, 1]; defaults to model.yml."),
    tracker_mask_threshold: float | None = Form(None, description="Tracked mask-logit cutoff in [0, 1]; defaults to model.yml."),
) -> dict[str, Any]:
    if not text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty.")
    configured_max = int(request.app.state.max_video_frames)
    if max_frames < 1 or max_frames > configured_max:
        raise HTTPException(status_code=422, detail=f"max_frames must be within 1..{configured_max}.")
    runtime = request.app.state.runtime
    score_threshold = _threshold(score_threshold, "score_threshold", runtime.score_threshold)
    mask_threshold = _threshold(mask_threshold, "mask_threshold", runtime.mask_threshold)
    tracker_mask_threshold = _threshold(
        tracker_mask_threshold, "tracker_mask_threshold", runtime.tracker_mask_threshold
    )
    data = await _read_upload(video, request)
    frames, source_indices = _video_frames(data, Path(video.filename or "video.mp4").suffix, max_frames)
    if not frames:
        raise HTTPException(status_code=400, detail="The uploaded video contains no decodable frames.")
    all_frames: list[dict[str, Any]] = []
    try:
        detections = _instances(
            runtime, frames[0], text,
            score_threshold=score_threshold,
            mask_threshold=mask_threshold,
        )
        states: dict[int, dict[str, Any]] = {}
        initial_objects: list[dict[str, Any]] = []
        for object_id, detection in enumerate(detections, start=1):
            instances, state = _tracker_instances(
                runtime,
                frames[0],
                box=detection["box_xyxy"],
                score_threshold=score_threshold,
                mask_threshold=tracker_mask_threshold,
            )
            states[object_id] = state
            if instances:
                instance = instances[0]
                instance["object_id"] = object_id
                initial_objects.append(instance)
        all_frames.append({"frame_index": source_indices[0], "instances": initial_objects})
        for image, source_index in zip(frames[1:], source_indices[1:]):
            frame_objects: list[dict[str, Any]] = []
            for object_id, state in list(states.items()):
                instances, updated_state = _tracker_instances(
                    runtime,
                    image,
                    previous_state=state,
                    score_threshold=score_threshold,
                    mask_threshold=tracker_mask_threshold,
                )
                states[object_id] = updated_state
                if instances:
                    instance = instances[0]
                    instance["object_id"] = object_id
                    frame_objects.append(instance)
            all_frames.append({"frame_index": source_index, "instances": frame_objects})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SAM3 TensorRT video detection failed: {exc}") from exc
    return {
        "model": request.app.state.model_id,
        "text": text,
        "score_threshold": score_threshold,
        "parameters": {
            "max_frames": max_frames,
            "score_threshold": score_threshold,
            "mask_threshold": mask_threshold,
            "tracker_mask_threshold": tracker_mask_threshold,
        },
        "sampled_frames": len(frames),
        "tracking": "SAM3 tracker temporal-memory TensorRT step initialized by first-frame text detections",
        "frames": all_frames,
    }


@router.post("/v1/video/pvs/sessions", status_code=201)
async def create_video_session(
    request: Request,
    video: UploadFile = File(...),
    max_frames: int = Form(50, description="Number of uniformly sampled frames; capped by runtime.max_video_frames."),
    score_threshold: float | None = Form(None, description="Tracker object-confidence cutoff in [0, 1]; defaults to model.yml."),
    mask_threshold: float | None = Form(None, description="Tracker mask-logit cutoff in [0, 1]; defaults to model.yml."),
) -> dict[str, Any]:
    configured_max = int(request.app.state.max_video_frames)
    if max_frames < 1 or max_frames > configured_max:
        raise HTTPException(status_code=422, detail=f"max_frames must be within 1..{configured_max}.")
    runtime = request.app.state.runtime
    score_threshold = _threshold(score_threshold, "score_threshold", runtime.score_threshold)
    mask_threshold = _threshold(mask_threshold, "mask_threshold", runtime.tracker_mask_threshold)
    data = await _read_upload(video, request)
    frames, source_indices = _video_frames(data, Path(video.filename or "video.mp4").suffix, max_frames)
    if not frames:
        raise HTTPException(status_code=400, detail="The uploaded video contains no decodable frames.")
    store = _VideoSessionStore().get_or_create(request.app)
    if store.count >= 2:
        raise HTTPException(status_code=429, detail="At most two video sessions can be active per process.")
    session_id = uuid.uuid4().hex
    store.sessions[session_id] = _VideoSession(
        frames, source_indices, {}, score_threshold=score_threshold, mask_threshold=mask_threshold
    )
    request.app.state.live_sessions = store.count
    return {
        "session_id": session_id,
        "sampled_frames": len(frames),
        "source_frame_indices": source_indices,
        "image_size": {"width": frames[0].width, "height": frames[0].height},
        "parameters": {
            "max_frames": max_frames,
            "score_threshold": score_threshold,
            "mask_threshold": mask_threshold,
        },
    }


@router.post("/v1/video/pvs/sessions/{session_id}/prompts")
async def set_video_prompt(
    session_id: str,
    request: Request,
    frame_index: int = Form(...),
    points: str | None = Form(None, description="JSON array of original-image pixel coordinates [x,y]."),
    point_labels: str | None = Form(None, description="JSON array aligned with points; 1 positive, 0 negative."),
    boxes: str | None = Form(None, description="JSON array of original-image pixel boxes [x1,y1,x2,y2]."),
    box_labels: str | None = Form(None, description="JSON array aligned with boxes; 1 positive, 0 negative."),
) -> dict[str, Any]:
    store = getattr(request.app.state, "sam3_video_sessions", None)
    session = store.sessions.get(session_id) if store else None
    if session is None:
        raise HTTPException(status_code=404, detail="Video session was not found.")
    if not 0 <= frame_index < len(session.frames):
        raise HTTPException(status_code=422, detail="frame_index is outside this session.")
    image = session.frames[frame_index]
    points = _json_list(points, "points")
    point_labels = _json_list(point_labels, "point_labels")
    boxes = _json_list(boxes, "boxes")
    box_labels = _json_list(box_labels, "box_labels")
    prompt_boxes, prompt_labels = _boxes_from_prompts(
        width=image.width,
        height=image.height,
        points=points,
        point_labels=point_labels,
        boxes=boxes,
        box_labels=box_labels,
    )
    if not prompt_boxes:
        raise HTTPException(status_code=422, detail="Provide at least one point or box prompt.")
    prompt_items: list[dict[str, Any]] = []
    if points:
        point_coords = [
            [
                max(0.0, min(float(image.width), float(value[0]))),
                max(0.0, min(float(image.height), float(value[1]))),
            ]
            for value in points
        ]
        labels = [int(value) for value in point_labels] if point_labels is not None else [1] * len(point_coords)
        prompt_items.append({"points": point_coords, "point_labels": labels})
    for index, value in enumerate(boxes or []):
        label = int(box_labels[index]) if box_labels and index < len(box_labels) else 1
        x1, y1, x2, y2 = (float(item) for item in value)
        box = [
            max(0.0, min(float(image.width), x1)),
            max(0.0, min(float(image.height), y1)),
            max(0.0, min(float(image.width), x2)),
            max(0.0, min(float(image.height), y2)),
        ]
        if label == 0:
            prompt_items.append(
                {
                    "points": [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]],
                    "point_labels": [0],
                }
            )
        else:
            prompt_items.append({"box": box, "label": label})
    session.prompts[frame_index] = prompt_items
    return {
        "session_id": session_id,
        "frame_index": frame_index,
        "prompt_points_xy": points or [],
        "prompt_boxes_xyxy": boxes or [],
    }


@router.post("/v1/video/pvs/sessions/{session_id}/propagate")
async def propagate_video_session(
    session_id: str,
    request: Request,
    start_frame: int = Form(0),
    end_frame: int | None = Form(None),
    score_threshold: float | None = Form(None, description="Optional tracker confidence override for this propagation call."),
    mask_threshold: float | None = Form(None, description="Optional tracker mask-logit override for this propagation call."),
):
    store = getattr(request.app.state, "sam3_video_sessions", None)
    session = store.sessions.get(session_id) if store else None
    if session is None:
        raise HTTPException(status_code=404, detail="Video session was not found.")
    end = len(session.frames) - 1 if end_frame is None else end_frame
    if start_frame < 0 or end < start_frame or end >= len(session.frames):
        raise HTTPException(status_code=422, detail="Requested propagation range is invalid.")
    prompt_indices = sorted(index for index in session.prompts if index <= end)
    sequential = session.last_frame_index is not None and start_frame == session.last_frame_index + 1
    if not prompt_indices and not (sequential and session.tracker_states):
        raise HTTPException(status_code=409, detail="Add a point or box prompt before propagation.")
    runtime = request.app.state.runtime
    score_threshold = _threshold(
        score_threshold, "score_threshold", session.score_threshold
    )
    mask_threshold = _threshold(mask_threshold, "mask_threshold", session.mask_threshold)
    outputs = []
    try:
        if sequential:
            first_frame = start_frame
        else:
            applicable_prompts = [index for index in prompt_indices if index <= start_frame]
            first_frame = min(applicable_prompts or prompt_indices)
            session.tracker_states.clear()
        for index in range(first_frame, end + 1):
            objects = []
            prompted_object_ids: set[int] = set()
            if index in session.prompts:
                prompt_items = session.prompts[index]
                object_ids = session.prompt_object_ids.setdefault(index, [])
                if len(object_ids) > len(prompt_items):
                    del object_ids[len(prompt_items):]
                for prompt_index, prompt in enumerate(prompt_items):
                    if prompt_index == len(object_ids):
                        object_ids.append(session.next_object_id)
                        session.next_object_id += 1
                    object_id = object_ids[prompt_index]
                    prompted_object_ids.add(object_id)
                    instances, state = _tracker_instances(
                        runtime,
                        session.frames[index],
                        points=prompt.get("points"),
                        point_labels=prompt.get("point_labels"),
                        box=prompt.get("box"),
                        previous_state=session.tracker_states.get(object_id),
                        score_threshold=score_threshold,
                        mask_threshold=mask_threshold,
                    )
                    session.tracker_states[object_id] = state
                    if instances:
                        instance = instances[0]
                        instance["object_id"] = object_id
                        objects.append(instance)
            for object_id, state in list(session.tracker_states.items()):
                if object_id in prompted_object_ids:
                    continue
                instances, updated_state = _tracker_instances(
                    runtime,
                    session.frames[index],
                    previous_state=state,
                    score_threshold=score_threshold,
                    mask_threshold=mask_threshold,
                )
                session.tracker_states[object_id] = updated_state
                if instances:
                    instance = instances[0]
                    instance["object_id"] = object_id
                    objects.append(instance)
            session.last_frame_index = index
            if index >= start_frame:
                outputs.append({"frame_index": session.source_indices[index], "objects": objects})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SAM3 TensorRT video prompt propagation failed: {exc}") from exc
    return {
        "session_id": session_id,
        "tracking": "SAM3 tracker temporal-memory TensorRT step with Python session state",
        "parameters": {
            "start_frame": start_frame,
            "end_frame": end,
            "score_threshold": score_threshold,
            "mask_threshold": mask_threshold,
        },
        "frames": outputs,
    }


@router.delete("/v1/video/pvs/sessions/{session_id}", status_code=204)
async def delete_video_session(session_id: str, request: Request) -> None:
    store = getattr(request.app.state, "sam3_video_sessions", None)
    if store is None or session_id not in store.sessions:
        raise HTTPException(status_code=404, detail="Video session was not found.")
    del store.sessions[session_id]
    request.app.state.live_sessions = store.count
