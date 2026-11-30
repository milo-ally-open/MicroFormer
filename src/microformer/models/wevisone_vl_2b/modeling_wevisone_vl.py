"""WeVisOne-VL inference orchestration across its configured runtimes."""

from __future__ import annotations

import gc
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .configuration_wevisone_vl import ARCHITECTURE_VERSION, WeVisOneConfig
from .feature_bridge import (
    LastHiddenCapture,
    VisualFeatureCapture,
    extract_t_seg,
    per_sample_premerge_feature_maps,
)
from .prompts import build_prompt
from .processing_wevisone_vl import WeVisOneInputs, WeVisOneProcessor


_BOX_RE = re.compile(r"<box>(.*?)(?:</box>|$)", re.DOTALL | re.IGNORECASE)
_COORD_RE = re.compile(r"<(\d{1,4})>")
_OBJ_RE = re.compile(r"<OBJ>", re.IGNORECASE)


@dataclass
class WeVisOneResult:
    """Structured result from one local WeVisOne image request."""

    response: str
    prompt: str
    boxes: list[list[float]] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)
    latency_s: float = 0.0


def parse_seg_boxes(text: str) -> list[list[float]]:
    """Extract normalized XYXY boxes paired with generated ``<OBJ>`` tokens."""
    text = (text or "").split("<|im_end|>", 1)[0]
    boxes: list[list[float]] = []
    for body in _BOX_RE.findall(text):
        for prefix in _OBJ_RE.split(body)[:-1]:
            numbers = [int(value) for value in _COORD_RE.findall(prefix)]
            if len(numbers) < 4:
                continue
            x1, y1, x2, y2 = numbers[-4:]
            if all(0 <= value <= 1000 for value in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1:
                boxes.append([x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0])
    return boxes


def parse_boxes(text: str) -> list[list[float]]:
    """Extract all valid normalized XYXY boxes from structured model output."""
    text = (text or "").split("<|im_end|>", 1)[0]
    boxes: list[list[float]] = []
    for body in _BOX_RE.findall(text):
        values = [int(value) for value in _COORD_RE.findall(body)]
        for start in range(0, len(values) - 3, 4):
            x1, y1, x2, y2 = values[start : start + 4]
            if all(0 <= value <= 1000 for value in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1:
                boxes.append([x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0])
    return boxes


class WeVisOneTensorRTRuntime:
    """Run Qwen generation, official feature capture, and the AOT pixel decoder.

    TensorRT-LLM owns autoregressive generation. A Transformers teacher-forced
    pass on the configured feature device recovers the official intermediate
    tensors; the named Torch-TensorRT program then produces the pixel output.
    Keeping the feature pass on CPU avoids placing a second 2B model on a small
    serving GPU while retaining the same released weights and forward path.
    """

    def __init__(
        self,
        *,
        backends: Mapping[str, Any],
        processor: WeVisOneProcessor,
        model_path: str | Path,
        runtime_options: Mapping[str, Any] | None = None,
    ) -> None:
        self.backends = dict(backends)
        try:
            self.vlm_backend = self.backends["vlm"]
            self.decoder_backend = self.backends["pixel_decoder"]
        except KeyError as exc:
            raise ValueError("WeVisOne requires backends named 'vlm' and 'pixel_decoder'.") from exc
        self.processor = processor
        self.model_path = Path(model_path).expanduser().resolve()
        self.options = dict(runtime_options or {})
        self.feature_device = str(self.options.get("feature_device", "cpu"))
        self.feature_dtype_name = str(self.options.get("feature_dtype", "bfloat16"))
        self.feature_threads = int(self.options.get("feature_threads", 4))
        self.decoder_program = str(self.options.get("decoder_program", "mask_decoder"))
        self.max_new_tokens = int(self.options.get("max_new_tokens", 512))
        self.generation_options = dict(self.options.get("generation", {}))
        self._feature_model: Any | None = None
        self._feature_lock = Lock()
        self._torch: Any | None = None
        self.config: WeVisOneConfig | None = None
        self.seg_token_id: int | None = None
        self.spatial_merge_size = 2
        self.feature_grid = int(self.options.get("feature_grid", 28))
        self.max_objects = int(self.options.get("max_objects", 4))
        self._started = False

    @property
    def is_started(self) -> bool:
        return self._started

    def start(self) -> None:
        if self._started:
            return
        sidecar_path = self.model_path / "mask_decoder.pt"
        if not sidecar_path.is_file():
            raise FileNotFoundError(f"WeVisOne decoder weights are missing: {sidecar_path}")
        if self.processor.processor is None:
            raise RuntimeError("Start WeVisOneProcessor before starting its inference runtime.")
        import torch

        sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=True)
        if not isinstance(sidecar, dict) or not isinstance(sidecar.get("state_dict"), dict):
            raise ValueError(f"Invalid WeVisOne decoder checkpoint: {sidecar_path}")
        self.config = WeVisOneConfig.from_dict(sidecar.get("cfg"))
        if self.config.architecture_version != ARCHITECTURE_VERSION:
            raise RuntimeError(
                f"Unsupported decoder architecture version: {self.config.architecture_version!r}."
            )
        token_id = self.processor.tokenizer.convert_tokens_to_ids("<OBJ>")
        if token_id is None or int(token_id) < 0:
            raise RuntimeError("The local WeVisOne tokenizer does not contain the <OBJ> token.")
        saved_token_id = sidecar.get("seg_token_id")
        if saved_token_id is not None and int(saved_token_id) != int(token_id):
            raise RuntimeError(
                f"<OBJ> token mismatch: tokenizer={int(token_id)}, sidecar={int(saved_token_id)}"
            )
        model_config = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
        vision_config = model_config["vision_config"]
        text_config = model_config["text_config"]
        self.seg_token_id = int(token_id)
        self.spatial_merge_size = int(vision_config["spatial_merge_size"])
        if self.feature_grid < 1:
            raise ValueError("runtime.feature_grid must be a positive integer.")
        if self.max_objects < 1:
            raise ValueError("runtime.max_objects must be a positive integer.")
        if self.feature_threads < 1:
            raise ValueError("runtime.feature_threads must be a positive integer.")
        torch.set_num_threads(self.feature_threads)
        torch.device(self.feature_device)
        self._torch = torch
        self._started = True

    def close(self) -> None:
        self._release_feature_model()
        self.config = None
        self.seg_token_id = None
        self._started = False

    def predict(
        self,
        image: Image.Image,
        *,
        task: str = "freeform",
        query: str | list[str] = "",
        prompt: str | None = None,
        max_new_tokens: int | None = None,
        **sampling_options: Any,
    ) -> WeVisOneResult:
        if not self._started:
            raise RuntimeError("WeVisOne runtime has not been started.")
        started = time.perf_counter()
        actual_prompt = prompt or build_prompt(task, query, image_size=image.size)
        inputs = self.processor.prepare_task(image, task=task, query=query, prompt=prompt)
        options = dict(self.generation_options)
        options.update(sampling_options)
        options.setdefault("max_new_tokens", self.max_new_tokens if max_new_tokens is None else max_new_tokens)
        options.setdefault("temperature", 0.0)
        options.setdefault("top_p", 0.8)
        options.setdefault("top_k", 20)
        options.setdefault("repetition_penalty", 1.0)
        options.setdefault("skip_special_tokens", False)
        options.setdefault("stop", ["<|im_end|>"])
        result = self.vlm_backend.generate(inputs.generation_input, options)
        response = result.text.split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0].strip()
        boxes = parse_boxes(response)
        masks: list[np.ndarray] = []

        if task in {"segmentation", "matting"}:
            boxes = parse_seg_boxes(response)
            if boxes:
                if len(boxes) > self.max_objects:
                    raise ValueError(
                        f"The compiled pixel decoder supports at most {self.max_objects} objects; "
                        f"received {len(boxes)}."
                    )
                masks = self._decode_masks(inputs, response, boxes)

        return WeVisOneResult(
            response=response,
            prompt=actual_prompt,
            boxes=boxes,
            masks=masks,
            latency_s=time.perf_counter() - started,
        )

    def _decode_masks(
        self,
        inputs: WeVisOneInputs,
        response: str,
        boxes: list[list[float]],
    ) -> list[np.ndarray]:
        # Temporary Transformer hooks and shared output buffers are not safe
        # to use concurrently.
        with self._feature_lock:
            return self._decode_masks_locked(inputs, response, boxes)

    def _decode_masks_locked(
        self,
        inputs: WeVisOneInputs,
        response: str,
        boxes: list[list[float]],
    ) -> list[np.ndarray]:
        if self._torch is None or self.config is None or self.seg_token_id is None:
            raise RuntimeError("WeVisOne runtime has not been initialized.")
        torch = self._torch
        model = self._load_feature_model()
        teacher = self.processor.prepare_teacher_inputs(inputs, response)
        grid_thw = teacher.get("image_grid_thw")
        if grid_thw is None:
            raise RuntimeError("WeVisOne processor did not return image_grid_thw.")
        old_use_cache = getattr(model.config, "use_cache", True)
        model.config.use_cache = False
        try:
            with torch.inference_mode():
                with VisualFeatureCapture(
                    model,
                    feature_layers=self.config.vision_feature_layers,
                ) as visual_capture:
                    with LastHiddenCapture(model) as hidden_capture:
                        output = model(
                            **teacher,
                            output_hidden_states=False,
                            return_dict=True,
                            use_cache=False,
                        )
        finally:
            model.config.use_cache = old_use_cache

        hidden = hidden_capture.hidden
        if hidden is None:
            hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            raise RuntimeError("Transformers returned no final hidden state for <OBJ> decoding.")
        t_seg = extract_t_seg(hidden, teacher["input_ids"], self.seg_token_id)[0]
        count = min(len(boxes), int(t_seg.shape[0]))
        if count == 0:
            return []
        if count > self.max_objects:
            raise ValueError(
                f"The compiled pixel decoder supports at most {self.max_objects} objects; received {count}."
            )
        visual_maps = per_sample_premerge_feature_maps(
            visual_capture.premerge_features,
            self.config.vision_feature_layers,
            grid_thw,
            self.spatial_merge_size,
        )[0]
        target_grid = (self.feature_grid, self.feature_grid)
        visual_maps = [
            torch.nn.functional.interpolate(
                feature.float(),
                size=target_grid,
                mode="bilinear",
                align_corners=False,
            )
            if tuple(feature.shape[-2:]) != target_grid
            else feature.float()
            for feature in visual_maps
        ]
        device = self.decoder_backend.device
        decoder_image = self._decoder_image_tensor(
            inputs.image,
            device,
            image_size=self.config.cnn_image_size,
        )
        features = [feature.to(device=device, dtype=torch.float32) for feature in visual_maps]
        boxes_tensor = torch.tensor(boxes[:count], device=device, dtype=torch.float32)
        t_seg = t_seg[:count].to(device=device, dtype=torch.float32)
        if count == 1:
            # torch.export specializes a dynamic dimension with minimum 1 to 2.
            # The decoder is permutation-equivariant over identical queries, so
            # duplicating the sole query preserves its mask and satisfies the
            # compiled engine's minimum shape.
            boxes_tensor = torch.cat((boxes_tensor, boxes_tensor), dim=0)
            t_seg = torch.cat((t_seg, t_seg), dim=0)
        logits = self.decoder_backend.run(
            self.decoder_program,
            decoder_image,
            *features,
            t_seg,
            boxes_tensor,
        )
        probabilities = logits[:count].sigmoid().detach().float().cpu().numpy()
        return [self._restore_mask(mask, inputs) for mask in probabilities]

    def _load_feature_model(self) -> Any:
        if self._feature_model is not None:
            return self._feature_model
        from transformers import AutoModelForImageTextToText

        torch = self._torch
        dtype = getattr(torch, self.feature_dtype_name)
        self._feature_model = AutoModelForImageTextToText.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            trust_remote_code=False,
            dtype=dtype,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).to(self.feature_device).eval()
        return self._feature_model

    def _release_feature_model(self) -> None:
        model, self._feature_model = self._feature_model, None
        del model
        gc.collect()
        if self._torch is not None and self.feature_device.startswith("cuda"):
            self._torch.cuda.empty_cache()

    @staticmethod
    def _decoder_image_tensor(
        image: Image.Image,
        device: Any,
        *,
        image_size: int = 1024,
    ) -> Any:
        torch = __import__("torch")
        array = np.asarray(
            image.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        )
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous().div_(255.0).unsqueeze(0)
        return tensor.to(device=device)

    def _restore_mask(self, mask: np.ndarray, inputs: WeVisOneInputs) -> np.ndarray:
        if self._torch is None:
            raise RuntimeError("WeVisOne runtime has not been initialized.")
        probabilities = self._torch.from_numpy(np.asarray(mask, dtype=np.float32))[None, None]
        restored = self._torch.nn.functional.interpolate(
            probabilities,
            size=(inputs.source_size[1], inputs.source_size[0]),
            mode="bilinear",
            align_corners=False,
        )
        return restored[0, 0].numpy()


__all__ = ["WeVisOneResult", "WeVisOneTensorRTRuntime", "parse_boxes", "parse_seg_boxes"]
