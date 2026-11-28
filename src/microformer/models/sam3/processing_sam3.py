"""SAM3 preprocessing and post-processing through upstream Transformers APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class Sam3ProcessorBundle:
    """Loads local processor metadata without loading a Transformers model."""

    def __init__(self, model_path: str | Path, *, image_size: int = 1008) -> None:
        self.model_path = Path(model_path).resolve()
        self.image_size = image_size
        self._processor: Any | None = None
        self._tracker_processor: Any | None = None
        self.tracker_memory_shape = (72 * 72, 1, 64)
        self.tracker_hidden_size = 256

    @property
    def is_started(self) -> bool:
        return self._processor is not None

    def start(self) -> None:
        if self._processor is not None:
            return
        try:
            from transformers import Sam3Processor, Sam3VideoConfig, Sam3VideoProcessor
            from transformers.models.sam3_tracker_video.processing_sam3_tracker_video import Sam3TrackerVideoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "SAM3 preprocessing requires transformers==5.5.4; install the sam3-tensorrt extra."
            ) from exc
        self._processor = Sam3Processor.from_pretrained(
            str(self.model_path), local_files_only=True
        )
        video_processor = Sam3VideoProcessor.from_pretrained(
            str(self.model_path), local_files_only=True
        )
        self._tracker_processor = Sam3TrackerVideoProcessor(
            image_processor=video_processor.image_processor,
            video_processor=video_processor.video_processor,
        )
        video_config = Sam3VideoConfig.from_pretrained(
            str(self.model_path), local_files_only=True
        )
        tracker_config = video_config.tracker_config
        feature_height, feature_width = tracker_config.vision_config.backbone_feature_sizes[-1]
        self.tracker_memory_shape = (
            feature_height * feature_width,
            1,
            tracker_config.memory_encoder_output_channels,
        )
        self.tracker_hidden_size = tracker_config.memory_attention_hidden_size

    def close(self) -> None:
        self._processor = None
        self._tracker_processor = None

    def prepare_image(
        self,
        *,
        image: Any,
        text: str,
        input_boxes: list[list[float]] | None,
        input_boxes_labels: list[int] | None,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if self._processor is None:
            raise RuntimeError("SAM3 processor bundle has not been started.")
        values: dict[str, Any] = {
            "images": image,
            "text": text,
            "return_tensors": "pt",
        }
        if input_boxes:
            values["input_boxes"] = [input_boxes]
            values["input_boxes_labels"] = [input_boxes_labels or [1] * len(input_boxes)]
        encoded = self._processor(**values)
        pixel_values = encoded["pixel_values"].to(device=device, dtype=torch.float16)
        input_ids = encoded["input_ids"].to(device=device, dtype=torch.int32)
        attention_mask = encoded["attention_mask"].to(device=device, dtype=torch.bool)
        if "input_boxes" in encoded:
            boxes = encoded["input_boxes"].to(device=device, dtype=torch.float16)
            labels = encoded["input_boxes_labels"].to(device=device, dtype=torch.int32)
        else:
            boxes = torch.zeros((pixel_values.shape[0], 1, 4), device=device, dtype=torch.float16)
            labels = torch.full((pixel_values.shape[0], 1), -10, device=device, dtype=torch.int32)
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "input_boxes": boxes,
            "input_boxes_labels": labels,
            "original_sizes": encoded["original_sizes"],
        }

    def prepare_tracker_prompt(
        self,
        *,
        image: Any,
        points: list[list[float]] | None,
        point_labels: list[int] | None = None,
        box: list[float] | None = None,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Preprocess one prompt using the upstream SAM3 video-tracker processor."""
        if self._tracker_processor is None:
            raise RuntimeError("SAM3 tracker processor has not been started.")
        if box is not None:
            encoded = self._tracker_processor(
                images=image,
                input_boxes=[[box]],
                return_tensors="pt",
            )
            normalized_box = encoded["input_boxes"].to(dtype=torch.float32)
            input_points = normalized_box.reshape(1, 1, 2, 2)
            input_labels = torch.tensor([[[2, 3]]], dtype=torch.int32)
        elif points is not None:
            if not points or len(points) > 2:
                raise ValueError("The compiled SAM3 tracker accepts one or two points per object prompt.")
            labels = point_labels or [1] * len(points)
            if len(labels) != len(points):
                raise ValueError("Each tracker point must have exactly one label.")
            encoded = self._tracker_processor(
                images=image,
                input_points=[[points]],
                input_labels=[[labels]],
                return_tensors="pt",
            )
            input_points = encoded["input_points"]
            input_labels = encoded["input_labels"]
            if len(points) == 1:
                input_points = torch.nn.functional.pad(input_points, (0, 0, 0, 1))
                input_labels = torch.nn.functional.pad(input_labels, (0, 1), value=-10)
        else:
            encoded = self._tracker_processor(images=image, return_tensors="pt")
            input_points = torch.zeros((1, 1, 2, 2), dtype=torch.float32)
            input_labels = torch.full((1, 1, 2), -10, dtype=torch.int32)
        return {
            "pixel_values": encoded["pixel_values"].to(device=device, dtype=torch.float16),
            "input_points": input_points.to(device=device, dtype=torch.float32),
            "input_labels": input_labels.to(device=device, dtype=torch.int32),
            "original_sizes": torch.as_tensor(encoded["original_sizes"], device=device),
        }

    def restore_tracker_masks(
        self,
        masks: torch.Tensor,
        original_sizes: torch.Tensor,
        *,
        mask_threshold: float = 0.0,
    ) -> list[torch.Tensor]:
        """Restore tracker masks with the upstream image processor implementation."""
        if self._tracker_processor is None:
            raise RuntimeError("SAM3 tracker processor has not been started.")
        restored = self._tracker_processor.post_process_masks(
            [masks[0].unsqueeze(1)],
            original_sizes.cpu().tolist(),
            mask_threshold=mask_threshold,
            binarize=True,
        )
        return restored

    def postprocess(self, prediction: dict[str, torch.Tensor], *, score_threshold: float, mask_threshold: float):
        if self._processor is None:
            raise RuntimeError("SAM3 processor bundle has not been started.")
        from transformers.models.sam3.modeling_sam3 import Sam3ImageSegmentationOutput

        output = Sam3ImageSegmentationOutput(
            pred_masks=prediction["pred_masks"],
            pred_boxes=prediction["pred_boxes"],
            pred_logits=prediction["pred_logits"],
            presence_logits=prediction["presence_logits"],
            semantic_seg=prediction["semantic_seg"],
        )
        return self._processor.post_process_instance_segmentation(
            output,
            threshold=score_threshold,
            mask_threshold=mask_threshold,
            target_sizes=prediction["original_sizes"].tolist(),
        )[0]

    def postprocess_semantic(self, prediction: dict[str, torch.Tensor], *, threshold: float = 0.5):
        if self._processor is None:
            raise RuntimeError("SAM3 processor bundle has not been started.")
        if prediction.get("semantic_seg") is None:
            raise RuntimeError(
                "This SAM3 detector artifact does not include the semantic projection output. "
                "Rebuild the detector AOT artifact to enable semantic masks."
            )
        from transformers.models.sam3.modeling_sam3 import Sam3ImageSegmentationOutput

        output = Sam3ImageSegmentationOutput(
            pred_masks=prediction["pred_masks"],
            pred_boxes=prediction["pred_boxes"],
            pred_logits=prediction["pred_logits"],
            presence_logits=prediction["presence_logits"],
            semantic_seg=prediction["semantic_seg"],
        )
        return self._processor.image_processor.post_process_semantic_segmentation(
            output,
            target_sizes=prediction["original_sizes"].tolist(),
            threshold=threshold,
        )[0]
