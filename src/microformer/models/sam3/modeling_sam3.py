"""SAM3 inference calls backed by serialized Torch-TensorRT programs."""

from __future__ import annotations

from typing import Any

import torch


class Sam3TensorRTRuntime:
    """Small model-specific adapter over ``backends.tensorrt``."""

    def __init__(
        self,
        backend: Any,
        processor: Any,
        *,
        score_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        semantic_threshold: float = 0.5,
        tracker_mask_threshold: float = 0.0,
    ) -> None:
        self.backend = backend
        self.processor = processor
        self.score_threshold = score_threshold
        self.mask_threshold = mask_threshold
        self.semantic_threshold = semantic_threshold
        self.tracker_mask_threshold = tracker_mask_threshold

    @property
    def device(self) -> torch.device:
        return self.backend.device

    @torch.inference_mode()
    def predict(
        self,
        *,
        image: Any,
        text: str,
        input_boxes: list[list[float]] | None = None,
        input_boxes_labels: list[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        inputs = self.processor.prepare_image(
            image=image,
            text=text,
            input_boxes=input_boxes,
            input_boxes_labels=input_boxes_labels,
            device=self.device,
        )
        outputs = self.backend.run(
            "sam3_detector",
            inputs["pixel_values"],
            inputs["input_ids"],
            inputs["attention_mask"],
            inputs["input_boxes"],
            inputs["input_boxes_labels"],
        )
        if len(outputs) == 3:
            masks, boxes, logits = outputs
            presence_logits = None
            semantic_seg = None
        elif len(outputs) == 5:
            masks, boxes, logits, presence_logits, semantic_seg = outputs
        else:
            raise RuntimeError(
                "SAM3 detector artifact must return three legacy tensors or five tensors "
                f"including presence and semantic outputs; received {len(outputs)}."
            )
        return {
            "pred_masks": masks,
            "pred_boxes": boxes,
            "pred_logits": logits,
            "presence_logits": presence_logits,
            "semantic_seg": semantic_seg,
            "original_sizes": inputs["original_sizes"],
        }

    @torch.inference_mode()
    def predict_tracker_prompt(
        self,
        *,
        image: Any,
        points: list[list[float]] | None = None,
        point_labels: list[int] | None = None,
        box: list[float] | None = None,
        previous_state: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        if (points is not None and box is not None) or (
            points is None and box is None and previous_state is None
        ):
            raise ValueError("Provide one prompt for initialization, or a previous state for propagation.")
        inputs = self.processor.prepare_tracker_prompt(
            image=image,
            points=points,
            point_labels=point_labels,
            box=box,
            device=self.device,
        )
        has_memory = previous_state is not None
        if previous_state is None:
            previous_memory = torch.zeros(
                self.processor.tracker_memory_shape,
                device=self.device,
                dtype=torch.float16,
            )
            previous_memory_pos = torch.zeros_like(previous_memory)
            previous_pointer = torch.zeros(
                (1, 1, self.processor.tracker_hidden_size),
                device=self.device,
                dtype=torch.float16,
            )
        else:
            previous_memory = previous_state["memory"]
            previous_memory_pos = previous_state["memory_pos"]
            previous_pointer = previous_state["pointer"]
        has_memory_tensor = torch.tensor(has_memory, device=self.device)
        (
            pred_masks,
            high_res_masks,
            object_pointer,
            object_score_logits,
            iou_scores,
            next_memory,
            next_memory_pos,
        ) = self.backend.run(
            "sam3_tracker_step",
            inputs["pixel_values"],
            inputs["input_points"],
            inputs["input_labels"],
            previous_memory,
            previous_memory_pos,
            previous_pointer,
            has_memory_tensor,
        )
        return {
            "pred_masks": pred_masks,
            "high_res_masks": high_res_masks,
            "object_pointer": object_pointer,
            "object_score_logits": object_score_logits,
            "iou_scores": iou_scores,
            "original_sizes": inputs["original_sizes"],
            "tracker_state": {
                "memory": next_memory,
                "memory_pos": next_memory_pos,
                "pointer": object_pointer,
            },
        }

    def postprocess(
        self,
        prediction: dict[str, torch.Tensor],
        *,
        score_threshold: float | None = None,
        mask_threshold: float | None = None,
    ):
        return self.processor.postprocess(
            prediction,
            score_threshold=self.score_threshold if score_threshold is None else score_threshold,
            mask_threshold=self.mask_threshold if mask_threshold is None else mask_threshold,
        )
