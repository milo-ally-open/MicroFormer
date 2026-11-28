"""Tensor-only SAM3 wrappers used by the offline Torch-TensorRT builder.

The upstream Transformers modules remain the source of the model computation.
These wrappers only make input and output tensors explicit for AOT export.
"""

from __future__ import annotations

from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Sam3DetectionExportModule(nn.Module):
    """Export SAM3 text-conditioned detection and mask prediction."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        pixel_values: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
        input_boxes: Tensor,
        input_boxes_labels: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        output = self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            input_boxes=input_boxes,
            input_boxes_labels=input_boxes_labels,
        )
        return (
            output.pred_masks,
            output.pred_boxes,
            output.pred_logits,
            output.presence_logits,
            output.semantic_seg,
        )


class Sam3TrackerStepExportModule(nn.Module):
    """Export SAM3's memory-conditioned tracker step as one tensor-only graph.

    The host retains one spatial memory frame and one object pointer per tracked
    object. Video/session orchestration stays outside the compiled graph.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        pixel_values: Tensor,
        input_points: Tensor,
        input_labels: Tensor,
        previous_memory: Tensor,
        previous_memory_pos: Tensor,
        previous_pointer: Tensor,
        has_memory: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        vision = self.model.get_image_features(pixel_values, return_dict=True)
        vision_features = vision.fpn_hidden_states
        vision_positions = vision.fpn_position_encoding
        current_top = vision_features[-1]
        current_pos = vision_positions[-1]

        pointer_memory, pointer_pos = self.model._process_object_pointers(
            temporal_offsets=[1],
            pointer_tokens=[previous_pointer.squeeze(0)],
            max_object_pointers_to_use=self.model.config.max_object_pointers_in_encoder,
            batch_size=1,
            num_channels=self.model.hidden_dim,
            device=pixel_values.device,
        )
        temporal_memory_pos = previous_memory_pos + self.model.memory_temporal_positional_encoding[0]
        combined_memory = torch.cat((previous_memory, pointer_memory), dim=0)
        combined_memory_pos = torch.cat((temporal_memory_pos, pointer_pos), dim=0)
        conditioned_flat = self.model.memory_attention(
            current_vision_features=current_top,
            current_vision_position_embeddings=current_pos,
            memory=combined_memory,
            memory_posision_embeddings=combined_memory_pos,
            num_object_pointer_tokens=pointer_memory.shape[0],
        )

        height, width = self.model.backbone_feature_sizes[-1]
        conditioned = conditioned_flat.squeeze(1).permute(0, 2, 1).reshape(
            1, self.model.hidden_dim, height, width
        )
        no_memory = (current_top + self.model.no_memory_embedding).permute(1, 2, 0).reshape(
            1, self.model.hidden_dim, height, width
        )
        top_feature = torch.where(has_memory.reshape(1, 1, 1, 1), conditioned, no_memory)
        high_res_features = [
            feature.permute(1, 2, 0).reshape(1, feature.shape[-1], *size)
            for feature, size in zip(vision_features[:-1], self.model.backbone_feature_sizes[:-1])
        ]
        output = self.model._single_frame_forward(
            image_embeddings=high_res_features + [top_feature],
            input_points=input_points,
            input_labels=input_labels,
            multimask_output=True,
        )
        mask_input_height, mask_input_width = self.model.prompt_encoder.mask_input_size
        memory_mask_size = (mask_input_height * 4, mask_input_width * 4)
        memory_mask = F.interpolate(
            output.high_res_masks.float(),
            size=memory_mask_size,
            mode="bilinear",
            align_corners=False,
            antialias=False,
        ).to(output.high_res_masks.dtype)
        next_memory, next_memory_pos = self.model._encode_new_memory(
            current_vision_feats=current_top,
            pred_masks_high_res=memory_mask,
            object_score_logits=output.object_score_logits,
            is_mask_from_pts=False,
        )
        return (
            output.pred_masks,
            output.high_res_masks,
            output.object_pointer,
            output.object_score_logits,
            output.iou_scores,
            next_memory.to(current_top.dtype),
            next_memory_pos.to(current_top.dtype),
        )


def prepare_sam3_for_aot(model: nn.Module, *, image_size: int) -> nn.Module:
    """Apply fixed-shape, semantics-preserving rewrites for Torch-TensorRT export.

    The upstream decoder turns its tensor-valued 72x72 feature-map dimensions into
    Python scalars, which creates unsupported ``aten._local_scalar_dense`` nodes.
    The image processor fixes the model input size, so these dimensions can be
    specialized from that contract. The geometry encoder's torchvision ROIAlign
    custom op is replaced with torchvision's equivalent tensor implementation.
    """
    import importlib

    from transformers.models.sam3.modeling_sam3 import (
        Sam3DetrDecoder,
        Sam3GeometryEncoder,
        box_cxcywh_to_xyxy,
    )

    if image_size % 14:
        raise ValueError("SAM3 image_size must be divisible by its 14-pixel feature stride.")
    feature_size = image_size // 14
    roi_module = importlib.import_module("torchvision.ops.roi_align")
    roi_align_tensor = roi_module._roi_align
    convert_boxes = roi_module.convert_boxes_to_roi_format

    def fixed_rpb(self: Any, reference_boxes: Tensor, spatial_shape: Any) -> Tensor:
        return Sam3DetrDecoder._get_rpb_matrix(
            self, reference_boxes, (feature_size, feature_size)
        )

    def tensor_encode_boxes(
        self: Any,
        boxes: Tensor,
        boxes_mask: Tensor,
        boxes_labels: Tensor,
        vision_features: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch_size, num_boxes = boxes.shape[:2]
        height, width = vision_features.shape[-2:]
        boxes_embed = self.boxes_direct_project(boxes)
        boxes_xyxy = box_cxcywh_to_xyxy(boxes)
        scale = boxes_xyxy.new_tensor([width, height, width, height]).view(1, 1, 4)
        boxes_xyxy = boxes_xyxy * scale
        rois = convert_boxes(boxes_xyxy.unbind(0))
        dtype = torch.float16 if vision_features.dtype == torch.bfloat16 else vision_features.dtype
        sampled_features = roi_align_tensor(
            vision_features.to(dtype),
            rois.to(dtype),
            1.0,
            self.roi_size[0] if isinstance(self.roi_size, (tuple, list)) else self.roi_size,
            self.roi_size[1] if isinstance(self.roi_size, (tuple, list)) else self.roi_size,
            -1,
            False,
        ).to(vision_features.dtype)
        pooled_projection = self.boxes_pool_project(sampled_features)
        pooled_projection = pooled_projection.view(batch_size, num_boxes, self.hidden_size)
        boxes_embed = boxes_embed + pooled_projection
        center_x, center_y, box_width, box_height = boxes.unbind(-1)
        pos_enc = self._encode_box_coordinates(
            center_x.flatten(), center_y.flatten(), box_width.flatten(), box_height.flatten()
        )
        pos_enc = pos_enc.view(batch_size, num_boxes, pos_enc.shape[-1])
        boxes_embed = boxes_embed + self.boxes_pos_enc_project(pos_enc)
        label_embed = self.label_embed(boxes_labels.long())
        return label_embed + boxes_embed, boxes_mask

    for module in model.modules():
        if isinstance(module, Sam3DetrDecoder):
            module._get_rpb_matrix = MethodType(fixed_rpb, module)
        elif isinstance(module, Sam3GeometryEncoder):
            module._encode_boxes = MethodType(tensor_encode_boxes, module)
    return model
