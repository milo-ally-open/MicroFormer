"""TensorRT-LLM model provider for the Mage-VL checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

from tensorrt_llm._torch.models.checkpoints.hf.qwen3vl_weight_mapper import Qwen3VLHfWeightMapper
from tensorrt_llm._torch.models.modeling_qwen3vl import (
    Qwen3VLModelBase,
    Qwen3VisionModelBase,
)
from tensorrt_llm._torch.models.modeling_utils import ModelConfig, register_auto_model, register_vision_encoder
from tensorrt_llm.inputs import (
    ContentFormat,
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
    register_input_processor,
    support_multimodal_disaggregated,
)

from .modular_mage_vl import MageVLVisionPretrainedModel, build_patch_positions
from .processing_mage_vl import MageVLTRTInputProcessor


_MAGE_ARCHITECTURE = "MageVLForConditionalGeneration"
_QWEN3_VL_RUNTIME_ARCHITECTURE = "Qwen3VLForConditionalGeneration"


class MageVLHfWeightMapper(Qwen3VLHfWeightMapper):
    """Adapt compressed-tensors INT4 blocks to TRT-LLM's AWQ loader format."""

    def filter_weights(self, prefix: str, weights: Any) -> dict[str, torch.Tensor]:
        module_weights = super().filter_weights(prefix, weights)
        packed = module_weights.pop("weight_packed", None)
        if packed is None:
            return module_weights
        shape = module_weights.pop("weight_shape", None)
        if shape is None:
            raise ValueError(f"Compressed Mage-VL tensor has no weight_shape: {prefix}")
        original_shape = torch.Size(int(dimension) for dimension in shape.tolist())
        unpacked = unpack_from_int32(packed, 4, original_shape)
        if unpacked.shape[0] % 2:
            raise ValueError(f"Mage-VL INT4 output width must be even: {prefix}")
        low = unpacked[0::2].to(torch.int16) & 0x0F
        high = (unpacked[1::2].to(torch.int16) & 0x0F) << 4
        # compressed-tensors packs the input axis into int32 words. TRT-LLM's
        # W4A16 loader expects adjacent output channels in each int8 element.
        module_weights["weight"] = (low | high).to(torch.int8).contiguous()
        return module_weights


class MageVLVisual(nn.Module):
    """TRT-LLM vision wrapper that runs the checkpoint's own Mage-VL ViT."""

    def __init__(self, model_config: ModelConfig[Any]) -> None:
        super().__init__()
        config = model_config.pretrained_config
        model_path = getattr(config, "_name_or_path", "")
        if not model_path or not Path(model_path).is_dir():
            raise FileNotFoundError(
                "Mage-VL TRT-LLM loading requires a local checkpoint path in config._name_or_path."
            )
        self._build_patch_positions = build_patch_positions
        self.hf_visual = MageVLVisionPretrainedModel._from_config(config.vision_config)
        self.config = config.vision_config

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        patch_positions = self._build_patch_positions(
            grid_thw,
            spatial_merge_size=self.config.spatial_merge_size,
        ).to(device=pixel_values.device)
        vision_output = self.hf_visual(
            pixel_values,
            grid_thw=grid_thw,
            patch_positions=patch_positions,
            return_dict=True,
        )
        embeddings = vision_output.last_hidden_state.reshape(
            -1, vision_output.last_hidden_state.shape[-1]
        )
        return embeddings, []


class MageVisionEncoderBase(Qwen3VisionModelBase):
    """TRT-LLM's multimodal encoder shell using Mage's HF visual weights."""

    def load_weights(self, weights: dict[str, torch.Tensor], allow_partial_loading: bool = False):
        visual = self.visual.hf_visual
        prefix = "model.visual."
        visual_weights = {
            name[len(prefix):]: tensor
            for name, tensor in weights.items()
            if name.startswith(prefix)
        }
        if not visual_weights:
            if allow_partial_loading:
                return
            raise ValueError("The checkpoint contains no model.visual.* weights for Mage-VL.")
        incompatible = visual.load_state_dict(visual_weights, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError(
                "Mage-VL visual checkpoint keys do not match its bundled Transformers model. "
                f"Missing={incompatible.missing_keys[:8]}, "
                f"unexpected={incompatible.unexpected_keys[:8]}"
            )


@support_multimodal_disaggregated
@register_vision_encoder(MageVisionEncoderBase, vlm_base_model=MageVLVisual)
@register_auto_model(_MAGE_ARCHITECTURE)
@register_input_processor(
    MageVLTRTInputProcessor,
    model_type="mage_vl",
    placeholder_metadata=MultimodalPlaceholderMetadata(
        placeholder_map={"image": "<|vision_start|><|image_pad|><|vision_end|>"},
        placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
        placeholders_separator="",
        content_format=ContentFormat.STRING,
    ),
)
class MageVLForConditionalGeneration(Qwen3VLModelBase):
    """Mage-VL image/text model composed from TRT-LLM Qwen3 plus Mage ViT."""

    supports_encoder_cache = True

    def __init__(self, model_config: ModelConfig[Any], *args: Any, **kwargs: Any) -> None:
        config = model_config.pretrained_config
        architectures = list(config.architectures or [_MAGE_ARCHITECTURE])
        config.architectures = [_QWEN3_VL_RUNTIME_ARCHITECTURE]
        try:
            kwargs["vision_model_class"] = MageVLVisual
            # Mage's Qwen3 text backbone uses ordinary 1-D RoPE. The TRT-LLM
            # Qwen3-VL wrapper is used for media scheduling and embedding fusion;
            # its fused multi-axis RoPE path is disabled for this architecture.
            kwargs["disable_fuse_rope"] = True
            super().__init__(model_config, *args, **kwargs)
        finally:
            config.architectures = architectures
        # Qwen3VLModelBase marks every child text config as MRoPE. TRT-LLM's
        # executor then creates 3-axis position IDs from that marker, while
        # Mage-VL's checkpoint uses ordinary 1-D Qwen3 RoPE.
        config.text_config.rope_scaling = None
        if hasattr(config, "rope_scaling"):
            config.rope_scaling = None
        for layer in self.llm.model.layers:
            # The Qwen3-VL wrapper disables its fused MRoPE path for Mage's
            # ordinary 1-D RoPE config. Keep QK normalization, but use TRT's
            # unfused RoPE path so it consumes the scheduler's 1-D positions.
            layer.self_attn.fuse_qk_norm_rope = False
        self.original_arch = _MAGE_ARCHITECTURE

    def load_weights(self, weights: dict[str, torch.Tensor], weight_mapper: Any) -> None:
        if self.mm_encoder is not None:
            MageVisionEncoderBase.load_weights(self.mm_encoder, weights)

        mapper = MageVLHfWeightMapper()
        mapper.init_model_and_config(self.llm, self.model_config)
        language_weights = {
            name: tensor for name, tensor in weights.items() if not name.startswith("model.visual.")
        }
        self.llm.load_weights(
            language_weights,
            mapper,
            params_map={r"^model\.language_model\.(.*)$": r"model.\1"},
        )


__all__ = ["MageVLForConditionalGeneration"]
