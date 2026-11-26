"""Mage-VL processors for TensorRT-LLM and MicroFormer's OpenAI API."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from .configuration_mage_vl import MageVLConfig


def _register_checkpoint_config(model_path: str | Path, *, trust_remote_code: bool = True) -> Any:
    """Register MicroFormer's local Mage config before TRT-LLM or AutoProcessor loads it."""
    config = MageVLConfig.from_pretrained(
        str(model_path),
        local_files_only=True,
    )
    model_type = getattr(config, "model_type", None)
    if not isinstance(model_type, str) or not model_type:
        raise RuntimeError("The Mage-VL checkpoint config has no model_type.")
    if model_type not in CONFIG_MAPPING:
        AutoConfig.register(model_type, type(config))
    elif CONFIG_MAPPING[model_type] is not type(config):
        raise RuntimeError(
            f"Transformers already registered a different config for model_type={model_type!r}."
        )
    return config


class MageVLTRTInputProcessor(Qwen3VLInputProcessorBase):
    """Use TRT-LLM's Qwen3-VL multimodal request preparation for Mage-VL."""

    def __init__(self, model_path: str, config: Any, tokenizer: Any, **kwargs: Any) -> None:
        trust_remote_code = kwargs.get("trust_remote_code", True)
        _register_checkpoint_config(model_path, trust_remote_code=trust_remote_code)
        super().__init__(model_path, config, tokenizer, **kwargs)


class MageVLChatInputProcessor:
    """Translate OpenAI chat messages into TRT-LLM prompt inputs."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        min_pixels: int = 200704,
        max_pixels: int = 200704,
        trust_remote_code: bool = True,
        local_files_only: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.trust_remote_code = trust_remote_code
        self.local_files_only = local_files_only
        self.processor: Any | None = None

    @property
    def tokenizer(self) -> Any:
        if self.processor is None:
            raise RuntimeError("Mage-VL chat processor has not been started.")
        return self.processor.tokenizer

    def start(self) -> None:
        if self.processor is not None:
            return
        _register_checkpoint_config(self.model_path, trust_remote_code=self.trust_remote_code)
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            str(self.model_path),
            trust_remote_code=self.trust_remote_code,
            local_files_only=self.local_files_only,
        )

    def close(self) -> None:
        self.processor = None

    def prepare_chat(self, messages: list[dict[str, Any]]) -> str | dict[str, Any]:
        if self.processor is None:
            raise RuntimeError("Mage-VL chat processor has not been started.")

        hf_messages: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, str) or content is None:
                hf_messages.append({"role": message["role"], "content": content or ""})
                continue

            parts: list[dict[str, Any]] = []
            for part in content:
                if part.get("type") == "text":
                    parts.append({"type": "text", "text": part.get("text", "")})
                elif part.get("type") == "image_url":
                    images.append(_decode_data_image(part["image_url"]["url"]))
                    parts.append({"type": "image"})
                else:
                    raise ValueError(f"Unsupported Mage-VL content part: {part.get('type')!r}.")
            hf_messages.append({"role": message["role"], "content": parts})

        prompt = self.processor.apply_chat_template(
            hf_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if not images:
            return prompt
        return {
            "prompt": prompt,
            "multi_modal_data": {"image": images},
            "mm_processor_kwargs": {
                "min_pixels": self.min_pixels,
                "max_pixels": self.max_pixels,
            },
        }


def _decode_data_image(url: str) -> Image.Image:
    if not isinstance(url, str) or not url.lower().startswith("data:image/") or "," not in url:
        raise ValueError("Mage-VL image inputs must use a data:image URL.")
    header, encoded = url.split(",", 1)
    if ";base64" not in header.lower():
        raise ValueError("Mage-VL image data URLs must use base64 encoding.")
    try:
        payload = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(payload)) as image:
            return image.convert("RGB").copy()
    except Exception as exc:
        raise ValueError("The Mage-VL image data URL is invalid or unreadable.") from exc


__all__ = ["MageVLChatInputProcessor", "MageVLTRTInputProcessor"]
