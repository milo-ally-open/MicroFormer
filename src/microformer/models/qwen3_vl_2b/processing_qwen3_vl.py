"""Qwen3-VL's Transformers processor and MicroFormer's request adapter."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor


class Qwen3VLInputProcessor:
    """Convert OpenAI chat messages to TensorRT-LLM prompt inputs."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        min_pixels: int = 224 * 224,
        max_pixels: int = 448 * 448,
    ) -> None:
        if min_pixels < 1 or max_pixels < min_pixels:
            raise ValueError("Image pixel limits must satisfy 1 <= min_pixels <= max_pixels.")
        self.model_path = Path(model_path)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.processor: Any | None = None

    def start(self) -> None:
        if self.processor is None:
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                local_files_only=True,
                trust_remote_code=False,
            )

    def close(self) -> None:
        self.processor = None

    def prepare_chat(self, messages: list[dict[str, Any]]) -> str | dict[str, Any]:
        if self.processor is None:
            raise RuntimeError("Qwen3-VL input processor has not been started.")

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
                    image = _decode_data_image(part["image_url"]["url"])
                    images.append(image)
                    parts.append({"type": "image"})
                else:
                    raise ValueError(f"Unsupported Qwen3-VL content part: {part.get('type')!r}.")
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
    if not isinstance(url, str) or not url.startswith("data:image/") or "," not in url:
        raise ValueError("Qwen3-VL accepts image inputs as data:image URLs.")
    header, encoded = url.split(",", 1)
    if ";base64" not in header:
        raise ValueError("Qwen3-VL image data URLs must use base64 encoding.")
    try:
        payload = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(payload)) as image:
            return image.convert("RGB").copy()
    except Exception as exc:
        raise ValueError("The Qwen3-VL image data URL is invalid or unreadable.") from exc


__all__ = ["Qwen3VLInputProcessor", "Qwen3VLProcessor"]
