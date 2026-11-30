"""WeVisOne-VL image preparation for TensorRT-LLM and Transformers."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from .prompts import build_prompt


SYSTEM_PROMPT = "You are a helpful assistant."


@dataclass(frozen=True)
class WeVisOneInputs:
    """Inputs shared by generation, feature capture, and mask postprocessing."""

    image: Image.Image
    source_size: tuple[int, int]
    prompt: str
    generation_input: str | dict[str, Any]


class WeVisOneProcessor:
    """Load the local Qwen3-VL processor and build model-specific prompts."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        min_pixels: int = 200704,
        max_pixels: int = 200704,
    ) -> None:
        if min_pixels < 1 or max_pixels < min_pixels:
            raise ValueError("Image pixel limits must satisfy 1 <= min_pixels <= max_pixels.")
        self.model_path = Path(model_path).expanduser().resolve()
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.processor: Any | None = None

    @property
    def tokenizer(self) -> Any:
        if self.processor is None:
            raise RuntimeError("WeVisOne processor has not been started.")
        return self.processor.tokenizer

    def start(self) -> None:
        if self.processor is not None:
            return
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            trust_remote_code=False,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

    def close(self) -> None:
        self.processor = None

    def prepare_task(
        self,
        image: Image.Image,
        *,
        task: str,
        query: str | list[str] = "",
        prompt: str | None = None,
    ) -> WeVisOneInputs:
        if self.processor is None:
            raise RuntimeError("WeVisOne processor has not been started.")
        source = image.convert("RGB")
        prompt = prompt or build_prompt(task, query, image_size=source.size)
        generation_input = self._generation_input(source, prompt)
        return WeVisOneInputs(
            image=source,
            source_size=source.size,
            prompt=prompt,
            generation_input=generation_input,
        )

    def prepare_chat(self, messages: list[dict[str, Any]]) -> str | dict[str, Any]:
        """Translate OpenAI image/text content into TensorRT-LLM prompt inputs."""
        if self.processor is None:
            raise RuntimeError("WeVisOne processor has not been started.")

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
                    raise ValueError(f"Unsupported WeVisOne content part: {part.get('type')!r}.")
            hf_messages.append({"role": message["role"], "content": parts})

        text = self.processor.apply_chat_template(
            hf_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if not images:
            return text
        return {
            "prompt": text,
            "multi_modal_data": {"image": images},
            "mm_processor_kwargs": self._mm_processor_kwargs(),
        }

    def prepare_teacher_inputs(
        self,
        inputs: WeVisOneInputs,
        response: str,
    ) -> Any:
        """Tokenize prompt plus generated answer for the official feature pass."""
        if self.processor is None:
            raise RuntimeError("WeVisOne processor has not been started.")
        messages = self._messages(inputs.image, inputs.prompt)
        messages.append({"role": "assistant", "content": response})
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return self.processor(
            text=[text],
            images=[inputs.image],
            padding=True,
            return_tensors="pt",
        )

    def _generation_input(self, image: Image.Image, prompt: str) -> dict[str, Any]:
        text = self.processor.apply_chat_template(
            self._messages(image, prompt),
            tokenize=False,
            add_generation_prompt=True,
        )
        return {
            "prompt": text,
            "multi_modal_data": {"image": [image]},
            "mm_processor_kwargs": self._mm_processor_kwargs(),
        }

    @staticmethod
    def _messages(image: Image.Image, prompt: str) -> list[dict[str, Any]]:
        del image  # The real image is supplied alongside this placeholder to TRT-LLM.
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            },
        ]

    def _mm_processor_kwargs(self) -> dict[str, int]:
        return {"min_pixels": self.min_pixels, "max_pixels": self.max_pixels}


def _decode_data_image(url: str) -> Image.Image:
    if not isinstance(url, str) or not url.startswith("data:image/") or "," not in url:
        raise ValueError("WeVisOne accepts image inputs as data:image URLs.")
    header, encoded = url.split(",", 1)
    if ";base64" not in header:
        raise ValueError("WeVisOne image data URLs must use base64 encoding.")
    try:
        payload = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(payload)) as image:
            return image.convert("RGB").copy()
    except Exception as exc:
        raise ValueError("The WeVisOne image data URL is invalid or unreadable.") from exc


__all__ = ["WeVisOneInputs", "WeVisOneProcessor"]
