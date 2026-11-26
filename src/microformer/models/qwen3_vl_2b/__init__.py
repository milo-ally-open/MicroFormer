"""Qwen3-VL-2B model package with lazy Transformers-compatible exports."""

from importlib import import_module

_EXPORTS = {
    "Qwen3VLConfig": (".configuration_qwen3_vl", "Qwen3VLConfig"),
    "Qwen3VLTextConfig": (".configuration_qwen3_vl", "Qwen3VLTextConfig"),
    "Qwen3VLVisionConfig": (".configuration_qwen3_vl", "Qwen3VLVisionConfig"),
    "Qwen3VLProcessor": (".processing_qwen3_vl", "Qwen3VLProcessor"),
    "Qwen3VLInputProcessor": (".processing_qwen3_vl", "Qwen3VLInputProcessor"),
    "Qwen3VLForConditionalGeneration": (".modeling_qwen3_vl", "Qwen3VLForConditionalGeneration"),
    "Qwen3VLModel": (".modeling_qwen3_vl", "Qwen3VLModel"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
