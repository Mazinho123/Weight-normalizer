"""Offline model architecture → GGUF type mapping.

Maps HuggingFace model_type values to their corresponding GGUF architecture
identifiers used by llama.cpp's convert_hf_to_gguf.py.
"""

from __future__ import annotations

# Maps HuggingFace model_type → GGUF architecture name
GGUF_ARCH_MAP: dict[str, str] = {
    "llama": "llama",
    "mistral": "llama",
    "mixtral": "llama",
    "qwen2": "qwen2",
    "qwen2_moe": "qwen2",
    "gemma": "gemma",
    "gemma2": "gemma",
    "gemma3": "gemma",
    "glm": "glm",
    "chatglm": "glm",
    "deepseek_v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "phi3": "phi3",
    "starcoder2": "starcoder2",
    "falcon": "falcon",
    "bert": "bert",
    "nomic_bert": "bert",
    "cohere": "cohere",
    "command-r": "cohere",
}

# Known architecture families for display purposes
ARCH_FAMILIES: dict[str, list[str]] = {
    "llama": ["llama", "mistral", "mixtral"],
    "qwen2": ["qwen2", "qwen2_moe"],
    "gemma": ["gemma", "gemma2", "gemma3"],
    "glm": ["glm", "chatglm"],
    "deepseek2": ["deepseek_v2", "deepseek_v3"],
    "phi3": ["phi3"],
    "starcoder2": ["starcoder2"],
    "falcon": ["falcon"],
    "bert": ["bert", "nomic_bert"],
    "cohere": ["cohere", "command-r"],
}


def get_gguf_arch(model_type: str) -> str | None:
    """Look up the GGUF architecture for a given HuggingFace model_type.

    Returns:
        The GGUF architecture name, or None if the model_type is unknown.
    """
    return GGUF_ARCH_MAP.get(model_type.lower())


def is_supported_arch(model_type: str) -> bool:
    """Check if a model architecture is supported for GGUF conversion."""
    return model_type.lower() in GGUF_ARCH_MAP


def list_supported_archs() -> list[str]:
    """Return a sorted list of all supported model_type values."""
    return sorted(GGUF_ARCH_MAP.keys())
