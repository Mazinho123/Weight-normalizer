"""Parse config.json from model weights to extract architecture metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Parsed model configuration metadata."""

    model_type: str = "unknown"
    num_hidden_layers: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    vocab_size: int = 0
    max_position_embeddings: int = 0
    raw: dict[str, Any] | None = None

    @property
    def estimated_params(self) -> int:
        """Estimate parameter count from architectural dimensions.

        Approximation based on transformer architecture:
        - Embedding: vocab_size * hidden_size
        - Per layer: 4 * hidden_size^2 (attention) + 2 * hidden_size * intermediate_size (FFN)
        - LM head: vocab_size * hidden_size (often tied)
        """
        if not self.hidden_size or not self.num_hidden_layers:
            return 0

        embedding_params = self.vocab_size * self.hidden_size

        # Attention: Q, K, V projections + output projection
        attn_params = 4 * self.hidden_size * self.hidden_size
        # Adjust for GQA (grouped query attention)
        if self.num_key_value_heads and self.num_attention_heads:
            kv_ratio = self.num_key_value_heads / self.num_attention_heads
            # K and V are smaller with GQA
            attn_params = self.hidden_size * self.hidden_size * (2 + 2 * kv_ratio)

        # FFN: gate + up + down projections
        ffn_intermediate = self.intermediate_size or (4 * self.hidden_size)
        ffn_params = 3 * self.hidden_size * ffn_intermediate

        # Layer norms per layer (2 per layer)
        norm_params = 4 * self.hidden_size

        per_layer = attn_params + ffn_params + norm_params

        total = embedding_params + (self.num_hidden_layers * per_layer) + embedding_params
        return int(total)


def parse_config(config_dict: dict[str, Any]) -> ModelConfig:
    """Parse a config.json dictionary into a ModelConfig."""
    return ModelConfig(
        model_type=config_dict.get("model_type", "unknown"),
        num_hidden_layers=config_dict.get("num_hidden_layers", 0),
        hidden_size=config_dict.get("hidden_size", 0),
        intermediate_size=config_dict.get("intermediate_size", 0),
        num_attention_heads=config_dict.get("num_attention_heads", 0),
        num_key_value_heads=config_dict.get("num_key_value_heads", 0),
        vocab_size=config_dict.get("vocab_size", 0),
        max_position_embeddings=config_dict.get("max_position_embeddings", 0),
        raw=config_dict,
    )


def load_config(path: Path) -> ModelConfig:
    """Load and parse a config.json file."""
    try:
        with open(path) as f:
            data = json.load(f)
        return parse_config(data)
    except (json.JSONDecodeError, OSError) as e:
        raise ValueError(f"Failed to parse config.json at {path}: {e}") from e
