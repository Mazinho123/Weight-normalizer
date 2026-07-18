"""Plan dataclass and action types for the build pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    """Pipeline action to perform."""

    CONVERT_AND_QUANTIZE = "convert_and_quantize"
    QUANTIZE_ONLY = "quantize_only"
    SERVE = "serve"


@dataclass
class Plan:
    """Detailed build plan with resource estimates and rationale."""

    action: Action
    quant_type: str = "Q4_K_M"
    n_gpu_layers: int = 0
    ctx_size: int = 8192
    estimated_final_size: float = 0.0  # bytes
    estimated_disk_needed: float = 0.0  # bytes (includes intermediates)
    estimated_time_hours: float = 0.0
    rationale: list[str] = field(default_factory=list)

    @property
    def final_size_gb(self) -> float:
        return self.estimated_final_size / (1024**3)

    @property
    def disk_needed_gb(self) -> float:
        return self.estimated_disk_needed / (1024**3)

    def summary(self) -> str:
        lines = [
            f"Action: {self.action.value}",
            f"Quantization: {self.quant_type}",
            f"GPU layers: {self.n_gpu_layers}",
            f"Context size: {self.ctx_size}",
            f"Estimated final size: {self.final_size_gb:.2f} GB",
            f"Estimated disk needed: {self.disk_needed_gb:.2f} GB",
            f"Estimated time: {self.estimated_time_hours:.1f} hours",
        ]
        if self.rationale:
            lines.append("")
            lines.append("Rationale:")
            for r in self.rationale:
                lines.append(f"  • {r}")
        return "\n".join(lines)
