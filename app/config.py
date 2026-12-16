from dataclasses import dataclass
import math
import os
from pathlib import Path


class ConfigurationError(ValueError):
    """Raised when runtime environment settings are invalid."""


def parse_priority_threshold(raw_value: str | None) -> float:
    if raw_value is None or raw_value.strip() == "":
        return 0.70
    cleaned = raw_value.strip()
    try:
        threshold = float(cleaned)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid PRIORITY_THRESHOLD '{raw_value}': must be numeric in [0.0, 1.0]."
        ) from exc
    if math.isnan(threshold) or math.isinf(threshold) or not (0.0 <= threshold <= 1.0):
        raise ConfigurationError(
            f"Invalid PRIORITY_THRESHOLD '{raw_value}': must be within [0.0, 1.0]."
        )
    return threshold


@dataclass(frozen=True)
class Settings:
    model_path: Path
    model_version: str
    priority_threshold: float
    host: str
    port: int

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_path=Path(os.getenv("MODEL_PATH", "artifacts/model.joblib")),
            model_version=os.getenv("MODEL_VERSION", "istidrak-lr-v0.1.0"),
            priority_threshold=parse_priority_threshold(os.getenv("PRIORITY_THRESHOLD")),
            host=os.getenv("APP_HOST", "0.0.0.0"),
            port=int(os.getenv("APP_PORT", "8000")),
        )
