from pathlib import Path
from typing import Any
import joblib
import pandas as pd


class ModelStore:
    def __init__(self, model_path: Path, fallback_version: str) -> None:
        self.model_path = model_path
        self.fallback_version = fallback_version
        self._bundle: dict[str, Any] | None = None
        self.load()

    def load(self) -> None:
        if not self.model_path.exists():
            self._bundle = None
            return
        loaded = joblib.load(self.model_path)
        if isinstance(loaded, dict) and "model" in loaded:
            self._bundle = loaded
        else:
            self._bundle = None

    @property
    def is_ready(self) -> bool:
        return self._bundle is not None

    @property
    def model_version(self) -> str:
        if self._bundle and "version" in self._bundle:
            return str(self._bundle["version"])
        return self.fallback_version

    def predict_score(
        self,
        delay_hours: float,
        failed_delivery_attempts: int,
        alternative_available: bool,
    ) -> float:
        if not self._bundle:
            raise RuntimeError("Model is not loaded.")
        features = self._bundle.get(
            "features", ["delay_hours", "failed_delivery_attempts", "alternative_available"]
        )
        row = pd.DataFrame(
            [
                {
                    "delay_hours": float(delay_hours),
                    "failed_delivery_attempts": int(failed_delivery_attempts),
                    "alternative_available": int(alternative_available),
                }
            ]
        )[features]
        prob = float(self._bundle["model"].predict_proba(row)[0, 1])
        return round(prob, 6)
