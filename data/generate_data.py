from pathlib import Path
import numpy as np
import pandas as pd


def generate_dataset(rows: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    delay_hours = np.round(rng.uniform(0.0, 168.0, size=rows), 2)
    failed_delivery_attempts = rng.integers(0, 11, size=rows)
    alternative_available = rng.choice([True, False], size=rows)

    risk_score = (
        0.015 * delay_hours
        + 0.22 * failed_delivery_attempts
        - 0.65 * alternative_available.astype(float)
    )
    priority_label = np.where(risk_score >= 1.65, "high", "normal")

    return pd.DataFrame(
        {
            "delay_hours": delay_hours,
            "failed_delivery_attempts": failed_delivery_attempts,
            "alternative_available": alternative_available,
            "priority_label": priority_label,
        }
    )


def main() -> None:
    out_path = Path("data/deliveries.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df["priority_label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
