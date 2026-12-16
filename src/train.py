from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_VERSION = "istidrak-lr-v0.1.0"
FEATURE_COLS = ["delay_hours", "failed_delivery_attempts", "alternative_available"]


def train_and_evaluate(
    data_path: Path = Path("data/deliveries.csv"),
    model_path: Path = Path("artifacts/model.joblib"),
) -> None:
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLS].copy()
    X["alternative_available"] = X["alternative_available"].astype(int)
    y = (df["priority_label"] == "high").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    print(f"Model version: {MODEL_VERSION}")
    print("Confusion matrix [rows=actual 0/1, cols=pred 0/1]:")
    print(cm)

    misclassified = X_test[y_test != preds]
    if len(misclassified) > 0:
        idx = misclassified.index[0]
        row = X_test.loc[idx]
        prob = pipeline.predict_proba(X_test.loc[[idx]])[0, 1]
        print(
            f"Sample error idx={idx}: features={row.to_dict()}, "
            f"actual={y_test.loc[idx]}, pred={preds[list(X_test.index).index(idx)]}, prob_high={prob:.4f}"
        )
    else:
        print("No misclassified rows in test split; errors likely occur near decision boundary.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": pipeline, "version": MODEL_VERSION, "features": FEATURE_COLS}, model_path)
    print(f"Saved model bundle to {model_path}")


if __name__ == "__main__":
    train_and_evaluate()
