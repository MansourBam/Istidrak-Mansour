from pathlib import Path
from fastapi.testclient import TestClient
import pytest
from app.config import ConfigurationError, Settings, parse_priority_threshold
from app.decision import classify_priority
from app.main import create_app


def test_decision_and_threshold_acceptance_cases() -> None:
    assert classify_priority(0.60, 0.70) == "normal"
    assert classify_priority(0.60, 0.50) == "high"
    assert classify_priority(0.70, 0.70) == "high"
    with pytest.raises(ConfigurationError):
        parse_priority_threshold("1.20")
    with pytest.raises(ConfigurationError):
        parse_priority_threshold("invalid")


def test_api_integration_and_missing_model(tmp_path: Path) -> None:
    missing_settings = Settings(
        model_path=tmp_path / "missing.joblib",
        model_version="istidrak-lr-v0.1.0",
        priority_threshold=0.70,
        host="0.0.0.0",
        port=8000,
    )
    client_missing = TestClient(create_app(missing_settings))
    assert client_missing.get("/health").status_code == 200
    assert client_missing.get("/ready").status_code == 503
    res_503 = client_missing.post(
        "/v1/predict",
        json={"delay_hours": 10, "failed_delivery_attempts": 1, "alternative_available": True},
    )
    assert res_503.status_code == 503

    real_settings = Settings(
        model_path=Path("artifacts/model.joblib"),
        model_version="istidrak-lr-v0.1.0",
        priority_threshold=0.70,
        host="0.0.0.0",
        port=8000,
    )
    client_ready = TestClient(create_app(real_settings))
    assert client_ready.get("/ready").status_code == 200

    res_422 = client_ready.post(
        "/v1/predict",
        json={"delay_hours": 10, "failed_delivery_attempts": 1.5, "alternative_available": True},
    )
    assert res_422.status_code == 422

    res_200 = client_ready.post(
        "/v1/predict",
        json={"delay_hours": 120.0, "failed_delivery_attempts": 6, "alternative_available": False},
    )
    assert res_200.status_code == 200
    body = res_200.json()
    assert set(body.keys()) == {"priority", "score", "model_version", "threshold_used"}
    assert body["priority"] == "high"
    assert 0.0 <= body["score"] <= 1.0
    assert body["threshold_used"] == 0.70


def test_real_model_behavior_fixed_inputs() -> None:
    client = TestClient(
        create_app(
            Settings(
                model_path=Path("artifacts/model.joblib"),
                model_version="istidrak-lr-v0.1.0",
                priority_threshold=0.70,
                host="0.0.0.0",
                port=8000,
            )
        )
    )
    low_case = client.post(
        "/v1/predict",
        json={"delay_hours": 1.0, "failed_delivery_attempts": 0, "alternative_available": True},
    ).json()
    high_case = client.post(
        "/v1/predict",
        json={"delay_hours": 150.0, "failed_delivery_attempts": 8, "alternative_available": False},
    ).json()
    assert low_case["priority"] == "normal"
    assert high_case["priority"] == "high"
    assert high_case["score"] > low_case["score"]
