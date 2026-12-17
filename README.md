# Istidrak - Delivery Exception Triage Service

## Quick Summary

Istidrak is a containerized FastAPI service for triaging delivery-exception reports. It recommends `normal` for routine review or `high` for early review using Logistic Regression model `istidrak-lr-v0.1.0`. The recommendation threshold is controlled by `PRIORITY_THRESHOLD`, whose default is `0.70`.

The synthetic dataset contains `600` rows generated locally by `data/generate_data.py` with `seed=42`. It contains `376` `high` labels and `224` `normal` labels. Triage-time features are:

- `delay_hours`: `0` to `168`, including fractional values
- `failed_delivery_attempts`: integer `0` to `10`
- `alternative_available`: boolean

## Problem, Triage Trade-offs, and Users

The service helps operations staff order delivery work by reported urgency and repeated delivery failures instead of processing reports only in arrival order. A human review still decides the final response.

- If an urgent report is classified as `normal`, it can wait longer and miss a time-sensitive intervention window.
- If too many reports are classified as `high`, the early-review queue can become overloaded and delay genuinely urgent work.

Operations agents use the recommendations during report review, shift supervisors use the threshold setting to control queue pressure, and integration or technical reviewers call the API and verify model readiness, validation, and release behavior.

## Key Result

Labels are generated from:

```text
risk_score =
  0.015 * delay_hours
  + 0.22 * failed_delivery_attempts
  - 0.65 * alternative_available
```

The label is `high` when `risk_score >= 1.65`; otherwise it is `normal`.

The model is trained with `StandardScaler` plus `LogisticRegression` after a stratified `75/25` split with `random_state=42`. `src/train.py` saves the trained bundle to `artifacts/model.joblib`.

The test confusion matrix, with `[actual 0/1 rows, pred 0/1 cols]`, is:

```text
[[54, 2],
 [ 1, 93]]
```

The first test misclassification is at `idx=500`: `delay_hours=123.77`, `failed_delivery_attempts=2.0`, `alternative_available=True`. The actual label is `0`/`normal`, but the model predicts `1`/`high` with `prob_high=0.5986`.

These results are from synthetic data and do not prove real-world performance.

### Container Verification

| Image / container | Verified setting | `score` | `threshold_used` | `priority` |
| :--- | :--- | :--- | :--- | :--- |
| `istidrak-service:trial` (`sha256:10a36325cce344fe57bd3c24fe40f6039384121891bc704e5f7cde5369334e4f`, `796MB`) | `0.70` | `0.002519` | `0.7` | `normal` |
| `istidrak-mansour-istidrak-api-1` | `0.50` | `0.002519` | `0.5` | `normal` |

The same image identification was verified for the container threshold checks.

## Confidence-Threshold Strategy

The running application compares the model score with `PRIORITY_THRESHOLD`:

```text
score >= PRIORITY_THRESHOLD -> high
score <  PRIORITY_THRESHOLD -> normal
```

`Settings` reads `PRIORITY_THRESHOLD` from the environment. It uses `0.70` when the value is absent or empty. A non-numeric value or a value outside `[0, 1]` raises a clear configuration error rather than silently falling back to the default.

To diagnose a threshold change:

1. A configuration error means the new setting did not reach the application: the value was invalid or outside `[0, 1]`.
2. A stale `threshold_used` means the setting may not have reached the running process, commonly because the Compose container was not recreated.
3. If a recreated application reports the new `threshold_used`, the setting reached the application. The verified `0.002519` score remains below both `0.70` and `0.50`, so it does not cross the threshold and remains `normal`.

## Technical Pipeline

```text
+----------+        +---------------------------+
|  Client  | --->   | POST /v1/predict         |
+----------+        | Pydantic validation      |
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    | Settings                  |
                    | MODEL_PATH / MODEL_VERSION|
                    | PRIORITY_THRESHOLD        |
                    +-------------+-------------+
                                  |
                                  v
+-----------+       +---------------------------+
| /health   |       | ModelStore                |
| /ready    |       | load / readiness check    |
+-----+-----+       +-------------+-------------+
      |                           |
      v                           v
  200 / 503                 200 / 422 / 503
                                  |
                                  v
                    +---------------------------+
                    | Logistic Regression score |
                    | score >= threshold ?      |
                    | high : normal             |
                    +-------------+-------------+
                                  |
                                  v
                    {priority, score,
                     model_version,
                     threshold_used}
```

1. `PredictRequest` validates `delay_hours` from `0.0` through `168.0`, `failed_delivery_attempts` as a strict integer from `0` through `10`, and `alternative_available` as a strict boolean.
2. `Settings` reads the model path, model version, and `PRIORITY_THRESHOLD` from the environment. `.env.example` documents `MODEL_PATH=artifacts/model.joblib`, `MODEL_VERSION=istidrak-lr-v0.1.0`, `PRIORITY_THRESHOLD=0.70`, `APP_HOST=0.0.0.0`, and `APP_PORT=8000`.
3. `ModelStore` loads `artifacts/model.joblib` at application startup. `GET /health` returns `200` with `{"status":"ok"}` even if the model is unavailable. `GET /ready` and `POST /v1/predict` return `503` when the model is not ready.
4. Invalid prediction input returns `422`. An invalid `failed_delivery_attempts` value, such as `1.5`, demonstrates strict integer validation.
5. When the model is ready, `ModelStore` builds the feature row and returns the rounded probability for the `high` class. `classify_priority` compares it with `Settings.priority_threshold` and returns the priority, score, model version, and threshold used.

## Repository Structure

```text
.
|-- .env.example
|-- .github/
|   `-- workflows/
|       `-- pr.yml
|-- app/
|   |-- __init__.py
|   |-- config.py
|   |-- decision.py
|   |-- main.py
|   `-- model_loader.py
|-- artifacts/
|   `-- model.joblib
|-- data/
|   |-- deliveries.csv
|   `-- generate_data.py
|-- src/
|   |-- __init__.py
|   `-- train.py
|-- tests/
|   |-- __init__.py
|   `-- test_all.py
|-- Dockerfile
|-- compose.yaml
|-- pyproject.toml
|-- requirements.txt
`-- README.md
```

## Quick Start

Install the dependencies and generate, train, and verify the project:

```bash
pip install -r requirements.txt
python data/generate_data.py
python -m src.train
ruff check .
ruff format --check .
mypy app src
pytest
```

Build or run the image with Compose:

```bash
docker compose up -d --build
curl -f http://localhost:8000/health
curl -f http://localhost:8000/ready
```

To apply a threshold, recreate the service container:

```bash
PRIORITY_THRESHOLD=0.70 docker compose up -d --force-recreate
PRIORITY_THRESHOLD=0.50 docker compose up -d --force-recreate
```

The repository workflow in `.github/workflows/pr.yml` also builds `istidrak-service:pr`, saves the image artifact, loads it, starts `istidrak-check`, checks `/ready`, and submits a prediction request.

### API Examples

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "delay_hours": 120.0,
    "failed_delivery_attempts": 6,
    "alternative_available": false
  }'
```

A ready model at the default threshold returns:

```json
{
  "priority": "high",
  "score": 0.999852,
  "model_version": "istidrak-lr-v0.1.0",
  "threshold_used": 0.7
}
```

Status behavior:

- `GET /health`: `200` while the process is running
- `GET /ready`: `200` when the model is ready; `503` when it is not
- `POST /v1/predict`: `200` for valid ready-model input; `422` for invalid input; `503` when the model is unavailable

## Review, Release Evidence, and Attribution

- PR `#1` on branch `feat/istidrak`, authored by `MansourBam`.
- GitHub Actions run: https://github.com/MansourBam/Istidrak-Mansour/actions/runs/49902400786
- Workflow name: `PR Quality, Tests & Image Verification #1`
- Workflow setting demonstrated: `PRIORITY_THRESHOLD`
- Documented commits on `main`: `3e9fcc2dd89b6d943f79898c3624b2dec4620412` and `7a0b3ed`.
- This project is attributed to SDAIA Academy's Awlawiya challenge, dated `December 2026`.
- The dataset is generated locally by `data/generate_data.py`; AI assistance was used in implementation, verification, and documentation.
