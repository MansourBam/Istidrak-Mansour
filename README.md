# Istidrak — Delivery Exception Triage Service

## Quick Summary
Istidrak is a containerized FastAPI service for classifying delivery-exception priority (`normal` for routine review vs. `high` for early review) using a Logistic Regression model (`istidrak-lr-v0.1.0`), controlled via `PRIORITY_THRESHOLD` (default `0.70`).

## Problem, Triage Trade-offs, and Users
- **Ordering the work:** Prioritizes time-sensitive or repeatedly failed delivery exceptions over arrival-order queues while keeping final decisions with human staff.
- **If an urgent report is classified as `normal`:** High-priority or long-delayed shipments can wait longer and miss intervention windows.
- **If too many reports are sent to `high`:** The early-review queue becomes overloaded and slows down response on critical cases.
- **Users:** Operations agent (reviews recommendation and decides escalation), shift supervisor (sets and audits `PRIORITY_THRESHOLD`), and integration/technical reviewer (calls API, inspects errors, and reruns the release).

## Data, Model, and Evaluation
- **Data source & generation:** Synthetic dataset (`600` rows) generated locally via `data/generate_data.py` (`seed=42`) with no real names, phones, addresses, or shipment numbers.
- **Features (triage-time only):** `delay_hours` (`0` to `168`, fractions allowed), `failed_delivery_attempts` (`0` to `10`, integer), `alternative_available` (`true` or `false`), and training target `priority_label` (`normal` or `high`, not sent to `/v1/predict`).
- **Labeling & class counts:** Labeled by `risk_score = 0.015 * delay_hours + 0.22 * failed_delivery_attempts - 0.65 * alternative_available` (`>= 1.65` -> `high`, else `normal`) - `high`: `376`, `normal`: `224`.
- **Reproducibility & training:** Generate data with `python3 data/generate_data.py` and train/save the artifact with `python3 src/train.py` (writes `artifacts/model.joblib` with `istidrak-lr-v0.1.0` so container startup loads the saved artifact without retraining).
- **Evaluation & model limits:** Trained with Logistic Regression (`StandardScaler` + `LogisticRegression`) on a stratified `75/25` train/test split (`random_state=42`). Confusion matrix `[actual 0/1 rows, pred 0/1 cols]` on the test set: `[[54, 2], [1, 93]]`. At `idx=500` (`delay_hours=123.77`, `failed_delivery_attempts=2.0`, `alternative_available=True`), the model predicted `1` (`high`, `prob_high=0.5986`) while the ground-truth label was `0` (`normal`), showing how linear probability boundaries can misclassify points near the decision margin. Results on synthetic/offline data do not prove real-world performance.

## Architecture and Configuration
- **Flow:** Client -> FastAPI (`GET /health`, `GET /ready`, `POST /v1/predict` with Pydantic validation) -> reads `Settings` (`.env.example` / `PRIORITY_THRESHOLD` default `0.70`, model path/version) -> checks `ModelStore` readiness (`503` when model is not ready while `/health` remains `200`) -> scores features and compares `score >= threshold` to return `priority`, `score`, `model_version`, and `threshold_used`.
- **Config validation:** Rejects non-numeric values or values outside `0` to `1` with a clear configuration error rather than silently falling back to the default.

## Verification Evidence
- **Image:** `istidrak-service:trial` (`sha256:10a36325cce344fe57bd3c24fe40f6039384121891bc704e5f7cde5369334e4f`, `796MB`)
- **Container:** `istidrak-mansour-istidrak-api-1`
- **Readiness (`GET /ready`):** `{"status":"ready","model_version":"istidrak-lr-v0.1.0"}`

| Threshold setting | `score` | `threshold_used` | `priority` | Image ID |
| :--- | :--- | :--- | :--- | :--- |
| `0.70` | `0.002519` | `0.7` | `normal` | `sha256:10a36325cce344fe57bd3c24fe40f6039384121891bc704e5f7cde5369334e4f` |
| `0.50` | `0.002519` | `0.5` | `normal` | `sha256:10a36325cce344fe57bd3c24fe40f6039384121891bc704e5f7cde5369334e4f` |

**Diagnostic note:** A setting change that did not reach the running application shows up either as a startup/configuration error when given a non-numeric value or a number outside `[0, 1]`, or as a stale `threshold_used` value when the container was not recreated after updating the environment variable. When the setting reaches the running application via a recreated container, `threshold_used` updates to the new value (`0.7` or `0.5`), while `priority` still stays `normal` if `score` (`0.002519`) has not reached or crossed that threshold.

## Quick Start, API Examples, and Checks
```bash
docker compose up -d --build
curl -s http://localhost:8000/health
curl -s http://localhost:8000/ready
PRIORITY_THRESHOLD=0.70 docker compose up -d --force-recreate
PRIORITY_THRESHOLD=0.50 docker compose up -d --force-recreate
```
- Request example: `{"delay_hours": 12.5, "failed_delivery_attempts": 2, "alternative_available": false}`
- Response example (`200`): `{"priority": "high", "score": 0.81, "model_version": "istidrak-lr-v0.1.0", "threshold_used": 0.7}` (invalid input returns `422`; unready model returns `503` without a default classification).
- Checks: `ruff check . && ruff format --check . && mypy [app_dir] && pytest`

## Review, Release Evidence, and Attribution
- **PR & review note:** Self-review / branch updates in `MansourBam/Istidrak-Mansour` - verified `threshold_used` response behavior across `0.70` and `0.50` via container recreation and documented dataset/evaluation metrics in `README.md`.
- **Actions run:** `PRIORITY_THRESHOLD` (`PR Quality, Tests & Image Verification #1`, `Dec 16, 23:54 GMT+3`, `2m 17s`, `feat/istidrak`) — https://github.com/MansourBam/Istidrak-Mansour/actions/runs/49902400786
- **Commit & guide:** Commit `3e9fcc2dd89b6d943f79898c3624b2dec4620412` | Guide: SDAIA Academy Awlawiya challenge guide (December 2026).
- **Originality & AI assistance:** Built for the Software Engineering Practices for AI Systems (Awlawiya) challenge by SDAIA Academy (December 2026). Data generated locally via `data/generate_data.py`; AI assistance was used for implementation, verification steps, and documentation.
