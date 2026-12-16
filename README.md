# Istidrak — Delivery Exception Triage Service

## Quick Summary

Istidrak is a containerized FastAPI service for classifying delivery exception priority (`normal` vs. `high`) using a Scikit-Learn Logistic Regression model (`istidrak-lr-v0.1.0`), with decision sensitivity controlled via the `PRIORITY_THRESHOLD` environment variable. It validates incoming requests, checks service readiness (`/ready`), and returns priority predictions from `/v1/predict`.

## Key Result

- Priority decisions are governed by the configurable `PRIORITY_THRESHOLD` environment variable (such as `0.70` vs. `0.50`).
- Containerized service verification uses image `istidrak-service:trial` (`sha256:10a36325cce344fe57bd3c24fe40f6039384121891bc704e5f7cde5369334e4f`, `796MB`) running inside container `istidrak-mansour-istidrak-api-1`.
- Readiness check `GET /ready` confirms `{"status":"ready","model_version":"istidrak-lr-v0.1.0"}`.

## Threshold Strategy

- `PRIORITY_THRESHOLD` sets the probability cutoff used to assign priority (`normal` vs. `high`) without rebuilding the Docker image when recreating the container.
- Higher thresholds (such as `0.70`) require stronger predicted probability before escalating, while lower thresholds (such as `0.50`) increase sensitivity.

## Technical Pipeline

1. Incoming requests are validated against the expected schema (`delay_hours`, `failed_delivery_attempts`, `alternative_available`).
2. The container starts with `PRIORITY_THRESHOLD` and loads the trained model artifact (`istidrak-lr-v0.1.0`).
3. `GET /ready` reports service readiness and model version.
4. `POST /v1/predict` computes the prediction and applies `PRIORITY_THRESHOLD` to return the priority result.

## Verification Evidence

- **Image**: `istidrak-service:trial` (`sha256:10a36325cce344fe57bd3c24fe40f6039384121891bc704e5f7cde5369334e4f`, `796MB`)
- **Container**: `istidrak-mansour-istidrak-api-1`
- **Readiness (`GET /ready`)**: `{"status":"ready","model_version":"istidrak-lr-v0.1.0"}`

| `PRIORITY_THRESHOLD` | `POST /v1/predict` Response |
| :--- | :--- |
| `0.70` | N/A |
| `0.50` | N/A |

## Quick Start

Build and start the service with Docker Compose:

```bash
docker compose up -d --build
curl -s http://localhost:8000/ready
```

Test threshold changes without rebuilding:

```bash
PRIORITY_THRESHOLD=0.70 docker compose up -d --force-recreate
PRIORITY_THRESHOLD=0.50 docker compose up -d --force-recreate
```

## Peer Review

- Pull request and changes reviewed by [Sultan AL-Otaibi].

## Training-Program Attribution

This challenge was completed as part of the Software Engineering Practices for AI Systems (Awlawiya) workshop, delivered by SDAIA Academy. Session: December 2026.
